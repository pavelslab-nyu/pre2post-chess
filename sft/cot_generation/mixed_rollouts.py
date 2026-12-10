"""Mixed rollouts: one policy plays the player side, another the opponent side.

The default generator asks ONE model to write the whole continuation in one call, so the same policy plays
both sides. Here the rollout is built move by move instead:

    root --candidate (player)--> opp --player--> opp --player--> ...   until the slot's depth, game over,
                                                                       or an unparsable / missing move

- player moves: the sampling model (e.g. the 680M model), one batched generate call per ply over all
  active slots, max_new_tokens = tokens_per_move, first legal move parsed (same parser as the default path);
- opponent moves: an `Opponent` (Stockfish in a worker pool, or a second HF model, e.g. the pretrained 50M model).

The return format equals generate_trajectories_multi_position_batched, so finalize_position_puzzle is unchanged.
The opponent settings used here must be the same ones the live responder uses at RL/eval
(rl/verl/workers/chess_responder.py), so the opponent in the SFT data matches the one the model meets there.
"""
import multiprocessing
import os
import random
from typing import Dict, List, Optional, Tuple

import chess
import chess.engine

from .policy import stockfish_sampling_policy

# ---------------------------------------------------------------------------- Stockfish opponent (pool)
_opp_engine = None
_opp_cfg: dict = {}


def _init_opp_worker(stockfish_path: str, cfg: dict, base_seed: int):
    import atexit
    global _opp_engine, _opp_cfg
    _opp_engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    atexit.register(_opp_engine.quit)
    _opp_cfg = cfg
    # forked workers share the parent's RNG state; give each its own stream
    random.seed(base_seed * 100003 + os.getpid())


def _opp_worker(fen_and_stack: Tuple[str, List[str]]) -> Optional[str]:
    fen, _ = fen_and_stack
    board = chess.Board(fen)
    legal = list(board.legal_moves)
    if not legal:
        return None
    mv = stockfish_sampling_policy(
        board, legal, _opp_engine,
        time_limit=_opp_cfg["time"], temperature=_opp_cfg["temperature"], seed=None,
        depth=_opp_cfg["depth"], top_k=_opp_cfg["top_k"],
    )
    return mv.uci() if mv is not None else None


class StockfishOpponent:
    """Stockfish softmax sampling over multipv scores (centipawns).

    NOTE: scores are in centipawns, so temperature is in centipawns too. temperature=1.0 (the generator's
    default for --sampling_policy stockfish) is effectively argmax; use e.g. 50-100 to get several distinct lines.
    """

    def __init__(self, stockfish_path: str, temperature: float, depth: Optional[int], top_k: int,
                 time_limit: float, workers: int, seed: int):
        self.cfg = {"temperature": temperature, "depth": depth, "top_k": top_k, "time": time_limit}
        self.pool = multiprocessing.Pool(workers, initializer=_init_opp_worker,
                                         initargs=(stockfish_path, self.cfg, seed))

    def batch_moves(self, boards: List[chess.Board]) -> List[Optional[chess.Move]]:
        ucis = self.pool.map(_opp_worker, [(b.fen(), []) for b in boards], chunksize=4)
        return [chess.Move.from_uci(u) if u else None for u in ucis]

    def describe(self) -> dict:
        return {"type": "stockfish", **self.cfg}

    def close(self):
        self.pool.terminate()
        self.pool.join()


# ---------------------------------------------------------------------------- HF model opponent / player
def _model_batch_moves(policy, boards: List[chess.Board], batch_size: int, tokens_per_move: int
                       ) -> List[Optional[chess.Move]]:
    """One move per board from a ModelSamplingPolicy, batched (same parser as the default rollout path)."""
    from evaluation.inference import generate_moves_batch
    if not boards:
        return []
    states = [policy._board_to_state(b) for b in boards]
    n = len(states)
    padded = ((n + 15) // 16) * 16
    outs, _ = generate_moves_batch(
        model=policy.model, tokenizer=policy.tokenizer, states=states + [states[0]] * (padded - n),
        device=policy.device, batch_size=batch_size, max_new_tokens=tokens_per_move,
        temperature=policy.temperature, top_k=None, seed=policy.seed,
    )
    moves: List[Optional[chess.Move]] = []
    for b, out in zip(boards, outs[:n]):
        mv = None
        legal = list(b.legal_moves)
        for tok in (out or "").split():
            if tok[:1].isdigit() or tok == "...":
                continue
            mv = policy._parse_move_from_output(tok, b, legal)
            break
        moves.append(mv)
    return moves


class ModelOpponent:
    def __init__(self, policy, batch_size: int, tokens_per_move: int, name: str):
        self.policy, self.batch_size, self.tpm, self.name = policy, batch_size, tokens_per_move, name

    def batch_moves(self, boards: List[chess.Board]) -> List[Optional[chess.Move]]:
        return _model_batch_moves(self.policy, boards, self.batch_size, self.tpm)

    def describe(self) -> dict:
        return {"type": "hf_model", "model": self.name, "temperature": self.policy.temperature}

    def close(self):
        pass


# ---------------------------------------------------------------------------- mixed rollout
def generate_trajectories_multi_position_mixed(
    position_specs: List[dict],
    player_policy,
    opponent,
    batch_size: int = 32,
    tokens_per_move: int = 6,
) -> List[Dict[chess.Move, List[List[chess.Move]]]]:
    """Same inputs/outputs as generate_trajectories_multi_position_batched, but alternating policies."""
    results: List[Dict[chess.Move, List[List[chess.Move]]]] = [
        {mv: [] for mv in spec["candidate_moves"]} for spec in position_specs
    ]
    # slot = [pos_idx, cand_move, board_after_candidate, remaining_plies, moves_so_far]
    slots = []
    for pi, spec in enumerate(position_specs):
        for ci, cand in enumerate(spec["candidate_moves"]):
            b = spec["board"].copy()
            b.push(cand)
            for ti in range(spec["n_traj_per_cand"][ci]):
                slots.append([pi, cand, b.copy(), max(0, spec["depths_per_slot"][ci][ti] - 1), [cand]])
    if not slots:
        return results

    active = [s for s in slots if s[3] > 0 and not s[2].is_game_over()]
    ply = 0  # ply 0 after the candidate = opponent to move
    while active:
        boards = [s[2] for s in active]
        if ply % 2 == 0:
            moves = opponent.batch_moves(boards)
        else:
            moves = _model_batch_moves(player_policy, boards, batch_size, tokens_per_move)
        nxt = []
        for s, mv in zip(active, moves):
            if mv is None or mv not in s[2].legal_moves:
                continue  # rollout ends here, like the default parser stopping at a bad token
            s[2].push(mv)
            s[4].append(mv)
            s[3] -= 1
            if s[3] > 0 and not s[2].is_game_over():
                nxt.append(s)
        active = nxt
        ply += 1

    for pi, cand, _, _, traj in slots:
        results[pi][cand].append(traj)
    return results
