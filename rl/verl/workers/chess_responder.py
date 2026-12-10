"""Responder for <call_env> INSIDE the reasoning <T> ... </T>.

At RL/eval the model writes reasoning lines such as

    <T> Ra1c1 <call_env> [reply] Bf4h2 <call_env> [reply] <sep> Ng5xe6 <call_env> [reply] ...

Every line starts from the puzzle position (extra_info FEN, player to move). For a <call_env> inside <T>,
the responder replays the current line (the moves since the last <T>/<sep>, env replies included) on that
board and answers with one opponent move in the same LAN format as the SFT data (e.g. "Pb7xc6", "Nf6d5+").
A <call_env> after </T> is the answer part and keeps the scripted Lichess replies (unchanged behaviour).

The responder settings here must equal the ones used to write the SFT data
(cot_generation/mixed_rollouts.py: StockfishOpponent), so the opponent at RL/eval matches the one in the SFT data.
"""
import random
import re
from typing import List, Optional

import chess
import chess.engine

_LAN_RE = re.compile(r"^([KQRBNP])([a-h][1-8])x?([a-h][1-8])(?:=([QRBN]))?[+#]?$")


def move_to_lan(board: chess.Board, move: chess.Move) -> str:
    """Same format as sft/cot_generation/subtree_minimax_generator.py:move_to_lan."""
    if board.is_castling(move):
        s = "O-O" if chess.square_file(move.to_square) == 6 else "O-O-O"
    else:
        piece = board.piece_at(move.from_square)
        s = (piece.symbol().upper() if piece else "P") + chess.square_name(move.from_square)
        if board.is_capture(move):
            s += "x"
        s += chess.square_name(move.to_square)
        if move.promotion:
            s += "=" + chess.piece_symbol(move.promotion).upper()
    board.push(move)
    s += "#" if board.is_checkmate() else "+" if board.is_check() else ""
    board.pop()
    return s


def parse_lan(board: chess.Board, word: str) -> Optional[chess.Move]:
    w = word.rstrip("+#")
    if w in ("O-O", "O-O-O"):
        for mv in board.legal_moves:
            if board.is_castling(mv) and (chess.square_file(mv.to_square) == 6) == (w == "O-O"):
                return mv
        return None
    m = _LAN_RE.match(w)
    if not m:
        return None
    mv = chess.Move(chess.parse_square(m.group(2)), chess.parse_square(m.group(3)),
                    promotion=chess.Piece.from_symbol(m.group(4)).piece_type if m.group(4) else None)
    return mv if mv in board.legal_moves else None


def current_line(response_text: str) -> Optional[List[str]]:
    """Move words of the reasoning line being written, or None if the reasoning is already closed."""
    if "</T>" in response_text:
        return None
    tail = re.split(r"<sep>|<T>", response_text)[-1]
    return [w for w in tail.split() if w != "<call_env>" and not w.startswith("<")]


def _stockfish_sample(board, engine, temperature, depth, top_k):
    """Copy of sft/cot_generation/policy.py:stockfish_sampling_policy (depth path), seed=None."""
    import math
    legal = list(board.legal_moves)
    if not legal:
        return None
    info_list = engine.analyse(board, chess.engine.Limit(depth=depth), multipv=min(top_k, len(legal)))
    cands, scores, seen = [], [], set()
    for e in info_list:
        pv, sc = e.get("pv", []), e.get("score")
        if not pv or sc is None or pv[0].uci() in seen:
            continue
        seen.add(pv[0].uci())
        cands.append(pv[0])
        scores.append(float(sc.pov(board.turn).score(mate_score=100000)))
    if not cands:
        return random.choice(legal)
    if temperature <= 0:
        return cands[0]

    def softmax(xs):
        m = max(x / temperature for x in xs)
        ex = [math.exp(x / temperature - m) for x in xs]
        z = sum(ex)
        return [e / z for e in ex]

    p_full = softmax(scores)
    h = -sum(max(p, 1e-12) * math.log(max(p, 1e-12)) for p in p_full)
    k = len(cands)
    width = 1 if k <= 1 else max(1, min(k, int(round(1 + (h / math.log(k)) * (k - 1)))))
    cands, scores = cands[:width], scores[:width]
    probs = softmax(scores)
    r, c = random.random(), 0.0
    for mv, p in zip(cands, probs):
        c += p
        if r <= c:
            return mv
    return cands[-1]


def _reply_one(engine, cfg, fen: str, line_words: List[str]) -> Optional[str]:
    """LAN reply for the position after `line_words` from `fen`, or None (illegal line / game over)."""
    board = chess.Board(fen)
    for w in line_words:
        mv = parse_lan(board, w)
        if mv is None:
            return None
        board.push(mv)
    if board.is_game_over() or board.turn == chess.Board(fen).turn:
        return None  # the opponent is not the side to move here
    mv = _stockfish_sample(board, engine, cfg["temperature"], cfg["depth"], cfg["top_k"])
    return move_to_lan(board, mv) if mv is not None else None


_pool_engine = None
_pool_cfg: dict = {}


def _pool_init(stockfish_path: str, cfg: dict):
    import atexit
    import os
    global _pool_engine, _pool_cfg
    _pool_engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    atexit.register(_pool_engine.quit)
    _pool_cfg = cfg
    random.seed(int.from_bytes(os.urandom(8), "little"))


def _pool_reply(args):
    fen, words = args
    try:
        return _reply_one(_pool_engine, _pool_cfg, fen, words)
    except Exception:
        return None


class StockfishResponder:
    """Stockfish multipv softmax sampling; temperature in centipawns (same as StockfishOpponent).

    reply_batch answers all <call_env> of one rollout round in a process pool (one engine per worker)."""

    def __init__(self, stockfish_path: str, temperature: float = 100.0, depth: int = 10, top_k: int = 6,
                 workers: int = 16):
        import multiprocessing
        self.cfg = {"temperature": temperature, "depth": depth, "top_k": top_k}
        self.engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        self.pool = None
        if workers > 1:
            ctx = multiprocessing.get_context("spawn")  # no fork inside a CUDA / Ray process
            self.pool = ctx.Pool(workers, initializer=_pool_init, initargs=(stockfish_path, self.cfg))

    def reply(self, fen: str, line_words: List[str]) -> Optional[str]:
        return _reply_one(self.engine, self.cfg, fen, line_words)

    def reply_batch(self, items: List[tuple]) -> List[Optional[str]]:
        if self.pool is None or len(items) < 4:
            return [self.reply(f, w) for f, w in items]
        return self.pool.map(_pool_reply, items, chunksize=max(1, len(items) // 256))

    def close(self):
        try:
            self.engine.quit()
            if self.pool is not None:
                self.pool.terminate()
        except Exception:
            pass


class ModelResponder:
    """Frozen HF chess LM as the opponent inside <T> (e.g. the pretrained 50M or the 680M model).

    This is the SAME code path as the opponent that wrote the SFT data (sft/cot_generation/mixed_rollouts.py:
    ModelOpponent -> _model_batch_moves): the state is the whole game as PGN (_board_to_state), tokens_per_move
    new tokens are sampled at `temperature` (no top-k), and the first legal move is parsed. The board is rebuilt
    from the eval prompt (the game so far, LAN, e.g. "Pd2d4 Pd7d5 ... Rc8xc4+ <T>") plus the current reasoning line.

    A model whose SFT loss skipped the opponent moves cannot play this role itself: it was never trained on the
    opponent tokens after <call_env>. In an eval where such a model wrote the reply itself, it produced e.g.
    "<T> Qb4xc4 <call_env> Qb4xc4 Nf5xe3 <call_env>" (its own move repeated where the reply belongs), and only
    ~7% of rollouts reached </T>."""

    def __init__(self, model_path: str, config_path: str, device: str = "cuda", temperature: float = 1.0,
                 batch_size: int = 128, tokens_per_move: int = 6, precision: str = "fp32"):
        # precision (speed): with the 680M model as responder, fp32 prefill took ~5 s per batch of 128 (the whole
        # game PGN is re-encoded on every call). "tf32" keeps fp32 weights and runs matmuls on TF32 tensor cores,
        # the same setting as the data generator's --model_precision tf32; "bf16" also casts the weights.
        import os
        import sys
        import torch
        if precision not in ("fp32", "tf32", "bf16"):
            raise ValueError(f"unknown precision {precision!r}")
        if precision == "tf32":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.precision = precision
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        for p in (root, os.path.join(root, "sft")):
            if p not in sys.path:
                sys.path.insert(0, p)
        from cot_generation.mixed_rollouts import ModelOpponent
        from cot_generation.subtree_minimax_generator import ModelSamplingPolicy, load_hf_model_and_tokenizer
        model, tok = load_hf_model_and_tokenizer(model_path, device, config_path=config_path,
                                                 torch_dtype=torch.bfloat16 if precision == "bf16" else None)
        self.opp = ModelOpponent(ModelSamplingPolicy(model, tok, device, temperature=temperature),
                                 batch_size=batch_size, tokens_per_move=tokens_per_move, name=model_path)

    @staticmethod
    def board_from(prompt_text: str, line_words: List[str]) -> Optional[chess.Board]:
        """Game board (with move history) after the prompt's moves and the reasoning line, or None if illegal."""
        board = chess.Board()
        game = prompt_text.split("<T>")[0]
        for w in game.split():
            if w.startswith("<"):
                continue
            mv = parse_lan(board, w)
            if mv is None:
                return None
            board.push(mv)
        root_turn = board.turn
        for w in line_words:
            mv = parse_lan(board, w)
            if mv is None:
                return None
            board.push(mv)
        if board.is_game_over() or board.turn == root_turn:
            return None  # the opponent is not the side to move here
        return board

    def reply_batch(self, items: List[tuple], max_tries: int = 8) -> List[Optional[str]]:
        """Resample until the shared parser accepts the move (up to max_tries).

        The data generator ends a line when the opponent's sampled move does not parse (python-chess rejects
        pawn LAN such as "Pb5xc4", so in practice: a pawn move). The opponent replies the SFT model saw are
        therefore samples conditioned on "parsable"; rejection sampling here reproduces that distribution."""
        boards = [self.board_from(p, w) for p, w in items]
        out: List[Optional[str]] = [None] * len(items)
        todo = [i for i, b in enumerate(boards) if b is not None]
        self.n_retries = 0
        for t in range(max_tries):
            if not todo:
                break
            self.n_retries += len(todo) if t else 0
            moves = self.opp.batch_moves([boards[i] for i in todo])
            left = []
            for i, mv in zip(todo, moves):
                if mv is not None and mv in boards[i].legal_moves:
                    out[i] = move_to_lan(boards[i], mv)
                else:
                    left.append(i)
            todo = left
        return out

    def close(self):
        pass


class LichessResponder:
    """Answer a <call_env> inside <T> with the Lichess solution reply while the reasoning line still follows
    the solution; once the line leaves the solution, ask the wrapped StockfishResponder instead (which
    returns None only for an illegal line / game over).

    items: (fen, line_words, solution_uci) with solution_uci = the puzzle's moves after the FEN position,
    alternating player / opponent, starting with the player (extra_info.Moves without its setup move)."""

    def __init__(self, stockfish: "StockfishResponder"):
        self.sf = stockfish
        self.n_lichess = 0
        self.n_stockfish = 0

    @staticmethod
    def solution_reply(fen: str, line_words: List[str], solution_uci: List[str]) -> Optional[str]:
        if not fen or len(line_words) % 2 == 0 or len(line_words) >= len(solution_uci):
            return None  # player to move, or beyond the end of the solution
        board = chess.Board(fen)
        for k, w in enumerate(line_words):
            mv = parse_lan(board, w)
            if mv is None or mv.uci() != solution_uci[k]:
                return None  # illegal or off the solution
            board.push(mv)
        try:
            mv = chess.Move.from_uci(solution_uci[len(line_words)])
        except ValueError:
            return None
        return move_to_lan(board, mv) if mv in board.legal_moves else None

    def reply_batch(self, items: List[tuple]) -> List[Optional[str]]:
        out: List[Optional[str]] = [None] * len(items)
        rest = []
        for i, (fen, words, sol) in enumerate(items):
            r = self.solution_reply(fen, words, list(sol))
            if r is not None:
                out[i] = r
                self.n_lichess += 1
            else:
                rest.append(i)
        if rest:
            self.n_stockfish += len(rest)
            for i, r in zip(rest, self.sf.reply_batch([(items[i][0], items[i][1]) for i in rest])):
                out[i] = r
        return out

    def close(self):
        self.sf.close()
