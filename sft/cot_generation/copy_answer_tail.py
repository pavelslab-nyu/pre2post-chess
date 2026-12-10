#!/usr/bin/env python
"""Give newly generated shards the SAME answer part as the source dataset.

Use case: the source shards' answer tails (text after </T>) were rebuilt after generation from the full
Lichess solution (recorded as solution_tail_patch in the shards' config), while a regenerated dataset
(e.g. --opponent_policy stockfish) gets a tail capped at max_puzzle_moves. For each new example, find the
source example with the same (original_pgn, moves_list) and replace everything from </T> on with the source's text.
Examples without a source match are dropped (counted). Each output shard is named after the source shard
of its examples, so the trainer's file order (and its eval_holdout = last files) matches the source dataset.

Usage: python copy_answer_tail.py --src_dir SOURCE_SHARDS --in_dir NEW_SHARDS --out_dir OUT
"""
import argparse
import json
from pathlib import Path

FIELD = ("cot_by_method", "trajectory_sep", "cot_format_no_labels")


def _get(r):
    node = r
    for k in FIELD[:-1]:
        node = node[k]
    return node


def _key(r):
    return r["original_pgn"], tuple(r["moves_list"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_dir", required=True)
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    tails = {}
    for f in sorted(Path(a.src_dir).rglob("*.json")):
        for r in json.loads(f.read_text())["results"]:
            t = _get(r)[FIELD[-1]]
            tails[_key(r)] = (t[t.index("</T>"):], f.name)
    n = kept = changed = 0
    used = set()
    for f in sorted(Path(a.in_dir).rglob("*.json")):
        d = json.loads(f.read_text())
        out, names = [], set()
        for r in d["results"]:
            n += 1
            tail, src = tails.get(_key(r), (None, None))
            node = _get(r)
            t = node[FIELD[-1]]
            if tail is None or "</T>" not in t:
                continue
            new = t[:t.index("</T>")] + tail
            changed += new != t
            node[FIELD[-1]] = new
            out.append(r)
            names.add(src)
        kept += len(out)
        d["results"] = out
        d.setdefault("config", {})["answer_tail_source"] = str(a.src_dir)
        if len(names) != 1:
            raise SystemExit(f"{f.name}: examples come from {len(names)} source shards {sorted(names)[:3]}")
        name = names.pop()
        if name in used:
            raise SystemExit(f"two new shards map to source {name}")
        used.add(name)
        dst = Path(a.out_dir) / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(d))
    print(f"[copy_answer_tail] {n} examples, kept {kept} (matched), tail replaced in {changed}")
    if kept < 0.95 * n:
        raise SystemExit("fewer than 95% of examples matched a source example")


if __name__ == "__main__":
    main()
