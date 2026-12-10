#!/usr/bin/env python
"""Turn existing SFT shards into a puzzle CSV for puzzle_sequence_generator.py (CoT format test, C1).

Keeps the same puzzles AND the same candidate first moves as the source dataset, so a new dataset that only
changes who plays the opponent side (--opponent_policy) differs from the source in that one respect.

Columns: ctx (PGN before the opponent's first puzzle move), Moves (puzzle solution, UCI, space-separated),
fixed_candidates (the source's candidate moves, UCI), src_file, src_index.
Row order = sorted shard files, then result order, so --num_skip_samples / --num_samples shard it the same way.

Usage: python shards_to_puzzle_csv.py --in_dir SHARDS --out puzzles.csv
"""
import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = sorted(Path(args.in_dir).rglob("*.json"))
    n = 0
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ctx", "Moves", "fixed_candidates", "src_file", "src_index"])
        for fp in files:
            for r in json.loads(fp.read_text())["results"]:
                cands = [c["move"] for c in r["candidate_details"]]
                w.writerow([r["original_pgn"], " ".join(r["moves_list"]), " ".join(cands), fp.name, r["index"]])
                n += 1
    print(f"[shards_to_puzzle_csv] {len(files)} files -> {n} puzzles -> {args.out}")


if __name__ == "__main__":
    main()
