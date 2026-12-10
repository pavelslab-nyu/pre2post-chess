#!/usr/bin/env python
"""Insert <call_env> after the player moves inside the reasoning <T> ... </T>.

Builds SFT data where the opponent moves in the reasoning are not trained on.
Each reasoning line (between <sep>) alternates player / opponent moves,
starting with the player:

    <T> P1 O1 P2 <sep> P1' O1' </T> answer

With probability p a line is "masked": <call_env> goes after every player move
that is followed by an opponent move, so the SFT loss skips that opponent move
(MultiTurnSFTDataset masks the one move after each <call_env>):

    <T> P1 <call_env> O1 P2 <sep> P1' <call_env> O1' </T> answer

p = 1.0 masks every line; 0 < p < 1 masks a random subset of the lines.
The answer part after </T> is left unchanged. The output keeps the shard layout
and field names, so run_sft.sh only needs TRAIN_DATA_DIR pointed at it.

Usage:
    python insert_call_env.py --in_dir SHARDS --out_dir OUT [--p 1.0] [--seed 0]
"""
import argparse
import json
import random
from pathlib import Path

CALL_ENV = "<call_env>"
FIELD = ("cot_by_method", "trajectory_sep", "cot_format_no_labels")


def mask_line(line: str) -> str:
    """'P1 O1 P2' -> 'P1 <call_env> O1 P2'."""
    words = line.split()
    out = []
    for i, w in enumerate(words):
        out.append(w)
        if i % 2 == 0 and i + 1 < len(words):  # player move followed by an opponent move
            out.append(CALL_ENV)
    return " ".join(out)


def transform(text: str, p: float, rng: random.Random):
    """Returns (new_text, n_lines, n_masked_lines)."""
    if not text.startswith("<T>") or "</T>" not in text:
        raise ValueError(f"not a thinking trace: {text[:80]!r}")
    reasoning, answer = text[len("<T>"):].split("</T>", 1)
    if CALL_ENV in reasoning:
        raise ValueError("reasoning already contains <call_env>")
    lines = [ln.strip() for ln in reasoning.split("<sep>")]
    new_lines, n_masked = [], 0
    for ln in lines:
        if ln and rng.random() < p:
            ln = mask_line(ln)
            n_masked += 1
        new_lines.append(ln)
    body = " <sep> ".join(x for x in new_lines if x)
    # keep a trailing <sep> if the original had one before </T>
    if reasoning.rstrip().endswith("<sep>"):
        body += " <sep>"
    return f"<T> {body} </T>{answer}", sum(1 for x in lines if x), n_masked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--p", type=float, default=1.0, help="probability that a line is masked")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    in_dir, out_dir = Path(args.in_dir), Path(args.out_dir)
    files = sorted(in_dir.rglob("*.json"))
    if not files:
        raise SystemExit(f"no .json shards under {in_dir}")
    tot_lines = tot_masked = tot_ex = 0
    for f in files:
        d = json.loads(f.read_text())
        for r in d["results"]:
            node = r
            for k in FIELD[:-1]:
                node = node[k]
            node[FIELD[-1]], n, m = transform(node[FIELD[-1]], args.p, rng)
            tot_lines += n
            tot_masked += m
            tot_ex += 1
        d.setdefault("config", {})["call_env_postprocess"] = {
            "script": "sft/cot_generation/insert_call_env.py", "p": args.p, "seed": args.seed,
            "field": ".".join(FIELD)}
        dst = out_dir / f.relative_to(in_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(d))
    print(f"[insert_call_env] {len(files)} files, {tot_ex} examples, {tot_lines} lines, "
          f"{tot_masked} masked ({tot_masked / max(tot_lines, 1):.3f}), p={args.p}")


if __name__ == "__main__":
    main()
