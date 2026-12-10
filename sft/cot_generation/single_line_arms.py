#!/usr/bin/env python
"""Build two SFT datasets from existing shards: "none" (empty reasoning) and "single" (one reasoning line).

Both datasets ("arms") reuse the source shards and only rewrite the field the SFT trains on
(cot_by_method.trajectory_sep.cot_format_no_labels), so the SFT config is unchanged:

    none   : <T> </T> + answer
    single : <T> <Lichess solution line> </T> + answer   (= cot_by_method.successful_only_cot)

A third, masked arm is "single" passed through insert_call_env.py --p 1. The answer part after </T> is
identical in every arm (the Lichess solution with <call_env> before each reply, as in the source shards).
"""
import argparse
import glob
import json
import os

FIELD = ("cot_by_method", "trajectory_sep", "cot_format_no_labels")
SINGLE = ("cot_by_method", "successful_only_cot", "cot_format_no_labels")


def get(d, path):
    for k in path:
        d = d[k]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_root", required=True, help="writes <out_root>/none and <out_root>/single")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.in_dir, "*.json")))
    assert files, args.in_dir
    n = {"examples": 0, "answer_equal": 0}
    for arm in ("none", "single"):
        os.makedirs(os.path.join(args.out_root, arm), exist_ok=True)
    for f in files:
        data = json.load(open(f))
        outs = {"none": json.loads(json.dumps(data)), "single": json.loads(json.dumps(data))}
        for i, r in enumerate(data["results"]):
            base = get(r, FIELD)
            single = get(r, SINGLE)
            assert single.startswith("<T>") and single.count("</T>") == 1, (f, i, single[:80])
            tail = single.split("</T>", 1)[1]
            n["examples"] += 1
            n["answer_equal"] += tail.strip() == base.split("</T>", 1)[1].strip()
            get(outs["none"]["results"][i], FIELD[:-1])[FIELD[-1]] = "<T> </T>" + tail
            get(outs["single"]["results"][i], FIELD[:-1])[FIELD[-1]] = single
        for arm, d in outs.items():
            json.dump(d, open(os.path.join(args.out_root, arm, os.path.basename(f)), "w"))
    print(f"[single_line_arms] {len(files)} files, {n['examples']} examples, "
          f"answer part equal to Base in {n['answer_equal']}")
    assert n["answer_equal"] == n["examples"], "answer part differs from Base"


if __name__ == "__main__":
    main()
