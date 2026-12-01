"""Recompute Table II of the paper (per-question changes on Qwen when a module joins first or last).

Each cell: previously correct -> incorrect / previously incorrect -> correct.
Contributors: m = mathematics, c = code, r = reading. Reads results/per_question/qwen/.

    python scripts/table2_flips.py            # the six rows of Table II
    python scripts/table2_flips.py --all      # all twelve additions
"""
import argparse
import json
from pathlib import Path

DIR = Path(__file__).resolve().parents[1] / "results" / "per_question" / "qwen"
TASKS = ["gsm8k", "humaneval_strict", "humaneval_stop", "mbpp"]
NAMES = {"m": "mathematics", "c": "code", "r": "reading"}
KEY = [("", "m"), ("cr", "mcr"), ("", "c"), ("mr", "mcr"), ("", "r"), ("mc", "mcr")]
ALL = [(b, "".join(k for k in "mcr" if k in b or k == j))
       for j in "mcr" for b in ("", *[x for x in ("m", "c", "r", "mc", "mr", "cr") if j not in x])]


def load(task, subset):
    index = json.load(open(DIR / "index.json", encoding="utf-8"))
    return json.load(open(DIR / index[task][subset or "none"], encoding="utf-8"))["per_problem"]


def flips(task, before, after):
    a, b = load(task, before), load(task, after)
    keys = sorted(set(a) & set(b))
    return sum(a[k] and not b[k] for k in keys), sum(b[k] and not a[k] for k in keys)


def label(s):
    return " + ".join(NAMES[k] for k in s) if s else "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    joins = ALL if ap.parse_args().all else KEY
    print(f"{'registered':<22}{'added':<13}" + "".join(f"{t:>18}" for t in TASKS))
    for before, after in joins:
        added = [k for k in after if k not in before][0]
        cells = "".join(f"{'%d / %d' % flips(t, before, after):>18}" for t in TASKS)
        print(f"{label(before):<22}{NAMES[added]:<13}{cells}")


if __name__ == "__main__":
    main()
