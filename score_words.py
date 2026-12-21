"""Score the position statements in words (make_word_facts.py).

Usage (from video-claim-verification/):
    python score_words.py results/words/vlm_words.json
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", type=Path, help="probability of yes for each statement, from Kaggle")
    parser.add_argument("--key", type=Path, default=Path("results/words/key.json"))
    args = parser.parse_args()
    key = json.loads(args.key.read_text(encoding="utf-8"))
    said = json.loads(args.answers.read_text(encoding="utf-8"))
    missing = [number for number in key if number not in said]
    if missing:
        raise SystemExit(f"no answer for {len(missing)} statements, first {missing[0]}")

    true = [said[n] for n, k in key.items() if k["holds"]]
    for away, label in ((None, "all false"), (1, "false, next third"), (2, "false, opposite third")):
        false = [said[n] for n, k in key.items() if not k["holds"] and away in (None, k["away"])]
        ranked = np.mean([(a > b) + 0.5 * (a == b) for a, b in itertools.product(true, false)])
        print(f"{label}: true ranked above false {ranked:.2f} (0.5 is chance), "
              f"said no to {sum(v < 0.5 for v in false)} of {len(false)}")
    print(f"true statements: said yes to {sum(v >= 0.5 for v in true)} of {len(true)}")

    groups = {}
    for number, k in key.items():
        groups.setdefault(k["group"], []).append((said[number], k["holds"]))
    right = sum(max(answers)[1] for answers in groups.values())
    print(f"right third got the highest yes: {right} of {len(groups)} (guessing would give about {len(groups) / 3:.0f})")


if __name__ == "__main__":
    main()
