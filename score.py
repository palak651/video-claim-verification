"""Score the checkers: how often they raise a false alarm, and how large an error they notice.

A checker gives each statement a "doubt" number. It rejects the statement when the doubt is above a limit.
The limit is set on the tuning clips so that about 10 % of true statements there are rejected.
    tracker  results/checks/tracker.json  distance between statement and tracks; one limit per fact type
    vlm      results/checks/vlm.json      probability of "yes" from the model; doubt = 1 - that; one limit
    vlm, one limit per type    the same answers, with a separate limit for each fact type
    always   the baseline that accepts everything

The tuning clips are the ten in TUNING (two of each category; the first five were already looked at while
building the statements). If only tuning clips are given, every clip is used both to set and to test. That is only good for a first
look: the numbers are then kinder to the checker than they will be on new clips.

Intervals are 95 % bootstrap over clips: clips are drawn again and again with replacement.

Usage (from video-claim-verification/):
    python score.py scenes/car_stop [more scenes] [--tune car_stop passing]
"""
import argparse
import json
from pathlib import Path

import numpy as np

TARGET_FALSE_ALARM = 0.10
TUNING = ["count_walkers", "car_stop", "walk_and_roll", "kick_roles", "passing",
          "count_2", "timing_2", "place_2", "roles_2", "cross_2"]
DISTANCES = [(4, 10), (10, 20), (20, 40), (40, 101)]  # position errors, % of picture width
LOWEST_LIMIT = {"timing": 0.125, "position": 2.5, "count": 0.0, "roles": 0.0}  # half the smallest error tested


def limit_for(doubts):
    """Smallest limit that rejects at most TARGET_FALSE_ALARM of these true statements."""
    ordered = sorted(doubts)
    allowed = int(TARGET_FALSE_ALARM * len(ordered))
    return ordered[len(ordered) - 1 - allowed]


def rejections(facts, doubts, checker, tuning):
    """{fact id: True if the checker says the statement does not match the video}"""
    tune = [f for f in facts if f["holds"] and f["scene"] in tuning]
    if checker in ("tracker", "vlm, one limit per type"):
        floors = LOWEST_LIMIT if checker == "tracker" else dict.fromkeys(LOWEST_LIMIT, 0.0)  # floors are in tracker units
        limits = {kind: max(limit_for([doubts[f["id"]] for f in tune if f["type"] == kind]), lowest)
                  for kind, lowest in floors.items()}
    else:
        limits = dict.fromkeys(LOWEST_LIMIT, limit_for([doubts[f["id"]] for f in tune]))
    return {f["id"]: doubts[f["id"]] > limits[f["type"]] + 1e-9 for f in facts}, limits


def rate(facts, rejected, scenes, draws=2000):
    """Share of these statements rejected, with a 95 % interval from drawing clips again."""
    counts = np.array([[sum(rejected[f["id"]] for f in facts if f["scene"] == s),
                        sum(f["scene"] == s for f in facts)] for s in scenes], float)
    total = counts.sum(0)
    picks = np.random.default_rng(0).integers(0, len(scenes), (draws, len(scenes)))
    sums = counts[picks].sum(1)
    low, high = np.percentile(sums[sums[:, 1] > 0, 0] / sums[sums[:, 1] > 0, 1], [2.5, 97.5])
    return f"{total[0] / total[1]:4.0%} [{low:.0%}-{high:.0%}] of {int(total[1])}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", type=Path, nargs="+")
    parser.add_argument("--tune", nargs="+", default=[], help="scene names used only to set the limits")
    parser.add_argument("--checks", type=Path, default=Path("results/checks"))
    args = parser.parse_args()
    facts = []
    for scene in args.scenes:
        data = json.loads((scene / "facts.json").read_text(encoding="utf-8"))
        facts += [dict(fact, scene=data["scene"]) for fact in data["facts"]]
    names = sorted({f["scene"] for f in facts})
    chosen = set(args.tune or TUNING)
    if not set(names) - chosen:  # nothing left to test on
        chosen = set()
    tuning = chosen or set(names)
    testing = [s for s in names if s not in chosen]
    tested = [f for f in facts if f["scene"] in testing]
    print(f"limits set on {len(tuning)} clips, scores from {len(testing)} clips")
    if not chosen:
        print("NOTE: limits are set and tested on the same clips (first look only)")

    for checker in ("always", "tracker", "vlm", "vlm, one limit per type"):
        path = args.checks / f"{checker.split(',')[0]}.json"
        if checker == "always":
            rejected, limits = {f["id"]: False for f in facts}, {}
        elif not path.exists():
            print(f"\n{checker}: no answers yet ({path})")
            continue
        else:
            values = json.loads(path.read_text(encoding="utf-8"))
            missing = [f["id"] for f in facts if f["id"] not in values]
            if missing:
                raise SystemExit(f"{path} has no answer for {len(missing)} statements, first {missing[0]}")
            doubts = {f["id"]: values[f["id"]] if checker == "tracker" else 1 - values[f["id"]] for f in facts}
            rejected, limits = rejections(facts, doubts, checker, tuning)
        print(f"\n{checker}" + (f"  limits {({k: round(v, 3) for k, v in limits.items()})}" if limits else ""))
        print(f"  false alarms (true statements rejected): {rate([f for f in tested if f['holds']], rejected, testing)}")
        for kind, unit in (("timing", " s"), ("position", " % width"), ("count", ""), ("roles", " (swapped)")):
            found = []
            false = [f for f in tested if f["type"] == kind and not f["holds"]]
            if kind == "position":  # the distance differs from clip to clip, so group it
                groups = [(low, f"{low}-{min(high, 100)}", [f for f in false if low <= f["error"] < high])
                          for low, high in DISTANCES]
            else:
                groups = [(size, size, [f for f in false if f["error"] == size])
                          for size in sorted({f["error"] for f in false})]
            for size, label, group in groups:
                if not group:
                    continue
                print(f"  {kind} error {label}{unit}: noticed {rate(group, rejected, testing)}")
                found.append((size, np.mean([rejected[f["id"]] for f in group])))
            if kind in ("timing", "position"):
                smallest = next((s for s, _ in found if all(share >= 0.8 for t, share in found if t >= s)), None)
                print(f"  {kind}: smallest error noticed at least 80 % of the time: "
                      f"{f'{smallest}{unit}' if smallest is not None else 'none tested'}")


if __name__ == "__main__":
    main()
