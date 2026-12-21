"""Score the unassisted tracker against the assisted v1 run, side by side.

Reads the per-scene files written by unassisted.py and the saved v1 photoreal answers
(results/colab_photoreal/files/results/checks/tracker.json). Each statement gets the same v1 doubt
(check_tracks.doubt), and the v1 scoring (score.py) sets one limit per statement type on the ten
tuning scenes and measures the rest. The assisted and the unassisted checker are scored separately,
each with the limit its own doubts give on the tuning scenes.

Writes:
    tracker_unassisted.json   {fact id: doubt}, the same format as the v1 tracker.json
    tables.md                 the tables used in unassisted.md
    summary.json              limits, assignment counts and a few totals

Usage (from video-claim-verification/):
    python v2/unassisted/summarise.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from check_tracks import MISSING, doubt  # noqa: E402
from score import DISTANCES, TUNING, rate, rejections  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
ASSISTED = ROOT / "results/colab_photoreal/files/results/checks/tracker.json"
SCENES = ROOT / "photoreal/scenes"


def load_facts():
    facts = []
    for path in sorted(SCENES.glob("*/facts.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        facts += [dict(fact, scene=data["scene"], fps=data["fps"]) for fact in data["facts"]]
    return facts


def load_runs():
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(RUNS.glob("*.json"))}


def unassisted_doubts(facts, runs):
    """v1 doubt for every statement, from the unassisted tracks. Also counts the unseen ones."""
    values, unseen = {}, []
    for fact in facts:
        run = runs[fact["scene"]]
        value = round(float(doubt(fact, run["objects"], run["yolo_frames"], run["width"], fact["fps"])), 4)
        values[fact["id"]] = value
        if value >= MISSING:
            unseen.append(fact["id"])
    return values, unseen


def groups_for(facts, kind, moment=None):
    """(label, facts) per error size, the same grouping score.py prints."""
    chosen = [f for f in facts if f["type"] == kind and not f["holds"]
              and (moment is None or f.get("check", {}).get("moment") == moment)]
    if kind == "position":
        return [(f"{low}-{min(high, 100)} % width", [f for f in chosen if low <= f["error"] < high])
                for low, high in DISTANCES]
    return [(f"{size}", [f for f in chosen if f["error"] == size]) for size in sorted({f["error"] for f in chosen})]


def noticed(facts, rejected, testing, kind, moment=None):
    """(label, rate text, share, count) per error size."""
    rows = []
    for label, group in groups_for(facts, kind, moment):
        if group and any(f["scene"] in testing for f in group):
            share = float(np.mean([rejected[f["id"]] for f in group]))
            rows.append((label, rate(group, rejected, testing), share, len(group)))
    return rows


def smallest(rows):
    """Smallest error noticed at least 80 % of the time, as score.py defines it."""
    for number, (label, _, share, _) in enumerate(rows):
        if share >= 0.8 and all(later >= 0.8 for _, _, later, _ in rows[number:]):
            return label
    return None


def assignment_stats(runs):
    stats = {"objects": 0, "found": 0, "not_found": [], "ambiguous": [], "wrong": [], "fallback": [],
             "median_hand_iou": None}
    overlaps = []
    for scene, run in runs.items():
        for name, record in run["assignments"].items():
            stats["objects"] += 1
            label = f"{scene}/{name}"
            if record["frame"] is None:
                stats["not_found"].append(label)
            else:
                stats["found"] += 1
            if record["flags"]:
                stats["ambiguous"].append(f"{label} (frame {record['frame']}: {'; '.join(record['flags'])})")
            if record["wrong_object"]:
                stats["wrong"].append(f"{label} fits {record['wrong_object']} better "
                                      f"({record['other_iou']:.2f} vs {record['hand_iou']:.2f})")
            if record["reason"].startswith("fallback"):
                stats["fallback"].append(f"{label}: {record['reason']}")
            if record["hand_iou"] is not None:
                overlaps.append(record["hand_iou"])
    if overlaps:
        stats["median_hand_iou"] = round(float(np.median(overlaps)), 2)
    return stats


def main():
    facts_all = load_facts()
    runs = load_runs()
    if not runs:
        raise SystemExit("no scene files yet: run unassisted.py first")
    scenes = sorted(runs)
    facts = [f for f in facts_all if f["scene"] in runs]
    assisted = json.loads(ASSISTED.read_text(encoding="utf-8"))
    unassisted, unseen = unassisted_doubts(facts, runs)

    (HERE / "tracker_unassisted.json").write_text(json.dumps(unassisted, indent=1), encoding="utf-8")

    tuning = [s for s in TUNING if s in runs]
    warning = ""
    if not tuning:  # only scenes without a tuning clip have run so far
        tuning = scenes
        warning = "No tuning scene has run yet, so limits are set and tested on the same clips (first look only)."
    testing = [s for s in scenes if s not in tuning]
    if not testing:  # nothing left to test on: show the tuning clips themselves
        testing = scenes
    rejected_a, limits_a = rejections(facts, assisted, "tracker", tuning)
    rejected_u, limits_u = rejections(facts, unassisted, "tracker", tuning)

    lines = [f"Scenes: {len(scenes)} ({len(tuning)} tuning, {len(testing)} test). Limits are set on the tuning scenes.",
             "",
             f"- assisted (v1 hand boxes): {', '.join(f'{k} {v:g}' for k, v in limits_a.items())}",
             f"- unassisted (YOLO + colour): {', '.join(f'{k} {v:g}' for k, v in limits_u.items())}",
             ""]
    if warning:
        lines.insert(0, warning)

    def table(title, kind, moment=None):
        left = noticed(facts, rejected_a, testing, kind, moment)
        right = noticed(facts, rejected_u, testing, kind, moment)
        if not left and not right:
            return
        lines.extend([f"### {title}", "", "| Error | Assisted | Unassisted |", "|---|---|---|"])
        labels = sorted({label for label, _, _, _ in left} | {label for label, _, _, _ in right},
                        key=lambda label: float(label.split()[0].split("-")[0]))
        left, right = dict((label, text) for label, text, _, _ in left), dict((label, text) for label, text, _, _ in right)
        for label in labels:
            lines.append(f"| {label} | {left.get(label, '-')} | {right.get(label, '-')} |")
        lines.append("")

    table("Timing", "timing")
    table("Position, start of the clip", "position", "start")
    table("Position, end of the clip", "position", "end")
    table("Count", "count")
    table("Roles", "roles")
    lines.append("| Checker | True statements rejected |")
    lines.append("|---|---|")
    for name, rejected in (("assisted", rejected_a), ("unassisted", rejected_u)):
        lines.append(f"| {name} | {rate([f for f in facts if f['holds'] and f['scene'] in testing], rejected, testing)} |")
    lines.append("")

    for name, rows in (("assisted", noticed(facts, rejected_a, testing, "timing")),
                       ("unassisted", noticed(facts, rejected_u, testing, "timing"))):
        lines.append(f"- {name}, smallest timing error noticed at least 80 % of the time: {smallest(rows) or 'none tested'} s")
    lines.append("")

    stats = assignment_stats(runs)
    lines.extend(["### Start boxes", "",
                  f"- {stats['objects']} objects, {stats['found']} found, {len(stats['not_found'])} not found, "
                  f"{len(stats['ambiguous'])} ambiguous at the chosen frame, {len(stats['wrong'])} fitted another object better.",
                  f"- median overlap with the hand box at the start frame: {stats['median_hand_iou']}",
                  f"- {len(unseen)} statements were checked against an object that was never followed (doubt {MISSING:g}).",
                  ""])
    for key in ("not_found", "ambiguous", "wrong", "fallback"):
        if stats[key]:
            lines.append(f"- {key}: " + "; ".join(stats[key]))
    lines.append("")

    text = "\n".join(lines)
    (HERE / "tables.md").write_text(text, encoding="utf-8")
    (HERE / "summary.json").write_text(json.dumps(
        {"scenes": scenes, "limits_assisted": limits_a, "limits_unassisted": limits_u,
         "unseen_statements": len(unseen), "assignments": stats}, indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
