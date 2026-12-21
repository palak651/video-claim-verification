"""Score the unassisted tracker run against the assisted v1 run, on this computer only.

The Colab notebook (Unassisted-Run.ipynb) writes one JSON per scene. Put the downloaded files in
downloads/ (the zip holds runs/<scene>.json), then run this script. It merges downloads/ with the
local pilot in runs/, writes tracker_unassisted.json in the v1 tracker.json format, and writes
unassisted.md with the assisted and unassisted results side by side.

Two limit schemes are shown side by side, both from score.py's own rule (one limit per statement
type, with its floors):
    A  both checkers get the limits score.py sets for the assisted v1 tracker on the ten tuning
       scenes, so the limits do not move while the unassisted run grows;
    B  the limits are set from the unassisted answers on the ten tuning scenes, once all ten are
       present (before that, scheme B is reported as pending).
The hand boxes are read locally from photoreal/scenes/<scene>/boxes.json, only for the start-box
comparison.

Usage (from video-claim-verification/):
    python v2/unassisted/score_unassisted.py
    python v2/unassisted/score_unassisted.py --downloads some/folder
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for folder in (ROOT, HERE):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from check_tracks import MISSING, doubt  # noqa: E402
from score import DISTANCES, TUNING, rate, rejections  # noqa: E402
from unassisted import hand_match  # noqa: E402

RUNS, DOWNLOADS = HERE / "runs", HERE / "downloads"
SCENES = ROOT / "photoreal/scenes"
ASSISTED = ROOT / "results/colab_photoreal/files/results/checks/tracker.json"
OUT_MD, OUT_JSON = HERE / "unassisted.md", HERE / "tracker_unassisted.json"
EXPECTED = 40  # photoreal scenes in v1


def load_records(folders):
    """({scene: record}, {scene: file}, [(scene, kept file, other file)]): the first folder wins."""
    records, sources, conflicts = {}, {}, []
    for folder in folders:
        for path in sorted(Path(folder).glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            scene = record.get("scene", path.stem)
            if scene != path.stem:
                raise ValueError(f"{path}: the record inside is for {scene}")
            if scene in records:
                if records[scene] != record:  # same scene, different numbers: keep the first
                    conflicts.append((scene, str(sources[scene]), str(path)))
                continue
            records[scene], sources[scene] = record, path
    return records, sources, conflicts


def load_facts(folder=SCENES):
    facts = []
    for path in sorted(Path(folder).glob("*/facts.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        facts += [dict(fact, scene=data["scene"], fps=data["fps"]) for fact in data["facts"]]
    return facts


def doubts(facts, records):
    """v1 doubt per statement from the unassisted tracks, and the ids where nothing was followed."""
    values, unseen = {}, []
    for fact in facts:
        run = records[fact["scene"]]
        value = round(float(doubt(fact, run["objects"], run["yolo_frames"], run["width"], fact["fps"])), 4)
        values[fact["id"]] = value
        if value >= MISSING:
            unseen.append(fact["id"])
    return values, unseen


def v1_limits(facts, assisted):
    """Scheme A: the limit score.py sets for each statement type from the v1 tracker on the tuning scenes."""
    tuning = [fact for fact in facts if fact["scene"] in TUNING]
    _, limits = rejections(tuning, assisted, "tracker", TUNING)
    return limits


def scheme_b_limits(facts, values):
    """Scheme B: the same rule on the unassisted answers, or None until all ten tuning scenes are in.

    facts: the statements of the scenes that have a result. values: {fact id: unassisted doubt}.
    """
    if not set(TUNING) <= {fact["scene"] for fact in facts}:
        return None
    _, limits = rejections(facts, values, "tracker", TUNING)
    return limits


def rejected(facts, values, limits):
    """{fact id: above its limit}, the same rule as score.rejections."""
    return {fact["id"]: values[fact["id"]] > limits[fact["type"]] + 1e-9 for fact in facts}


def rate_kn(facts, rejected_ids, scenes):
    """'k/n [low-high]': the counts, with the scene-resampled 95 % interval score.rate computes."""
    if not facts:
        return "-"
    text = rate(facts, rejected_ids, scenes).strip()  # e.g. ' 73% [67%-93%] of 30'
    interval = text[text.index("[") + 1:text.index("]")]
    return f"{sum(bool(rejected_ids[fact['id']]) for fact in facts)}/{len(facts)} [{interval}]"


def groups(facts, kind, moment=None):
    """(label, facts) per error size, grouped as score.py does."""
    chosen = [fact for fact in facts if fact["type"] == kind and not fact["holds"]
              and (moment is None or fact.get("check", {}).get("moment") == moment)]
    if kind == "position":
        return [(f"{low}-{min(high, 100)} % width", [fact for fact in chosen if low <= fact["error"] < high])
                for low, high in DISTANCES]
    return [(str(size), [fact for fact in chosen if fact["error"] == size])
            for size in sorted({fact["error"] for fact in chosen})]


def noticed(facts, decisions, testing, kind, moment=None):
    """(label, k/n [interval], share, count) per error size, on the test scenes."""
    rows = []
    for label, group in groups(facts, kind, moment):
        group = [fact for fact in group if fact["scene"] in testing]
        if group:
            share = float(np.mean([decisions[fact["id"]] for fact in group]))
            rows.append((label, rate_kn(group, decisions, testing), share, len(group)))
    return rows


def table(facts, columns, testing, kind, moment=None, unit=""):
    """One row per error size, one column per (label, {fact id: rejected})."""
    rows = [(label, noticed(facts, decisions, testing, kind, moment)) for label, decisions in columns]
    if not any(row for _, row in rows):
        return []
    lines = ["| Error | " + " | ".join(label for label, _ in rows) + " |",
             "|---" * (len(rows) + 1) + "|"]
    labels = sorted({label for _, row in rows for label, _, _, _ in row},
                    key=lambda label: float(label.split()[0].split("-")[0]))
    cells = [(dict((label, text) for label, text, _, _ in row)) for _, row in rows]
    for label in labels:
        lines.append(f"| {label}{unit} | " + " | ".join(cell.get(label, "-") for cell in cells) + " |")
    return lines


def smallest(rows):
    """Smallest error noticed at least 80 % of the time, as score.py defines it."""
    for number, (label, _, share, _) in enumerate(rows):
        if share >= 0.8 and all(later >= 0.8 for _, _, later, _ in rows[number:]):
            return label
    return None


def assignment_stats(records, scenes=SCENES):
    """What the automatic start box did, compared with the hand box at the same frame."""
    stats = {"objects": 0, "found": 0, "missing": [], "ambiguous": [], "wrong": [], "fallback": [], "overlaps": []}
    for scene, record in sorted(records.items()):
        path = Path(scenes) / scene / "boxes.json"
        truth = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        for name, found in record["assignments"].items():
            stats["objects"] += 1
            label = f"{scene}/{name}"
            if found["frame"] is None:
                stats["missing"].append(label)
                continue
            stats["found"] += 1
            if found["flags"]:
                stats["ambiguous"].append(f"{label} (frame {found['frame']}: {'; '.join(found['flags'])})")
            if found["reason"].startswith("fallback"):
                stats["fallback"].append(f"{label}: {found['reason']}")
            if truth is None or not found["box"]:
                continue
            hand, other, other_iou, wrong = hand_match(found["box"], name, truth, found["frame"])
            if hand is not None:
                stats["overlaps"].append(hand)
            if wrong:
                stats["wrong"].append(f"{label} fits {wrong} better ({other_iou:.2f} vs {hand:.2f})")
    stats["median_hand_iou"] = round(float(np.median(stats["overlaps"])), 2) if stats["overlaps"] else None
    return stats


def shown(path):
    try:
        return Path(path).resolve().relative_to(HERE).as_posix()
    except ValueError:
        return Path(path).as_posix()


def origin(path):
    """Where a result file came from: the local pilot, the Colab download, or somewhere else."""
    parent = Path(path).resolve().parent
    for name, folder in (("local pilot", RUNS), ("downloaded", DOWNLOADS)):
        if parent == Path(folder).resolve():
            return name
    return "another folder"


def report(records, sources, conflicts, facts_all, assisted, values, unseen, limits, stats, limits_b=None):
    scenes = sorted(records)
    facts = [fact for fact in facts_all if fact["scene"] in scenes]
    tuning = [scene for scene in TUNING if scene in scenes]
    held_out = [scene for scene in scenes if scene not in tuning]
    testing = held_out or scenes
    rejected_a = rejected(facts, assisted, limits)
    rejected_u = rejected(facts, values, limits)
    rejected_b = rejected(facts, values, limits_b) if limits_b else None
    pending = len(records) < EXPECTED
    lines = ["# Unassisted tracker: assisted vs unassisted", ""]

    if pending:
        counts = {name: 0 for name in ("local pilot", "downloaded", "another folder")}
        for scene in scenes:
            counts[origin(sources[scene])] += 1
        places = (f"{counts['local pilot']} local pilot, {counts['downloaded']} downloaded"
                  + (f", {counts['another folder']} from another folder" if counts["another folder"] else ""))
        lines += [f"Status: **pending**. {len(records)} of {EXPECTED} scenes have a result ({places}). "
                  "The tables below are a pilot on those scenes, not evidence about the full run.", ""]
    else:
        lines += [f"Status: complete. All {len(records)} scenes have a result.", ""]

    lines += [
        "Assisted: SAM 2.1 tiny started from one true, hand-drawn box per object (v1). "
        "Unassisted: SAM started from YOLO detections assigned to names by class and colour "
        "(`v2/unassisted/unassisted.py`).",
        "",
        "Scheme A (same limits as assisted): both checkers use the limits `score.py` sets from the assisted "
        "v1 tracker on the ten tuning scenes, so the only difference in its tables is the start boxes. "
        "Scheme B (unassisted limits): the same rule sets the limits from the unassisted answers on the ten "
        "tuning scenes; it is shown once all ten are present. Scenes: " +
        (f"{len(scenes)} ({len(tuning)} tuning, {len(held_out)} test)." if held_out else
         f"{len(scenes)} ({len(tuning)} tuning, no test scene yet: the tuning clips are shown too, "
         "so scheme A is a first look here)."),
        "",
        "## Scenes merged",
        "",
        "| Scene | Split | Result from | Seconds on the machine |",
        "|---|---|---|---|",
    ]
    for scene in scenes:
        split = "tuning" if scene in TUNING else "test"
        lines.append(f"| {scene} | {split} | {shown(sources[scene])} | {records[scene].get('seconds', '-')} |")
    lines.append("")

    lines += ["## Limits used", "",
              "Both schemes use `score.py`'s rule (one limit per statement type, with its floors).",
              "",
              "| Scheme | Set from | Timing (s) | Position (% width) | Count | Roles |",
              "|---|---|---|---|---|---|"]
    def limit_row(name, origin_text, values_):
        return (f"| {name} | {origin_text} | "
                + " | ".join(f"{values_[kind]:g}" for kind in ("timing", "position", "count", "roles")) + " |")
    lines.append(limit_row("A: same limits as assisted", "assisted v1 tracker, tuning scenes", limits))
    if limits_b:
        lines.append(limit_row("B: unassisted limits", "unassisted, tuning scenes", limits_b))
    else:
        present = len(set(TUNING) & set(scenes))
        lines.append(f"| B: unassisted limits | pending: results from {present} of {len(TUNING)} tuning scenes "
                     "| - | - | - | - |")
    lines.append("")

    lines += ["## Statements: assisted vs unassisted", "",
              "A statement is rejected when its doubt is above the limit of its type. Cells: k/n rejected "
              "[95 % interval]. The interval redraws whole scenes as `score.rate` does, so with few scenes it "
              "is very wide or collapses to one value; n is the number of statements in the cell.", ""]
    columns = [("Assisted", rejected_a), ("Unassisted A", rejected_u)]
    if rejected_b is not None:
        columns.append(("Unassisted B", rejected_b))
    for title, kind, moment, unit in (("Timing", "timing", None, " s"),
                                      ("Position, start claims", "position", "start", ""),
                                      ("Position, end claims", "position", "end", ""),
                                      ("Count", "count", None, ""),
                                      ("Roles", "roles", None, "")):
        body = table(facts, columns, testing, kind, moment, unit)
        if body:
            lines += [f"### {title}", ""] + body + [""]

    lines += ["| Checker | True statements rejected |", "|---|---|"]
    checks = [("assisted", rejected_a), ("unassisted A", rejected_u)]
    if rejected_b is not None:
        checks.append(("unassisted B", rejected_b))
    for name, decisions in checks:
        lines.append(f"| {name} | {rate_kn([f for f in facts if f['holds'] and f['scene'] in testing], decisions, testing)} |")
    lines.append("")
    for name, decisions in checks:
        best = smallest(noticed(facts, decisions, testing, "timing"))
        lines.append(f"- {name}, smallest timing error noticed at least 80 % of the time: "
                     f"{best + ' s' if best else 'none tested'}")
    lines.append("")

    lines += ["## Start boxes", "",
              f"- {stats['objects']} objects, {stats['found']} assigned, {len(stats['missing'])} never found, "
              f"{len(stats['ambiguous'])} ambiguous at the chosen frame, "
              f"{len(stats['wrong'])} picked another object better.",
              f"- median overlap with the hand box at the start frame: {stats['median_hand_iou']}",
              f"- {len(unseen)} statements were checked against an object that was never followed "
              f"(doubt {MISSING:g}).", ""]
    for key in ("missing", "ambiguous", "wrong", "fallback"):
        if stats[key]:
            lines.append(f"- {key}: " + "; ".join(stats[key]))
    if conflicts:
        lines += ["", "Scenes found more than once with different numbers (the first was kept): "
                  + "; ".join(f"{scene}: {kept} over {other}" for scene, kept, other in conflicts)]
    lines.append("")

    lines += ["## Limits of this comparison", "",
              f"- {len(scenes)} scenes, {len(held_out)} of them test scenes. Few scenes make every rate and "
              "interval uncertain; one scene can move a table row.",
              "- The hand boxes are the marked boxes of one person, interpolated between marked frames, "
              "so the start-box overlap is only as good as those marks.",
              "- Scheme A's limits are fixed from v1, so the unassisted false-alarm rate is not tuned to it. "
              "Scheme B's limits come from the unassisted run itself on ten tuning scenes, so they are only as "
              "good as those ten answers, and they are not refit on resampled scenes.",
              "- GPU and CPU arithmetic can differ in the last decimals, so a box on the edge of a limit "
              "can be rejected on one machine and not the other.",
              "- No correction for the many statements and error sizes compared.",
              ""]
    lines += ["## Rerun", "",
              "1. Run the Colab notebook (`run_unassisted.md`).",
              "2. Put the downloaded JSON files in `v2/unassisted/downloads/`.",
              "3. `python v2/unassisted/score_unassisted.py`",
              ""]
    return "\n".join(lines)


def build(folders=(RUNS, DOWNLOADS), out_md=OUT_MD, out_json=OUT_JSON):
    records, sources, conflicts = load_records(folders)
    if not records:
        raise SystemExit("no scene results yet: run the Colab notebook first (see run_unassisted.md)")
    facts_all = load_facts()
    missing = sorted(set(records) - {fact["scene"] for fact in facts_all})
    if missing:
        raise SystemExit(f"no facts.json for {missing[0]}")
    assisted = json.loads(ASSISTED.read_text(encoding="utf-8"))
    facts = [fact for fact in facts_all if fact["scene"] in records]
    values, unseen = doubts(facts, records)
    limits = v1_limits(facts_all, assisted)
    limits_b = scheme_b_limits(facts, values)
    stats = assignment_stats(records)
    text = report(records, sources, conflicts, facts_all, assisted, values, unseen, limits, stats, limits_b)
    Path(out_md).write_text(text, encoding="utf-8")
    Path(out_json).write_text(json.dumps(values, indent=1), encoding="utf-8")
    return {"scenes": len(records), "statements": len(values), "pending": len(records) < EXPECTED,
            "scheme_b": limits_b is not None, "wrong_object": len(stats["wrong"]), "unseen": len(unseen)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=RUNS, help="local pilot results")
    parser.add_argument("--downloads", type=Path, default=DOWNLOADS, help="downloaded Colab results")
    parser.add_argument("--out-md", type=Path, default=OUT_MD)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    args = parser.parse_args(argv)
    result = build([args.runs, args.downloads], args.out_md, args.out_json)
    state = "pending" if result["pending"] else "complete"
    print(f"{result['scenes']} scenes ({state}), {result['statements']} statements scored, "
          f"{result['wrong_object']} start boxes picked another object, {result['unseen']} statements unseen.")
    print(f"Scheme B limits: {'shown' if result['scheme_b'] else 'pending (all ten tuning scenes are needed)'}.")
    print(f"Written: {args.out_md} and {args.out_json}")


if __name__ == "__main__":
    main()
