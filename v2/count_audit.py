"""Audit the count statements of the saved v1 answers, and build a balanced count set.

    python v2/count_audit.py

Reads the saved v1 answers in results/kaggle_run2/files (clay) and results/colab_photoreal/files
(photoreal), plus the photoreal hand marks. Runs no model and needs no network.
Writes v2/count.md and v2/count_balanced.json.

In v1 every off-by-one count statement is about people and every off-by-two statement is about
the total number of objects (make_facts.py), so subject and error size are mixed. This script
splits the saved answers by subject and error size, using the limits score.py sets on the tuning
scenes, and writes a balanced set of statements for a future run. The VLM is scored twice: with
one shared limit for all types, and with one limit per type (both are schemes in score.rejections).
"""
import json
import sys
from pathlib import Path
from statistics import median

V2 = Path(__file__).resolve().parent
ROOT = V2.parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import score  # noqa: E402
import photoreal_facts  # noqa: E402

DATASETS = {"clay": ROOT / "results/kaggle_run2/files",
            "photoreal": ROOT / "results/colab_photoreal/files"}
CHECKERS = ("tracker", "vlm", "vlm_per_type")
SCORE_CHECKER = {"tracker": "tracker", "vlm": "vlm", "vlm_per_type": "vlm, one limit per type"}
TABLE_HEAD = {"tracker": "Tracker", "vlm": "VLM (shared limit)", "vlm_per_type": "VLM (one limit per type)"}
GAP_NAME = {"tracker": "tracker", "vlm": "vlm (shared)", "vlm_per_type": "vlm (per type)"}
SUBJECTS = {"person": "people", "all": "total"}
MARKS = ROOT / "photoreal/marks"
NAMES = ROOT / "scenes"
BALANCED = V2 / "count_balanced.json"
COUNT_MD = V2 / "count.md"

SCHEMA = {
    "version": "1.0",
    "purpose": "Balanced count statements for a future checker run. No model has been run on them.",
    "source": "True counts from the photoreal hand marks (photoreal/marks), read as in "
              "photoreal_facts.py; wording copied from make_facts.py.",
    "fields": {
        "scene": "photoreal scene name",
        "split": "tuning or test, from TUNING in score.py",
        "subject": "people (how many people) or total (people, cars and balls together)",
        "error": "0 for a true statement; for a wrong one, how far the claimed number is from the true count",
        "direction": "none for a true statement; higher or lower for a wrong one",
        "text": "the statement, worded as in v1",
        "label": "true or false",
    },
    "counts": "true count per scene: people and total",
    "order": "statements are grouped by scene: true people, true total, then subject people/total, "
             "error 1/2, direction higher/lower",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def count_text(subject, number):
    """The v1 sentence for a count, copied from count_fact in make_facts.py."""
    one, many = ("person", "people") if subject == "people" else ("object", "objects")
    note = "" if subject == "people" else " (counting every person, car and ball)"
    return f"Exactly {number} {one if number == 1 else many}{note} {'appears' if number == 1 else 'appear'} in the video."


def load_facts(where):
    """All statements of one saved run, each with its scene name (as score.py does)."""
    facts = []
    for folder in sorted(path for path in (where / "scenes").iterdir() if path.is_dir()):
        data = read_json(folder / "facts.json")
        facts += [dict(fact, scene=data["scene"]) for fact in data["facts"]]
    return facts


def split_scenes(scenes):
    """(tuning, test), with the same fallback as score.py when nothing is left to test on."""
    chosen = set(score.TUNING)
    if not set(scenes) - chosen:
        chosen = set()
    tuning = chosen or set(scenes)
    return tuning, [scene for scene in sorted(scenes) if scene not in tuning]


def count_cells(tested, rejected, doubts):
    """{(subject, error): {k, n, median_doubt}} over the statements of the test scenes."""
    cells = {}
    for fact in tested:
        if fact["type"] != "count":
            continue
        key = (SUBJECTS[fact["check"]["what"]], fact["error"])
        cell = cells.setdefault(key, {"k": 0, "n": 0, "doubts": []})
        cell["k"] += bool(rejected[fact["id"]])
        cell["n"] += 1
        cell["doubts"].append(doubts[fact["id"]])
    for cell in cells.values():
        cell["median_doubt"] = round(median(cell.pop("doubts")), 4)
    return cells


def count_directions(tested, truth):
    """{(subject, error): {higher, lower}} for wrong count statements."""
    out = {}
    for fact in tested:
        if fact["type"] != "count" or fact["holds"]:
            continue
        key = (SUBJECTS[fact["check"]["what"]], fact["error"])
        true = truth[(fact["scene"], fact["check"]["what"])]
        direction = "higher" if fact["check"]["value"] > true else "lower"
        out.setdefault(key, {"higher": 0, "lower": 0})[direction] += 1
    return out


def audit_dataset(where):
    """Count cells per checker for one saved run, with limits from the tuning scenes only."""
    facts = load_facts(where)
    scenes = sorted({fact["scene"] for fact in facts})
    tuning, testing = split_scenes(scenes)
    tested = [fact for fact in facts if fact["scene"] in testing]
    truth = {(fact["scene"], fact["check"]["what"]): fact["check"]["value"]
             for fact in facts if fact["type"] == "count" and fact["holds"]}
    result = {"scenes": len(scenes), "tuning": len(tuning), "test": len(testing), "checkers": {}}
    for checker in CHECKERS:
        answers = read_json(where / "results" / "checks" / f"{SCORE_CHECKER[checker].split(',')[0]}.json")
        doubts = {fact["id"]: answers[fact["id"]] if checker == "tracker" else 1 - answers[fact["id"]]
                  for fact in facts}
        rejected, limits = score.rejections(facts, doubts, SCORE_CHECKER[checker], tuning)
        result["checkers"][checker] = {
            "limit": round(limits["count"], 4),
            "cells": count_cells(tested, rejected, doubts),
            "directions": count_directions(tested, truth),
        }
    return result


def audit():
    return {name: audit_dataset(where) for name, where in DATASETS.items()}


def scene_counts(marks, names):
    """(people, total) for one marked clip, read the same way as facts_for in make_facts.py."""
    tracks, _, _ = photoreal_facts.read_marks(marks)
    seen = [name for name, track in tracks.items() if any(track)]
    people = sum(names[name][1] == "person" for name in seen) + marks["extra_people"]
    total = len(seen) + marks["extra_people"] + marks["extra_other"]
    return people, total


def balanced_counts():
    """{scene: (people, total)} for every complete photoreal mark, in name order."""
    counts = {}
    for file in sorted(MARKS.glob("*.json")):
        marks = read_json(file)
        if not marks["complete"]:
            continue
        scene = marks["scene"]
        counts[scene] = scene_counts(marks, read_json(NAMES / scene / "names.json"))
    return counts


def balanced_statements(counts):
    """True and wrong statements for both subjects at error 1 and 2, both directions where allowed."""
    rows = []
    for scene, (people, total) in counts.items():
        split = "tuning" if scene in score.TUNING else "test"
        for subject, number in (("people", people), ("total", total)):
            rows.append({"scene": scene, "split": split, "subject": subject, "error": 0,
                         "direction": "none", "text": count_text(subject, number), "label": True})
            for error in (1, 2):
                for direction in ("higher", "lower"):
                    claimed = number + error if direction == "higher" else number - error
                    if claimed < 0:
                        continue
                    rows.append({"scene": scene, "split": split, "subject": subject, "error": error,
                                 "direction": direction, "text": count_text(subject, claimed),
                                 "label": False})
    return rows


def balanced_document():
    counts = balanced_counts()
    return {
        "schema": SCHEMA,
        "counts": {scene: {"people": people, "total": total} for scene, (people, total) in counts.items()},
        "statements": balanced_statements(counts),
    }


def cell_text(cell):
    if not cell:
        return "not asked in v1"
    return f"{cell['k']}/{cell['n']} ({cell['k'] / cell['n']:.0%})"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    return lines


def gap_points(cells, checker):
    first, second = cells[checker]["cells"][("people", 1)], cells[checker]["cells"][("total", 2)]
    return round(100 * (first["k"] / first["n"] - second["k"] / second["n"]))


def render_markdown(results, document):
    counts = {scene: (entry["people"], entry["total"]) for scene, entry in document["counts"].items()}
    rows = document["statements"]
    true = sum(row["label"] for row in rows)
    per_cell = {}
    for row in rows:
        if not row["label"]:
            per_cell.setdefault((row["subject"], row["error"], row["direction"]), 0)
            per_cell[(row["subject"], row["error"], row["direction"])] += 1
    out = [
        "# Count statements: subject and error size",
        "",
        "Written by `v2/count_audit.py`. It reads saved v1 answers and photoreal hand marks only; no model was run.",
        "",
        "## What was measured",
        "",
        "- The two saved v1 runs: clay (`results/kaggle_run2/files`) and photoreal (`results/colab_photoreal/files`).",
        "- Count statements only, on the 30 test scenes of each run. The 10 tuning scenes in `TUNING` (`score.py`) set the limits and are not scored.",
        "- A statement is rejected when its doubt passes the limit `score.py` sets: the tracker's count distance (one limit for the count type, at least 0.0), or one minus the VLM's Yes probability. The VLM is scored twice: with one shared limit for all types, and with one limit per type (`score.rejections`).",
        "- Split by subject (`people` = how many people; `total` = people, cars and balls together) and error size (0 = true statement; 1 or 2 = claimed count off by that much).",
        "- Rejecting a true statement is a false alarm. Rejecting a wrong statement is a detection.",
        "- The error-1 and error-2 rows match the count lines of each run's `results/score.txt`, in both its `vlm` and `vlm, one limit per type` sections.",
        "",
        "## Why subject and error size are mixed in v1",
        "",
        "`make_facts.py` writes four count statements per clip: two true (people, total), then "
        "`people - 1` (or `people + 1` when there is at most one person) labelled error 1, and "
        "`total + 2` labelled error 2. `photoreal_facts.py` builds the photoreal statements with the same "
        "function. So in v1 every off-by-one statement is about people, every off-by-two statement is about "
        "the total, and the wrong total is always too high. Subject, error size, direction and wording "
        "(the total sentence adds a parenthetical) change together.",
        "",
        "## Table",
        "",
    ]
    for name in DATASETS:
        result = results[name]
        cells = result["checkers"]
        out += [f"### {name.capitalize()}",
                "",
                f"{result['test']} test scenes, {result['tuning']} tuning scenes. Count limit: "
                f"tracker {cells['tracker']['limit']}, VLM {cells['vlm']['limit']} shared, "
                f"VLM {cells['vlm_per_type']['limit']} one per type.",
                ""]
        rows_table = []
        for subject, error in (("people", 0), ("total", 0), ("people", 1), ("total", 2),
                               ("people", 2), ("total", 1)):
            rows_table.append([subject, f"{error} (true)" if error == 0 else error] +
                              [cell_text(cells[checker]["cells"].get((subject, error))) for checker in CHECKERS])
        out += table(["Subject", "Error"] + [TABLE_HEAD[checker] for checker in CHECKERS], rows_table) + [""]
        directions = cells["tracker"]["directions"]
        out += [f"Wrong-statement direction: people off by 1 was lower in {directions[('people', 1)]['lower']} "
                f"and higher in {directions[('people', 1)]['higher']} test scenes; total off by 2 was higher in "
                f"{directions[('total', 2)]['higher']} of 30.",
                ""]

    out += [
        "## How much of the off-by-1 vs off-by-2 gap could come from subject alone",
        "",
        "The gap is detection at error 1 (people) minus detection at error 2 (total). No scene asks people at "
        "error 2 or total at error 1, so subject and error size cannot be separated: a subject-only "
        "explanation accounts for 100% of the gap, and an error-size-only explanation accounts for 0%. "
        "The data cannot choose between them.",
        "",
    ]
    gap_rows = []
    for name in DATASETS:
        for checker in CHECKERS:
            cell = results[name]["checkers"][checker]["cells"]
            gap_rows.append([name, GAP_NAME[checker], cell_text(cell[("people", 1)]), cell_text(cell[("total", 2)]),
                             f"{gap_points(results[name]['checkers'], checker):+d}"])
    out += table(["Run", "Checker", "Off by 1 (people)", "Off by 2 (total)", "Gap (points)"], gap_rows) + [""]

    clay, photo = results["clay"]["checkers"], results["photoreal"]["checkers"]
    out += [
        "The only subject comparison at a fixed error is on true statements (error 0). False alarms: with "
        f"the shared limit the VLM rejects {clay['vlm']['cells'][('people', 0)]['k']}/30 true people and "
        f"{clay['vlm']['cells'][('total', 0)]['k']}/30 true total statements on clay, and "
        f"{photo['vlm']['cells'][('people', 0)]['k']}/30 and {photo['vlm']['cells'][('total', 0)]['k']}/30 on "
        "photoreal, one statement apart. With one limit per type it rejects "
        f"{clay['vlm_per_type']['cells'][('people', 0)]['k']}/30 and "
        f"{clay['vlm_per_type']['cells'][('total', 0)]['k']}/30 on clay, and "
        f"{photo['vlm_per_type']['cells'][('people', 0)]['k']}/30 and "
        f"{photo['vlm_per_type']['cells'][('total', 0)]['k']}/30 on photoreal, "
        f"{photo['vlm_per_type']['cells'][('total', 0)]['k'] - photo['vlm_per_type']['cells'][('people', 0)]['k']} "
        f"statements apart, because the count limit is only {clay['vlm_per_type']['limit']} and "
        f"{photo['vlm_per_type']['limit']}. The tracker rejects {clay['tracker']['cells'][('people', 0)]['k']}/30 "
        f"and {clay['tracker']['cells'][('total', 0)]['k']}/30 on clay, and "
        f"{photo['tracker']['cells'][('people', 0)]['k']}/30 and "
        f"{photo['tracker']['cells'][('total', 0)]['k']}/30 on photoreal. Under the shared limit these "
        "differences are one statement or less and cannot explain the gaps above; under the per-type limit the "
        "true total statements are clearly harder for the VLM, and the VLM gap is 0 points (both detections are "
        "30/30), so that gap carries no information. The total sentence also has the parenthetical, so even this "
        "comparison is not a pure subject contrast.",
        "",
        "The tracker's count limit differs by run: 2.0 on clay and 0.0 on photoreal. On clay the median doubt is "
        f"{clay['tracker']['cells'][('people', 1)]['median_doubt']} for off-by-one and "
        f"{clay['tracker']['cells'][('total', 2)]['median_doubt']} for off-by-two, so a limit of 2.0 never "
        f"rejects the first ({clay['tracker']['cells'][('people', 1)]['k']}/30) and often rejects the second "
        f"({clay['tracker']['cells'][('total', 2)]['k']}/30). On photoreal the same doubts with a limit of 0.0 "
        f"are rejected {photo['tracker']['cells'][('people', 1)]['k']}/30 and "
        f"{photo['tracker']['cells'][('total', 2)]['k']}/30. The tracker gap is "
        f"{gap_points(clay, 'tracker'):+d} points at the clay limit and {gap_points(photo, 'tracker'):+d} at the "
        "photoreal limit, so it changes with the limit and is not a stable property of the subject.",
        "",
        "The VLM gap goes the other way under the shared limit: off-by-one people statements are noticed more "
        "often than off-by-two total statements. The shared limit is "
        f"{clay['vlm']['limit']} on clay and {photo['vlm']['limit']} on photoreal. Median doubt is "
        f"{clay['vlm']['cells'][('people', 1)]['median_doubt']} for people off by 1, and "
        f"{clay['vlm']['cells'][('total', 2)]['median_doubt']} and "
        f"{photo['vlm']['cells'][('total', 2)]['median_doubt']} for total off by 2, so "
        f"{30 - clay['vlm']['cells'][('total', 2)]['k']} and {30 - photo['vlm']['cells'][('total', 2)]['k']} "
        "of the off-by-two statements are still believed. With one limit per type the count limit is "
        f"{clay['vlm_per_type']['limit']} on clay and {photo['vlm_per_type']['limit']} on photoreal: both "
        "off-by-one people and off-by-two total statements are rejected "
        f"{clay['vlm_per_type']['cells'][('people', 1)]['k']}/30 and "
        f"{clay['vlm_per_type']['cells'][('total', 2)]['k']}/30, so the gap is 0 and this scheme is at a "
        "ceiling. It also rejects far more true statements (see above). That could be subject difficulty or the "
        "parenthetical wording; the v1 design cannot tell.",
        "",
        "## The balanced set (`v2/count_balanced.json`)",
        "",
        "For all "
        f"{len(counts)} photoreal scenes it asks both subjects at both error sizes and both directions "
        "(where the claimed count is not negative), using the photoreal hand marks for the true counts and the "
        f"v1 wording. It has {len(rows)} statements: {true} true and {len(rows) - true} wrong, in "
        f"{len({row['scene'] for row in rows if row['split'] == 'tuning'})} tuning and "
        f"{len({row['scene'] for row in rows if row['split'] == 'test'})} test scenes. No model has been run on it.",
        "",
    ]
    balanced_rows = [["people", "0 (true)", "-", "-", sum(1 for row in rows if row["label"] and row["subject"] == "people")],
                     ["total", "0 (true)", "-", "-", sum(1 for row in rows if row["label"] and row["subject"] == "total")]]
    for subject in ("people", "total"):
        for error in (1, 2):
            balanced_rows.append([subject, error,
                                  per_cell.get((subject, error, "higher"), 0),
                                  per_cell.get((subject, error, "lower"), 0),
                                  sum(per_cell.get((subject, error, direction), 0) for direction in ("higher", "lower"))])
    out += table(["Subject", "Error", "Higher", "Lower", "Total"], balanced_rows) + [
        "",
        "Lower statements are kept only when the claimed count is not negative, so the "
        f"{sum(1 for people, _ in counts.values() if people == 1)} scenes with one person have no people "
        "off-by-2 lower statement. A lower off-by-1 statement at one person claims zero people.",
        "",
        "The file holds a schema block, the true count of each scene, and one record per statement with "
        "`scene`, `split`, `subject`, `error`, `direction`, `text` and `label`. A future run should set any limit "
        "on the 10 tuning scenes and score the 30 test scenes, as v1 does.",
        "",
        "## How to rerun",
        "",
        "```",
        "python v2\\test_count_audit.py",
        "python v2\\count_audit.py",
        "```",
        "",
        "`count_audit.py` rewrites `v2/count.md` and `v2/count_balanced.json`. It is deterministic: the same inputs "
        "give the same files.",
        "",
        "## Limits",
        "",
        "- Post hoc and exploratory. Nothing here was preregistered.",
        "- One small VLM, one prompt, one tracker run, 30 test scenes per run. Each cell has 30 statements, so one statement is 3.3 points. No intervals are shown.",
        "- With one limit per type the count limit is tiny, so every wrong count statement is rejected (30/30 in each cell) and the VLM gap is 0. That scheme is at a ceiling: it mostly shows how many true statements pass the tiny limit.",
        "- The count comparison is fully confounded: subject, error size, direction and wording all change together.",
        "- The tracker was given one true box per object, and its count doubts come from those tracks.",
        "- The VLM Yes score is a single sample per statement.",
        "- The balanced set comes from one person's hand marks; a wrong mark changes a true count. It has no model answers and no cutoff yet.",
        "- `total` counts people, cars and balls only, as in v1.",
        "",
    ]
    return "\n".join(out)


def main():
    results = audit()
    document = balanced_document()
    COUNT_MD.write_text(render_markdown(results, document), encoding="utf-8")
    BALANCED.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    for name, result in results.items():
        for checker in CHECKERS:
            cells = result["checkers"][checker]["cells"]
            print(f"{name:9s} {checker:7s} true people {cell_text(cells[('people', 0)]):14s} "
                  f"true total {cell_text(cells[('total', 0)]):14s} "
                  f"people off by 1 {cell_text(cells[('people', 1)]):14s} "
                  f"total off by 2 {cell_text(cells[('total', 2)])}")
    print(f"{len(document['statements'])} balanced statements for {len(document['counts'])} photoreal scenes")
    print(f"wrote {COUNT_MD.relative_to(ROOT)} and {BALANCED.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
