"""Failure study: where each checker is wrong, on the photoreal clips (clay clips for comparison).

Writes results/failure_study.md. All numbers are computed here from the saved answers; the sentences that
explain them are written by hand below and must be re-read if the numbers change.

Usage (from video-claim-verification/):
    python failure_study.py
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import plots
import score
from check_tracks import YOLO_KINDS, seen_count

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/failure_study.md"
TUNING = set(score.TUNING)


SUMMARY = """## 7. What this shows

- **Tracker timing is limited by noise, not by the limit.** On true statements the tracker is off by 0.17 s at the median
  and 0.67 s at the 90th percentile on photoreal clips (clay: 0.12 s and 0.29 s). Errors of 0.25 s and 0.5 s sit inside that
  noise (chance of ranking a wrong statement above a true one: 0.67 and 0.80). From 1 s up it is reliable (0.95, 0.97).
- **The tracker struggles most where the video model changed the motion.** It rejected 6 of 30 true statements in
  timing_7, timing_3 and roles_5 (where cars start early, stop late or keep driving) and 14 of 285 in the other test
  clips. The language model shows no such difference (4 of 30 against 47 of 285). That the cause is the changed motion is
  the likely reading of three clips, not something this test proves.
- **All 7 tracker count false alarms are YOLO seeing one object too few** (count_4, place_3, place_4, timing_7; in
  place_4 and timing_7 it sees no person at all). Counting is YOLO's job here, so these are YOLO misses, not SAM misses.
- **Tracker roles false alarms (4)** include roles_5 (both cars keep driving) and roles_7, where the orange person's
  movement is a small kick step that was marked as moving; that one may be a marking choice, not a tracker error.
- **Tracker position cannot be separated from perfect with this test.** Every wrong position statement is rejected and no
  true one is. The smallest wrong claim that exists is 4.2 % of the width, so the true limit of the tracker is below what was
  tested. Finer claims (for example "about a quarter of the way from the left edge") would be needed to find it. The tracker
  also starts from one true box per object, which the language model does not get.
- **Language model timing is close to a coin flip up to 1 s** (0.35, 0.67, 0.42 at 0.25, 0.5, 1 s on photoreal) and only works
  at 2 s (0.86). Position improves steadily with size (0.81 at 4-10 %, 0.98 at 40-100 %).
- **The language model has two habits that cause most of its false alarms, identical on clay and photoreal.** It rejects true
  "middle third" statements far more than left or right ones (15 of 52 against 1 of 41 and 1 of 43; clay 11 of 52 against 0 of 42
  and 2 of 40), and it rejects true "N objects" totals more than "N people" (13 of 30 against 3 of 30, both runs). These are
  properties of the model and the question wording, not of the video, so they would stay if the clips were improved.
- **Clay against photoreal:** the language model barely changes (all differences 0.18 or less). The tracker loses most on timing,
  and counting improves because YOLO counts the photoreal people better than the clay ones.

Limits of this study: 30 test clips, so intervals are wide (tracker 0.5 s: 33 % to 67 %). One video model and one prompt per clip.
Truth for the photoreal clips was marked once by one person; the second marking of 10 clips is not done. Several explanations
above are readings of a handful of clips.
"""


def auc(false_doubts, true_doubts):
    """Chance that a wrong statement gets more doubt than a true one (0.5 = no better than a coin)."""
    true_doubts = np.asarray(true_doubts)
    return float(np.mean([(x > true_doubts).mean() + 0.5 * (x == true_doubts).mean() for x in false_doubts]))


def run_data(run):
    facts, answers = plots.load(run)
    test = [f for f in facts if f["scene"] not in TUNING]
    per_checker = {}
    for name, (_, doubt_of, kind) in plots.CHECKERS.items():
        doubts = {f["id"]: doubt_of(answers[name][f["id"]]) for f in facts}
        rejected, limits = score.rejections(facts, doubts, kind, TUNING)
        per_checker[name] = (doubts, rejected, limits)
    return facts, test, per_checker


def bucket_name(kind, size):
    return f"{size[0]}-{min(size[1], 100)} % width" if kind == "position" else (f"{size} s" if kind == "timing" else str(size))


def error_groups(test):
    groups = []
    for kind, sizes in (("timing", [0.25, 0.5, 1.0, 2.0]), ("position", score.DISTANCES), ("count", [1, 2]), ("roles", [1])):
        for size in sizes:
            if kind == "position":
                members = [f for f in test if f["type"] == kind and not f["holds"] and size[0] <= f["error"] < size[1]]
            else:
                members = [f for f in test if f["type"] == kind and not f["holds"] and f["error"] == size]
            groups.append((kind, bucket_name(kind, size), members))
    return groups


def main():
    lines = ["# Failure study", "",
             "Photoreal clips first, clay clips for comparison. Limits are set on the 10 tuning clips, everything "
             "below is counted on the 30 test clips (315 true statements). "
             "\"Doubt\" is the number each checker gives a statement; a statement is rejected when the doubt is above "
             "the limit.", ""]
    data = {run: run_data(run) for run in plots.RUNS}

    # 1. threshold-free view
    lines += ["## 1. Do wrong statements get more doubt than true ones, whatever the limit?", "",
              "Chance that a wrong statement gets more doubt than a true statement of the same type (0.50 = coin flip, "
              "1.00 = always). It does not depend on where the limit is put, so it shows what the checker can see "
              "and what the limit hides.", "",
              "| error | tracker photoreal | tracker clay | language model photoreal | language model clay |",
              "|---|---|---|---|---|"]
    rows = {}
    for run, (_, test, per_checker) in data.items():
        for name, (doubts, _, _) in per_checker.items():
            for kind, label, members in error_groups(test):
                if not members:
                    continue
                true = [doubts[f["id"]] for f in test if f["holds"] and f["type"] == kind]
                rows.setdefault((kind, label), {})[(run, name)] = auc([doubts[f["id"]] for f in members], true)
    for (kind, label), cells in rows.items():
        lines.append(f"| {kind} {label} | " + " | ".join(
            f"{cells[(run, name)]:.2f}" for name in plots.CHECKERS for run in ("photoreal", "clay")) + " |")
    lines.append("")

    # 2. noise on true timing statements
    lines += ["## 2. How far off is the tracker on true timing statements? (the noise floor)", "",
              "Seconds between the moment the tracker finds and the moment the true statement gives, for true "
              "timing statements.", "", "| clips | median | 90th percentile | limit set on tuning clips |", "|---|---|---|---|"]
    notes = []
    for run in ("clay", "photoreal"):
        _, test, per_checker = data[run]
        doubts, _, limits = per_checker["tracker"]
        values = [doubts[f["id"]] for f in test if f["holds"] and f["type"] == "timing" and doubts[f["id"]] < 1e5]
        lost = sum(doubts[f["id"]] >= 1e5 for f in test if f["holds"] and f["type"] == "timing")
        lines.append(f"| {run} | {np.median(values):.2f} s | {np.percentile(values, 90):.2f} s | {limits['timing']:.2f} s |")
        if lost:
            notes.append(f"In the {run} clips the tracker found no movement for {lost} true timing statement(s); those are left out of the row above.")
    lines += [""] + notes + [""] if notes else [""]

    # 3. tracker false alarms
    facts, test, per_checker = data["photoreal"]
    doubts, rejected, limits = per_checker["tracker"]
    alarms = [f for f in test if f["holds"] and rejected[f["id"]]]
    true_counts = Counter(f["type"] for f in test if f["holds"])
    lines += ["## 3. Tracker: true statements it rejected (photoreal)", "",
              f"{len(alarms)} of {sum(true_counts.values())} true statements: "
              + ", ".join(f"{kind} {sum(f['type'] == kind for f in alarms)} of {true_counts[kind]}"
                          for kind in ("count", "timing", "roles", "position")) + ".", ""]
    yolo = {}
    for f in alarms:
        if f["type"] != "count":
            continue
        scene = ROOT / "results/colab_photoreal/files/scenes" / f["scene"]
        if f["scene"] not in yolo:
            yolo[f["scene"]] = json.loads((scene / "tracks_clay.json").read_text(encoding="utf-8"))["frames"]
    lines += ["| clip | type | what the tracker said | statement |", "|---|---|---|---|"]
    for f in sorted(alarms, key=lambda f: (f["type"], f["scene"])):
        if f["type"] == "count":
            seen = seen_count(yolo[f["scene"]], f["check"]["what"])
            said = f"YOLO counts {seen}, statement says {f['check']['value']}"
        elif f["type"] == "timing":
            said = "found no movement" if doubts[f["id"]] >= 1e5 else f"moment is {doubts[f['id']]:.2f} s away"
        else:
            said = "reads the pair as the other way round"
        lines.append(f"| {f['scene']} | {f['type']} | {said} | {f['text']} |")
    lines.append("")
    by_scene = Counter(f["scene"] for f in alarms)
    lines += ["Clips with most tracker false alarms: " + ", ".join(f"{s} ({n})" for s, n in by_scene.most_common(5)) + ".", ""]

    # 4. tracker misses
    lines += ["## 4. Tracker: wrong statements it accepted (photoreal)", ""]
    for kind, label, members in error_groups(test):
        if members:
            missed = sum(not rejected[f["id"]] for f in members)
            if missed:
                lines.append(f"- {kind} {label}: {missed} of {len(members)} accepted")
    lines.append("")

    # 5. language model
    doubts_v, rejected_v, limits_v = data["photoreal"][2]["language model"]
    lines += ["## 5. Language model: where it goes wrong (photoreal, one limit per type)", ""]
    for kind in ("count", "timing", "position", "roles"):
        true = [f for f in test if f["holds"] and f["type"] == kind]
        lines.append(f"- true {kind} statements rejected: {sum(rejected_v[f['id']] for f in true)} of {len(true)}")
    lines.append("")
    lines += ["True position statements rejected, by the third the statement names:", "",
              "| run | left | middle | right |", "|---|---|---|---|"]
    for run in ("photoreal", "clay"):
        _, test_r, per = data[run]
        _, rej, _ = per["language model"]
        cells = []
        for third in ("left", "middle", "right"):
            members = [f for f in test_r if f["holds"] and f["type"] == "position"
                       and re.search(r"in the (\w+) third", f["text"]).group(1) == third]
            cells.append(f"{sum(rej[f['id']] for f in members)} of {len(members)}")
        lines.append(f"| {run} | " + " | ".join(cells) + " |")
    lines.append("")
    lines += ["True count statements rejected, by what is counted:", "", "| run | people | all objects |", "|---|---|---|"]
    for run in ("photoreal", "clay"):
        _, test_r, per = data[run]
        _, rej, _ = per["language model"]
        cells = []
        for what in ("person", "all"):
            members = [f for f in test_r if f["holds"] and f["type"] == "count" and f["check"]["what"] == what]
            cells.append(f"{sum(rej[f['id']] for f in members)} of {len(members)}")
        lines.append(f"| {run} | " + " | ".join(cells) + " |")
    lines.append("")

    # 6. clips with video errors
    lines += ["## 6. Clips where the video model changed the motion", "",
              "From the hand marks (truth already contains these changes): timing_2 red person about 1 s late, "
              "timing_7 car starts about 1.1 s early, timing_3 car stops about 1 s late, roles_5 both cars keep "
              "driving. Share of true statements each checker rejected in these clips against the other test clips:", "",
              "| clips | tracker | language model |", "|---|---|---|"]
    odd = {"timing_7", "timing_3", "roles_5"}  # timing_2 is a tuning clip
    for label, chosen in (("timing_7, timing_3, roles_5", odd), ("other 27 test clips", None)):
        cells = []
        for name in plots.CHECKERS:
            _, rej, _ = data["photoreal"][2][name]
            members = [f for f in test if f["holds"] and ((f["scene"] in odd) if chosen else (f["scene"] not in odd))]
            cells.append(f"{sum(rej[f['id']] for f in members)} of {len(members)}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(SUMMARY)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
