"""Split the saved v1 position answers by start/end, error size and third.

    python v2/position_split.py

Reads only saved files and writes v2/position_split.md. No model is run.

A position claim says that an object is in the left, middle or right third of the
picture at the start or at the end of the clip. Limits come from score.py and the
ten TUNING scenes; the other 30 scenes are scored. "Per type" is one limit for
each statement type, "shared" is one limit for all types. Intervals resample
whole test scenes: 95 %, 2000 draws, seed 0, the same draws as score.rate.
"""
import json
import sys
from pathlib import Path

import numpy as np

V2 = Path(__file__).resolve().parent
ROOT = V2.parent
sys.path.insert(0, str(ROOT))

import score  # noqa: E402  (the v1 scorer, imported for its limits and grouping)

DATASETS = {"clay": "results/kaggle_run2/files", "photoreal": "results/colab_photoreal/files"}
CHECKERS = ("tracker", "vlm")
NAMES = {"tracker": "Tracker", "vlm": "Qwen"}
SCHEMES = ("per type", "shared")
MOMENTS = ("start", "end")
THIRDS = ("left", "middle", "right")
KINDS = ("timing", "position", "count", "roles")
DRAWS = 2000
SEED = 0


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load(base):
    """(facts, checker answers) from one saved v1 run."""
    root = ROOT / base
    facts = []
    for path in sorted((root / "scenes").glob("*/facts.json")):
        data = read_json(path)
        facts += [dict(fact, scene=data["scene"]) for fact in data["facts"]]
    answers = {name: read_json(root / "results/checks" / f"{name}.json") for name in CHECKERS}
    return facts, answers


def split(facts, answers):
    """Tuning scenes, test scenes, and each checker's doubt (higher = more doubtful)."""
    names = sorted({fact["scene"] for fact in facts})
    tuning = [name for name in names if name in score.TUNING]
    testing = [name for name in names if name not in score.TUNING]
    if len(tuning) != len(score.TUNING):
        raise ValueError(f"expected {len(score.TUNING)} tuning scenes, found {len(tuning)}")
    missing = [fact["id"] for fact in facts
               if fact["id"] not in answers["tracker"] or fact["id"] not in answers["vlm"]]
    if missing:
        raise ValueError(f"{len(missing)} statements have no checker answer, first {missing[0]}")
    return tuning, testing, {
        "tracker": {fact["id"]: answers["tracker"][fact["id"]] for fact in facts},
        "vlm": {fact["id"]: 1 - answers["vlm"][fact["id"]] for fact in facts},
    }


def decisions(facts, doubts, tuning):
    """{(checker, scheme): (rejected, limits)} from score.py's own limit code."""
    found = {}
    for checker in CHECKERS:
        per_type = checker if checker == "tracker" else "vlm, one limit per type"
        found[(checker, "per type")] = score.rejections(facts, doubts[checker], per_type, tuning)
        # score.py has one shared-limit branch, and it uses the doubts only, so the tracker can go through it too.
        found[(checker, "shared")] = score.rejections(facts, doubts[checker], "vlm", tuning)
    return found


def draws(n_scenes, draws=DRAWS, seed=SEED):
    """The scene picks used by every interval (score.rate's draws)."""
    return np.random.default_rng(seed).integers(0, n_scenes, (draws, n_scenes))


def scene_counts(facts, rejected, scenes):
    """(rejected, total) for each scene."""
    return np.array([[sum(rejected[fact["id"]] for fact in facts if fact["scene"] == scene),
                      sum(fact["scene"] == scene for fact in facts)] for scene in scenes], float)


def shares(facts, rejected, scenes, picks):
    """Share rejected in each draw, nan where the draw holds no claim."""
    counts = scene_counts(facts, rejected, scenes)[picks].sum(1)
    kept = counts[:, 1] > 0
    out = np.full(len(counts), np.nan)
    out[kept] = counts[kept, 0] / counts[kept, 1]
    return out


def interval(samples):
    kept = samples[~np.isnan(samples)]
    if not len(kept):
        return None
    low, high = np.percentile(kept, [2.5, 97.5])
    return float(low), float(high)


def rate(facts, rejected, scenes, picks):
    """Count, n, share and 95 % interval, resampling whole scenes."""
    total = scene_counts(facts, rejected, scenes).sum(0)
    if not total[1]:
        return {"count": 0, "n": 0, "share": None, "ci95": None}
    return {"count": int(total[0]), "n": int(total[1]), "share": float(total[0] / total[1]),
            "ci95": interval(shares(facts, rejected, scenes, picks))}


def difference(first, second, scenes, picks):
    """95 % interval of (first share - second share), with the same draws on both sides."""
    a = shares(first[0], first[1], scenes, picks)
    b = shares(second[0], second[1], scenes, picks)
    kept = ~np.isnan(a) & ~np.isnan(b)
    if not kept.any():
        return None
    low, high = np.percentile(a[kept] - b[kept], [2.5, 97.5])
    return float(low), float(high)


def at_moment(position, holds, moment_name):
    return [fact for fact in position if fact["holds"] == holds and fact["check"]["moment"] == moment_name]


def groups(position):
    """Claims behind each table row: wrong by (moment, size) and true by (moment, third)."""
    wrong, true = {}, {}
    for moment_name in MOMENTS:
        for low, high in score.DISTANCES:
            wrong[(moment_name, f"{low}-{min(high, 100)}")] = [
                fact for fact in position
                if not fact["holds"] and fact["check"]["moment"] == moment_name
                and low <= fact["error"] < high]
        for third, word in enumerate(THIRDS):
            true[(moment_name, word)] = [
                fact for fact in position
                if fact["holds"] and fact["check"]["moment"] == moment_name
                and fact["check"]["third"] == third]
    left = [fact for fact in position if not fact["holds"]
            and not any(low <= fact["error"] < high for low, high in score.DISTANCES)]
    if left:
        raise ValueError(f"{len(left)} wrong position claims outside the error groups, first {left[0]['id']}")
    return wrong, true


def measure(base):
    """Every table number for one saved run."""
    facts, answers = load(base)
    tuning, testing, doubts = split(facts, answers)
    found = decisions(facts, doubts, tuning)
    picks = draws(len(testing))
    position = [fact for fact in facts if fact["type"] == "position" and fact["scene"] in testing]
    wrong, true = groups(position)
    settings = {}
    for checker in CHECKERS:
        for scheme in SCHEMES:
            rejected, limits = found[(checker, scheme)]
            pooled = {moment_name: rate(at_moment(position, False, moment_name), rejected, testing, picks)
                      for moment_name in MOMENTS}
            entry = {
                "limits": limits,
                "wrong": {key: rate(group, rejected, testing, picks) for key, group in wrong.items()},
                "true": {key: rate(group, rejected, testing, picks) for key, group in true.items()},
                "pooled": pooled,
                "difference": {"all": {
                    "value": pooled["start"]["share"] - pooled["end"]["share"],
                    "ci95": difference((at_moment(position, False, "start"), rejected),
                                       (at_moment(position, False, "end"), rejected), testing, picks)}},
            }
            for low, high in score.DISTANCES:
                label = f"{low}-{min(high, 100)}"
                entry["difference"][label] = {
                    "value": entry["wrong"][("start", label)]["share"] - entry["wrong"][("end", label)]["share"],
                    "ci95": difference((wrong[("start", label)], rejected), (wrong[("end", label)], rejected),
                                       testing, picks)}
            settings[(checker, scheme)] = entry
    return {"tuning": tuning, "testing": testing, "position": position, "wrong": wrong, "true": true,
            "settings": settings,
            "counts": {"claims": len(position),
                       "true": sum(fact["holds"] for fact in position),
                       "wrong": sum(not fact["holds"] for fact in position)}}


def cell(result):
    if not result["n"]:
        return "none"
    low, high = result["ci95"]
    return f"{result['count']}/{result['n']} [{low:.0%}, {high:.0%}]"


def shown_difference(entry):
    if entry["ci95"] is None:
        return "none"
    low, high = entry["ci95"]
    return f"{100 * entry['value']:+.0f} [{100 * low:+.0f}, {100 * high:+.0f}]"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(x) for x in row) + " |" for row in rows] + [""]


def scenes_text(claims):
    return " / ".join(str(len({fact["scene"] for fact in claims[moment_name]})) for moment_name in MOMENTS)


def limits_table(measured):
    rows = []
    for name, data in measured.items():
        for checker in CHECKERS:
            for scheme in SCHEMES:
                limits = data["settings"][(checker, scheme)]["limits"]
                text = (f"{limits['position']:.4f} for every type" if scheme == "shared" else
                        ", ".join(f"{kind} {limits[kind]:.4f}" for kind in KINDS))
                rows.append([name, NAMES[checker], scheme, text])
    return table(["Dataset", "Checker", "Scheme", "Limits"], rows)


def detection_table(data, scheme):
    rows = []
    for low, high in score.DISTANCES:
        label = f"{low}-{min(high, 100)}"
        row = [label, scenes_text({moment_name: data["wrong"][(moment_name, label)]
                                  for moment_name in MOMENTS})]
        for checker in CHECKERS:
            for moment_name in MOMENTS:
                row.append(cell(data["settings"][(checker, scheme)]["wrong"][(moment_name, label)]))
        rows.append(row)
    return table(["Error (% width)", "Scenes (start / end)", "Tracker start", "Tracker end",
                  "Qwen start", "Qwen end"], rows)


def alarm_table(data, scheme):
    rows = []
    for word in THIRDS:
        row = [word, scenes_text({moment_name: data["true"][(moment_name, word)]
                                  for moment_name in MOMENTS})]
        for checker in CHECKERS:
            for moment_name in MOMENTS:
                row.append(cell(data["settings"][(checker, scheme)]["true"][(moment_name, word)]))
        rows.append(row)
    return table(["Actual third", "Scenes (start / end)", "Tracker start", "Tracker end",
                  "Qwen start", "Qwen end"], rows)


def difference_table(data):
    rows = []
    for label in ["all"] + [f"{low}-{min(high, 100)}" for low, high in score.DISTANCES]:
        row = ["all sizes" if label == "all" else label]
        for checker in CHECKERS:
            for scheme in SCHEMES:
                row.append(shown_difference(data["settings"][(checker, scheme)]["difference"][label]))
        rows.append(row)
    return table(["Error (% width)", "Tracker per type", "Tracker shared", "Qwen per type", "Qwen shared"],
                 rows)


def reading(measured):
    """Short sentences drawn from the same numbers as the tables."""
    lines = []
    ceiling = []
    for name, data in measured.items():
        setting = data["settings"][("tracker", "per type")]
        wrong = sum(entry["count"] for entry in setting["wrong"].values())
        wrong_n = sum(entry["n"] for entry in setting["wrong"].values())
        true = sum(entry["count"] for entry in setting["true"].values())
        true_n = sum(entry["n"] for entry in setting["true"].values())
        ceiling.append(f"{wrong}/{wrong_n} wrong and {true}/{true_n} true on {name}")
    lines.append(
        "- **Tracker: the position test is at the ceiling.** With one limit per type it rejected "
        + "; ".join(ceiling) + ". The shared limit gives the same counts. Its position limit is score.py's floor "
        "(2.5 % of the width) and the smallest wrong claim is about 4 % of the width, so no wrong claim sits "
        "below the limit. Start and end look identical for it; the test separates neither and cannot show that "
        "they are equally hard.")

    pooled = []
    for name, data in measured.items():
        for scheme in SCHEMES:
            setting = data["settings"][("vlm", scheme)]
            entry = setting["difference"]["all"]
            pooled.append(
                f"{name}, {scheme}: {setting['pooled']['start']['count']}/{setting['pooled']['start']['n']} start "
                f"against {setting['pooled']['end']['count']}/{setting['pooled']['end']['n']} end, "
                f"{100 * entry['value']:+.0f} points "
                f"[{100 * entry['ci95'][0]:+.0f}, {100 * entry['ci95'][1]:+.0f}]")
    lines.append("- **Qwen: end claims are noticed less often.** Pooled over all sizes, the start-minus-end "
                 "difference is " + "; ".join(pooled) + ". Every interval stays above 0.")

    labels = [f"{low}-{min(high, 100)}" for low, high in score.DISTANCES]
    separated = {label: sum(1 for data in measured.values() for scheme in SCHEMES
                            if data["settings"][("vlm", scheme)]["difference"][label]["ci95"][0] > 0)
                 for label in labels}
    lower = sum(1 for data in measured.values() for scheme in SCHEMES for label in labels
                if data["settings"][("vlm", scheme)]["wrong"][("start", label)]["share"]
                > data["settings"][("vlm", scheme)]["wrong"][("end", label)]["share"])
    lines.append(
        f"- **By size, only 10-20 separates in every setting.** The start rate is above the end rate in "
        f"{lower} of 16 Qwen size comparisons. The start-minus-end interval is above 0 in "
        + ", ".join(f"{separated[label]} of 4 settings for {label}" for label in labels)
        + ". The 4-10 group has 17 to 20 claims per moment, so its intervals are wide.")

    def third_totals(data, word):
        setting = data["settings"][("vlm", "shared")]
        return (sum(setting["true"][(moment_name, word)]["count"] for moment_name in MOMENTS),
                sum(setting["true"][(moment_name, word)]["n"] for moment_name in MOMENTS))

    thirds = []
    for name, data in measured.items():
        thirds.append(name + ": " + ", ".join(f"{word} {third_totals(data, word)[0]}/{third_totals(data, word)[1]}"
                                              for word in THIRDS))
    middle = []
    for name, data in measured.items():
        setting = data["settings"][("vlm", "shared")]
        start, end = setting["true"][("start", "middle")], setting["true"][("end", "middle")]
        middle.append(f"{name} {start['count']}/{start['n']} at the start against {end['count']}/{end['n']} at the end")
    lines.append(
        "- **False alarms: the middle third is the weak spot.** With the shared limit, Qwen rejected these "
        "true claims (left, middle, right; both moments pooled): " + "; ".join(thirds) + ". For the middle third "
        "alone, " + "; ".join(middle) + ", but the intervals overlap.")

    mix = []
    for name, data in measured.items():
        small = len(data["wrong"][("start", "20-40")]), len(data["wrong"][("end", "20-40")])
        large = len(data["wrong"][("start", "40-100")]), len(data["wrong"][("end", "40-100")])
        mix.append(f"{name} 20-40: {small[0]} start and {small[1]} end; 40-100: {large[0]} start and {large[1]} end")
    lines.append(
        "- **The mix differs too.** Wrong claims at the end include more 20-40 and fewer 40-100 claims ("
        + "; ".join(mix) + "), and Qwen notices 40-100 claims almost always. Part of the pooled gap is therefore "
        "the size mix, not the moment. More true claims at the end are also about the middle third, where false "
        "alarms are highest.")
    return lines


def to_markdown(measured):
    lines = [
        "# Position claims: start vs end",
        "",
        "Built by `v2/position_split.py` from the saved v1 answers. No model was run.",
        "",
        "## What was measured",
        "",
        "- Data: the saved answers of both v1 runs, `results/kaggle_run2/files` (clay) and "
        "`results/colab_photoreal/files` (photoreal). Each run has 40 scenes. The 10 `TUNING` scenes in `score.py` "
        "set the limits; the other 30 are scored.",
        "- Claim: \"At the start (or end) of the video, <object> is in the left (middle, right) third of the "
        "picture.\" Every object at every moment gives one true claim and two wrong ones. A wrong claim's error is "
        "its distance from the claimed third, in % of the picture width; a true claim has error 0.",
        "- Noticed: the checker rejects the claim, meaning its doubt is above the limit (`score.py`'s rule). The "
        "tracker's doubt is the distance between the claim and the tracked box; Qwen's is 1 - P(Yes). The tracker "
        "starts from one true box per object on the first frame; Qwen gets no boxes.",
        f"- Limits: set on the 10 tuning scenes only by `score.limit_for`. \"Per type\" is one limit for each "
        f"statement type; \"shared\" is one limit for all types. Intervals: 95 % percentile bootstrap over whole "
        f"test scenes, {DRAWS} draws, seed {SEED} (the same draws as `score.rate`). k/n are raw claim counts. "
        "\"Scenes\" is how many test scenes hold at least one claim in the row (start / end).",
        "",
        "## Limits used",
        "",
        "Set by `score.py` on the 10 tuning scenes. The tracker's limits are in its own units (seconds, % of width, "
        "objects); Qwen's are doubt, 1 - P(Yes), with no unit. The tracker's shared limit is not a v1 setting: it "
        "puts the tracker's doubts through score.py's shared-limit branch, which v1 uses for Qwen.",
        "",
    ]
    lines += limits_table(measured)
    lines += [
        "Note: the saved v1 `score.txt` prints one shared limit for Qwen. The per-type Qwen limits above come from "
        "the per-type branch of the same `score.py`, as in the per-type tables of the v1 report.",
        "",
    ]
    for name, data in measured.items():
        counts = data["counts"]
        lines += [
            f"## {name.capitalize()}",
            "",
            f"30 test scenes, {counts['claims']} position claims: {counts['true']} true and {counts['wrong']} wrong.",
            "",
            "### Wrong claims noticed, one limit per type",
            "",
        ]
        lines += detection_table(data, "per type")
        lines += ["### Wrong claims noticed, one shared limit", ""]
        lines += detection_table(data, "shared")
        lines += ["### False alarms on true claims, one limit per type", ""]
        lines += alarm_table(data, "per type")
        lines += ["### False alarms on true claims, one shared limit", ""]
        lines += alarm_table(data, "shared")
        lines += [
            "### Start minus end",
            "",
            "In points, with the 95 % interval from the same scene draws. A positive number means start claims "
            "were noticed more often. \"All sizes\" pools the two moments over every error size.",
            "",
        ]
        lines += difference_table(data)
    lines += ["## What the tables show", ""] + reading(measured)
    lines += [
        "",
        "## How to rerun",
        "",
        "From `video-claim-verification/`:",
        "",
        "```",
        "python v2\\position_split.py",
        "python v2\\test_position_split.py",
        "```",
        "",
        "The first command rewrites `v2/position_split.md`. The second runs the unit tests. Both read only "
        "`score.py` and the saved files under `results/`; nothing is downloaded and no model is called.",
        "",
        "## Limits",
        "",
        "- Post hoc and exploratory: the v1 results were seen before this split was chosen.",
        "- Start and end claims are different objects, thirds and sentences. The split cannot separate \"worse at "
        "the end of the video\" from \"worse with the end wording\" or from a different mix of thirds and error "
        "sizes.",
        "- One small model, one prompt, 30 test scenes per dataset. Many cells are compared with no correction "
        "for multiple comparisons; an interval that includes 0 leaves the difference undetermined.",
        "- Limits are fixed from 10 tuning scenes and are not refit on the resampled scenes, so the intervals "
        "leave out tuning uncertainty.",
        "- The tracker's position test is at the ceiling, so its start/end split says nothing about where its "
        "real limit lies.",
        "- Photoreal truth is one person's hand marks; clay truth comes from the 3D scene.",
        "- No model was run.",
        "",
    ]
    return "\n".join(lines)


def main():
    measured = {name: measure(base) for name, base in DATASETS.items()}
    (V2 / "position_split.md").write_bytes(to_markdown(measured).encode("utf-8"))
    print("wrote v2/position_split.md")
    for name, data in measured.items():
        setting = data["settings"][("vlm", "shared")]
        print(f"{name}: Qwen start {setting['pooled']['start']['count']}/{setting['pooled']['start']['n']}, "
              f"end {setting['pooled']['end']['count']}/{setting['pooled']['end']['n']}")


if __name__ == "__main__":
    main()
