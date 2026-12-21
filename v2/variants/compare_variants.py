"""Compare the five real Colab variant runs of the v2 timing question (c0 baseline, c1 to c4).

The per-scene same-sentence difference is computed by v2/fresh_eval.py itself (event mean, then
scene mean, test scenes only), imported as a module. Each variant is then paired with c0 scene by
scene, and the paired mean gets a scene-resampled bootstrap interval.

From video-claim-verification/:
    python v2\\variants\\compare_variants.py
Writes v2/variants/results.md. The five result files are read from v2/variants/runs/ and are
not changed. `--downloads` points at another folder.

Tests: python v2\\variants\\test_compare_variants.py
"""
import argparse
import math
import random
import statistics
import sys
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]
if str(V2) not in sys.path:
    sys.path.insert(0, str(V2))
import fresh_eval as fe  # noqa: E402  (needs v2 on sys.path)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.md"
DOWNLOADS = HERE / "runs"
BASE = "c0"
LEVEL95 = 0.95
# 99.375 % is Bonferroni for the four overall contrasts: 0.625 % outside each (0.3125 % per tail),
# 2.5 % in total, which is conservative against the usual 5 %. Percentile bootstrap, so nominal.
LEVEL_BONFERRONI = 0.99375

# (run id, the one change against c0, result file, condition passed to fresh_eval)
RUNS = (
    ("c0", "none (baseline)", "variants_c0_82a5a18a3636.json", "fps4"),
    ("c1", "8 fps instead of 4 (32 frames instead of 16)", "variants_c1_33ce5faea721.json", "fps8"),
    ("c2", "the frame time burned into each frame's corner", "variants_c2_7c4624e49148.json", "fps4"),
    ("c3", "a more precise question about the claimed moment", "variants_c3_7941dfcfc66c.json", "fps4"),
    ("c4", "four worked examples as text", "variants_c4_a7f07bda4155.json", "fps4"),
)
SHORT = {"c0": "baseline", "c1": "8 fps", "c2": "time burned in", "c3": "precise wording", "c4": "few-shot"}

GROUPS = (
    ("gap 0.5 s", lambda pair: pair["gap_seconds"] == 0.5),
    ("gap 1 s", lambda pair: pair["gap_seconds"] == 1.0),
    ("starts", lambda pair: pair["action"] == "starts"),
    ("stops", lambda pair: pair["action"] == "stops"),
)
GROUPS_WITH_ALL = (("all", None),) + GROUPS
GROUP_NAMES = tuple(name for name, _ in GROUPS)


# ---------------------------------------------------------------- data

def load_runs(manifest, downloads=DOWNLOADS, runs=RUNS):
    """Read and check the five result files. {run id: {scores, identity, run_id}}."""
    loaded = {}
    for run_id, _, filename, condition in runs:
        data = fe.read_json(Path(downloads) / filename)
        scores, identity, file_run_id = fe.import_model_results(manifest, data, condition)
        loaded[run_id] = {"scores": scores, "identity": identity, "run_id": file_run_id}
    return loaded


def motion_win_rate(motion_path=fe.MOTION):
    """Overall win rate of the pixel motion rule from v2/motion.json."""
    overall = fe.read_json(motion_path)["results"]["test"]["overall"]
    return {"wins": overall["wins"], "ties": overall["ties"], "losses": overall["losses"],
            "pairs": overall["pairs"], "win_rate": overall["win_rate_ties_half"]}


# ---------------------------------------------------------------- per-run and paired measures

def scene_differences(manifest, scores, keep=None):
    """{scene: mean over its events of the mean same-sentence difference}, test scenes only.

    Uses fresh_eval.make_pairs and fresh_eval.scene_means, so events are averaged first and scenes
    second, exactly as in the fresh_eval reports. keep optionally selects pairs (gap, action).
    """
    pairs = [pair for pair in fe.make_pairs(manifest, scores) if pair["split"] == "test"]
    if keep is not None:
        pairs = [pair for pair in pairs if keep(pair)]
    return fe.scene_means(pairs, lambda pair: pair["true_score"] - pair["false_score"])


def percentile_interval(values, level=LEVEL95, draws=fe.BOOTSTRAP_DRAWS, seed=fe.BOOTSTRAP_SEED):
    """Percentile bootstrap interval over whole scenes, resampling values with replacement.

    Same algorithm, seed and draw count as fresh_eval.interval; at level 0.95 the two agree exactly.
    """
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(draws))
    tail = (1.0 - level) / 2.0
    return [means[int(tail * (draws - 1))], means[math.ceil((1.0 - tail) * (draws - 1))]]


def paired_differences(variant, base):
    """[(scene, variant mean minus base mean)] over the scenes present in both, sorted by scene."""
    return [(scene, variant[scene] - base[scene]) for scene in sorted(set(variant) & set(base))]


def paired_summary(variant, base):
    differences = [value for _, value in paired_differences(variant, base)]
    return {
        "scenes": len(differences),
        "mean": statistics.fmean(differences) if differences else None,
        "interval95": percentile_interval(differences, LEVEL95),
        "interval_bonferroni": percentile_interval(differences, LEVEL_BONFERRONI),
        "higher": sum(value > 0 for value in differences),
        "lower": sum(value < 0 for value in differences),
        "equal": sum(value == 0 for value in differences),
    }


def compare(manifest, runs, motion, base=BASE):
    """Everything the report needs: per-run rows, paired rows and the motion reference."""
    summaries = {run_id: fe.score(manifest, entry["scores"]) for run_id, entry in runs.items()}
    base_scenes = {name: scene_differences(manifest, runs[base]["scores"], keep)
                   for name, keep in GROUPS_WITH_ALL}

    rows = []
    for run_id, change, filename, condition in RUNS:
        summary = summaries[run_id]
        test = summary["test"]
        rows.append({
            "run": run_id, "change": change, "file": filename, "condition": condition,
            "run_id": runs[run_id]["run_id"],
            "wins": test["wins"], "ties": test["ties"], "losses": test["losses"],
            "win_share": test["win_share"], "tie_share": test["tie_share"],
            "win_rate": test["win_share"] + test["tie_share"] / 2,
            "both_correct": test["both_correct_share"], "cutoff": summary["tuning"]["threshold"],
            "difference": test["difference"], "interval95": test["interval95"],
        })

    comparisons = []
    for run_id, change, _, _ in RUNS:
        if run_id == base:
            continue
        for group, keep in GROUPS_WITH_ALL:
            variant_scenes = scene_differences(manifest, runs[run_id]["scores"], keep)
            comparisons.append({"run": run_id, "change": change, "group": group,
                                **paired_summary(variant_scenes, base_scenes[group])})
    return {"base": base, "runs": rows, "comparisons": comparisons, "motion": motion}


# ---------------------------------------------------------------- report

def _signed(value, digits=4):
    return "n/a" if value is None else f"{value:+.{digits}f}"


def _span(interval, digits=4):
    if interval is None:
        return "n/a"
    return f"{interval[0]:+.{digits}f} to {interval[1]:+.{digits}f}"


def _rate(value):
    return "n/a" if value is None else f"{value:.3f}"


def _verdict(interval):
    if interval is None:
        return "undetermined"
    if interval[0] > 0:
        return "above 0"
    if interval[1] < 0:
        return "below 0"
    return "includes 0"


def _verdict_sentence(interval):
    return {"above 0": "is above 0", "below 0": "is below 0",
            "includes 0": "includes 0, so nothing is established"}[_verdict(interval)]


def _groups_by_verdict(comparisons, level):
    found = {}
    for row in comparisons:
        if row["group"] == "all":
            continue
        key = _verdict(row[level])
        found.setdefault(key, []).append(row["group"])
    return found


def render(comparison):
    """Markdown report of one compare() result."""
    motion = comparison["motion"]
    lines = [
        "# Variant comparison: five runs of the timing question",
        "",
        "Generated by `v2/variants/compare_variants.py` from the five Colab result files. No model was run here.",
        "",
        "## What was measured",
        "",
        "The v2 fresh questions (296 test, 80 tuning) were asked five times, once per condition, in Colab on a "
        "T4 with Qwen3-VL-4B-Instruct. Only one thing changes against c0 in each variant:",
        "",
        "| run | the one change against c0 |",
        "|---|---|",
    ]
    lines += [f"| {row['run']} | {row['change']} |" for row in comparison["runs"]]
    lines += [
        "",
        "All five runs use the same model revision, transformers 4.57.1, torch 2.14.1+cu130, float16 and seed 0. "
        "c1 samples 8 fps (32 frames per clip); the other runs sample 4 fps (16 frames).",
        "",
        "Each run is scored with `v2/fresh_eval.py`. The main number is the same-sentence difference: the Yes "
        "score of a sentence on the window where it is true minus its score on the other window, averaged per "
        "event, then per scene, then over the 25 test scenes. Intervals resample whole scenes (10000 draws, "
        f"seed {fe.BOOTSTRAP_SEED}).",
        "",
        "## The five runs",
        "",
        "| run | change | file run id | wins / ties / losses | win rate (ties half) | both correct at cutoff "
        "| cutoff | mean difference (95 % interval) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in comparison["runs"]:
        lines.append(f"| {row['run']} | {SHORT[row['run']]} | `{row['run_id']}` "
                     f"| {row['wins']} / {row['ties']} / {row['losses']} | {_rate(row['win_rate'])} "
                     f"| {100 * row['both_correct']:.1f} % | {row['cutoff']:.4f} "
                     f"| {_signed(row['difference'])} ({_span(row['interval95'])}) |")
    lines += [
        "",
        "The win rate counts a tie as half a win, to match the motion rule below. Both-correct and the cutoff "
        "come from each run's own tuning scenes, so the cutoff is not comparable across runs.",
        "",
        "## Paired comparison with c0",
        "",
        "For each variant, the same-sentence difference is computed scene by scene as above, then the variant's "
        "value minus c0's is taken in each test scene and averaged with equal weight per scene. The interval "
        "resamples scenes. Scenes higher counts the scenes where the variant is above c0.",
        "",
        "| variant | group | scenes | mean (variant − c0) | 95 % interval | 99.375 % interval "
        "| scenes higher / lower |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in comparison["comparisons"]:
        lines.append(f"| {row['run']} | {row['group']} | {row['scenes']} | {_signed(row['mean'])} "
                     f"| {_span(row['interval95'])} | {_span(row['interval_bonferroni'])} "
                     f"| {row['higher']} / {row['lower']} |")
    lines += [
        "",
        "The 95 % column makes four comparisons (c1 to c4 against c0) without correction. The 99.375 % "
        "column is Bonferroni-adjusted for those four overall comparisons only: each has a nominal 0.625 % "
        "two-sided error (0.3125 % in each tail), so the four together allow 2.5 %, which is conservative "
        "against the usual 5 % (a 5 % family-wise level would allow 98.75 % per comparison). Both columns "
        "are percentile bootstrap intervals, so these levels are nominal (approximate coverage), not "
        "exact. The gap and action rows are exploratory subgroups: they are not multiplicity-corrected, "
        "and the 99.375 % column is not a correction for them.",
        "",
        "## Win rate against the pixel motion rule",
        "",
        "The motion rule of `v2/motion.md` uses no model and scores in percentage points of changed pixels, so "
        "only the win rate can be compared. Both rates are scene-weighted, with ties counted half.",
        "",
        "| method | wins / ties / losses | win rate (ties half) |",
        "|---|---|---|",
        f"| pixel motion rule | {motion['wins']} / {motion['ties']} / {motion['losses']} of {motion['pairs']} "
        f"| {_rate(motion['win_rate'])} |",
    ]
    for row in comparison["runs"]:
        lines.append(f"| {row['run']} {SHORT[row['run']]} | {row['wins']} / {row['ties']} / {row['losses']} "
                     f"of 148 | {_rate(row['win_rate'])} |")
    lines += [
        "",
        "## What it says",
        "",
    ]
    for row in comparison["runs"]:
        if row["run"] == comparison["base"]:
            continue
        rows = [c for c in comparison["comparisons"] if c["run"] == row["run"]]
        overall = next(c for c in rows if c["group"] == "all")
        by95 = _groups_by_verdict(rows, "interval95")
        by_bonf = _groups_by_verdict(rows, "interval_bonferroni")
        better = ", ".join(by95.get("above 0", [])) or "none"
        worse = ", ".join(by95.get("below 0", [])) or "none"
        open_ = ", ".join(by95.get("includes 0", [])) or "none"
        second = {"above 0": "is still above 0", "below 0": "is still below 0",
                  "includes 0": "still includes 0"}[_verdict(overall["interval_bonferroni"])]
        lines.append(
            f"- **{row['run']} ({SHORT[row['run']]})**: overall paired mean {_signed(overall['mean'])}, "
            f"95 % interval {_span(overall['interval95'])}, {overall['higher']} of {overall['scenes']} scenes "
            f"higher. The overall 95 % interval {_verdict_sentence(overall['interval95'])}. The 99.375 % "
            f"Bonferroni interval for the four overall comparisons {second} (nominal bootstrap level). "
            f"By group (95 %): better {better}; worse {worse}; undetermined {open_}. The group rows are "
            "exploratory and not multiplicity-corrected.")
    best = max(comparison["runs"], key=lambda row: row["win_rate"])
    surviving = [f"{row['run']} all ({_verdict(row['interval_bonferroni'])})"
                 for row in comparison["comparisons"]
                 if row["group"] == "all" and _verdict(row["interval_bonferroni"]) != "includes 0"]
    lines += [
        f"- **All five runs rank pairs less often correctly than the pixel motion rule**: the best is "
        f"{best['run']} at {_rate(best['win_rate'])} against {_rate(motion['win_rate'])} "
        f"({motion['wins']} of {motion['pairs']} wins for the rule). The score units differ, so only the "
        "rates are compared.",
        "- **How sure**: each condition is one run, and the intervals only reflect variation between the 25 "
        "scenes. A change whose interval includes 0 is undetermined, not proven absent. The 99.375 % column "
        "is a nominal bootstrap Bonferroni interval for the four overall comparisons only; among those, "
        f"only these stay away from 0: {'; '.join(surviving) if surviving else 'none'}. The gap and action "
        "rows are exploratory and not multiplicity-corrected, so the 99.375 % column is not a correction "
        "for them. Each is still a single run.",
        "",
        "## Limits",
        "",
        "- One run per condition. Run-to-run sampling noise is not measured, so the intervals are narrower "
        "than the real uncertainty.",
        "- One model (Qwen3-VL-4B-Instruct), one prompt family, one GPU type, one seed.",
        "- The truth is one person's hand marks, made once. A mark wrong by more than 0.2 s makes a label wrong.",
        "- Events from one scene are related, and the two windows of a pair overlap by 75 % or more.",
        "- The two windows start with objects in different places, so a positive difference does not prove "
        "that the method timed the event itself.",
        "- The 95 % column makes four comparisons without correction. The gap and action rows are "
        "exploratory and not multiplicity-corrected, and the 99.375 % Bonferroni column covers only the "
        "four overall ones. Both columns are bootstrap intervals, so their levels are nominal.",
        "- c2 is not a strict one-variable change: the time-stamped clips were decoded and re-encoded "
        "(x264, crf 18), and the corner clock can differ from the template's own time tokens by up to 0.25 s.",
        "- c4 used an in-session patch that sent the system text as one text part (see "
        "`v2/variants/run_variants.md`), and it shows several sentences per call, unlike the one-sentence "
        "reading of the scoring rule.",
        "- c1 doubles the vision tokens and its tuned cutoff is much lower, so its both-correct share is not "
        "comparable with the other runs.",
        "- The motion rule reads pixels while the runs read Yes scores. The win rate is the only shared unit.",
        "",
        "## Rerun",
        "",
        "```",
        "python v2\\variants\\test_compare_variants.py",
        "python v2\\variants\\compare_variants.py",
        "```",
        "",
        "The five result files are read from `v2/variants/runs/` and are not changed. "
        "`--downloads DIR` points at another folder; `--motion` and `--output` change the other inputs.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--downloads", type=Path, default=DOWNLOADS, help="folder with the five result files")
    parser.add_argument("--motion", type=Path, default=fe.MOTION, help="v2/motion.json")
    parser.add_argument("--output", type=Path, default=RESULTS, help="report to write")
    args = parser.parse_args(argv)

    manifest = fe.load_manifest()
    runs = load_runs(manifest, args.downloads)
    comparison = compare(manifest, runs, motion_win_rate(args.motion))
    text = render(comparison)
    args.output.write_text(text, encoding="utf-8", newline="\n")

    print("Variant comparison (same-sentence difference; paired means are variant minus c0)")
    for row in comparison["runs"]:
        print(f"  {row['run']} {SHORT[row['run']]:14s} {row['wins']:3d}/{row['ties']}/{row['losses']:3d} "
              f"win rate {row['win_rate']:.3f}  both correct {100 * row['both_correct']:5.1f} %  "
              f"difference {row['difference']:+.4f} [{_span(row['interval95'])}]")
    for row in comparison["comparisons"]:
        print(f"  {row['run']} vs c0 {row['group']:10s} n={row['scenes']:2d} mean {row['mean']:+.4f} "
              f"95 % [{_span(row['interval95'])}] Bonferroni [{_span(row['interval_bonferroni'])}] "
              f"higher {row['higher']}")
    motion = comparison["motion"]
    print(f"  motion rule: win rate {motion['win_rate']:.3f} ({motion['wins']} of {motion['pairs']})")
    print(f"Written: {args.output}")


if __name__ == "__main__":
    main()
