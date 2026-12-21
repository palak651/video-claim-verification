"""Scoring for the fresh experiment (does the video change the answer?). Standard library only, no model is run.

As a library:
    manifest = load_manifest()                     # v2/fresh/manifest.json
    result = score(manifest, {query_id: float})    # one finite number for EVERY query, higher means "more Yes"
    text = render(result, "my method")             # markdown report

From video-claim-verification/:
    python v2/fresh_eval.py model PATH/timing_....json [--condition fps4]   # results downloaded from the notebook
    python v2/fresh_eval.py scores PATH/scores.json --name pixel-baseline   # any other method: {query_id: number}
    python v2/fresh_eval.py verify-motion    # re-check the aggregates in v2/motion.json; writes nothing
Reports go to v2/outputs/ (ignored by git). See v2/run_fresh.md.
"""
import argparse
import hashlib
import json
import math
import random
import re
import statistics
from pathlib import Path

V2 = Path(__file__).resolve().parent
MANIFEST = V2 / "fresh" / "manifest.json"
OUTPUTS = V2 / "outputs"

MANIFEST_SCHEMA = "fresh-windows-1"
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261220
MOTION = V2 / "motion.json"
TOLERANCE = 1e-9

INDEPENDENCE_RULE = (
    "Scoring rule: each query must be scored on its own, from one clip and one claim, with no sibling window and no "
    "other candidate time. Comparing windows jointly could expose their offset through the overlap. The paired "
    "difference is computed only afterwards. File names, metadata and source IDs must never be inputs to a "
    "prediction.")
IMPORT_LIMIT = (
    "This tool sees only the numbers it is given. It cannot verify that imported scores, third-party ones "
    "included, were produced under the scoring rule.")


class ScoringError(ValueError):
    """Input that must not be scored."""


def need(condition, message):
    if not condition:
        raise ScoringError(message)


# ---------------------------------------------------------------- reading

def read_json(path):
    """JSON without repeated keys and without NaN or Infinity."""
    def unique(pairs):
        keys = [key for key, _ in pairs]
        need(len(keys) == len(set(keys)), "repeated key in JSON (duplicate entry)")
        return dict(pairs)

    def constant(name):
        raise ScoringError(f"non-finite number in JSON: {name}")

    path = Path(path)
    need(path.is_file(), f"file not found: {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique, parse_constant=constant)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ScoringError(f"{path.name} is not valid JSON: {error}") from None


def fingerprint(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_manifest(manifest):
    """The pairing that the scores rely on. Raises ScoringError."""
    need(manifest.get("schema") == MANIFEST_SCHEMA, "unknown manifest schema")
    queries = manifest.get("queries")
    need(queries, "manifest has no queries")
    ids = [q["query_id"] for q in queries]
    need(len(ids) == len(set(ids)), "manifest repeats a query_id")
    claims, cells, splits = {}, {}, {}
    for query in queries:
        need(type(query["label"]) is bool, "a label is not true/false")
        need(query["split"] in ("tuning", "test"), "unknown split")
        need(splits.setdefault(query["scene"], query["split"]) == query["split"], "a scene is in both splits")
        claims.setdefault(query["claim_id"], []).append(query)
        cells.setdefault((query["quartet_id"], query["video_id"]), []).append(query["label"])
    for claim_id, pair in claims.items():
        need(len(pair) == 2 and sorted(q["label"] for q in pair) == [False, True], f"{claim_id}: not a true/false pair")
        need(pair[0]["video_id"] != pair[1]["video_id"], f"{claim_id}: same video twice")
        for field in ("claim", "scene", "event_id", "quartet_id", "action", "gap_seconds"):
            need(pair[0][field] == pair[1][field], f"{claim_id}: the pair differs in {field}")
    for labels in cells.values():
        need(sorted(labels) == [False, True], "a video does not have one true and one false sentence")


def load_manifest(path=MANIFEST):
    need(Path(path).is_file(), "v2/fresh/manifest.json not found: run python v2/make_controls.py first")
    manifest = read_json(path)
    check_manifest(manifest)
    return manifest


def check_scores(manifest, scores):
    """scores must be {query_id: finite number} with exactly the manifest's queries. Returns floats."""
    need(isinstance(scores, dict), "scores must be an object {query_id: number}")
    expected = {q["query_id"] for q in manifest["queries"]}
    missing, extra = expected - set(scores), set(scores) - expected
    need(not missing, f"{len(missing)} queries have no score, for example {sorted(missing)[:2]}")
    need(not extra, f"{len(extra)} scores are for unknown queries, for example {sorted(map(str, extra))[:2]}")
    for key, value in scores.items():
        need(type(value) in (int, float) and math.isfinite(value), f"{key}: score is not a finite number")
    return {key: float(value) for key, value in scores.items()}


# ---------------------------------------------------------------- scoring

def make_pairs(manifest, scores):
    """One record per sentence: its score on the video where it is true and on the video where it is false."""
    claims = {}
    for query in manifest["queries"]:
        claims.setdefault(query["claim_id"], {})[query["label"]] = query
    return [{**{k: both[True][k] for k in ("claim_id", "scene", "split", "event_id", "action", "gap_seconds")},
             "true_score": scores[both[True]["query_id"]], "false_score": scores[both[False]["query_id"]]}
            for _, both in sorted(claims.items())]


def scene_means(pairs, value):
    """{scene: mean over its events of the mean over each event's pairs}."""
    events = {}
    for pair in pairs:
        events.setdefault((pair["scene"], pair["event_id"]), []).append(value(pair))
    scenes = {}
    for (scene, _), values in sorted(events.items()):
        scenes.setdefault(scene, []).append(statistics.fmean(values))
    return {scene: statistics.fmean(values) for scene, values in scenes.items()}


def interval(values):
    """95 % percentile interval from resampling whole scenes. None with fewer than two scenes."""
    if len(values) < 2:
        return None
    rng = random.Random(BOOTSTRAP_SEED)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP_DRAWS))
    return [means[int(0.025 * (BOOTSTRAP_DRAWS - 1))], means[math.ceil(0.975 * (BOOTSTRAP_DRAWS - 1))]]


def tune_threshold(pairs):
    """Cutoff with the best accuracy on the given (tuning) pairs, scenes weighted equally. None without pairs."""
    if not pairs:
        return None
    values = sorted({p[k] for p in pairs for k in ("true_score", "false_score")})
    cuts = [values[0] - 1.0] + [(a + b) / 2 for a, b in zip(values, values[1:])] + [values[-1] + 1.0]

    def accuracy(cut):
        return statistics.fmean(scene_means(
            pairs, lambda p: ((p["true_score"] >= cut) + (p["false_score"] < cut)) / 2).values())

    results = [(accuracy(cut), cut) for cut in cuts]
    best = max(a for a, _ in results)
    tied = [cut for a, cut in results if a >= best - 1e-12]
    return tied[len(tied) // 2]


def summarise(pairs, threshold):
    """All measures for one set of test pairs."""
    def weighted(value):
        return statistics.fmean(scene_means(pairs, value).values()) if pairs else None

    def difference(pair):
        return pair["true_score"] - pair["false_score"]

    def both_correct(pair):
        return pair["true_score"] >= threshold and pair["false_score"] < threshold

    per_scene = scene_means(pairs, difference)
    return {
        "scenes": len(per_scene),
        "events": len({p["event_id"] for p in pairs}),
        "pairs": len(pairs),
        "queries": 2 * len(pairs),
        "difference": weighted(difference),
        "interval95": interval([per_scene[s] for s in sorted(per_scene)]),
        "wins": sum(difference(p) > 0 for p in pairs),
        "ties": sum(difference(p) == 0 for p in pairs),
        "losses": sum(difference(p) < 0 for p in pairs),
        "win_share": weighted(lambda p: float(difference(p) > 0)),
        "tie_share": weighted(lambda p: float(difference(p) == 0)),
        "both_correct_share": None if threshold is None else weighted(lambda p: float(both_correct(p))),
    }


def score(manifest, scores):
    """Pure function: manifest and {query_id: number} in, result dictionary out. Test scenes only are reported;
    tuning scenes are used for the optional cutoff only."""
    check_manifest(manifest)
    pairs = make_pairs(manifest, check_scores(manifest, scores))
    tuning = [p for p in pairs if p["split"] == "tuning"]
    test = [p for p in pairs if p["split"] == "test"]
    need(test, "manifest has no test pairs")
    threshold = tune_threshold(tuning)

    def groups(field):
        return {str(v): summarise([p for p in test if p[field] == v], threshold)
                for v in sorted({p[field] for p in test})}

    return {
        "label": "fresh experiment",
        "manifest_fingerprint": fingerprint(manifest),
        "tuning": {"scenes": len({p["scene"] for p in tuning}), "events": len({p["event_id"] for p in tuning}),
                   "pairs": len(tuning), "queries": 2 * len(tuning), "threshold": threshold},
        "test": summarise(test, threshold),
        "test_by_gap_seconds": groups("gap_seconds"),
        "test_by_action": groups("action"),
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "unit": "scene"},
    }


def render(result, name, notes=()):
    """Markdown report of one score() result."""
    def number(value):
        return "n/a" if value is None else f"{value:+.4f}"

    def percent(value):
        return "n/a" if value is None else f"{100 * value:.1f} %"

    def span(value):
        return "n/a (fewer than 2 scenes)" if value is None else f"{number(value[0])} to {number(value[1])}"

    lines = [f"# Fresh experiment: {name}", "", INDEPENDENCE_RULE, "", IMPORT_LIMIT, ""]
    lines += [f"- {note}" for note in notes]
    lines += [f"- Manifest fingerprint: `{result['manifest_fingerprint'][:16]}`",
              f"- Tuning: {result['tuning']['scenes']} scenes, {result['tuning']['events']} events, "
              f"{result['tuning']['queries']} questions; cutoff {result['tuning']['threshold']}",
              "",
              "Difference: score of a sentence on the video where it is true minus its score on the video where it "
              "is false. Averaged per event, then per scene, then over test scenes. 0 means the video made no "
              "difference. Wins, ties and losses count sentences; the shares give scenes equal weight.",
              "",
              "| test set | scenes | events | pairs | difference | 95 % interval (scenes resampled) "
              "| wins / ties / losses | win share | tie share | both correct at cutoff |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    rows = [("all", result["test"])]
    rows += [(f"gap {float(k):g} s", v) for k, v in result["test_by_gap_seconds"].items()]
    rows += [(k, v) for k, v in result["test_by_action"].items()]
    for label, row in rows:
        lines.append(f"| {label} | {row['scenes']} | {row['events']} | {row['pairs']} | {number(row['difference'])} "
                     f"| {span(row['interval95'])} | {row['wins']} / {row['ties']} / {row['losses']} "
                     f"| {percent(row['win_share'])} | {percent(row['tie_share'])} "
                     f"| {percent(row['both_correct_share'])} |")
    lines += ["", "## Limits", "",
              "- The truth is one person's marks, made once. A mark wrong by more than 0.2 s makes a label wrong.",
              "- Events from one scene are not independent, and the two windows of a pair overlap by 75 % or more.",
              "- The two windows start with objects in different places, so a positive difference does not prove "
              "that the method timed the event itself.",
              "- Early starts and late stops are not covered. The clips were re-encoded once more than in v1.",
              "- The interval reflects the choice of scenes only. The group rows are small and were not corrected "
              "for multiple comparisons.",
              "- The cutoff comes from the tuning scenes only; the primary difference does not use it.", ""]
    return "\n".join(lines)


def write_report(result, stem, name, notes=(), folder=OUTPUTS):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    text = render(result, name, notes)
    (folder / f"{stem}.json").write_text(json.dumps({"name": name, "notes": list(notes), **result}, indent=1) + "\n",
                                         encoding="utf-8", newline="\n")
    (folder / f"{stem}.md").write_text(text, encoding="utf-8", newline="\n")
    return text


# ---------------------------------------------------------------- model results from the notebook

def import_model_results(manifest, data, condition):
    """Check a downloaded results file against the current manifest. Returns ({query_id: score}, identity, run_id)."""
    import pack_fresh as pack

    inputs, mapping = pack.blind_spec(manifest)
    need(isinstance(data, dict) and data.get("schema") == pack.RESULTS_SCHEMA, "not a results file of this study")
    identity, records = data.get("identity"), data.get("records")
    need(isinstance(identity, dict) and isinstance(records, list), "results file lacks identity or records")
    need(identity.get("pack_id") == inputs["pack_id"],
         "results were made from another pack or another manifest (stale upload)")
    need(condition in pack.CONDITIONS, "unknown condition")
    sample_fps = pack.CONDITIONS[condition]
    need(identity.get("condition") == condition and identity.get("sample_fps") == sample_fps,
         f"results are not from condition {condition}")
    need(identity.get("model") == pack.MODEL, "wrong model")
    need(identity.get("prompt") == pack.PROMPT, "wrong prompt")
    need(identity.get("transformers") == pack.TRANSFORMERS, "wrong transformers version")
    need(re.fullmatch(r"[0-9a-f]{40}", str(identity.get("revision", ""))), "model revision is not recorded")
    need(identity.get("dtype") in ("float16", "bfloat16") and type(identity.get("seed")) is int,
         "dtype or seed is not recorded")
    yes, no = identity.get("yes_ids"), identity.get("no_ids")
    need(isinstance(yes, list) and isinstance(no, list) and yes and no and not set(yes) & set(no),
         "Yes/No token ids are missing or overlap")
    run_id = data.get("run_id")
    need(re.fullmatch(r"[0-9a-f]{12}", str(run_id)), "run_id is missing")

    videos = {v["id"]: v for v in inputs["videos"]}
    blind_queries = {q["query_id"]: q for q in inputs["queries"]}
    scores = {}
    for record in records:
        key = record.get("query_id")
        need(key in blind_queries, "results contain an unknown query (extra entry)")
        query_id = mapping[key]
        need(query_id not in scores, "results contain a query twice (duplicate)")
        video = videos[blind_queries[key]["video_id"]]
        need(record.get("video_id") == video["id"] and record.get("video_sha256") == video["sha256"],
             "a record belongs to another video (stale or mixed upload)")
        need(record.get("frames") == pack.expected_frames(sample_fps), "a record used the wrong number of frames")
        value = record.get("yes_score")
        need(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1, "a score is not in 0 to 1")
        scores[query_id] = float(value)
    need(len(scores) == len(mapping), f"incomplete run: {len(scores)} of {len(mapping)} questions. Resume it first.")
    need(data.get("complete") is True, "the run is not marked complete")
    return scores, identity, run_id


# ---------------------------------------------------------------- cross-check of the recorded motion results

def verify_motion(manifest_path=MANIFEST, motion_path=MOTION):
    """Recompute the test aggregates of the motion baseline from its recorded per-query scores with score().
    Reads only. Returns (result of score(), list of discrepancies); raises ScoringError on unusable input."""
    manifest = load_manifest(manifest_path)
    motion = read_json(motion_path)
    need(isinstance(motion, dict) and motion.get("schema") == "motion-results-1", "not a motion results file")
    try:
        recorded_hash = motion["fingerprints"]["manifest"]["sha256"]
        rows = motion["queries"]
        ids = [row["query_id"] for row in rows]
        values = [row["score"] for row in rows]
        recorded = motion["results"]["test"]
        groups = {"overall": {"all": recorded["overall"]}, "by_gap_seconds": recorded["by_gap_seconds"],
                  "by_action": recorded["by_action"]}
    except (KeyError, TypeError):
        raise ScoringError("motion results lack the manifest hash, query scores or test aggregates") from None
    need(recorded_hash == hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
         "motion results were made from another manifest (hash differs)")
    need(all(isinstance(key, str) for key in ids) and len(ids) == len(set(ids)),
         "motion results repeat a query_id or hold one that is not text")
    result = score(manifest, dict(zip(ids, values)))

    problems = []
    queries = {q["query_id"]: q for q in manifest["queries"]}
    differing = sum(any(row.get(k) != queries[row["query_id"]][k] for k in ("claim", "label", "video_id"))
                    for row in rows)
    if differing:
        problems.append(f"{differing} recorded queries differ from the manifest in claim, label or video")

    computed = {"overall": {"all": result["test"]}, "by_gap_seconds": result["test_by_gap_seconds"],
                "by_action": result["test_by_action"]}
    for section, mine in computed.items():
        theirs = groups[section]
        if not isinstance(theirs, dict) or set(theirs) != set(mine):
            problems.append(f"{section}: recorded groups differ from {sorted(mine)}")
            continue
        for name, row in mine.items():
            old = theirs[name] if isinstance(theirs[name], dict) else {}
            for field in ("scenes", "pairs", "wins", "ties", "losses"):
                if old.get(field) != row[field]:
                    problems.append(f"{section} {name} {field}: recorded {old.get(field)}, recomputed {row[field]}")
            for field, value in (("mean_difference", row["difference"]),
                                 ("win_rate_ties_half", row["win_share"] + row["tie_share"] / 2)):
                number = old.get(field)
                if type(number) not in (int, float) or not math.isclose(number, value, rel_tol=0, abs_tol=TOLERANCE):
                    problems.append(f"{section} {name} {field}: recorded {number}, recomputed {value}")
    return result, problems


def motion_summary(result, problems):
    """Short console text. Deliberately not a report file and not labelled as a model."""
    test = result["test"]
    lines = ["Cross-check of the motion baseline: a training-free pixel rule. These are NOT model results.",
             "Differences are in percentage points of changed pixels, not Yes scores.",
             f"Test: {test['scenes']} scenes, {test['pairs']} pairs, wins/ties/losses "
             f"{test['wins']}/{test['ties']}/{test['losses']}, equal-scene mean difference "
             f"{test['difference']:+.6f} points"]
    lines += [f"  gap {gap} s: {row['wins']}/{row['ties']}/{row['losses']}, {row['difference']:+.6f} points"
              for gap, row in result["test_by_gap_seconds"].items()]
    lines.append("Intervals are not compared (the two scripts use different random generators). Nothing was written.")
    if problems:
        lines.append(f"DISCREPANCIES for separate review ({len(problems)}):")
        lines += [f"  {text}" for text in problems]
    else:
        lines.append("AGREES: manifest hash, query IDs, counts, wins/ties/losses, win rates and means "
                     "(overall, by gap, by action).")
    return "\n".join(lines)


def main(argv=None):
    layout = {"formatter_class": argparse.RawDescriptionHelpFormatter, "epilog": f"{INDEPENDENCE_RULE}\n{IMPORT_LIMIT}"}
    parser = argparse.ArgumentParser(description=__doc__, **layout)
    commands = parser.add_subparsers(dest="command", required=True)
    model = commands.add_parser("model", help="import and score a results file from the notebook", **layout)
    model.add_argument("results", type=Path)
    model.add_argument("--condition", default="fps4", choices=["fps4", "fps8"])
    other = commands.add_parser("scores", help="score any other method: JSON {query_id: number}", **layout)
    other.add_argument("scores", type=Path)
    other.add_argument("--name", required=True, help="short method name (letters, digits, - and _)")
    commands.add_parser("verify-motion", help="re-check v2/motion.json aggregates; writes nothing", **layout)
    args = parser.parse_args(argv)
    try:
        if args.command == "verify-motion":
            result, problems = verify_motion()
            print(motion_summary(result, problems))
            if problems:
                raise SystemExit(1)
            return
        manifest = load_manifest()
        if args.command == "model":
            scores, identity, run_id = import_model_results(manifest, read_json(args.results), args.condition)
            name = f"Qwen3-VL-4B-Instruct, {args.condition}"
            notes = [f"Run `{run_id}`, revision `{identity['revision']}`, {identity['dtype']}, seed "
                     f"{identity['seed']}, transformers {identity['transformers']}, torch {identity.get('torch')}, "
                     f"GPU {identity.get('gpu')}",
                     "Score: share of the Yes tokens among the Yes and No tokens at the first answer position"]
            stem = f"fresh_model_{args.condition}_{run_id}"
        else:
            need(re.fullmatch(r"[A-Za-z0-9_-]{1,60}", args.name), "--name may hold letters, digits, - and _ only")
            scores = read_json(args.scores)
            name, stem = args.name, f"fresh_other_{args.name}"
            notes = ["Scores supplied by the user for a method other than the language model"]
        print(write_report(score(manifest, scores), stem, name, notes))
        print(f"Written: v2/outputs/{stem}.md and .json")
    except ValueError as error:  # ScoringError, also when raised by pack_fresh's copy of this module
        raise SystemExit(f"NOT SCORED: {error}")


if __name__ == "__main__":
    main()
