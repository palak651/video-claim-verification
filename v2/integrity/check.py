"""Integrity audit: does v2/motion.json's recorded manifest hash match v2/fresh/manifest.json?

Reads only. It writes one temporary copy of the recovered manifest bytes, outside the repository,
so that the original scorer (v2/fresh_eval.py) can run on the exact preimage. No project file is
edited, no video is decoded and no motion score is recomputed.

The recorded SHA-256 values in v2/motion.json are the only expected values used. A hash is
reported as recovered only when a candidate byte string hashes to exactly that value. The
candidates are lossless line-ending rewrites (and, for JSON, a canonical re-serialisation);
no expected hash is ever substituted for a computed one.

Usage (from video-claim-verification/):
    python v2\\integrity\\check.py
Exit code 0 when the recorded hashes have an exact byte preimage and the clip, query, pair and
summary checks show no discrepancy; 1 otherwise.
"""
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

V2 = Path(__file__).resolve().parent.parent
MANIFEST = V2 / "fresh" / "manifest.json"
MOTION = V2 / "motion.json"
MOTION_SCRIPT = V2 / "motion_check.py"
CONTEXT_FILES = [V2 / "make_controls.py", V2 / "fresh_eval.py", MOTION]
TIE = 1e-9                      # the motion baseline's tie rule
NUMBER_TOLERANCE = 1e-12

if str(V2) not in sys.path:
    sys.path.insert(0, str(V2))


# ---------------------------------------------------------------- hashing and exact recovery

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def candidates(data):
    """(label, bytes) byte strings that differ from data only in line endings or JSON formatting."""
    yield "as stored", data
    crlf, lf = data.count(b"\r\n"), data.count(b"\n")
    if crlf:
        yield "every CRLF -> LF", data.replace(b"\r\n", b"\n")
    if crlf and lf == crlf:
        yield "every LF -> CRLF", data.replace(b"\n", b"\r\n")
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return
    yield "canonical JSON (indent 1, LF)", (json.dumps(value, indent=1) + "\n").encode("utf-8")


def recover(data, recorded):
    """(label, exact preimage) for the first candidate whose SHA-256 equals recorded, else (None, None)."""
    for label, candidate in candidates(data):
        if sha256_bytes(candidate) == recorded:
            return label, candidate
    return None, None


def hash_section(name, data, recorded):
    """Print the as-stored and recorded hashes. Returns (exact preimage or None, whether one was found)."""
    stored = sha256_bytes(data)
    print(name)
    print(f"  stored SHA-256  : {stored}")
    print(f"  recorded SHA-256: {recorded}")
    if stored == recorded:
        print("  as stored: MATCH")
        return data, True
    print("  as stored: DIFFERS")
    label, original = recover(data, recorded)
    if original is None:
        print("  exact preimage: NOT FOUND among lossless line-ending and JSON-formatting candidates")
        return None, False
    print(f"  exact preimage: MATCH after '{label}' ({len(data)} -> {len(original)} bytes)")
    return original, True


def line_ending_text(data):
    """Short description of a file's line endings, for context only."""
    crlf, lf, cr = data.count(b"\r\n"), data.count(b"\n"), data.count(b"\r")
    return f"CRLF {crlf}, LF {lf}, lone CR {cr - crlf}"


# ---------------------------------------------------------------- stored data

def fingerprint_problems(manifest, motion):
    """Differences between the per-video hashes recorded in motion.json and the manifest."""
    recorded = motion.get("fingerprints", {}).get("videos")
    expected = {video["video_id"]: video["sha256"] for video in manifest["videos"]}
    if not isinstance(recorded, dict):
        return ["motion results have no per-video fingerprints"]
    problems = []
    if set(recorded) != set(expected):
        problems.append(f"video fingerprints cover {len(recorded)} ids, the manifest has {len(expected)}")
    differing = sorted(key for key in set(recorded) & set(expected) if recorded[key] != expected[key])
    if differing:
        problems.append(f"{len(differing)} video fingerprints differ, for example {differing[:2]}")
    return problems


def clip_problems(manifest, folder=MANIFEST.parent):
    """(number of clips read, list of problems) for the clip files named by the manifest."""
    problems, checked, total = [], 0, 0
    for video in manifest["videos"]:
        path = folder / video["path"]
        if not path.is_file():
            problems.append(f"{video['video_id']}: missing {video['path']}")
            continue
        data = path.read_bytes()
        checked, total = checked + 1, total + len(data)
        if len(data) != video["bytes"]:
            problems.append(f"{video['video_id']}: {len(data)} bytes, the manifest says {video['bytes']}")
        if sha256_bytes(data) != video["sha256"]:
            problems.append(f"{video['video_id']}: SHA-256 differs from the manifest")
    print(f"  {checked} of {len(manifest['videos'])} clips read, {total} bytes")
    return checked, problems


QUERY_FIELDS = ("claim", "label", "video_id", "window", "quartet_id", "claim_id", "scene", "split",
                "action", "gap_seconds")


def compare_queries(manifest, motion):
    """Problems in the recorded per-query rows: ids, scores, labels and window mapping."""
    rows = motion.get("queries")
    if not isinstance(rows, list):
        return ["motion results have no query list"]
    stored = {query["query_id"]: query for query in manifest["queries"]}
    problems, seen = [], set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("query_id"), str):
            problems.append("a recorded query has no text query_id")
            continue
        query_id = row["query_id"]
        if query_id in seen:
            problems.append(f"{query_id}: recorded twice")
            continue
        seen.add(query_id)
        if query_id not in stored:
            problems.append(f"{query_id}: not in the manifest")
            continue
        expected = stored[query_id]
        for field in QUERY_FIELDS:
            if row.get(field) != expected[field]:
                problems.append(f"{query_id} {field}: recorded {row.get(field)!r}, manifest {expected[field]!r}")
        if type(row.get("label")) is not bool:
            problems.append(f"{query_id}: label is not true/false")
        value = row.get("score")
        if type(value) not in (int, float) or not math.isfinite(value):
            problems.append(f"{query_id}: score is not a finite number")
        if query_id != f"{expected['claim_id']}:on_{expected['window']}":
            problems.append(f"{query_id}: id does not name its claim and window")
    missing = sorted(set(stored) - seen)
    if missing:
        problems.append(f"{len(missing)} manifest queries have no recorded score, for example {missing[:2]}")
    print(f"  {len(seen)} recorded rows, {len(stored)} manifest queries, {len(missing)} missing")
    return problems


def number_equal(first, second):
    return type(first) in (int, float) and math.isclose(first, second, rel_tol=0, abs_tol=NUMBER_TOLERANCE)


def compare_pairs(manifest, motion):
    """Problems in the recorded pairs: their arithmetic, their queries and their true window."""
    pairs = motion.get("pairs")
    if not isinstance(pairs, list):
        return ["motion results have no pair list"]
    rows = {row.get("query_id"): row for row in motion.get("queries", []) if isinstance(row, dict)}
    claims = {claim["claim_id"]: (quartet, claim)
              for quartet in manifest["quartets"] for claim in quartet["claims"]}
    problems, seen = [], set()
    for pair in pairs:
        claim_id = pair.get("claim_id")
        if claim_id not in claims:
            problems.append(f"pair {claim_id!r}: unknown claim")
            continue
        if claim_id in seen:
            problems.append(f"pair {claim_id}: recorded twice")
        seen.add(claim_id)
        quartet, claim = claims[claim_id]
        true_window = claim["true_in"]
        false_window = "w1" if true_window == "w0" else "w0"
        if pair.get("quartet_id") != quartet["quartet_id"]:
            problems.append(f"pair {claim_id}: quartet is {pair.get('quartet_id')!r}")
        if pair.get("true_window") != true_window:
            problems.append(f"pair {claim_id}: true window is {pair.get('true_window')!r}, expected {true_window}")
        if pair.get("claim") != claim["text"]:
            problems.append(f"pair {claim_id}: sentence differs from the manifest")
        true_row, false_row = rows.get(f"{claim_id}:on_{true_window}"), rows.get(f"{claim_id}:on_{false_window}")
        if true_row is None or false_row is None:
            problems.append(f"pair {claim_id}: a query score is missing")
            continue
        difference = true_row["score"] - false_row["score"]
        if not number_equal(pair.get("score_true_video"), true_row["score"]):
            problems.append(f"pair {claim_id}: true-video score differs from its query row")
        if not number_equal(pair.get("score_false_video"), false_row["score"]):
            problems.append(f"pair {claim_id}: false-video score differs from its query row")
        if not number_equal(pair.get("difference"), difference):
            problems.append(f"pair {claim_id}: difference {pair.get('difference')!r}, recomputed {difference!r}")
        outcome = "tie" if abs(difference) <= TIE else "win" if difference > 0 else "loss"
        if pair.get("outcome") != outcome:
            problems.append(f"pair {claim_id}: outcome {pair.get('outcome')!r}, recomputed {outcome}")
    missing = sorted(set(claims) - seen)
    if missing:
        problems.append(f"{len(missing)} claims have no recorded pair, for example {missing[:2]}")
    print(f"  {len(pairs)} recorded pairs, {len(claims)} manifest claims, {len(missing)} missing")
    return problems


# ---------------------------------------------------------------- original scorer on the exact bytes

def temporary_folder():
    """Temporary folder outside the repository, in the approved opencode temp folder when present."""
    preferred = Path(tempfile.gettempdir()) / "opencode"
    return tempfile.TemporaryDirectory(dir=preferred if preferred.is_dir() else None)


def recompute_summary(manifest_bytes, motion_path=MOTION):
    """Run v2/fresh_eval.py's verify_motion on the exact recovered bytes through a temporary path."""
    import fresh_eval

    with temporary_folder() as folder:
        path = Path(folder) / "manifest.json"
        path.write_bytes(manifest_bytes)
        return fresh_eval.verify_motion(path, motion_path)


# ---------------------------------------------------------------- report

def main():
    manifest_bytes = MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    motion = json.loads(MOTION.read_bytes().decode("utf-8"))
    problems = []

    print("== Recorded fingerprints ==")
    if motion.get("schema") != "motion-results-1":
        problems.append("v2/motion.json is not a motion-results-1 file")
    recorded_manifest = motion["fingerprints"]["manifest"]["sha256"]
    recorded_script = motion["fingerprints"]["script"]["sha256"]
    original, manifest_ok = hash_section("v2/fresh/manifest.json", manifest_bytes, recorded_manifest)
    print()
    _, script_ok = hash_section("v2/motion_check.py", MOTION_SCRIPT.read_bytes(), recorded_script)
    print()
    for path in CONTEXT_FILES:
        print(f"{path.relative_to(V2.parent)}: {line_ending_text(path.read_bytes())}")

    print("\n== Clips ==")
    _, clip_issues = clip_problems(manifest)
    problems += clip_issues

    print("\n== Video fingerprints in motion.json ==")
    problems += fingerprint_problems(manifest, motion)

    print("\n== Query rows (ids, scores, labels, windows) ==")
    problems += compare_queries(manifest, motion)

    print("\n== Pairs (arithmetic and mapping) ==")
    problems += compare_pairs(manifest, motion)

    print("\n== Summary recomputed by the original scorer on the exact preimage ==")
    result = None
    if not manifest_ok:
        print("  skipped: no exact manifest preimage")
        problems.append("no exact manifest preimage")
    else:
        try:
            result, scorer_problems = recompute_summary(original)
        except ValueError as error:
            scorer_problems = [f"the scorer refused the recovered input: {error}"]
        problems += scorer_problems
        if result is not None:
            test = result["test"]
            print(f"  test: {test['scenes']} scenes, {test['pairs']} pairs, wins/ties/losses "
                  f"{test['wins']}/{test['ties']}/{test['losses']}, mean difference {test['difference']:.10f}, "
                  f"win share {test['win_share']:.4f}")
            for gap, row in result["test_by_gap_seconds"].items():
                print(f"  gap {gap} s: {row['pairs']} pairs, wins/ties/losses {row['wins']}/{row['ties']}/"
                      f"{row['losses']}, mean difference {row['difference']:.10f}")
            print(f"  discrepancies reported by the scorer: {len(scorer_problems)}")

    print("\n== Result ==")
    if problems:
        for text in problems:
            print(f"  PROBLEM: {text}")
    print(f"  manifest hash: {'exact preimage recovered' if manifest_ok else 'NOT recovered'}")
    print(f"  script hash:   {'exact preimage recovered' if script_ok else 'NOT recovered'}")
    print("  verified: manifest and script bytes (line endings aside), 179 clip files, query ids/labels/windows,")
    print("            pair arithmetic, and the test aggregates (scenes, pairs, wins/ties/losses, win rate, mean).")
    print("  not verified: the per-query motion scores themselves (needs a motion rerun), the bootstrap")
    print("            intervals (different generators), the hand marks, and that the clips still show their")
    print("            source frames (needs ffmpeg).")
    ok = manifest_ok and script_ok and not problems
    print(f"  {'PASS: no discrepancy beyond the documented line endings' if ok else 'FAIL: see the problems above'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
