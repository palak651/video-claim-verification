"""Unit tests for v2/integrity/check.py. Standard library only, no project files are read.

Run from video-claim-verification/:
    python v2\\integrity\\test_check.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check


def sha(text):
    return check.sha256_bytes(text)


def labels(data):
    return [label for label, _ in check.candidates(data)]


class RecoverTest(unittest.TestCase):
    def test_crlf_file_recovers_its_lf_preimage(self):
        stored, recorded = b"one\r\ntwo\r\n", sha(b"one\ntwo\n")
        self.assertEqual(check.recover(stored, recorded), ("every CRLF -> LF", b"one\ntwo\n"))

    def test_as_stored_wins_when_it_matches(self):
        data = b"one\ntwo\n"
        self.assertEqual(check.recover(data, sha(data)), ("as stored", data))

    def test_no_candidate_means_no_preimage(self):
        self.assertEqual(check.recover(b"one\r\ntwo\r\n", "0" * 64), (None, None))

    def test_wrong_hash_is_never_substituted(self):
        stored = b"one\r\ntwo\r\n"
        _, original = check.recover(stored, sha(b"one\ntwo\n"))
        self.assertNotEqual(sha(original), sha(stored))

    def test_lf_to_crlf_only_when_every_lf_is_in_a_crlf(self):
        self.assertIn("every LF -> CRLF", labels(b"a\r\nb\r\n"))
        self.assertNotIn("every LF -> CRLF", labels(b"a\nb\r\n"))

    def test_canonical_json_candidate(self):
        stored = b'{"b": 2, "a": 1}'
        canonical = (json.dumps(json.loads(stored), indent=1) + "\n").encode()
        self.assertEqual(check.recover(stored, sha(canonical)),
                         ("canonical JSON (indent 1, LF)", canonical))

    def test_non_json_has_no_json_candidate(self):
        self.assertFalse(any(label.startswith("canonical JSON") for label in labels(b"not json\r\n")))

    def test_line_ending_text(self):
        self.assertEqual(check.line_ending_text(b"a\r\nb\r\nc\rd\n"), "CRLF 2, LF 3, lone CR 1")


def tiny_manifest():
    videos = [{"video_id": "v0", "path": "clips/v0.mp4", "sha256": "a" * 64, "bytes": 3},
              {"video_id": "v1", "path": "clips/v1.mp4", "sha256": "b" * 64, "bytes": 3}]
    claims = [{"claim_id": "e:claim_w0", "true_in": "w0",
               "text": "A starts moving between 1.00 and 1.40 seconds into the video."},
              {"claim_id": "e:claim_w1", "true_in": "w1",
               "text": "A comes to a stop between 1.00 and 1.40 seconds into the video."}]
    quartet = {"quartet_id": "e:gap12", "claims": claims}
    queries = []
    for claim in claims:
        for window in ("w0", "w1"):
            queries.append({
                "query_id": f"{claim['claim_id']}:on_{window}", "claim_id": claim["claim_id"],
                "claim": claim["text"], "label": claim["true_in"] == window,
                "video_id": "v0" if window == "w0" else "v1", "window": window,
                "quartet_id": quartet["quartet_id"], "scene": "s", "split": "test",
                "action": "starts", "gap_seconds": 0.5})
    return {"videos": videos, "quartets": [quartet], "queries": queries}


def tiny_motion(manifest):
    rows = [{"query_id": query["query_id"], "score": 1.0 if query["label"] else 0.0}
            for query in manifest["queries"]]
    pairs = []
    for claim in manifest["quartets"][0]["claims"]:
        pairs.append({"claim_id": claim["claim_id"], "quartet_id": "e:gap12", "true_window": claim["true_in"],
                      "claim": claim["text"], "score_true_video": 1.0, "score_false_video": 0.0,
                      "difference": 1.0, "outcome": "win"})
    return {"queries": rows, "pairs": pairs}


class QueryTest(unittest.TestCase):
    def test_matching_rows_have_no_problems(self):
        manifest = tiny_manifest()
        rows = [{**query, "score": 1.0} for query in manifest["queries"]]
        self.assertEqual(check.compare_queries(manifest, {"queries": rows}), [])

    def test_label_and_window_changes_are_reported(self):
        manifest = tiny_manifest()
        rows = [{**query, "score": 1.0} for query in manifest["queries"]]
        rows[0]["label"] = not rows[0]["label"]
        rows[1]["window"] = "w0"
        problems = check.compare_queries(manifest, {"queries": rows})
        self.assertTrue(any("label" in text for text in problems))
        self.assertTrue(any("window" in text for text in problems))

    def test_missing_extra_and_duplicate_rows_are_reported(self):
        manifest = tiny_manifest()
        rows = [{**query, "score": 1.0} for query in manifest["queries"][:-1]]
        rows.append({**manifest["queries"][0], "score": 1.0})
        rows.append({**manifest["queries"][0], "score": 2.0})
        problems = check.compare_queries(manifest, {"queries": rows})
        self.assertTrue(any("recorded twice" in text for text in problems))
        self.assertTrue(any("no recorded score" in text for text in problems))

    def test_bad_score_is_reported(self):
        manifest = tiny_manifest()
        rows = [{**query, "score": float("nan")} for query in manifest["queries"]]
        self.assertTrue(any("finite" in text for text in check.compare_queries(manifest, {"queries": rows})))


class PairTest(unittest.TestCase):
    def test_consistent_pairs_have_no_problems(self):
        manifest = tiny_manifest()
        self.assertEqual(check.compare_pairs(manifest, tiny_motion(manifest)), [])

    def test_wrong_difference_and_outcome_are_reported(self):
        manifest = tiny_manifest()
        motion = tiny_motion(manifest)
        motion["pairs"][0]["difference"] = 0.5
        motion["pairs"][0]["outcome"] = "loss"
        problems = check.compare_pairs(manifest, motion)
        self.assertTrue(any("difference" in text for text in problems))
        self.assertTrue(any("outcome" in text for text in problems))

    def test_missing_pair_is_reported(self):
        manifest = tiny_manifest()
        motion = tiny_motion(manifest)
        motion["pairs"] = motion["pairs"][:1]
        self.assertTrue(any("no recorded pair" in text for text in check.compare_pairs(manifest, motion)))


class ClipTest(unittest.TestCase):
    def test_clip_size_and_hash_are_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "clips").mkdir()
            data = b"abc"
            (folder / "clips" / "v0.mp4").write_bytes(data)
            manifest = {"videos": [{"video_id": "v0", "path": "clips/v0.mp4",
                                    "sha256": check.sha256_bytes(data), "bytes": len(data)}]}
            self.assertEqual(check.clip_problems(manifest, folder), (1, []))
            (folder / "clips" / "v0.mp4").write_bytes(b"abcd")
            _, problems = check.clip_problems(manifest, folder)
            self.assertEqual(len(problems), 2)

    def test_missing_clip_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = {"videos": [{"video_id": "v0", "path": "clips/v0.mp4", "sha256": "a" * 64, "bytes": 3}]}
            self.assertEqual(check.clip_problems(manifest, Path(folder)), (0, ["v0: missing clips/v0.mp4"]))


class FingerprintTest(unittest.TestCase):
    def test_video_fingerprints_must_match_the_manifest(self):
        manifest = {"videos": [{"video_id": "v0", "sha256": "a" * 64}]}
        self.assertEqual(check.fingerprint_problems(manifest, {"fingerprints": {"videos": {"v0": "a" * 64}}}), [])
        self.assertTrue(check.fingerprint_problems(manifest, {"fingerprints": {"videos": {"v0": "b" * 64}}}))

    def test_missing_fingerprints_are_reported(self):
        self.assertEqual(check.fingerprint_problems({"videos": []}, {}),
                         ["motion results have no per-video fingerprints"])


if __name__ == "__main__":
    unittest.main()
