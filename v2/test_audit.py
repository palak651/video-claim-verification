"""Tests for audit_timing.py.  Run:  python v2/test_audit.py

Reads saved records; writes nothing.
"""
import csv
import io
import json
import sys
import unittest

sys.dont_write_bytecode = True

import audit_timing as audit  # noqa: E402


def fact(number, value, size, holds):
    return {"id": f"s-{number:02d}", "type": "timing", "holds": holds, "error": size,
            "text": f"The red car starts moving about {value:.2f} seconds into the video.",
            "check": {"object": "red_car", "what": "starts", "value": value}}


def event(facts, yes, scene="s"):
    qwen = {f["id"]: y for f, y in zip(facts, yes)}
    gap = {f["id"]: 0.0 for f in facts}
    return audit.make_events(scene, 6.0, facts, qwen, gap)


THREE = [fact(0, 2.0, 0, True), fact(1, 1.75, 0.25, False), fact(2, 3.0, 1.0, False)]


class Helpers(unittest.TestCase):
    def test_read_time(self):
        self.assertEqual(audit.read_time("A car starts moving about 1.12 seconds into the video."), 112)
        with self.assertRaises(ValueError):
            audit.read_time("A car starts moving at 1.12 seconds.")

    def test_cutoff_rejects_at_most_a_tenth(self):
        self.assertEqual(audit.cutoff(list(range(20))), 17)
        self.assertEqual(audit.cutoff(list(range(9))), 8)

    def test_sign_test(self):
        self.assertIsNone(audit.sign_test(0, 0))
        self.assertEqual(audit.sign_test(5, 5), 1.0)
        self.assertAlmostEqual(audit.sign_test(10, 0), 2 / 1024)
        self.assertEqual(audit.sign_test(3, 9), audit.sign_test(9, 3))

    def test_ties_are_not_wins(self):
        self.assertEqual(audit.outcome(0.5, 0.5), "tie")
        self.assertEqual(audit.outcome(0.6, 0.5), "win")
        self.assertEqual(audit.outcome(0.4, 0.5), "loss")

    def test_bootstrap_difference_is_paired(self):
        boot = audit.Bootstrap(["a", "b"], draws=200)
        rows = [("a", 1), ("b", 0)]
        self.assertEqual(boot.difference(rows, lambda x: x, rows, lambda x: x)["ci95"], [0.0, 0.0])
        self.assertEqual(boot.rate([], lambda x: x), {"count": 0, "n": 0, "share": None, "ci95": None})


class Rules(unittest.TestCase):
    def tuned(self, yes):
        events = event(THREE, yes, "car_stop") + audit.make_events(
            "car_stop", 6.0,
            [dict(fact(9, 4.0, 0, True), text="The car comes to a stop about 4.00 seconds into the video.",
                  check={"object": "car", "what": "stops", "value": 4.0})], {"s-09": 0.9}, {"s-09": 0.0})
        audit.decide(events)
        return {c["id"]: c for c in events[0]["claims"]}

    def test_middle_and_spacing_need_no_scores(self):
        claims = self.tuned([0.9, 0.2, 0.1])
        for rule in ("middle_time", "spacing"):
            self.assertEqual([i for i, c in claims.items() if c["accept"][rule]], ["s-00"])

    def test_relative_keeps_all_tied_top_scores(self):
        claims = self.tuned([0.9, 0.9, 0.1])
        self.assertEqual(sorted(i for i, c in claims.items() if c["accept"]["qwen_relative"]), ["s-00", "s-01"])

    def test_claims_are_ordered_by_time_not_label(self):
        self.assertEqual([c["id"] for c in event(THREE, [0.5] * 3)[0]["claims"]], ["s-01", "s-00", "s-02"])

    def test_bad_records_are_refused(self):
        for bad in ([THREE[1], THREE[2]], [THREE[0], dict(THREE[1], error=0.5)],
                    [dict(THREE[0], holds="yes")]):
            with self.assertRaises(ValueError):
                event(bad, [0.5] * len(bad))
        with self.assertRaises(ValueError):
            event(THREE, [0.5, 0.5, 1.5])
        with self.assertRaises(ValueError):
            audit.make_events("s", 6.0, THREE, {}, {})


class SavedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = audit.build()
        cls.photo = cls.result["datasets"]["photoreal"]

    def pairs(self, checker, field):
        return [self.photo["summary"]["pairs"][s]["checkers"][checker][field] for s in ("0.25", "0.5", "1", "2")]

    def test_known_pair_counts(self):
        self.assertEqual(self.pairs("qwen", "wins"), [13, 18, 19, 30])
        self.assertEqual(self.pairs("time_only", "wins"), [21, 20, 25, 27])
        self.assertEqual(self.pairs("qwen", "ties")[0], 4)
        self.assertEqual(self.pairs("qwen", "ties")[2], 1)
        self.assertEqual(self.pairs("time_only", "ties")[2], 1)
        both = {name: [r["count"] for r in self.pairs(name, "both_correct")] for name in ("qwen", "tracker")}
        self.assertEqual(both, {"qwen": [1, 3, 1, 17], "tracker": [1, 13, 25, 26]})

    def test_known_single_claim_counts(self):
        rules = self.photo["summary"]["rules"]
        self.assertEqual([rules["qwen"]["wrong_rejected"][s]["count"] for s in ("0.25", "0.5", "1", "2")],
                         [3, 7, 2, 22])
        self.assertEqual(rules["time_only"]["wrong_rejected"]["2"]["count"], 13)
        for rule, rejected in (("qwen", 7), ("time_only", 8)):
            self.assertEqual((rules[rule]["true_rejected"]["count"], rules[rule]["true_rejected"]["n"]),
                             (rejected, 59))

    def test_cutoffs_use_tuning_only(self):
        typical = self.photo["cutoffs"]["time_only_typical_s"]
        self.assertEqual(typical["start"], 1.0)
        self.assertAlmostEqual(typical["stop"], 4.08, delta=0.006)  # the study guide gives two decimals
        self.assertAlmostEqual(self.photo["cutoffs"]["qwen_min_yes"], 0.5156, places=4)

    def test_splits_and_pairs(self):
        for data in self.result["datasets"].values():
            self.assertEqual((len(data["tuning_scenes"]), len(data["test_scenes"])), (10, 30))
            self.assertFalse(set(data["tuning_scenes"]) & set(data["test_scenes"]))
            events = {e["event_id"]: e for e in data["events"]}
            for pair in data["pairs"]:
                claims = {c["id"]: c for c in events[pair["event_id"]]["claims"]}
                self.assertTrue(claims[pair["true_id"]]["label"])
                self.assertFalse(claims[pair["false_id"]]["label"])

    def test_review_flags_keep_labels(self):
        flags = self.result["review_flags"]
        self.assertEqual([f["id"] for f in flags], ["roles_3-19", "roles_5-28", "roles_7-25"])
        self.assertTrue(all(f["original_label"] for f in flags))

    def test_outputs_are_portable_and_stable(self):
        text = audit.to_json(self.result)
        self.assertEqual(json.loads(text)["schema_version"], audit.SCHEMA_VERSION)
        self.assertEqual(text, audit.to_json(audit.build()))
        sheet = audit.to_csv(self.result)
        rows = list(csv.DictReader(io.StringIO(sheet)))
        self.assertEqual(len(rows), sum(len(d["pairs"]) for d in self.result["datasets"].values()))
        for output in (text, sheet, audit.to_findings(self.result)):
            self.assertNotIn(str(audit.ROOT), output)
            self.assertNotIn(audit.ROOT.as_posix(), output)
        saved = audit.V2 / "audit.json"
        if saved.exists():
            self.assertEqual(saved.read_bytes().decode("utf-8"), text,
                             "v2/audit.json is out of date: run python v2/audit_timing.py")


if __name__ == "__main__":
    unittest.main()
