"""Offline tests for the fresh scoring and packing. All scores here are made up and are not project findings.

    python v2/test_fresh_eval.py
Everything is written to temporary folders. No model, network or ffmpeg is used.
"""
import contextlib
import copy
import hashlib
import io
import json
import random
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path

import fresh_eval as fe
import make_controls as mc
import pack_fresh as pf


def synthetic_manifest(folder):
    """The real planner on invented marks, with small invented files in place of the videos."""
    def marks(frame):
        return {"complete": True, "fps": 24, "frames": 144, "width": 640, "height": 360,
                "objects": {"a": {"present": True, "moves": True, "start": frame, "stop": 144}}}

    names = {"a": ["the red car", "car"]}
    tuning = mc.tuning_scenes()[0]
    scenes = {tuning: (marks(60), names), "toy_1": (marks(50), names), "toy_2": (marks(70), names),
              "toy_3": (marks(90), names)}
    manifest = mc.build_plan(scenes, {s: "not used here" for s in mc.tuning_scenes()[1:]})
    fresh = folder / "v2" / "fresh"
    (fresh / "clips").mkdir(parents=True)
    for video in manifest["videos"]:
        data = f"fake clip {video['video_id']}".encode()
        (fresh / video["path"]).write_bytes(data)
        source = folder / video["source_path"]
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"fake source " + video["scene"].encode())
        video.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
                     source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    return manifest, fresh


def number(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16) / 16 ** 12


def fake_results(manifest, condition="fps4"):
    inputs, mapping = pf.blind_spec(manifest)
    videos = {v["id"]: v for v in inputs["videos"]}
    labels = {q["query_id"]: q["label"] for q in manifest["queries"]}
    fps = pf.CONDITIONS[condition]
    records = [{"query_id": q["query_id"], "video_id": q["video_id"], "video_sha256": videos[q["video_id"]]["sha256"],
                "frames": pf.expected_frames(fps), "yes_score": 0.9 if labels[mapping[q["query_id"]]] else 0.1}
               for q in inputs["queries"]]
    identity = {"pack_id": inputs["pack_id"], "model": pf.MODEL, "revision": "a" * 40, "condition": condition,
                "sample_fps": fps, "seed": 0, "dtype": "float16", "attention": "sdpa", "prompt": pf.PROMPT,
                "yes_ids": [1, 2], "no_ids": [3, 4], "transformers": pf.TRANSFORMERS, "torch": "x", "gpu": "x"}
    return {"schema": pf.RESULTS_SCHEMA, "run_id": "0123456789ab", "identity": identity, "complete": True,
            "records": records}


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temporary.name)
        cls.manifest, cls.fresh = synthetic_manifest(cls.folder)
        cls.queries = cls.manifest["queries"]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def scores(self, rule):
        return {q["query_id"]: rule(q) for q in self.queries}


class Scoring(Base):
    def test_perfect_oracle(self):
        result = fe.score(self.manifest, self.scores(lambda q: float(q["label"])))
        test = result["test"]
        self.assertEqual((test["scenes"], test["events"], test["pairs"], test["queries"]), (3, 3, 12, 24))
        self.assertEqual((test["difference"], test["win_share"], test["both_correct_share"]), (1.0, 1.0, 1.0))
        self.assertEqual(test["interval95"], [1.0, 1.0])
        self.assertEqual(result["tuning"]["pairs"], 4)
        self.assertEqual(set(result["test_by_gap_seconds"]), {"0.5", "1.0"})
        self.assertEqual(set(result["test_by_action"]), {"starts"})
        self.assertIn("## Limits", fe.render(result, "oracle"))

    def test_constant_and_claim_only_are_blind(self):
        for rule in (lambda q: 0.7, lambda q: number(q["claim"])):
            test = fe.score(self.manifest, self.scores(rule))["test"]
            self.assertEqual((test["difference"], test["ties"], test["wins"], test["both_correct_share"]),
                             (0.0, test["pairs"], 0, 0.0))

    def test_video_only_cancels(self):
        test = fe.score(self.manifest, self.scores(lambda q: number(q["video_id"])))["test"]
        self.assertAlmostEqual(test["difference"], 0.0, places=12)
        self.assertEqual(test["wins"], test["losses"])

    def test_swapping_videos_flips_the_sign(self):
        by_cell = {(q["claim_id"], q["video_id"]): number(q["query_id"]) for q in self.queries}
        videos = {}
        for q in self.queries:
            videos.setdefault(q["claim_id"], set()).add(q["video_id"])
        plain = fe.score(self.manifest, self.scores(lambda q: by_cell[q["claim_id"], q["video_id"]]))
        swapped = fe.score(self.manifest, self.scores(
            lambda q: by_cell[q["claim_id"], (videos[q["claim_id"]] - {q["video_id"]}).pop()]))
        self.assertAlmostEqual(plain["test"]["difference"], -swapped["test"]["difference"])
        self.assertEqual(plain["test"]["wins"], swapped["test"]["losses"])

    def test_order_does_not_matter_and_scenes_weigh_equally(self):
        scores = self.scores(lambda q: float(q["label"]) if q["scene"] == "toy_1" else 0.0)
        items = list(scores.items())
        random.Random(1).shuffle(items)
        shuffled = copy.deepcopy(self.manifest)
        random.Random(2).shuffle(shuffled["queries"])
        first, second = fe.score(self.manifest, scores), fe.score(shuffled, dict(items))
        self.assertEqual(first["test"], second["test"])
        self.assertAlmostEqual(first["test"]["difference"], 1 / 3)

    def test_tuning_scores_do_not_enter_the_test_difference(self):
        base = self.scores(lambda q: float(q["label"]))
        changed = {q["query_id"]: base[q["query_id"]] if q["split"] == "test" else 5.0 for q in self.queries}
        self.assertEqual(fe.score(self.manifest, changed)["test"]["difference"], 1.0)

    def test_malformed_scores(self):
        good = self.scores(lambda q: 0.5)
        key = next(iter(good))
        for bad in ({k: v for k, v in good.items() if k != key}, {**good, "another": 1.0},
                    {**good, key: float("nan")}, {**good, key: float("inf")}, {**good, key: True},
                    {**good, key: "0.5"}, {**good, key: None}, list(good)):
            with self.assertRaises(fe.ScoringError):
                fe.score(self.manifest, bad)

    def test_strict_json(self):
        path = self.folder / "bad.json"
        for text in ('{"a": 1, "a": 2}', '{"a": NaN}', '{"a": Infinity}', "{"):
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(fe.ScoringError):
                fe.read_json(path)

    def test_broken_manifest(self):
        broken = copy.deepcopy(self.manifest)
        broken["queries"][0]["label"] = not broken["queries"][0]["label"]
        with self.assertRaises(fe.ScoringError):
            fe.check_manifest(broken)


class ModelImport(Base):
    def test_good_file(self):
        for condition in pf.CONDITIONS:
            scores, _, _ = fe.import_model_results(self.manifest, fake_results(self.manifest, condition), condition)
            self.assertEqual(set(scores), {q["query_id"] for q in self.queries})
            self.assertAlmostEqual(fe.score(self.manifest, scores)["test"]["difference"], 0.8)

    def test_rejections(self):
        changes = [
            lambda d: d["records"].pop(),
            lambda d: d["records"].append(d["records"][0]),
            lambda d: d["records"][0].update(query_id="0" * 16),
            lambda d: d["records"][0].update(yes_score=float("nan")),
            lambda d: d["records"][0].update(yes_score=1.5),
            lambda d: d["records"][0].update(frames=32),
            lambda d: d["records"][0].update(video_sha256="0" * 64),
            lambda d: d.update(complete=False),
            lambda d: d["identity"].update(condition="fps8"),
            lambda d: d["identity"].update(sample_fps=8),
            lambda d: d["identity"].update(pack_id="0" * 64),
            lambda d: d["identity"].update(model="other"),
            lambda d: d["identity"].update(prompt="other {claim}"),
            lambda d: d["identity"].update(revision="main"),
        ]
        for index, change in enumerate(changes):
            data = fake_results(self.manifest)
            change(data)
            with self.subTest(index), self.assertRaises(fe.ScoringError):
                fe.import_model_results(self.manifest, data, "fps4")

    def test_changed_manifest_makes_results_stale(self):
        data = fake_results(self.manifest)
        other = copy.deepcopy(self.manifest)
        other["events"][0]["source_frame"] += 1
        with self.assertRaises(fe.ScoringError):
            fe.import_model_results(other, data, "fps4")


class Packing(Base):
    def build(self, name):
        out = self.folder / name
        pf.build(self.manifest, self.fresh, self.folder, out)
        return out

    def helpers(self, out):
        """Run the notebook's standard-library cells."""
        book = json.loads((out / pf.NOTEBOOK_NAME).read_text(encoding="utf-8"))
        code = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
        space = {}
        exec(code[1], space)
        exec(code[2], space)
        return code, space

    def test_zip_is_blind_and_deterministic(self):
        first, second = self.build("one"), self.build("two")
        for name in (pf.ZIP_NAME, pf.NOTEBOOK_NAME):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
        with zipfile.ZipFile(first / pf.ZIP_NAME) as archive:
            names = archive.namelist()
            inputs = json.loads(archive.read("inputs.json"))
        self.assertEqual(len(names), 1 + len(self.manifest["videos"]))
        self.assertEqual(set(inputs), {"schema", "videos", "queries", "pack_id"})
        self.assertTrue(all(set(q) == {"query_id", "video_id", "claim"} for q in inputs["queries"]))
        self.assertTrue(all(set(v) == {"id", "file", "sha256", "bytes"} for v in inputs["videos"]))
        text = json.dumps(inputs) + " ".join(names) + (first / pf.NOTEBOOK_NAME).read_text(encoding="utf-8")
        for hidden in ["toy_", "label", "true_in", "claim_w0", "on_w1", str(self.folder.name)] + mc.tuning_scenes():
            if hidden == "label":
                self.assertNotIn(hidden, json.dumps(inputs))
            else:
                self.assertNotIn(hidden, text)

    def test_missing_or_changed_files_fail(self):
        video = self.manifest["videos"][0]
        for path in (self.fresh / video["path"], self.folder / video["source_path"]):
            data = path.read_bytes()
            try:
                path.write_bytes(data + b"x")
                with self.assertRaises(fe.ScoringError):
                    self.build("stale")
                path.unlink()
                with self.assertRaises(fe.ScoringError):
                    self.build("missing")
            finally:
                path.write_bytes(data)

    def test_notebook_compiles_and_unpacks_safely(self):
        out = self.build("book")
        code, space = self.helpers(out)
        for number_, cell in enumerate(code):
            compile("\n".join(x for x in cell.splitlines() if not x.startswith("%")), f"cell {number_}", "exec")
        self.assertIs(space["START"], False)
        inputs = space["unpack"](out / pf.ZIP_NAME, self.folder / "unpacked", space["ZIP_SHA256"], space["PACK_ID"])
        self.assertEqual(inputs, pf.blind_spec(self.manifest)[0])
        with self.assertRaises(ValueError):
            space["unpack"](out / pf.ZIP_NAME, self.folder / "no", "0" * 64, space["PACK_ID"])
        for index, name in enumerate(("../evil.mp4", "videos/../../evil", "inputs.json")):
            bad = self.folder / f"bad{index}.zip"
            bad.write_bytes((out / pf.ZIP_NAME).read_bytes())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with zipfile.ZipFile(bad, "a") as archive:
                    archive.writestr(name, b"x")
            with self.assertRaises(ValueError):
                space["unpack"](bad, self.folder / "no", pf.file_sha256(bad), space["PACK_ID"])

    def test_notebook_checkpoints(self):
        out = self.build("resume")
        _, space = self.helpers(out)
        inputs = pf.blind_spec(self.manifest)[0]
        data = fake_results(self.manifest)
        identity = data["identity"]
        records = {r["query_id"]: r for r in data["records"][:5]}
        path = self.folder / "checkpoint.json"
        space["save"](path, identity, data["run_id"], records, inputs)
        saved = fe.read_json(path)
        self.assertIs(saved["complete"], False)
        self.assertEqual(space["restore"](saved, identity, inputs), (data["run_id"], records))
        with self.assertRaises(fe.ScoringError):
            fe.import_model_results(self.manifest, saved, "fps4")
        with self.assertRaises(ValueError):
            space["restore"](saved, {**identity, "sample_fps": 8}, inputs)
        saved["records"].append(saved["records"][0])
        with self.assertRaises(ValueError):
            space["restore"](saved, identity, inputs)
        full = {r["query_id"]: r for r in data["records"]}
        space["save"](path, identity, data["run_id"], full, inputs)
        fe.import_model_results(self.manifest, fe.read_json(path), "fps4")

    def test_notebook_sampling_check(self):
        _, space = self.helpers(self.build("sampling"))
        space["check_sampling"](16, [0.1, 0.6, 1.1, 1.6, 2.1, 2.6, 3.1, 3.6], 4)
        for frames, times in ((8, [0.1, 1.1, 2.1, 3.1]), (16, []), (16, [0.0, 0.1, 0.1, 0.2, 0.2, 0.2, 0.3, 0.3])):
            with self.assertRaises(ValueError):
                space["check_sampling"](frames, times, 4)


class RealManifest(unittest.TestCase):
    """Only when v2/fresh/ has been generated on this computer."""

    @unittest.skipUnless(fe.MANIFEST.exists(), "v2/fresh/manifest.json not generated yet")
    def test_real_manifest_packs_and_blind_baselines_stay_at_zero(self):
        manifest = fe.load_manifest()
        self.assertEqual(mc.validate(manifest), [])
        claim_only = {q["query_id"]: number(q["claim"]) for q in manifest["queries"]}
        self.assertEqual(fe.score(manifest, claim_only)["test"]["difference"], 0.0)
        with tempfile.TemporaryDirectory() as folder:
            _, videos, queries = pf.build(manifest, out=folder)
        self.assertEqual((videos, queries), (len(manifest["videos"]), len(manifest["queries"])))


class Rules(Base):
    def test_rule_is_in_reports_and_help(self):
        report = fe.render(fe.score(self.manifest, self.scores(lambda q: 0.5)), "x")
        self.assertIn(fe.INDEPENDENCE_RULE, report)
        self.assertIn(fe.IMPORT_LIMIT, report)
        for argv in (["--help"], ["scores", "--help"]):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
                fe.main(argv)
            self.assertIn(fe.INDEPENDENCE_RULE, out.getvalue())

    def test_signed_scores_are_accepted(self):
        result = fe.score(self.manifest, self.scores(lambda q: -1.0 if q["label"] else -3.5))
        self.assertEqual((result["test"]["difference"], result["test"]["both_correct_share"]), (2.5, 1.0))
        self.assertLess(result["tuning"]["threshold"], 0)


@unittest.skipUnless(fe.MANIFEST.exists() and fe.MOTION.exists(), "v2 manifest or motion.json not present")
class MotionCrossCheck(unittest.TestCase):
    def test_recorded_results_agree_and_nothing_is_written(self):
        def state():
            return {p: p.stat().st_mtime_ns for p in fe.V2.rglob("*") if p.is_file() and "__pycache__" not in p.parts}

        before, out = state(), io.StringIO()
        with contextlib.redirect_stdout(out):
            fe.main(["verify-motion"])
        self.assertEqual(state(), before)
        self.assertIn("AGREES", out.getvalue())
        self.assertIn("NOT model results", out.getvalue())

    def test_changes_are_caught(self):
        motion = fe.read_json(fe.MOTION)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "motion.json"

            def check(change):
                data = copy.deepcopy(motion)
                change(data)
                path.write_text(json.dumps(data), encoding="utf-8")
                return fe.verify_motion(motion_path=path)[1]

            for change in (lambda d: d["results"]["test"]["overall"].update(wins=0),
                           lambda d: d["results"]["test"]["by_gap_seconds"]["0.5"].update(mean_difference=9.0),
                           lambda d: d["queries"][0].update(label=not d["queries"][0]["label"])):
                self.assertTrue(check(change))
            for change in (lambda d: d["fingerprints"]["manifest"].update(sha256="0" * 64),
                           lambda d: d["queries"].pop(),
                           lambda d: d["queries"].append(d["queries"][0]),
                           lambda d: d["queries"][0].update(query_id="unknown"),
                           lambda d: d["queries"][0].update(score="1"),
                           lambda d: d.pop("results")):
                with self.assertRaises(fe.ScoringError):
                    check(change)


if __name__ == "__main__":
    unittest.main()
