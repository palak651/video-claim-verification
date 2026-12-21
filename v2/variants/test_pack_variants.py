"""Tests for pack_variants.py. No model, GPU or network is used."""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path.insert(0, str(V2))
sys.path.insert(0, str(HERE))

from fresh_eval import ScoringError, import_model_results, load_manifest, render, score  # noqa: E402
import pack_fresh as pack  # noqa: E402
import pack_variants as pv  # noqa: E402


def fake_burn(source, target):
    """A fast stand-in for burn_clip: copy the bytes. Only the bookkeeping is under test."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(Path(source).read_bytes())


class FakeTorch:
    """Only what the run cell touches before the first model call."""

    __version__ = "2.5.1"

    class cuda:
        @staticmethod
        def get_device_name(index=0):
            return "Tesla T4"

    @staticmethod
    def inference_mode():
        return lambda function: function


class VariantsPackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_manifest()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name) / "bundles"
        cls.pack_id, cls.videos, cls.queries, cls.zip_sha = pv.build(cls.manifest, out=cls.out, burn=fake_burn)
        cls.zip_path = cls.out / pv.ZIP_NAME
        cls.notebook_path = cls.out / pv.NOTEBOOK_NAME
        with zipfile.ZipFile(cls.zip_path) as archive:
            cls.inputs = json.loads(archive.read("inputs.json"))
            cls.entries = archive.namelist()
            cls.entry_bytes = b"".join(archive.read(name) for name in cls.entries)
        cls.notebook_text = cls.notebook_path.read_text(encoding="utf-8")
        cls.notebook = json.loads(cls.notebook_text)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # ------------------------------------------------------------ small helpers

    def notebook_namespace(self):
        """Run the Settings and Helpers cells of the built notebook, as Colab would before the model loads."""
        sources = ["".join(cell["source"]) for cell in self.notebook["cells"] if cell["cell_type"] == "code"]
        settings = next(text for text in sources if "VARIANTS = " in text and "ZIP_SHA256" in text)
        helpers = next(text for text in sources if "def unpack(" in text)
        space = {}
        exec(compile(settings, "settings", "exec"), space)
        exec(compile(helpers, "helpers", "exec"), space)
        return space

    def identity(self, space, cid, condition=None):
        versions = {"transformers": pv.TRANSFORMERS, "torch": "2.5.1", "accelerate": "1.0.0", "av": "14.0.0"}
        return space["make_identity"](cid, "0" * 40, [1], [2], versions, "Tesla T4")

    def fake_records(self, fps):
        videos = {v["id"]: v for v in self.inputs["videos"] if v["kind"] == "plain"}
        frames = pv.CLIP_SECONDS * fps
        times = [round((i + 0.5) * pv.CLIP_SECONDS / (frames // 2), 4) for i in range(frames // 2)]
        return [{"query_id": q["query_id"], "video_id": q["video_id"],
                 "video_sha256": videos[q["video_id"]]["sha256"], "frames": frames,
                 "frame_times": times, "yes_score": 0.5, "seconds": 0.0} for q in self.inputs["queries"]]

    def fake_result(self, space, cid, complete=True):
        fps = pv.CONDITIONS[cid]["fps"]
        records = self.fake_records(fps)
        return {"schema": pv.RESULTS_SCHEMA, "run_id": "0123456789ab",
                "identity": self.identity(space, cid), "complete": complete, "model_seconds": 0.0,
                "records": records if complete else records[:-1]}

    def forbidden_words(self):
        words = {"tuning", "test", "label", "split", "window"}
        for video in self.manifest["videos"]:
            words |= {video["video_id"], video["scene"], video["source_path"]}
        words |= {query["query_id"] for query in self.manifest["queries"]}
        return words

    # ------------------------------------------------------------ inputs and privacy

    def test_zip_holds_only_inputs_and_videos(self):
        pattern = r"inputs\.json|videos/[0-9a-f]{16}\.mp4|time_burn/[0-9a-f]{16}\.mp4"
        self.assertEqual(len(self.entries), len(set(self.entries)))
        for name in self.entries:
            self.assertRegex(name, f"^(?:{pattern})$")
        self.assertEqual(set(self.entries),
                         {"inputs.json"} | {video["file"] for video in self.inputs["videos"]})

    def test_pack_id_is_reproducible(self):
        body = {key: value for key, value in self.inputs.items() if key != "pack_id"}
        self.assertEqual(self.inputs["schema"], pv.INPUTS_SCHEMA)
        self.assertEqual(self.inputs["pack_id"], self.pack_id)
        self.assertEqual(self.inputs["pack_id"], pack.fingerprint(body))
        self.assertEqual(pv.blind_spec(self.manifest, {
            v["video_id"]: {"sha256": "0" * 64, "bytes": 1} for v in self.manifest["videos"]})["schema"],
            pv.INPUTS_SCHEMA)

    def test_questions_are_exactly_pack_fresh_questions(self):
        base, _ = pack.blind_spec(self.manifest)
        self.assertEqual(self.inputs["queries"], base["queries"])
        self.assertEqual(len(self.inputs["queries"]), 376)
        self.assertEqual(self.inputs["base_pack_id"], base["pack_id"])

    def test_plain_videos_are_exactly_pack_fresh_videos(self):
        base, _ = pack.blind_spec(self.manifest)
        plain = [{k: v[k] for k in ("id", "file", "sha256", "bytes")}
                 for v in self.inputs["videos"] if v["kind"] == "plain"]
        self.assertEqual(plain, base["videos"])

    def test_every_clip_has_one_time_stamped_copy(self):
        plain = {v["id"]: v for v in self.inputs["videos"] if v["kind"] == "plain"}
        burned = [v for v in self.inputs["videos"] if v["kind"] == "time_burn"]
        self.assertEqual(len(burned), len(plain))
        self.assertEqual(sorted(v["source_id"] for v in burned), sorted(plain))
        self.assertEqual(len({v["id"] for v in burned}), len(burned))
        for video in burned:
            self.assertEqual(video["file"], f"time_burn/{video['id']}.mp4")
            self.assertRegex(video["id"], r"^[0-9a-f]{16}$")
            self.assertGreater(video["bytes"], 0)

    def test_query_entries_hold_no_label_split_scene_or_time(self):
        for query in self.inputs["queries"]:
            self.assertEqual(set(query), {"query_id", "video_id", "claim"})
        for video in self.inputs["videos"]:
            self.assertIn(set(video), ({"id", "file", "sha256", "bytes", "kind"},
                                       {"id", "file", "sha256", "bytes", "kind", "source_id"}))

    def test_inputs_text_has_no_forbidden_words(self):
        text = json.dumps(self.inputs).lower()
        for word in sorted(self.forbidden_words()):
            self.assertNotIn(word.lower(), text, f"inputs.json mentions {word!r}")

    def test_zip_bytes_have_no_scene_names(self):
        for word in sorted({video["scene"] for video in self.manifest["videos"]} | {"tuning", "test"}):
            self.assertNotIn(word.encode(), self.entry_bytes, f"a zip entry contains {word!r}")
        for name in self.entries:
            self.assertNotIn("facts.json", name)
            self.assertNotIn(".json", name.replace("inputs.json", ""))

    def test_write_zip_is_deterministic(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            files = {}
            for name in ("b.bin", "a.bin"):
                (folder / name).write_bytes(name.encode() * 10)
                files[name] = folder / name
            inputs = {"schema": "x", "pack_id": "y"}
            first, second = folder / "one.zip", folder / "two.zip"
            pv.write_zip(first, inputs, files)
            pv.write_zip(second, inputs, files)
            self.assertEqual(first.read_bytes(), second.read_bytes())

    # ------------------------------------------------------------ conditions and examples

    def test_each_condition_changes_exactly_one_thing(self):
        self.assertEqual(pv.changed_fields("c0"), [])
        self.assertEqual(pv.changed_fields("c1"), ["fps"])
        self.assertEqual(pv.changed_fields("c2"), ["video"])
        self.assertEqual(pv.changed_fields("c3"), ["prompt"])
        self.assertEqual(pv.changed_fields("c4"), ["system"])
        self.assertEqual(pv.CONDITIONS["c0"], {"name": "baseline", "fps": 4, "video": "plain",
                                               "prompt": "base", "system": "none"})
        self.assertEqual(pv.CONDITIONS["c3"]["prompt"], "precise")
        self.assertNotEqual(pv.PROMPT_PRECISE, pv.PROMPT)

    def test_few_shot_examples_are_from_tuning_scenes_only(self):
        examples = pv.few_shot_examples(self.manifest)
        self.assertEqual(len(examples), 4)
        self.assertEqual(sum(q["label"] for q in examples), 2)
        self.assertEqual({q["action"] for q in examples}, {"starts", "stops"})
        self.assertEqual(len({q["event_id"] for q in examples}), 4)
        test_claims = {q["claim"] for q in self.manifest["queries"] if q["split"] == "test"}
        for query in examples:
            self.assertEqual(query["split"], "tuning")
            self.assertNotIn(query["claim"], test_claims)
        text = pv.few_shot_system(self.manifest)
        for query in examples:
            self.assertIn(query["claim"], text)
            self.assertIn(f"Answer: {'Yes' if query['label'] else 'No'}", text)

    # ------------------------------------------------------------ notebook

    def test_notebook_code_compiles_and_has_no_placeholders(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        self.assertNotRegex(self.notebook_text, r"@[A-Z_]+@")
        compiled = 0
        for cell in self.notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            text = "".join(cell["source"])
            if text.lstrip().startswith("%"):
                continue
            compile(text, cell["id"], "exec")
            compiled += 1
        self.assertEqual(compiled, 6)

    def test_notebook_settings_default_to_a_safe_state(self):
        space = self.notebook_namespace()
        self.assertIs(space["START"], False)
        self.assertIs(space["RESUME"], False)
        self.assertEqual(space["CONDITIONS"], ["c0"])
        self.assertEqual(space["ZIP_SHA256"], self.zip_sha)
        self.assertEqual(space["VARIANTS_PACK_ID"], self.pack_id)
        self.assertEqual(set(space["VARIANTS"]), set(pv.CONDITIONS))
        self.assertEqual(space["VARIANTS"]["c0"]["prompt"], pv.PROMPT)
        self.assertEqual(space["VARIANTS"]["c3"]["prompt"], pv.PROMPT_PRECISE)
        self.assertEqual(space["VARIANTS"]["c4"]["system"], pv.few_shot_system(self.manifest))

    def test_notebook_helpers_unpack_the_zip(self):
        space = self.notebook_namespace()
        with tempfile.TemporaryDirectory() as folder:
            inputs = space["unpack"](self.zip_path, Path(folder) / "data", self.zip_sha, self.pack_id)
            self.assertEqual(len(inputs["queries"]), 376)
            self.assertEqual(len(inputs["videos"]), 358)
            self.assertEqual(len(list((Path(folder) / "data" / "videos").glob("*.mp4"))), 179)
            self.assertEqual(len(list((Path(folder) / "data" / "time_burn").glob("*.mp4"))), 179)
            with self.assertRaises(ValueError):
                space["unpack"](self.zip_path, Path(folder) / "bad", "0" * 64, self.pack_id)

    def test_notebook_has_no_test_scene_names_or_test_claims(self):
        for word in {video["scene"] for video in self.manifest["videos"]}:
            self.assertNotIn(word, self.notebook_text)
        for query in self.manifest["queries"]:
            if query["split"] == "test":
                self.assertNotIn(query["claim"], self.notebook_text)
                self.assertNotIn(query["query_id"], self.notebook_text)

    # ------------------------------------------------------------ the score files

    def test_fake_run_is_accepted_by_fresh_eval_for_every_condition(self):
        space = self.notebook_namespace()
        for cid in pv.CONDITION_ORDER:
            with self.subTest(condition=cid):
                data = self.fake_result(space, cid)
                scores, identity, run_id = import_model_results(self.manifest, data, pv.condition_label(cid))
                self.assertEqual(len(scores), 376)
                self.assertEqual(run_id, "0123456789ab")
                self.assertEqual(identity["variant"]["id"], cid)
                result = score(self.manifest, scores)
                self.assertEqual(result["test"]["pairs"], 148)
                self.assertIn("Fresh experiment: test", render(result, "test"))

    def test_incomplete_run_is_rejected(self):
        space = self.notebook_namespace()
        data = self.fake_result(space, "c0", complete=False)
        with self.assertRaises(ScoringError):
            import_model_results(self.manifest, data, "fps4")

    def test_wrong_condition_is_rejected(self):
        space = self.notebook_namespace()
        with self.assertRaises(ScoringError):
            import_model_results(self.manifest, self.fake_result(space, "c1"), "fps4")
        with self.assertRaises(ScoringError):
            import_model_results(self.manifest, self.fake_result(space, "c2"), "fps8")

    def test_result_from_another_pack_is_rejected(self):
        space = self.notebook_namespace()
        data = self.fake_result(space, "c0")
        data["identity"]["pack_id"] = "0" * 64
        with self.assertRaises(ScoringError):
            import_model_results(self.manifest, data, "fps4")

    def test_notebook_restore_reads_the_fake_run(self):
        space = self.notebook_namespace()
        data = self.fake_result(space, "c0")
        run_id, records = space["restore"](data, data["identity"], self.inputs)
        self.assertEqual(run_id, "0123456789ab")
        self.assertEqual(len(records), 376)

    # ------------------------------------------------------------ review fixes

    def code_cells(self):
        return ["".join(cell["source"]) for cell in self.notebook["cells"] if cell["cell_type"] == "code"]

    def run_cell(self):
        return next(text for text in self.code_cells() if "@torch.inference_mode()" in text)

    def load_cell(self):
        return next(text for text in self.code_cells() if "Qwen3VLForConditionalGeneration.from_pretrained" in text)

    def resume_scope(self, uploaded):
        """The settings and helpers, plus stubs, for the run cell up to the condition loop."""
        space = self.notebook_namespace()
        run = self.run_cell()
        prefix = run[:run.index("for cid in CONDITIONS:")]
        scope = dict(space)
        scope.update({
            "files": SimpleNamespace(upload=lambda: uploaded), "torch": FakeTorch,
            "transformers": SimpleNamespace(__version__=space["TRANSFORMERS"]),
            "accelerate": SimpleNamespace(__version__="1.0.0"), "av": SimpleNamespace(__version__="14.0.0"),
            "model": object(), "revision": "0" * 40, "YES": [1], "NO": [2], "RESUME": True,
            "inputs": self.inputs,
        })
        return scope, prefix

    def exec_prefix(self, scope, prefix):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(prefix, "run-prefix", "exec"), scope)
        return out.getvalue()

    def test_time_tokens_accept_one_two_and_three_decimals(self):
        space = self.notebook_namespace()
        prompt = ("frames <0.5 seconds> and <1.25 seconds>, a patch at <3.000 seconds>; "
                  "ignore <0.5 second> and <x seconds>")
        self.assertEqual(space["frame_times"](prompt), [0.5, 1.25, 3.0])

    def test_frame_count_is_hard_and_the_span_only_warns(self):
        space = self.notebook_namespace()
        good = [0.5 * i for i in range(8)]
        space["check_sampling"](16, good, 4, "prompt")
        with self.assertRaises(ValueError):
            space["check_sampling"](15, good, 4, "prompt")
        with self.assertRaises(ValueError):
            space["check_sampling"](16, good[:-1], 4, "prompt")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            space["check_sampling"](16, [0.25 * i for i in range(8)], 4, "prompt")
        self.assertIn("WARNING: time stamps look short", out.getvalue())

    def test_sampling_errors_show_the_prompt_tail(self):
        space = self.notebook_namespace()
        prompt = "A" * 100 + "B" * 300
        with self.assertRaises(ValueError) as caught:
            space["check_sampling"](16, [], 4, prompt)
        self.assertIn(prompt[-300:], str(caught.exception))

    def test_run_and_load_cells_have_the_review_guards(self):
        run, load = self.run_cell(), self.load_cell()
        self.assertIn('need("model" in globals(), "Run the Load the model cell first.")', run)
        self.assertIn("use_cache=False", run)
        self.assertIn("torch.cuda.empty_cache()", run)
        self.assertIn("processor.apply_chat_template(", run)
        self.assertIn('"type": "text", "text": variant["system"]', run)
        self.assertIn("attn_implementation='eager'", run)
        self.assertIn('need(DTYPE != "bfloat16" or torch.cuda.is_bf16_supported(), "this GPU has no bf16', load)
        self.assertNotIn("start a NEW run with DTYPE", self.notebook_text)
        self.assertNotIn('use "bfloat16"', self.notebook_text)

    def test_system_message_is_one_text_part_and_checked_on_the_real_path(self):
        run = self.run_cell()
        self.assertIn('{"role": "system", "content": [{"type": "text", "text": variant["system"]}]}', run)
        self.assertNotRegex(run, r'"role": "system", "content": (?!\[)')
        self.assertNotIn("system_content", run)
        helper = run[run.index("def messages_for"):run.index("@torch.inference_mode()")]
        self.assertIn('"type": "video"', helper)
        body = run[run.index("def check_few_shot"):run.index('if "runs" not in globals()')]
        self.assertIn("messages_for(query, variant)", body)
        self.assertIn("tokenize=True", body)
        self.assertIn("return_dict=True", body)
        self.assertIn('fps=variant["fps"]', body)
        self.assertIn('processor.tokenizer.decode(batch["input_ids"][0])', body)
        self.assertNotIn("tokenize=False", body)

    def test_each_condition_downloads_after_its_final_save(self):
        run = self.run_cell()
        final = run.rindex("save(checkpoint, identity, run_id, records, inputs)")
        after = run[final:]
        self.assertEqual(after.count("files.download(str(checkpoint))"), 1)
        self.assertLess(after.index("files.download(str(checkpoint))"), after.index("torch.cuda.empty_cache()"))

    def test_resume_restores_a_checkpoint_path(self):
        data = json.dumps(self.fake_result(self.notebook_namespace(), "c0")).encode()
        scope, prefix = self.resume_scope({"variants_c0_0123456789ab.json": data})
        self.exec_prefix(scope, prefix)
        self.assertEqual(scope["runs"]["c0"]["path"], Path("/content") / "variants_c0_0123456789ab.json")
        self.assertEqual(len(scope["runs"]["c0"]["records"]), 376)

    def test_resume_rejects_two_files_for_one_condition(self):
        data = json.dumps(self.fake_result(self.notebook_namespace(), "c0")).encode()
        scope, prefix = self.resume_scope({"old.json": data, "new.json": data})
        with self.assertRaises(ValueError) as caught:
            self.exec_prefix(scope, prefix)
        self.assertIn("two uploaded files for c0", str(caught.exception))

    def test_resume_warns_about_conditions_that_start_new_runs(self):
        scope, prefix = self.resume_scope({})
        out = self.exec_prefix(scope, prefix)
        self.assertIn("WARNING: these selected conditions start new runs: c0", out)

    # ------------------------------------------------------------ burning

    def test_burn_clip_stamps_a_changing_time(self):
        import cv2

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / "source.mp4"
            subprocess.run([str(pv.FFMPEG), "-y", "-loglevel", "error", "-f", "lavfi",
                            "-i", "testsrc=size=160x120:rate=24:duration=4", "-pix_fmt", "yuv420p", str(source)],
                           check=True)
            first, second = folder / "one.mp4", folder / "two.mp4"
            pv.burn_clip(source, first)
            pv.burn_clip(source, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            capture = cv2.VideoCapture(str(first))
            frames = []
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(frame)
            capture.release()
            self.assertEqual(len(frames), 96)
            self.assertFalse((frames[0][:40, :140] == frames[48][:40, :140]).all(),
                             "the corner text does not change with time")
            capture = cv2.VideoCapture(str(source))
            _, original = capture.read()
            capture.release()
            self.assertFalse((frames[0][:40, :140] == original[:40, :140]).all(), "the corner is unchanged")


if __name__ == "__main__":
    unittest.main(verbosity=2)
