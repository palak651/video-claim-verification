"""Tests for pack_unassisted.py. No model, GPU or network is used.

Run from video-claim-verification/:
    python -m unittest v2/unassisted/test_pack_unassisted.py -v
"""
import ast
import contextlib
import hashlib
import io
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pack_unassisted as pack  # noqa: E402

def scratch():
    """A temporary folder outside the repository."""
    return tempfile.TemporaryDirectory()


def make_scene(folder, name, video=b"video"):
    scene = Path(folder) / name
    scene.mkdir()
    (scene / pack.VIDEO).write_bytes(video + name.encode())
    (scene / pack.NAMES).write_text(json.dumps({"p": ["the person in the blue shirt", "person"]}), encoding="utf-8")
    # these must never be packed
    (scene / "boxes.json").write_text('{"objects": {"p": [[0, 0, 1, 1]]}}', encoding="utf-8")
    (scene / "facts.json").write_text('{"facts": [{"id": "x-00"}]}', encoding="utf-8")
    return scene


def code_sources(notebook):
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def cell_with(notebook, marker):
    """The source of the first code cell that contains marker."""
    return next(source for source in code_sources(notebook) if marker in source)


def definitions(notebook, names, space):
    """Compile only the named top-level functions from the notebook into space, and return them."""
    for source in code_sources(notebook):
        for node in ast.parse(without_magics(source)).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                exec(compile(ast.Module([node], []), node.name, "exec"), space)
    return {name: space[name] for name in names}


def without_magics(source):
    return "\n".join("" if line.lstrip().startswith(("%", "!")) else line for line in source.splitlines())


class BundleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = scratch()
        base = Path(cls.tmp.name)
        cls.scenes = base / "scenes"
        cls.scenes.mkdir()
        for name in ("s1", "s2", "s3"):
            make_scene(cls.scenes, name)
        cls.out, cls.out2 = base / "one", base / "two"
        cls.pack_id, cls.packed = pack.build(scenes=cls.scenes, done={"s3"}, out=cls.out)
        cls.pack_id2, _ = pack.build(scenes=cls.scenes, done={"s3"}, out=cls.out2)
        cls.zip_path = cls.out / pack.ZIP_NAME
        cls.notebook_path = cls.out / pack.NOTEBOOK_NAME
        with zipfile.ZipFile(cls.zip_path) as archive:
            cls.entries = archive.namelist()
            cls.names = {name: archive.read(name) for name in cls.entries}
        cls.notebook = json.loads(cls.notebook_path.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_only_the_unfinished_scenes_are_packed(self):
        self.assertEqual(self.packed, ["s1", "s2"])
        self.assertIn("scenes/s1/clay.mp4", self.entries)
        self.assertIn("scenes/s2/names.json", self.entries)
        self.assertNotIn("scenes/s3/clay.mp4", self.entries)

    def test_code_is_included(self):
        self.assertEqual({name for name in self.entries if name.startswith("code/")},
                         {f"code/{name}" for name in pack.CODE})

    def test_no_hand_boxes_or_labels(self):
        for name in self.entries:
            self.assertFalse(name.endswith(("boxes.json", "facts.json")), name)
            self.assertNotIn("marks", name)
            if name.startswith("scenes/"):
                self.assertIn(Path(name).name, {pack.VIDEO, pack.NAMES}, name)
        # names.json is copied unchanged: it holds object names and kinds, nothing else
        self.assertEqual(json.loads(self.names["scenes/s1/names.json"].decode()),
                         json.loads((self.scenes / "s1/names.json").read_text(encoding="utf-8")))

    def test_zip_is_reproducible(self):
        self.assertEqual(self.zip_path.read_bytes(), (self.out2 / pack.ZIP_NAME).read_bytes())
        self.assertEqual(self.notebook_path.read_bytes(), (self.out2 / pack.NOTEBOOK_NAME).read_bytes())

    def test_notebook_knows_this_zip(self):
        self.assertEqual(self.pack_id, hashlib.sha256(self.zip_path.read_bytes()).hexdigest())
        self.assertEqual(self.pack_id, self.pack_id2)
        self.assertIn(f'PACK_ID = "{self.pack_id}"', "\n".join(code_sources(self.notebook)))

    def test_notebook_code_cells_compile(self):
        sources = code_sources(self.notebook)
        self.assertTrue(sources)
        for number, source in enumerate(sources):
            compile(without_magics(source), f"cell-{number}", "exec")

    def test_notebook_checks_gpu_and_uploads(self):
        text = "\n".join(code_sources(self.notebook))
        self.assertIn("torch.cuda.is_available()", text)
        self.assertIn("files.upload()", text)
        self.assertIn(f"ultralytics=={pack.ULTRALYTICS}", text)

    def test_the_notebook_setup_cell_lists_the_packed_scenes(self):
        source = next(text for text in code_sources(self.notebook) if "SCENES = sorted(" in text)
        work = Path(self.tmp.name) / "unzipped"
        with zipfile.ZipFile(self.zip_path) as archive:
            archive.extractall(work)
        cwd, path = os.getcwd(), list(sys.path)
        try:
            space = {"work": work, "Path": Path}
            exec(compile(source, "setup", "exec"), space)
        finally:
            os.chdir(cwd)
            sys.path[:] = path
        self.assertEqual(space["SCENES"], self.packed)

    def test_the_packed_code_imports(self):
        code = Path(self.tmp.name) / "unzipped" / "code"
        with zipfile.ZipFile(self.zip_path) as archive:
            archive.extractall(code.parent)
        done = subprocess.run([sys.executable, "-c", "import unassisted, track_clay, track_objects, project_boxes"],
                              cwd=code, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])

    # ------------------------------------------------------------ the notebook's own logic, run with fakes

    def test_a_half_written_scene_file_is_not_saved(self):
        saved = definitions(self.notebook, {"saved"}, {"json": json, "Path": Path})["saved"]
        path = Path(self.tmp.name) / "scene.json"
        self.assertFalse(saved(path))                      # missing
        path.write_text('{"scene": "a"}', encoding="utf-8")
        self.assertTrue(saved(path))
        path.write_text('{"scene": ', encoding="utf-8")   # stopped write
        self.assertFalse(saved(path))

    def test_a_blocked_download_does_not_raise(self):
        class FakeFiles:
            def __init__(self, error=None):
                self.error, self.downloaded = error, []

            def download(self, path):
                if self.error:
                    raise RuntimeError(self.error)
                self.downloaded.append(path)

        runs = Path(self.tmp.name) / "pack-runs"
        runs.mkdir()
        (runs / "a.json").write_text("{}", encoding="utf-8")
        for error in (None, "blocked"):
            files = FakeFiles(error)
            pack = definitions(self.notebook, {"pack"},
                               {"RUNS": runs, "shutil": shutil, "files": files, "Path": Path})["pack"]
            destination = Path(self.tmp.name) / f"out-{error}.zip"
            self.assertEqual(pack(destination), destination)
            self.assertTrue(destination.is_file())
            self.assertEqual(files.downloaded, [] if error else [str(destination)])

    def test_the_run_cell_continues_after_a_failed_scene(self):
        base = Path(self.tmp.name) / "run-cell"
        runs = base / "runs"
        runs.mkdir(parents=True)
        started = []

        class FakeChild:
            def __init__(self, scene):
                self.scene, self.stdout = scene, []

            def wait(self):
                if self.scene == "a":
                    (runs / "a.json").write_text(json.dumps({"scene": "a"}), encoding="utf-8")
                    return 0
                if self.scene == "b":
                    return 1                               # a crash: no file
                (runs / "c.json").write_text("{half", encoding="utf-8")
                return 0                                    # a stopped write

        class FakeSubprocess:
            PIPE, STDOUT = subprocess.PIPE, subprocess.STDOUT

            @staticmethod
            def Popen(command, **kwargs):
                started.append(command[-1])
                return FakeChild(command[-1])

        class FakeShutil:
            made = []

            @classmethod
            def make_archive(cls, base_name, kind, root, folder):
                cls.made.append((base_name, kind, root, folder))
                return base_name + ".zip"

        class FakeFiles:
            downloaded = []

            @classmethod
            def download(cls, path):
                cls.downloaded.append(path)

        clock = time

        class FakeTime:
            now = 0.0

            @classmethod
            def time(cls):
                cls.now += 1.0
                return cls.now

            strftime = staticmethod(clock.strftime)

        space = {"sys": sys, "work": base / "work", "RUNS": runs, "SCENES": ["a", "b", "c"],
                 "subprocess": FakeSubprocess, "time": FakeTime, "statistics": statistics,
                 "json": json, "Path": Path, "shutil": FakeShutil, "files": FakeFiles}
        source = cell_with(self.notebook, "COMMAND = [sys.executable")
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source, "run-cell", "exec"), space)
        self.assertEqual(started, ["a", "b", "c"])           # every scene was tried
        self.assertEqual(space["failed"], ["b", "c"])
        self.assertEqual(sorted(path.name for path in runs.glob("*.json")), ["a.json"])
        self.assertEqual(len(FakeFiles.downloaded), 1)        # the final pack still ran
        self.assertTrue(FakeFiles.downloaded[0].endswith("Unassisted-Runs.zip"))

    def test_the_notebook_keeps_runs_and_checks_the_zip(self):
        upload = cell_with(self.notebook, "PACK_ID =")
        self.assertIn("for part in (\"code\", \"scenes\")", upload)
        self.assertNotIn("shutil.rmtree(work, ignore_errors=True)", upload)
        self.assertIn("\"..\" in Path(name).parts", upload)
        resume = cell_with(self.notebook, "RESUME = False")
        self.assertIn("json.loads(archive.read(member))", resume)
        setup = cell_with(self.notebook, "SCENES = sorted(")
        self.assertIn("assert SCENES", setup)
        weights = cell_with(self.notebook, "WEIGHTS = ((YOLO")
        self.assertIn("unlink(missing_ok=True)", weights)
        install = cell_with(self.notebook, "%pip install")
        self.assertIn("ultralytics==", install)
        self.assertIn("installed(\"torch\")", install)


class RealScenesTest(unittest.TestCase):
    def test_the_two_saved_scenes_are_left_out(self):
        done = pack.saved_scenes(pack.RUNS)
        folders = pack.scene_folders(pack.SCENES, done)
        names = [folder.name for folder in folders]
        self.assertEqual(names, sorted(names))
        for scene in done & {path.name for path in pack.SCENES.glob("*")}:
            self.assertNotIn(scene, names)
        self.assertEqual(len(names), len(list(pack.SCENES.glob("*/boxes.json"))) - len(done))


if __name__ == "__main__":
    unittest.main()
