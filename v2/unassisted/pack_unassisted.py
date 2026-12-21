"""Pack the unassisted tracker run for Google Colab. Nothing is uploaded and no model is run here.

    python v2/unassisted/pack_unassisted.py
        v2/bundles/Unassisted-Inputs.zip   the 38 clips not done yet, names.json for each, and the code
        v2/bundles/Unassisted-Run.ipynb    the notebook that runs YOLO + colour assignment + SAM 2.1 tiny on a T4

The zip holds no hand boxes (boxes.json), no facts (facts.json) and no marks: the point of this run is
to start from YOLO detections only. Scenes that already have a saved result in runs/ or downloads/ are
left out. The same inputs give the same two files (fixed zip dates and order).
"""
import hashlib
import json
import os
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
ROOT = V2.parent
BUNDLES = V2 / "bundles"
SCENES = ROOT / "photoreal/scenes"
RUNS = HERE / "runs"
DOWNLOADS = HERE / "downloads"

ZIP_NAME, NOTEBOOK_NAME = "Unassisted-Inputs.zip", "Unassisted-Run.ipynb"
ULTRALYTICS = "8.4.239"  # the version the two pilot scenes ran with
CODE = ("unassisted.py", "track_clay.py", "track_objects.py", "project_boxes.py")
VIDEO, NAMES = "clay.mp4", "names.json"


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def saved_scenes(*folders):
    """Scene names that already have a result file in these folders."""
    return {path.stem for folder in folders for path in Path(folder).glob("*.json")}


def scene_folders(scenes=SCENES, done=()):
    """Scene folders with a video and names.json, sorted, minus the scenes already done."""
    done = set(done)
    folders = sorted(path for path in Path(scenes).glob("*")
                     if (path / VIDEO).is_file() and (path / NAMES).is_file())
    return [path for path in folders if path.name not in done]


def code_files(here=HERE, root=ROOT):
    """{name in zip: local path}: unassisted.py from here, the v1 modules from the project root."""
    return {f"code/{name}": (here / name if (here / name).is_file() else root / name) for name in CODE}


def entries(folders, code):
    """{name in zip: local path} for the code and each scene's video and names."""
    files = dict(code)
    for scene in folders:
        files[f"scenes/{scene.name}/{VIDEO}"] = scene / VIDEO
        files[f"scenes/{scene.name}/{NAMES}"] = scene / NAMES
    return files


def write_zip(path, files):
    """Fixed order and dates, so the bytes are reproducible."""
    path = Path(path)
    partial = path.with_name(path.name + ".part")
    with zipfile.ZipFile(partial, "w") as archive:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system, info.external_attr = 3, 0o100644 << 16
            archive.writestr(info, Path(files[name]).read_bytes(), compress_type=zipfile.ZIP_STORED)
    os.replace(partial, path)


# ---------------------------------------------------------------- notebook text

INTRO = """# Unassisted tracker run (Google Colab, T4)

YOLO finds each named object in the clip, a colour rule assigns it to its name, and SAM 2.1 tiny follows it. No hand boxes are used. One JSON per scene is saved, so a stopped run continues where it stopped, and one failing scene does not stop the others.

Before running:

1. **Runtime > Change runtime type > T4 GPU** (free tier).
2. **Runtime > Run all**, or run the cells from the top one by one.
3. When asked, upload `Unassisted-Inputs.zip`. It was built together with this notebook, and another zip is refused.
4. Results download every few scenes and at the end. Allow several downloads if the browser asks. Keep this tab open.

The settings are in code cells under these headings: `## 3. Get the inputs` (`USE_DRIVE`, `DRIVE_ZIP`), `## 6. Optional: continue an earlier run` (`RESUME`) and `## 7. Run the scenes` (`COMMAND`, `BATCH`).

If the session stops: open the notebook again, run the cells from the top, and in the optional cell set `RESUME = True` and upload the newest runs zip. Scenes that already have a saved JSON are skipped.
"""

GPU_NOTE = """## 1. Check the GPU"""

GPU = """import torch

assert torch.cuda.is_available(), "no GPU: Runtime > Change runtime type > T4 GPU, then Runtime > Restart session and run all"
print(torch.cuda.get_device_name(0), "| torch", torch.__version__)"""

INSTALL_NOTE = f"""## 2. Install the packages

The Ultralytics version is pinned to the one the pilot ran with ({ULTRALYTICS}). It needs torch>=1.8.0, so pip normally keeps Colab's torch. If pip also changes torch, torchvision or numpy, Colab asks to restart the session: do it, then **Runtime > Run all** again."""

INSTALL = f"""%pip install -q ultralytics=={ULTRALYTICS} lap psutil
from importlib.metadata import version


def installed(name):
    try:
        return version(name)
    except Exception:
        return "missing"


print("installed: ultralytics", installed("ultralytics"), "| torch", installed("torch"),
      "| torchvision", installed("torchvision"))
print("If torch or torchvision differs from the version printed in cell 1, "
      "Runtime > Restart session, then Runtime > Run all again.")"""

UPLOAD_NOTE = """## 3. Get the inputs

Upload `Unassisted-Inputs.zip` from your computer, or put it in your Google Drive and set `USE_DRIVE = True` below. The zip is checked against this notebook before anything runs. Re-running this cell keeps the saved results in `/content/run/runs`."""

UPLOAD = """from google.colab import files
import hashlib, shutil, zipfile
from pathlib import Path

PACK_ID = "@PACK_ID@"    # sha256 of Unassisted-Inputs.zip, written by v2/unassisted/pack_unassisted.py
USE_DRIVE = False        # True: read the zip from Google Drive instead of uploading it
DRIVE_ZIP = "/content/drive/MyDrive/Unassisted-Inputs.zip"

if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    zip_path = Path(DRIVE_ZIP)
    assert zip_path.is_file(), f"put Unassisted-Inputs.zip at {DRIVE_ZIP}"
else:
    uploaded = files.upload()          # choose Unassisted-Inputs.zip
    assert len(uploaded) == 1, "choose exactly one file"
    name, data = next(iter(uploaded.items()))
    zip_path = Path("/content") / name
    zip_path.write_bytes(data)

assert hashlib.sha256(zip_path.read_bytes()).hexdigest() == PACK_ID, \\
    "this is not the zip built with this notebook: use the Unassisted-Inputs.zip from the same folder"

work = Path("/content/run")
work.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(zip_path) as archive:
    names = archive.namelist()
    assert len(names) == len(set(names)), "the zip repeats a file"
    assert all(name.startswith(("code/", "scenes/")) for name in names), "unexpected file in the zip"
    assert not any(".." in Path(name).parts or name.startswith("/") for name in names), "unsafe path in the zip"
    for part in ("code", "scenes"):   # replace the inputs, but keep runs/ and the weights from this session
        shutil.rmtree(work / part, ignore_errors=True)
    archive.extractall(work)
print(len(names), "files unpacked to", work)"""

SETUP_NOTE = """## 4. Set up the run folder"""

SETUP = """import os, statistics, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(work / "code"))
os.chdir(work)                 # the weight names below are relative to this folder
RUNS = Path("runs")
RUNS.mkdir(exist_ok=True)
SCENES = sorted(path.name for path in Path("scenes").iterdir() if (path / "clay.mp4").is_file())
assert SCENES, "the zip holds no scenes"
print(len(SCENES), "scenes:", ", ".join(SCENES))"""

WEIGHTS_NOTE = """## 5. Download the weights

The Ultralytics package downloads them from its own release page: `yolo11n.pt` counts people and objects, `yolo11s.pt` draws the start boxes, `sam2.1_t.pt` follows them."""

WEIGHTS = """from ultralytics import SAM, YOLO

WEIGHTS = ((YOLO, "yolo11n.pt"), (YOLO, "yolo11s.pt"), (SAM, "sam2.1_t.pt"))
for loader, name in WEIGHTS:
    try:
        loader(name)              # downloads the file into this folder when it is missing
    except Exception:
        Path(name).unlink(missing_ok=True)   # a half download is not a model: fetch it again
        loader(name)
assert all(Path(name).is_file() and Path(name).stat().st_size > 0 for _, name in WEIGHTS), "a weight is missing"
print("weights ready")"""

RESUME_NOTE = """## 6. Optional: continue an earlier run

Skip this cell the first time. After a stopped session, set `RESUME = True` and upload the newest `Unassisted-Runs.zip`; its scene files are restored and skipped below."""

RESUME = """import io

RESUME = False
if RESUME:
    earlier = files.upload()           # choose an earlier Unassisted-Runs.zip
    name, data = next(iter(earlier.items()))
    restored = skipped = 0
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in archive.namelist():
            if member.startswith("runs/") and member.endswith(".json"):
                try:
                    record = json.loads(archive.read(member))
                except ValueError:       # a half-written member is not a result
                    skipped += 1
                    continue
                (RUNS / Path(member).name).write_text(json.dumps(record), encoding="utf-8")
                restored += 1
    print(restored, "scene files restored,", skipped, "unreadable ones skipped;",
          len(list(RUNS.glob("*.json"))), "scenes will be skipped")"""

RUN_NOTE = """## 7. Run the scenes

Each scene runs in its own process: a failure is logged and the next scene still runs, and a scene with a saved JSON is never run again. The settings are the ones the two pilot scenes used (SAM picture size 384, assignment window 48 frames), except that everything runs on the GPU.

`COMMAND` below is the only place to change a setting. Leave the weight names as they are: they are the files cell 5 downloads. `BATCH` is the number of scenes between two downloads.

Runtime is an estimate, not a measurement: the CPU pilot took 423 s and 484 s per scene on a laptop, and a free T4 is much faster for SAM, so expect roughly 20 to 50 minutes for the 38 scenes."""

RUN = """COMMAND = [sys.executable, "-u", "code/unassisted.py",
           "--scenes", str(work / "scenes"), "--out", str(RUNS.resolve()),
           "--yolo", "yolo11n.pt", "--assign-yolo", "yolo11s.pt", "--sam", "sam2.1_t.pt",
           "--size", "384", "--window", "48", "--device", "cuda:0"]
BATCH = 5                 # scenes between two downloads


def saved(path):
    \"\"\"True when the scene file is complete JSON (a stopped write must not count as done).\"\"\"
    try:
        json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return True


def pack(destination=Path("/content/Unassisted-Runs.zip")):
    \"\"\"Zip the saved scene files and download them. A blocked download never stops the run.\"\"\"
    shutil.make_archive(str(destination.with_suffix("")), "zip", RUNS.parent, RUNS.name)
    try:
        files.download(str(destination))
    except Exception as error:
        print(f"!! the download failed ({error}); the zip is at {destination}", flush=True)
    return destination


done = {path.stem for path in RUNS.glob("*.json") if saved(path)}
todo = [scene for scene in SCENES if scene not in done]
print(f"{len(done)} scenes already saved, {len(todo)} to run", flush=True)
times, failed, started = [], [], time.time()
try:
    for number, scene in enumerate(todo, 1):
        began = time.time()
        child = subprocess.Popen(COMMAND + ["--only", scene], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in child.stdout:      # Colab does not show a child's output, so print it here
            print(line, end="", flush=True)
        code = child.wait()
        path = RUNS / f"{scene}.json"
        if not saved(path):
            failed.append(scene)
            path.unlink(missing_ok=True)   # a half-written file must not be skipped next time
            print(f"!! {scene}: no complete result (exit code {code}); the next scene still runs", flush=True)
            continue
        if code != 0:
            print(f"!! {scene}: the result was saved but the process exited with code {code}", flush=True)
        times.append(time.time() - began)
        left = statistics.mean(times) * (len(todo) - number)
        print(f"--- {number}/{len(todo)} this session: {statistics.mean(times):.0f} s per scene, "
              f"about {left / 60:.0f} min left", flush=True)
        if number % BATCH == 0 and number < len(todo):
            pack()
            print(f"partial results downloaded ({number} scenes this session)", flush=True)
finally:
    if list(RUNS.glob("*.json")):  # also after a stop or an error, so finished scenes are never lost
        pack()
print(f"this session: {len(list(RUNS.glob('*.json')))} of {len(SCENES)} scenes saved in "
      f"{time.time() - started:.0f} s, {len(failed)} failed" + (f": {', '.join(failed)}" if failed else ""))"""

FINISH_NOTE = """## 8. What you have

Each `Unassisted-Runs.zip` holds `runs/<scene>.json`, one file per finished scene. Keep them all; the newest zip has every scene, the earlier ones are spare copies.

On your own computer, unzip the newest file and put its `runs/*.json` into `v2/unassisted/downloads/`, then run

```
python v2/unassisted/score_unassisted.py
```

It merges them with the local pilot scenes and writes `v2/unassisted/unassisted.md` and `tracker_unassisted.json`. The tables show scheme A (the assisted v1 limits) and scheme B (limits from the unassisted answers on all ten tuning scenes, once they are present)."""

FINISH = """files_saved = sorted(path for path in RUNS.glob("*.json") if saved(path))
print(len(files_saved), "scene files:", ", ".join(path.stem for path in files_saved))"""


def notebook(pack_id):
    """The notebook as a dict, with the zip hash inside so the two files must travel together."""
    cells = []
    for kind, text in (("markdown", INTRO), ("markdown", GPU_NOTE), ("code", GPU),
                       ("markdown", INSTALL_NOTE), ("code", INSTALL),
                       ("markdown", UPLOAD_NOTE), ("code", UPLOAD.replace("@PACK_ID@", pack_id)),
                       ("markdown", SETUP_NOTE), ("code", SETUP),
                       ("markdown", WEIGHTS_NOTE), ("code", WEIGHTS),
                       ("markdown", RESUME_NOTE), ("code", RESUME),
                       ("markdown", RUN_NOTE), ("code", RUN),
                       ("markdown", FINISH_NOTE), ("code", FINISH)):
        cell = {"cell_type": kind, "id": f"cell-{len(cells):02d}", "metadata": {},
                "source": text.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}}}


def build(scenes=SCENES, done=None, out=BUNDLES, code=None):
    """Write the zip and the notebook. Returns (pack id, scene names packed)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if done is None:
        done = saved_scenes(RUNS, DOWNLOADS)
    folders = scene_folders(scenes, done)
    write_zip(out / ZIP_NAME, entries(folders, code or code_files()))
    pack_id = file_sha256(out / ZIP_NAME)
    (out / NOTEBOOK_NAME).write_text(json.dumps(notebook(pack_id), indent=1) + "\n",
                                    encoding="utf-8", newline="\n")
    return pack_id, [scene.name for scene in folders]


def main():
    # remove older outputs first, so a failed build cannot leave a stale pair that looks current
    for name in (ZIP_NAME, NOTEBOOK_NAME):
        (BUNDLES / name).unlink(missing_ok=True)
    pack_id, scenes = build()
    print(f"Written: v2/bundles/{ZIP_NAME} and v2/bundles/{NOTEBOOK_NAME}")
    print(f"pack {pack_id[:16]}: {len(scenes)} scenes, no hand boxes. "
          "Nothing was uploaded; no model was run.")


if __name__ == "__main__":
    main()
