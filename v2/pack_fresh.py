"""Write the two files for the optional Colab run. Nothing is uploaded and no model is run here.

    python v2/pack_fresh.py
        v2/bundles/Timing-Inputs.zip   the clips under opaque names, and for each question only (video, sentence)
        v2/bundles/Timing-Run.ipynb    the notebook that asks Qwen3-VL-4B-Instruct the questions

Labels, splits, scenes, times and original names stay on this computer. The opaque names are derived from the
whole manifest, so scoring rebuilds them and no key file is needed. The same input gives the same two files.
"""
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path

from fresh_eval import MANIFEST, ScoringError, fingerprint, load_manifest, need

V2 = Path(__file__).resolve().parent
ROOT = V2.parent
BUNDLES = V2 / "bundles"
ZIP_NAME, NOTEBOOK_NAME = "Timing-Inputs.zip", "Timing-Run.ipynb"

INPUTS_SCHEMA = "fresh-inputs-1"
RESULTS_SCHEMA = "fresh-results-1"
MODEL = "Qwen/Qwen3-VL-4B-Instruct"
TRANSFORMERS = "4.57.1"
CONDITIONS = {"fps4": 4, "fps8": 8}
CLIP_SECONDS = 4
PROMPT = ("Statement about this video: {claim}\n"
          "Does the video match this statement? Answer with one word: Yes or No.")


def expected_frames(sample_fps):
    return CLIP_SECONDS * sample_fps


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def blind_spec(manifest):
    """(inputs for the model, {opaque query id: manifest query_id}). Pure function of the manifest."""
    salt = fingerprint(["blind", manifest])

    def opaque(kind, name):
        return hashlib.sha256(f"{salt}|{kind}|{name}".encode("utf-8")).hexdigest()[:16]

    videos, names = [], {}
    for video in manifest["videos"]:
        need(re.fullmatch(r"[0-9a-f]{64}", str(video.get("sha256", ""))) and video.get("bytes", 0) > 0,
             f"{video['video_id']}: the manifest has no clip hash; run python v2/make_controls.py")
        need(video["frames"] == CLIP_SECONDS * video["fps"], f"{video['video_id']}: not a {CLIP_SECONDS} s clip")
        blind = opaque("video", video["video_id"])
        names[video["video_id"]] = blind
        videos.append({"id": blind, "file": f"videos/{blind}.mp4", "sha256": video["sha256"],
                       "bytes": video["bytes"]})
    queries, mapping = [], {}
    for query in manifest["queries"]:
        need(query["video_id"] in names, f"{query['query_id']}: unknown video")
        blind = opaque("query", query["query_id"])
        mapping[blind] = query["query_id"]
        queries.append({"query_id": blind, "video_id": names[query["video_id"]], "claim": query["claim"]})
    need(len(mapping) == len(manifest["queries"]) and len(set(names.values())) == len(manifest["videos"]),
         "opaque names collide")
    inputs = {"schema": INPUTS_SCHEMA, "videos": sorted(videos, key=lambda v: v["id"]),
              "queries": sorted(queries, key=lambda q: q["query_id"])}
    inputs["pack_id"] = fingerprint(inputs)
    return inputs, mapping


def approved_clips(manifest, fresh, root):
    """{manifest video_id: path}. Fails if a clip or its source is missing or changed."""
    fresh, root = Path(fresh), Path(root)
    clips, sources = {}, {}
    for video in manifest["videos"]:
        name = video["video_id"]
        need(video["path"] == f"clips/{name}.mp4" and re.fullmatch(r"\w+", name), f"{name}: unexpected clip path")
        clip = fresh / video["path"]
        need(clip.is_file() and clip.resolve().parent == (fresh / "clips").resolve(), f"{name}: clip missing")
        need(clip.stat().st_size == video["bytes"] and file_sha256(clip) == video["sha256"],
             f"{name}: clip differs from the manifest (stale)")
        source = video["source_path"]
        if source not in sources:
            need((root / source).is_file(), f"{name}: source video missing")
            sources[source] = file_sha256(root / source)
        need(sources[source] == video["source_sha256"], f"{name}: source video changed since the clips were cut")
        clips[name] = clip
    return clips


def write_zip(path, inputs, files):
    """files: {name in zip: local path}. Fixed order and dates, so the bytes are reproducible."""
    entries = [("inputs.json", (json.dumps(inputs, indent=1) + "\n").encode("utf-8"))]
    entries += [(name, Path(files[name]).read_bytes()) for name in sorted(files)]
    partial = path.with_name(path.name + ".part")
    with zipfile.ZipFile(partial, "w") as archive:
        for name, data in entries:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system, info.external_attr = 3, 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_STORED)
    os.replace(partial, path)


# ---------------------------------------------------------------- notebook text

INTRO = f"""# Timing run: does the video change the answer?

**Status: this notebook has not been run on a GPU.** If a cell fails, keep the message; do not edit the checks away.

One model, `{MODEL}`, is asked one sentence about one short video at a time. No labels are in this notebook or in
the zip. Scoring happens later on your own computer.

1. **Runtime > Change runtime type > T4 GPU** (free tier).
2. Run the cells from the top. In **Settings**, set `START = True` when you are ready for the model download and run.
3. Upload `Timing-Inputs.zip` when asked. It must be the zip built together with this notebook.
4. Partial result files download every 100 questions, and the full one at the end. Allow multiple downloads if the
   browser asks. Keep the tab open.

**If the session stops:** open this notebook again, set `START = True` and `RESUME = True`, run from the top, and
upload the newest `timing_....json` when asked. A run can only continue with the same model revision, settings,
library versions and GPU type; otherwise start a new run.

Do not use a shared notebook or mount a drive. The result files are yours to keep private.
"""

INSTALL = f"""%pip install -q "transformers=={TRANSFORMERS}" accelerate av"""

SETTINGS_NOTE = """## Settings

Change only `START`, `RESUME` and, for the optional second run, `SAMPLE_FPS` and `REVISION`.

- First run: `SAMPLE_FPS = 4` (16 frames per 4 s video).
- Optional later run: `SAMPLE_FPS = 8` (32 frames), with `REVISION` set to the revision printed by the first run and
  everything else unchanged. It is a separate run with its own result file.
"""

SETTINGS = """START = False        # set to True to download the model and run it on the GPU
RESUME = False       # set to True to continue from a downloaded timing_....json
SAMPLE_FPS = 4       # 4 (default) or 8
REVISION = ""        # model commit; empty takes the current one and records it
SEED = 0
DTYPE = "float16"    # use "bfloat16" for a NEW run only if the model returns NaN

MODEL = @MODEL@
PROMPT = @PROMPT@
PACK_ID = @PACK_ID@
ZIP_SHA256 = @ZIP_SHA256@
TRANSFORMERS = @TRANSFORMERS@
RESULTS_SCHEMA = @RESULTS_SCHEMA@
CLIP_SECONDS = @CLIP_SECONDS@
assert SAMPLE_FPS in (4, 8), "SAMPLE_FPS must be 4 or 8"
CONDITION = f"fps{SAMPLE_FPS}"
"""

HELPERS = r'''# Checks used below. Standard library only.
import hashlib, json, math, os, re, tempfile, zipfile
from pathlib import Path


def need(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def unpack(zip_path, folder, zip_sha256, pack_id):
    """Check the zip, then write only the expected files into folder. Returns the inputs."""
    zip_path, folder = Path(zip_path), Path(folder)
    need(hashlib.sha256(zip_path.read_bytes()).hexdigest() == zip_sha256,
         "this is not the zip built with this notebook")
    with zipfile.ZipFile(zip_path) as archive:
        names = [item.filename for item in archive.infolist()]
        need(len(names) == len(set(names)), "the zip repeats a name")
        need(all(re.fullmatch(r"inputs\.json|videos/[0-9a-f]{16}\.mp4", n) for n in names), "unexpected file in zip")
        need(sum(item.file_size for item in archive.infolist()) < 2_000_000_000, "the zip is too large")
        inputs = json.loads(archive.read("inputs.json"))
        body = {k: v for k, v in inputs.items() if k != "pack_id"}
        need(inputs["pack_id"] == pack_id == canonical_sha(body), "inputs do not match this notebook")
        need(set(names) == {"inputs.json"} | {v["file"] for v in inputs["videos"]}, "videos missing or extra")
        (folder / "videos").mkdir(parents=True, exist_ok=True)
        for video in inputs["videos"]:
            need(video["file"] == f"videos/{video['id']}.mp4", "unexpected video name")
            data = archive.read(video["file"])
            need(len(data) == video["bytes"] and hashlib.sha256(data).hexdigest() == video["sha256"],
                 "a video is damaged")
            (folder / video["file"]).write_bytes(data)
    known = {v["id"] for v in inputs["videos"]}
    need(all(q["video_id"] in known for q in inputs["queries"]), "a question has no video")
    return inputs


def check_sampling(frames, times, sample_fps):
    """frames: number the model received. times: the time stamps written into its prompt."""
    need(frames == CLIP_SECONDS * sample_fps,
         f"the model sees {frames} frames instead of {CLIP_SECONDS * sample_fps}: the sampling rate was not used")
    need(len(times) == frames // 2 and all(a < b for a, b in zip(times, times[1:])),
         f"unexpected time stamps in the prompt: {times}")
    need(0 <= times[0] < 0.6 and CLIP_SECONDS - 1 < times[-1] < CLIP_SECONDS,
         f"time stamps do not span the clip: {times}")


def restore(data, identity, inputs):
    """(run_id, {query_id: record}) from an earlier result file of the very same run settings."""
    need(data.get("schema") == RESULTS_SCHEMA, "not a result file")
    differing = sorted(k for k in set(identity) | set(data["identity"]) if identity.get(k) != data["identity"].get(k))
    need(not differing, f"cannot mix runs, these differ: {differing}")
    videos = {v["id"]: v for v in inputs["videos"]}
    queries = {q["query_id"]: q for q in inputs["queries"]}
    records = {}
    for record in data["records"]:
        key = record["query_id"]
        need(key in queries and key not in records, "unknown or repeated question in the result file")
        video = videos[queries[key]["video_id"]]
        need(record["video_id"] == video["id"] and record["video_sha256"] == video["sha256"],
             "a record belongs to another video")
        need(record["frames"] == CLIP_SECONDS * identity["sample_fps"], "a record has the wrong frame count")
        need(math.isfinite(record["yes_score"]) and 0 <= record["yes_score"] <= 1, "a stored score is invalid")
        records[key] = record
    return data["run_id"], records


def save(path, identity, run_id, records, inputs):
    order = [q["query_id"] for q in inputs["queries"]]
    data = {"schema": RESULTS_SCHEMA, "run_id": run_id, "identity": identity,
            "complete": len(records) == len(order),
            "model_seconds": round(sum(r.get("seconds", 0) for r in records.values()), 1),
            "records": [records[k] for k in order if k in records]}
    partial = Path(str(path) + ".part")
    partial.write_text(json.dumps(data, indent=1, allow_nan=False))
    os.replace(partial, path)
'''

UPLOAD_NOTE = """## Upload the inputs

Pick `Timing-Inputs.zip`. It goes to your own temporary Colab machine and is checked before use."""

UPLOAD = """from google.colab import files

uploaded = files.upload()
need(len(uploaded) == 1, "choose exactly one file: Timing-Inputs.zip")
folder = Path(tempfile.mkdtemp(prefix="timing_", dir="/content"))
zip_path = folder / "inputs.zip"
zip_path.write_bytes(next(iter(uploaded.values())))
inputs = unpack(zip_path, folder / "data", ZIP_SHA256, PACK_ID)
print(len(inputs["videos"]), "videos,", len(inputs["queries"]), "questions")"""

LOAD_NOTE = """## Load the model

This downloads the model weights from Hugging Face into the Colab machine. It runs only when `START = True`."""

LOAD = """need(START, "Set START = True in the Settings cell, run that cell, then run this one.")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
import random
import accelerate, av, torch, transformers
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

need(torch.cuda.is_available(), "no GPU: Runtime > Change runtime type > T4 GPU")
need(transformers.__version__ == TRANSFORMERS,
     f"transformers {transformers.__version__} is loaded: Runtime > Restart session, then run from the top")
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

revision = REVISION or HfApi().model_info(MODEL).sha
need(re.fullmatch(r"[0-9a-f]{40}", revision), "REVISION must be a full 40-character commit")
snapshot = snapshot_download(MODEL, revision=revision)
processor = AutoProcessor.from_pretrained(snapshot)
model = Qwen3VLForConditionalGeneration.from_pretrained(snapshot, dtype=getattr(torch, DTYPE), device_map="cuda:0",
                                                        attn_implementation="sdpa").eval()


def answer_ids(word):
    found = []
    for spelling in (word, word.lower(), " " + word, " " + word.lower()):
        ids = processor.tokenizer.encode(spelling, add_special_tokens=False)
        if len(ids) == 1 and processor.tokenizer.decode(ids).strip().lower() == word.lower():
            found += [i for i in ids if i not in found]
    need(processor.tokenizer.encode(word, add_special_tokens=False)[0] in found, f"{word} is not a single token")
    return found


YES, NO = answer_ids("Yes"), answer_ids("No")
need(not set(YES) & set(NO), "Yes and No share a token")
identity = {"pack_id": PACK_ID, "model": MODEL, "revision": revision, "condition": CONDITION,
            "sample_fps": SAMPLE_FPS, "seed": SEED, "dtype": DTYPE, "attention": "sdpa", "prompt": PROMPT,
            "yes_ids": YES, "no_ids": NO, "transformers": transformers.__version__, "torch": torch.__version__,
            "accelerate": accelerate.__version__, "av": av.__version__, "gpu": torch.cuda.get_device_name(0)}
print("revision", revision)
print("Yes ids", YES, "No ids", NO, "|", identity["gpu"])"""

RUN_NOTE = """## Ask the questions

Each question is a fresh prompt with one video and one sentence. The frame count and the time stamps in the prompt
are checked for every question. The score is the unrounded share of Yes among the Yes and No tokens."""

RUN = r"""import time, uuid

videos = {v["id"]: v for v in inputs["videos"]}
run_id, records = uuid.uuid4().hex[:12], {}
if "state" in globals() and state[0] == identity:
    run_id, records = state[1], state[2]   # this cell was stopped and started again
elif RESUME:
    print("pick the newest timing_....json of the run to continue")
    previous = files.upload()
    need(len(previous) == 1, "choose exactly one result file")
    run_id, records = restore(json.loads(next(iter(previous.values()))), identity, inputs)
state = (identity, run_id, records)
checkpoint = Path("/content") / f"timing_{CONDITION}_{run_id}.json"


@torch.inference_mode()
def ask(query):
    video = videos[query["video_id"]]
    messages = [{"role": "user", "content": [
        {"type": "video", "video": str(folder / "data" / video["file"])},
        {"type": "text", "text": PROMPT.format(claim=query["claim"])}]}]
    batch = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                          return_tensors="pt", fps=SAMPLE_FPS)
    frames = int(batch["video_grid_thw"][0][0]) * 2
    prompt = processor.tokenizer.decode(batch["input_ids"][0])
    times = [float(t) for t in re.findall(r"<(\d+\.\d) seconds>", prompt)]
    check_sampling(frames, times, SAMPLE_FPS)
    logits = model(**batch.to(model.device)).logits[0, -1].float()
    value = float(torch.softmax(logits[YES + NO], 0)[:len(YES)].sum())
    need(math.isfinite(value), "the model returned NaN: start a NEW run with DTYPE = 'bfloat16'")
    return {"query_id": query["query_id"], "video_id": video["id"], "video_sha256": video["sha256"],
            "frames": frames, "frame_times": times, "yes_score": min(max(value, 0.0), 1.0)}


todo = [q for q in inputs["queries"] if q["query_id"] not in records]
total, start = len(inputs["queries"]), time.time()
print(f"run {run_id}: {len(records)} done, {len(todo)} to do")
for number, query in enumerate(todo, 1):
    began = time.time()
    record = ask(query)
    record["seconds"] = round(time.time() - began, 3)
    records[query["query_id"]] = record
    if number % 10 == 0 or number == len(todo):
        save(checkpoint, identity, run_id, records, inputs)
        print(f"{len(records)}/{total}  {time.time() - start:.0f} s this session", flush=True)
    if number % 100 == 0 and number < len(todo):
        copy = checkpoint.with_name(f"{checkpoint.stem}_{len(records):04d}.json")
        copy.write_bytes(checkpoint.read_bytes())
        files.download(str(copy))
save(checkpoint, identity, run_id, records, inputs)"""

FINISH_NOTE = """## Download the result

Run this also after stopping the loop early: the partial file can be resumed. Score on your own computer with
`python v2/fresh_eval.py model <file>` (add `--condition fps8` for an 8 fps run)."""

FINISH = """save(checkpoint, identity, run_id, records, inputs)
files.download(str(checkpoint))
print(checkpoint.name, "|", len(records), "of", len(inputs["queries"]), "questions")"""


def notebook(pack_id, zip_sha256):
    settings = SETTINGS
    for key, value in (("MODEL", MODEL), ("PROMPT", PROMPT), ("PACK_ID", pack_id), ("ZIP_SHA256", zip_sha256),
                       ("TRANSFORMERS", TRANSFORMERS), ("RESULTS_SCHEMA", RESULTS_SCHEMA),
                       ("CLIP_SECONDS", CLIP_SECONDS)):
        settings = settings.replace(f"@{key}@", repr(value))
    cells = []
    for kind, text in (("markdown", INTRO), ("code", INSTALL), ("markdown", SETTINGS_NOTE), ("code", settings),
                       ("code", HELPERS), ("markdown", UPLOAD_NOTE), ("code", UPLOAD), ("markdown", LOAD_NOTE),
                       ("code", LOAD), ("markdown", RUN_NOTE), ("code", RUN), ("markdown", FINISH_NOTE),
                       ("code", FINISH)):
        cell = {"cell_type": kind, "id": f"cell-{len(cells):02d}", "metadata": {},
                "source": text.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}}}


def build(manifest, fresh=MANIFEST.parent, root=ROOT, out=BUNDLES):
    """Write the zip and the notebook. Returns (pack_id, number of videos, number of questions)."""
    clips = approved_clips(manifest, fresh, root)
    inputs, _ = blind_spec(manifest)
    by_hash = {v["video_id"]: v["sha256"] for v in manifest["videos"]}
    names = {by_hash[video_id]: path for video_id, path in clips.items()}
    files = {v["file"]: names[v["sha256"]] for v in inputs["videos"]}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_zip(out / ZIP_NAME, inputs, files)
    text = json.dumps(notebook(inputs["pack_id"], file_sha256(out / ZIP_NAME)), indent=1) + "\n"
    (out / NOTEBOOK_NAME).write_text(text, encoding="utf-8", newline="\n")
    return inputs["pack_id"], len(inputs["videos"]), len(inputs["queries"])


def main():
    # remove older outputs first, so a failed build cannot leave a stale pair that looks current
    for name in (ZIP_NAME, NOTEBOOK_NAME):
        (BUNDLES / name).unlink(missing_ok=True)
    try:
        pack_id, videos, queries = build(load_manifest())
    except ScoringError as error:
        raise SystemExit(f"NOT PACKED: {error}")
    print(f"Written: v2/bundles/{ZIP_NAME} and v2/bundles/{NOTEBOOK_NAME}")
    print(f"pack {pack_id[:16]}: {videos} videos, {queries} questions. Nothing was uploaded; no model was run.")


if __name__ == "__main__":
    main()
