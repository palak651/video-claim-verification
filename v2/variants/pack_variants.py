"""Build the variants Colab pack: five conditions that change one thing each against the v2 fresh run.

    python v2/variants/pack_variants.py
        v2/bundles/Variants-Inputs.zip   the clips under opaque names, plus a time-stamped copy of each
        v2/bundles/Variants-Run.ipynb    the notebook that asks Qwen3-VL-4B-Instruct all selected conditions

Labels, splits, scenes, true times and original names stay on this computer. The opaque names are derived
from the whole manifest, so scoring rebuilds them and no key file is needed. Nothing is uploaded and no model
is run here. The same input gives the same two files.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

V2 = Path(__file__).resolve().parent.parent
ROOT = V2.parent
if str(V2) not in sys.path:
    sys.path.insert(0, str(V2))

from fresh_eval import MANIFEST, ScoringError, fingerprint, load_manifest, need  # noqa: E402
import pack_fresh as pack  # noqa: E402

BUNDLES = V2 / "bundles"
ZIP_NAME, NOTEBOOK_NAME = "Variants-Inputs.zip", "Variants-Run.ipynb"
FFMPEG = ROOT / "tools" / "ffmpeg.exe"

INPUTS_SCHEMA = "variants-inputs-1"
MODEL = pack.MODEL
TRANSFORMERS = pack.TRANSFORMERS
PROMPT = pack.PROMPT
RESULTS_SCHEMA = pack.RESULTS_SCHEMA
CLIP_SECONDS = pack.CLIP_SECONDS
SOURCE_FPS = 24

PROMPT_PRECISE = ("Statement about this video: {claim}\n"
                  "Look at the claimed moment: does the named event happen inside that time interval in this video? "
                  "Answer with one word: Yes or No.")

FEW_SHOT_HEADER = ("Worked examples from other videos, which are not shown here. "
                   "Each statement was checked against its own clip.")
FEW_SHOT_TAIL = "Answer the statement in the message about the video in the message the same way, with one word: Yes or No."

# One change per condition against c0. prompt: base or precise; system: none or few_shot; video: plain or time_burn.
CONDITIONS = {
    "c0": {"name": "baseline", "fps": 4, "video": "plain", "prompt": "base", "system": "none"},
    "c1": {"name": "fps8", "fps": 8, "video": "plain", "prompt": "base", "system": "none"},
    "c2": {"name": "time_burn", "fps": 4, "video": "time_burn", "prompt": "base", "system": "none"},
    "c3": {"name": "precise_wording", "fps": 4, "video": "plain", "prompt": "precise", "system": "none"},
    "c4": {"name": "few_shot", "fps": 4, "video": "plain", "prompt": "base", "system": "few_shot"},
}
CONDITION_ORDER = list(CONDITIONS)


def expected_frames(sample_fps):
    return CLIP_SECONDS * sample_fps


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def condition_label(cid):
    return "fps8" if CONDITIONS[cid]["fps"] == 8 else "fps4"


def changed_fields(cid):
    """Names of the settings that differ from c0. Exactly one for every variant."""
    return sorted(key for key in CONDITIONS[cid] if key != "name" and CONDITIONS[cid][key] != CONDITIONS["c0"][key])


def few_shot_examples(manifest):
    """Four worked examples, text only, from tuning scenes: one start and one stop with each answer.

    Each query may see one clip and one sentence only, so an example cannot bring its own clip. The example is
    the sentence and the answer that the tuning window received.
    """
    tuning = [q for q in manifest["queries"] if q["split"] == "tuning"]
    by_claim = {}
    for query in sorted(tuning, key=lambda q: q["query_id"]):
        by_claim.setdefault(query["claim_id"], []).append(query)
    picked, used_claims, used_events = [], set(), set()
    for action, label in (("starts", True), ("starts", False), ("stops", True), ("stops", False)):
        for claim_id, group in by_claim.items():
            if claim_id in used_claims or group[0]["event_id"] in used_events:
                continue
            match = [q for q in group if q["action"] == action and q["label"] is label]
            if match:
                picked.append(match[0])
                used_claims.add(claim_id)
                used_events.add(match[0]["event_id"])
                break
    need(len(picked) == 4, "not enough tuning claims for four examples")
    return picked


def few_shot_system(manifest):
    lines = [FEW_SHOT_HEADER]
    for query in few_shot_examples(manifest):
        lines += [f"Statement: {query['claim']}", f"Answer: {'Yes' if query['label'] else 'No'}"]
    lines.append(FEW_SHOT_TAIL)
    return "\n".join(lines)


# ---------------------------------------------------------------- naming and the inputs file

def blind_names(manifest):
    """{kind: {manifest video_id: opaque id}}. Same salt and formula as pack_fresh for plain videos."""
    salt = fingerprint(["blind", manifest])

    def opaque(kind, name):
        return hashlib.sha256(f"{salt}|{kind}|{name}".encode("utf-8")).hexdigest()[:16]

    return {kind: {v["video_id"]: opaque(kind, v["video_id"]) for v in manifest["videos"]}
            for kind in ("video", "time_burn")}


def blind_spec(manifest, burned):
    """(inputs, ) for the zip. burned: {video_id: {"sha256", "bytes"}} of the time-stamped copies.

    The plain videos and the questions are exactly pack_fresh's, so a result is scored as it is.
    """
    base, _ = pack.blind_spec(manifest)
    names = blind_names(manifest)
    need(set(names["video"].values()) == {v["id"] for v in base["videos"]}, "plain names differ from pack_fresh")
    videos = [dict(video, kind="plain") for video in base["videos"]]
    for video in manifest["videos"]:
        name = video["video_id"]
        need(name in burned, f"{name}: no time-stamped copy")
        blind = names["time_burn"][name]
        videos.append({"id": blind, "file": f"time_burn/{blind}.mp4", "sha256": burned[name]["sha256"],
                       "bytes": burned[name]["bytes"], "kind": "time_burn", "source_id": names["video"][name]})
    videos.sort(key=lambda video: video["id"])
    ids = [video["id"] for video in videos]
    need(len(ids) == len(set(ids)), "opaque names collide")
    inputs = {"schema": INPUTS_SCHEMA, "base_pack_id": base["pack_id"], "videos": videos, "queries": base["queries"]}
    inputs["pack_id"] = fingerprint(inputs)
    return inputs


# ---------------------------------------------------------------- the time-stamped copies

def burn_clip(source, target):
    """Write a copy of source with its frame time in seconds in the top-left corner.

    Frames are read with OpenCV, stamped, and encoded once with ffmpeg (libx264, fixed settings, one thread),
    so the same input gives the same bytes.
    """
    import cv2

    source, target = Path(source), Path(target)
    need(FFMPEG.is_file(), f"ffmpeg not found: {FFMPEG}")
    capture = cv2.VideoCapture(str(source))
    need(capture.isOpened(), f"cannot read {source.name}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    need(abs(fps - SOURCE_FPS) < 0.01, f"{source.name}: {fps} frames a second, expected {SOURCE_FPS}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    command = [str(FFMPEG), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", str(SOURCE_FPS), "-i", "pipe:",
               "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-threads", "1", "-f", "mp4", str(partial)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            text = f"{count / SOURCE_FPS:.2f} s"
            (span, tall), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(frame, (4, 4), (12 + span, 12 + tall), (0, 0, 0), -1)
            cv2.putText(frame, text, (8, 8 + tall), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            process.stdin.write(frame.tobytes())
            count += 1
        process.stdin.close()
    finally:
        capture.release()
    need(process.wait() == 0, f"ffmpeg failed on {source.name}")
    need(count == CLIP_SECONDS * SOURCE_FPS, f"{source.name}: {count} frames, expected {CLIP_SECONDS * SOURCE_FPS}")
    os.replace(partial, target)


def make_burned(clips, folder, burn=burn_clip):
    """({video_id: {"sha256", "bytes"}}, {video_id: path}) for a time-stamped copy of every clip."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sizes, paths = {}, {}
    for video_id in sorted(clips):
        target = folder / f"{video_id}.mp4"
        if not target.is_file() or target.stat().st_size == 0:
            burn(clips[video_id], target)
        sizes[video_id] = {"sha256": file_sha256(target), "bytes": target.stat().st_size}
        paths[video_id] = target
    return sizes, paths


def write_zip(path, inputs, files):
    """files: {name in zip: local path}. Fixed order and dates, so the bytes are reproducible."""
    entries = [("inputs.json", (json.dumps(inputs, indent=1) + "\n").encode("utf-8"))]
    entries += [(name, Path(files[name]).read_bytes()) for name in sorted(files)]
    partial = Path(path).with_name(Path(path).name + ".part")
    with zipfile.ZipFile(partial, "w") as archive:
        for name, data in entries:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system, info.external_attr = 3, 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_STORED)
    os.replace(partial, path)


# ---------------------------------------------------------------- notebook text

INTRO = """# Timing variants: five ways to help the model time an event

One model, `Qwen3-VL-4B-Instruct`, checks one sentence against one short video at a time. This notebook repeats the v2 fresh run and four variants that change one thing each. Nothing is uploaded and no labels are in the inputs. Score the downloaded files later on your own computer with `v2/fresh_eval.py`.

| id | the one change | rough time on a free T4 |
|---|---|---|
| c0 | none: the v2 fresh baseline | 20-50 min |
| c1 | 8 frames a second instead of 4 | 35-90 min |
| c2 | the frame time in seconds burned into the corner | 20-50 min |
| c3 | a more precise question about the claimed moment | 20-50 min |
| c4 | four worked examples from tuning windows, as text | 20-55 min |

These times are estimates, not measurements: no measured runtime has been recorded yet. After every ten questions the notebook prints the measured speed and a projection. Each condition asks all questions once.

1. **Runtime > Change runtime type > T4 GPU** (free tier).
2. Run the cells from the top. In Settings set `START = True` and choose `CONDITIONS`.
3. Upload `Variants-Inputs.zip` when asked.
4. One result file per condition downloads after its last save, and partial files every hundred questions.

**If the session stops:** open the notebook again, set `START = True` and `RESUME = True`, run from the top, and upload the newest `variants_....json` files when asked. A condition can only continue with the same model revision, settings, library versions and GPU type.

Do not use a shared notebook or mount a drive. The result files are yours to keep private.
"""

INSTALL = f"""%pip install -q "transformers=={TRANSFORMERS}" accelerate av"""

SETTINGS_NOTE = """## Settings

Change only `START`, `RESUME` and `CONDITIONS`. Leave `REVISION` empty unless you resume an older run: the model commit is recorded in every result file.

`CONDITIONS` may list any of `c0`, `c1`, `c2`, `c3`, `c4`, for example `["c0", "c3"]`. Each condition is a separate run with its own file. Only `c1` is scored with `--condition fps8`.
"""

SETTINGS = """START = False        # set to True to download the model and run it on the GPU
RESUME = False       # set to True to continue from downloaded variants_....json files
CONDITIONS = ["c0"]  # any of c0, c1, c2, c3, c4 (see the table above)
REVISION = ""        # model commit; empty takes the current one and records it
SEED = 0
DTYPE = "float16"    # a T4 has no native bf16

MODEL = @MODEL@
PROMPT = @PROMPT@
PROMPT_PRECISE = @PROMPT_PRECISE@
FEW_SHOT_SYSTEM = @FEW_SHOT_SYSTEM@
VARIANTS = @VARIANTS@
BASE_PACK_ID = @BASE_PACK_ID@
VARIANTS_PACK_ID = @VARIANTS_PACK_ID@
ZIP_SHA256 = @ZIP_SHA256@
TRANSFORMERS = @TRANSFORMERS@
RESULTS_SCHEMA = @RESULTS_SCHEMA@
INPUTS_SCHEMA = @INPUTS_SCHEMA@
CLIP_SECONDS = @CLIP_SECONDS@
assert CONDITIONS and set(CONDITIONS) <= set(VARIANTS), "CONDITIONS must be a non-empty subset of c0..c4"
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
        need(all(re.fullmatch(r"inputs\.json|videos/[0-9a-f]{16}\.mp4|time_burn/[0-9a-f]{16}\.mp4", n) for n in names),
             "unexpected file in zip")
        need(sum(item.file_size for item in archive.infolist()) < 2_000_000_000, "the zip is too large")
        inputs = json.loads(archive.read("inputs.json"))
        body = {k: v for k, v in inputs.items() if k != "pack_id"}
        need(inputs.get("schema") == INPUTS_SCHEMA, "unknown inputs schema")
        need(inputs["pack_id"] == pack_id == canonical_sha(body), "inputs do not match this notebook")
        need(inputs.get("base_pack_id") == BASE_PACK_ID, "inputs were made from another fresh manifest")
        need(set(names) == {"inputs.json"} | {v["file"] for v in inputs["videos"]}, "videos missing or extra")
        for video in inputs["videos"]:
            need(video["file"].endswith(f"/{video['id']}.mp4"), "unexpected video name")
            data = archive.read(video["file"])
            need(len(data) == video["bytes"] and hashlib.sha256(data).hexdigest() == video["sha256"],
                 "a video is damaged")
            (folder / video["file"]).parent.mkdir(parents=True, exist_ok=True)
            (folder / video["file"]).write_bytes(data)
    plain = {v["id"] for v in inputs["videos"] if v["kind"] == "plain"}
    burned = {v["source_id"] for v in inputs["videos"] if v["kind"] == "time_burn"}
    need(all(q["video_id"] in plain for q in inputs["queries"]), "a question has no plain video")
    need(burned == plain, "every clip needs one time-stamped copy")
    return inputs


def frame_times(prompt):
    """The time stamps the template wrote into the prompt, in seconds.

    The format is assumed, not read from the processor. One or more decimal digits are accepted.
    """
    return [float(t) for t in re.findall(r"<([0-9.]+) seconds>", prompt)]


def check_sampling(frames, times, sample_fps, prompt=""):
    """frames: number the model received. times: the time stamps written into its prompt.

    The frame count is the hard fps check. The span only prints a warning, because the stamp format is assumed.
    """
    tail = f" | prompt tail: {prompt[-300:]!r}" if prompt else ""
    need(frames == CLIP_SECONDS * sample_fps,
         f"the model sees {frames} frames instead of {CLIP_SECONDS * sample_fps}: the sampling rate was not used{tail}")
    need(len(times) == frames // 2 and all(a < b for a, b in zip(times, times[1:])),
         f"unexpected time stamps: {times}{tail}")
    if not (0 <= times[0] < 0.6 and times[-1] > CLIP_SECONDS - 1):
        print("WARNING: time stamps look short; check the fps handling:", times)


def make_identity(cid, revision, yes, no, versions, gpu):
    """The identity block fresh_eval.py reads, for one condition.

    `prompt` keeps the baseline template because fresh_eval.py checks it against pack_fresh.PROMPT. `variant`
    holds the exact wording and the other settings this condition changed, so a file is never ambiguous.
    """
    variant = VARIANTS[cid]
    change = {"id": cid, "name": variant["name"], "video": variant["video"],
              "question": variant["prompt"], "system": variant["system"]}
    return {"pack_id": BASE_PACK_ID, "variants_pack_id": VARIANTS_PACK_ID, "model": MODEL, "revision": revision,
            "condition": "fps8" if variant["fps"] == 8 else "fps4", "sample_fps": variant["fps"],
            "seed": SEED, "dtype": DTYPE, "attention": "sdpa", "prompt": PROMPT, "variant": change,
            "yes_ids": yes, "no_ids": no, "transformers": versions["transformers"],
            "torch": versions["torch"], "accelerate": versions["accelerate"], "av": versions["av"], "gpu": gpu}


def restore(data, identity, inputs):
    """(run_id, {query_id: record}) from an earlier result file of the very same run settings."""
    need(data.get("schema") == RESULTS_SCHEMA, "not a result file")
    need("identity" in data and "records" in data, "result file lacks identity or records")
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

Pick `Variants-Inputs.zip`. It goes to your own temporary Colab machine and is checked before use."""

UPLOAD = """from google.colab import files

uploaded = files.upload()
need(len(uploaded) == 1, "choose exactly one file: Variants-Inputs.zip")
folder = Path(tempfile.mkdtemp(prefix="variants_", dir="/content"))
zip_path = folder / "inputs.zip"
zip_path.write_bytes(next(iter(uploaded.values())))
inputs = unpack(zip_path, folder / "data", ZIP_SHA256, VARIANTS_PACK_ID)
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
need(DTYPE != "bfloat16" or torch.cuda.is_bf16_supported(), "this GPU has no bf16: keep DTYPE = 'float16'")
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
print("revision", revision)
print("Yes ids", YES, "No ids", NO, "|", torch.cuda.get_device_name(0))"""

RUN_NOTE = """## Ask the questions

Each question is a fresh prompt with one video and one sentence. Every selected condition runs all questions, saves a checkpoint every ten, downloads a partial file every hundred and the full file at its end. The score is the unrounded share of Yes among the Yes and No tokens. The corner time in `c2` is the frame's own time in the clip, not the event time.
"""

RUN = r"""import time, uuid

need("model" in globals(), "Run the Load the model cell first.")
videos = {v["id"]: v for v in inputs["videos"]}
plain = {v["id"]: v for v in inputs["videos"] if v["kind"] == "plain"}
burned = {v["source_id"]: v for v in inputs["videos"] if v["kind"] == "time_burn"}
queries = inputs["queries"]
versions = {"transformers": transformers.__version__, "torch": torch.__version__,
            "accelerate": accelerate.__version__, "av": av.__version__}


def messages_for(query, variant):
    video = plain[query["video_id"]]
    shown = burned[video["id"]] if variant["video"] == "time_burn" else video
    messages = []
    if variant["system"]:
        messages.append({"role": "system", "content": [{"type": "text", "text": variant["system"]}]})
    messages.append({"role": "user", "content": [
        {"type": "video", "video": str(folder / "data" / shown["file"])},
        {"type": "text", "text": variant["prompt"].format(claim=query["claim"])}]})
    return messages


@torch.inference_mode()
def ask(query, variant):
    video = plain[query["video_id"]]
    shown = burned[video["id"]] if variant["video"] == "time_burn" else video
    batch = processor.apply_chat_template(messages_for(query, variant), tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors="pt", fps=variant["fps"])
    frames = int(batch["video_grid_thw"][0][0]) * 2
    prompt = processor.tokenizer.decode(batch["input_ids"][0])
    times = frame_times(prompt)
    check_sampling(frames, times, variant["fps"], prompt)
    logits = model(**batch.to(model.device), use_cache=False).logits[0, -1].float()
    value = float(torch.softmax(logits[YES + NO], 0)[:len(YES)].sum())
    need(math.isfinite(value), "the model returned NaN: keep DTYPE = 'float16' and try attn_implementation='eager'")
    return {"query_id": query["query_id"], "video_id": video["id"], "video_sha256": video["sha256"],
            "shown_video_sha256": shown["sha256"], "frames": frames, "frame_times": times,
            "yes_score": min(max(value, 0.0), 1.0)}


def check_few_shot(variant, query):
    # Render one c4 prompt with the same call as ask() and check that every example sentence reaches
    # the model. The system text is one text part, never a plain string: with tokenize=True the
    # Qwen3-VL template reads each message's content as a list of parts.
    statements = [line[len("Statement: "):] for line in variant["system"].splitlines()
                  if line.startswith("Statement: ")]
    need(statements, "the few-shot system text has no statements")
    batch = processor.apply_chat_template(messages_for(query, variant), tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors="pt", fps=variant["fps"])
    rendered = processor.tokenizer.decode(batch["input_ids"][0])
    missing = [statement for statement in statements if statement not in rendered]
    need(not missing, f"the chat template drops few-shot examples, for example: {missing[:1]} | "
                      f"prompt tail: {rendered[-300:]!r}")
    print("c4: all four few-shot examples reach the model in the real prompt")


if "runs" not in globals():
    runs = {}
if RESUME:
    print("pick the downloaded variants_....json files to continue")
    uploaded = set()
    for name, data in files.upload().items():
        previous = json.loads(data)
        cid = previous.get("identity", {}).get("variant", {}).get("id")
        need(cid in VARIANTS, f"{name}: not a result file of these variants")
        if cid not in CONDITIONS:
            print("not selected, skipped:", name)
            continue
        need(cid not in uploaded, f"two uploaded files for {cid}: upload only the newest variants_{cid}_....json")
        uploaded.add(cid)
        identity = make_identity(cid, revision, YES, NO, versions, torch.cuda.get_device_name(0))
        run_id, records = restore(previous, identity, inputs)
        runs[cid] = {"identity": identity, "run_id": run_id, "records": records,
                     "path": Path("/content") / f"variants_{cid}_{run_id}.json"}
        print(cid, "restored:", len(records), "records")
    starting = [cid for cid in CONDITIONS
                if cid not in runs or runs[cid]["identity"] != make_identity(
                    cid, revision, YES, NO, versions, torch.cuda.get_device_name(0))]
    print("WARNING: these selected conditions start new runs:", ", ".join(starting) or "none")

for cid in CONDITIONS:
    variant = VARIANTS[cid]
    identity = make_identity(cid, revision, YES, NO, versions, torch.cuda.get_device_name(0))
    if cid in runs and runs[cid]["identity"] == identity:
        run_id, records = runs[cid]["run_id"], runs[cid]["records"]
    else:
        run_id, records = uuid.uuid4().hex[:12], {}
    checkpoint = Path("/content") / f"variants_{cid}_{run_id}.json"
    runs[cid] = {"identity": identity, "run_id": run_id, "records": records, "path": checkpoint}
    if variant["system"]:
        check_few_shot(variant, queries[0])
    todo = [q for q in queries if q["query_id"] not in records]
    print(f"{cid} ({variant['name']}): {len(records)} done, {len(todo)} to do")
    started = time.time()
    for number, query in enumerate(todo, 1):
        began = time.time()
        record = ask(query, variant)
        record["seconds"] = round(time.time() - began, 3)
        records[query["query_id"]] = record
        if number % 10 == 0 or number == len(todo):
            save(checkpoint, identity, run_id, records, inputs)
            speed = (time.time() - started) / number
            print(f"  {len(records)}/{len(queries)}  {time.time() - started:.0f} s this session"
                  f"  about {speed * (len(todo) - number) / 60:.0f} min left", flush=True)
        if number % 100 == 0 and number < len(todo):
            copy = checkpoint.with_name(f"{checkpoint.stem}_{len(records):04d}.json")
            copy.write_bytes(checkpoint.read_bytes())
            files.download(str(copy))
    save(checkpoint, identity, run_id, records, inputs)
    files.download(str(checkpoint))
    torch.cuda.empty_cache()"""

FINISH_NOTE = """## Download the results

The full file of each condition has already downloaded after its last save, so run this cell only after a run that stopped early: each partial file can be resumed. Score a file on your own computer with `python v2/fresh_eval.py model <file>` (add `--condition fps8` for `c1`). Each file records its variant in `identity.variant`, but the report does not name it, so keep the file name with its report.
"""

FINISH = """for cid, run in runs.items():
    save(run["path"], run["identity"], run["run_id"], run["records"], inputs)
    files.download(str(run["path"]))
    print(cid, run["path"].name, "|", len(run["records"]), "of", len(inputs["queries"]), "questions")"""


def variants_literal(conditions=CONDITIONS):
    rows = ["{"]
    for cid, item in conditions.items():
        prompt = "PROMPT" if item["prompt"] == "base" else "PROMPT_PRECISE"
        system = "None" if item["system"] == "none" else "FEW_SHOT_SYSTEM"
        rows.append(f'    "{cid}": {{"name": "{item["name"]}", "fps": {item["fps"]}, "video": "{item["video"]}", '
                    f'"prompt": {prompt}, "system": {system}}},')
    rows.append("}")
    return "\n".join(rows)


def notebook(manifest, pack_id, base_pack_id, zip_sha256):
    settings = SETTINGS
    values = {"MODEL": repr(MODEL), "PROMPT": repr(PROMPT), "PROMPT_PRECISE": repr(PROMPT_PRECISE),
              "FEW_SHOT_SYSTEM": repr(few_shot_system(manifest)), "VARIANTS": variants_literal(),
              "BASE_PACK_ID": repr(base_pack_id), "VARIANTS_PACK_ID": repr(pack_id),
              "ZIP_SHA256": repr(zip_sha256), "TRANSFORMERS": repr(TRANSFORMERS),
              "RESULTS_SCHEMA": repr(RESULTS_SCHEMA), "INPUTS_SCHEMA": repr(INPUTS_SCHEMA),
              "CLIP_SECONDS": repr(CLIP_SECONDS)}
    for key, value in values.items():
        settings = settings.replace(f"@{key}@", value)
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


def build(manifest, fresh=MANIFEST.parent, root=ROOT, out=BUNDLES, burn=burn_clip):
    """Write the zip and the notebook. Returns (pack_id, videos, questions, zip sha256)."""
    clips = pack.approved_clips(manifest, fresh, root)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        burned, burned_paths = make_burned(clips, Path(folder) / "time_burn", burn)
        inputs = blind_spec(manifest, burned)
        names = blind_names(manifest)
        source_of = {names["time_burn"][video_id]: video_id for video_id in names["time_burn"]}
        clip_by_hash = {video["sha256"]: clips[video["video_id"]] for video in manifest["videos"]}
        files = {}
        for video in inputs["videos"]:
            files[video["file"]] = (clip_by_hash[video["sha256"]] if video["kind"] == "plain"
                                   else burned_paths[source_of[video["id"]]])
        zip_path = out / ZIP_NAME
        write_zip(zip_path, inputs, files)
        text = json.dumps(notebook(manifest, inputs["pack_id"], inputs["base_pack_id"], file_sha256(zip_path)),
                          indent=1) + "\n"
        (out / NOTEBOOK_NAME).write_text(text, encoding="utf-8", newline="\n")
    return inputs["pack_id"], len(inputs["videos"]), len(inputs["queries"]), file_sha256(zip_path)


def main():
    for name in (ZIP_NAME, NOTEBOOK_NAME):
        (BUNDLES / name).unlink(missing_ok=True)
    try:
        pack_id, videos, queries, zip_sha = build(load_manifest())
    except ScoringError as error:
        raise SystemExit(f"NOT PACKED: {error}")
    print(f"Written: v2/bundles/{ZIP_NAME} and v2/bundles/{NOTEBOOK_NAME}")
    print(f"pack {pack_id[:16]}: {videos} videos, {queries} questions, zip {zip_sha[:16]}. "
          "Nothing was uploaded; no model was run.")


if __name__ == "__main__":
    main()
