"""Build the video-controlled timing experiment from the hand-marked photoreal test clips.

For one marked start or stop and one gap, two windows of the same length are cut from the same 640x360 video.
Window w1 begins `gap` seconds later in the source than w0, so the event shows up `gap` seconds EARLIER in w1.
Two sentences are asked of both windows. Each is true in one window and false in the other, so no rule that reads
only the text can score anything but 50 %. See v2/controls.md. No model is run here.

Usage (from video-claim-verification/):
    python v2/make_controls.py --check     # plan and check in memory: no ffmpeg, nothing written
    python v2/make_controls.py             # cut the clips, check them frame by frame, write v2/fresh/manifest.json
    python v2/make_controls.py --verify    # check the manifest and clips already written
Only the standard library and ffmpeg are needed.
"""
import argparse
import ast
import hashlib
import json
import operator
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

V2 = Path(__file__).resolve().parent
ROOT = V2.parent
FRESH = V2 / "fresh"
MANIFEST = FRESH / "manifest.json"
FFMPEG = ROOT / "tools" / "ffmpeg.exe"

SCHEMA = "fresh-windows-1"
FPS, WIDTH, HEIGHT = 24, 640, 360
SOURCE_FRAMES = 144
WINDOW_FRAMES = 96                # 4 s
GAP_FRAMES = [12, 24]             # 0.5 s and 1.0 s
MARGIN_FRAMES = 12                # the event is at least 0.5 s from both ends of both windows
MIN_MOVE_FRAMES = 12              # shorter movements give too little to see
TOLERANCE_CS = 20                 # half width of the claimed interval, in hundredths of a second
VERBS = {"starts": "starts moving", "stops": "comes to a stop"}
OPEN_LABEL_QUESTIONS = ["roles_3-19", "roles_5-28", "roles_7-25"]
THUMB = (64, 36)
ENCODE = ["-an", "-r", str(FPS), "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
          "-threads", "1", "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact",
          "-movflags", "+faststart"]


def tuning_scenes():
    """The v1 tuning clips, read from score.py so that the split cannot drift (score.py itself needs numpy)."""
    for node in ast.parse((ROOT / "score.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "TUNING" for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise SystemExit("score.py: TUNING not found")


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def source_path(scene):
    return ROOT / "photoreal" / "scenes" / scene / "clay.mp4"  # photoreal picture, despite the name


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- planning (no ffmpeg)

def load_scenes():
    """{scene: (marks or None, names or None)} for every scene that has marks, names or a tuning place."""
    found = {p.stem for p in (ROOT / "photoreal" / "marks").glob("*.json")}
    found |= {p.parent.name for p in (ROOT / "scenes").glob("*/names.json")
              if (ROOT / "photoreal" / "done" / f"{p.parent.name}.mp4").exists()}
    found |= set(tuning_scenes())

    def read(path):
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    return {scene: (read(ROOT / "photoreal" / "marks" / f"{scene}.json"), read(ROOT / "scenes" / scene / "names.json"))
            for scene in sorted(found)}


def scene_events(scene, marks, names):
    """(chosen events, exclusions). At most one start and one stop per scene, the one nearest the middle."""
    excluded = []

    def drop(reason, name=None, action=None, frame=None):
        excluded.append({"scene": scene, "object": name, "action": action, "source_frame": frame, "reason": reason})

    if marks is None or names is None:
        drop("marks or names file missing")
        return [], excluded
    if not marks.get("complete"):
        drop("marks not complete")
        return [], excluded
    if (marks["fps"], marks["frames"], marks["width"], marks["height"]) != (FPS, SOURCE_FRAMES, WIDTH, HEIGHT):
        drop("marks use another frame rate, length or size")
        return [], excluded

    low = MARGIN_FRAMES + max(GAP_FRAMES)
    high = SOURCE_FRAMES - MARGIN_FRAMES - max(GAP_FRAMES)
    eligible = []
    for name, mark in sorted(marks["objects"].items()):
        if name not in names:
            drop("object has no display name", name)
        elif not mark["present"]:
            drop("object not present in the video", name)
        elif not mark["moves"]:
            drop("object marked as not moving", name)
        else:
            start, stop = mark["start"], mark["stop"]
            for action, frame in (("starts", start), ("stops", stop)):
                if action == "starts" and frame <= 0:
                    drop("already moving in the first frame, so no start is seen", name, action, frame)
                elif action == "stops" and frame >= SOURCE_FRAMES:
                    drop("still moving at the end, so no stop is seen", name, action, frame)
                elif stop - start < MIN_MOVE_FRAMES:
                    drop("movement shorter than 0.5 s", name, action, frame)
                elif not low <= frame <= high:
                    drop(f"outside source frames {low} to {high}, needed for every gap", name, action, frame)
                else:
                    eligible.append({"event_id": f"{scene}:{name}:{action}", "scene": scene, "object": name,
                                     "object_text": names[name][0], "action": action, "source_frame": frame})
    chosen = []
    for action in VERBS:
        same = sorted((e for e in eligible if e["action"] == action),
                      key=lambda e: (abs(e["source_frame"] - SOURCE_FRAMES // 2), e["object"]))
        chosen += same[:1]
        for event in same[1:]:
            drop(f"eligible, but the scene already has a '{action}' event nearer the middle",
                 event["object"], action, event["source_frame"])
    if not chosen:
        drop("scene has no eligible event")
    return chosen, excluded


def window_start(event, gap):
    """Source frame where w0 begins. Spread over the allowed range by a fixed hash, so claimed times vary."""
    frame = event["source_frame"]
    low = max(0, frame - WINDOW_FRAMES + MARGIN_FRAMES)
    high = min(SOURCE_FRAMES - gap - WINDOW_FRAMES, frame - gap - MARGIN_FRAMES)
    if low > high:
        raise ValueError(f"{event['event_id']}: no window fits gap {gap}")
    number = int(hashlib.sha256(f"{event['event_id']}|{gap}".encode()).hexdigest()[:8], 16)
    return low + number % (high - low + 1)


def claim_text(object_text, action, center_cs):
    lower, upper = (center_cs - TOLERANCE_CS) / 100, (center_cs + TOLERANCE_CS) / 100
    subject = object_text[0].upper() + object_text[1:]
    return f"{subject} {VERBS[action]} between {lower:.2f} and {upper:.2f} seconds into the video."


def build_plan(scenes=None, unusable=None):
    """The whole manifest without file hashes of the clips. unusable: {scene: reason} for bad source videos."""
    scenes = load_scenes() if scenes is None else scenes
    unusable = unusable or {}
    tuning = tuning_scenes()
    videos, events, quartets, queries, excluded = {}, [], [], [], []
    for scene, (marks, names) in sorted(scenes.items()):
        split = "tuning" if scene in tuning else "test"
        if scene in unusable:
            excluded.append({"scene": scene, "object": None, "action": None, "source_frame": None,
                             "reason": unusable[scene]})
            continue
        chosen, dropped = scene_events(scene, marks, names)
        excluded += dropped
        for event in chosen:
            event = {**event, "split": split, "source_time_seconds": round(event["source_frame"] / FPS, 4)}
            events.append(event)
            for gap in GAP_FRAMES:
                quartet_id = f"{event['event_id']}:gap{gap:02d}"
                starts = {"w0": window_start(event, gap)}
                starts["w1"] = starts["w0"] + gap
                times, ids, claims = {}, {}, []
                for window, start in starts.items():
                    video_id = f"{scene}_f{start:03d}"
                    ids[window] = video_id
                    times[window] = round((event["source_frame"] - start) / FPS, 4)
                    videos[video_id] = {
                        "video_id": video_id, "path": f"clips/{video_id}.mp4", "scene": scene, "split": split,
                        "source_path": relative(source_path(scene)), "source_start_frame": start,
                        "source_end_frame_exclusive": start + WINDOW_FRAMES, "frames": WINDOW_FRAMES, "fps": FPS,
                        "width": WIDTH, "height": HEIGHT}
                for window, start in starts.items():
                    center = round((event["source_frame"] - start) * 100 / FPS)
                    claims.append({"claim_id": f"{quartet_id}:claim_{window}", "true_in": window,
                                   "center_seconds": center / 100,
                                   "lower_seconds": (center - TOLERANCE_CS) / 100,
                                   "upper_seconds": (center + TOLERANCE_CS) / 100,
                                   "text": claim_text(event["object_text"], event["action"], center)})
                shared = {"quartet_id": quartet_id, "event_id": event["event_id"], "scene": scene, "split": split,
                          "object": event["object"], "action": event["action"], "gap_seconds": gap / FPS}
                quartets.append({**shared, "videos": ids, "event_time_in_video_seconds": times, "claims": claims})
                for window in ("w0", "w1"):
                    for claim in claims:
                        queries.append({
                            **shared, "query_id": f"{claim['claim_id']}:on_{window}", "window": window,
                            "video_id": ids[window], "video_path": videos[ids[window]]["path"],
                            "claim_id": claim["claim_id"], "claim": claim["text"],
                            "label": claim["true_in"] == window, "true_event_time_seconds": times[window],
                            "claimed_center_seconds": claim["center_seconds"]})
    manifest = {
        "schema": SCHEMA,
        "label": "fresh experiment",
        "status": "controls only; no model has been run on them",
        "model_input_rule": "Give the model only the video frames and the 'claim' text inside a fixed prompt. "
                            "Never pass ids, paths, labels, times or other fields.",
        "path_rule": "video paths are relative to the folder of this file; source paths to the repository root",
        "settings": {"fps": FPS, "width": WIDTH, "height": HEIGHT, "source_frames": SOURCE_FRAMES,
                     "window_frames": WINDOW_FRAMES, "gap_frames": GAP_FRAMES,
                     "margin_frames": MARGIN_FRAMES, "min_movement_frames": MIN_MOVE_FRAMES,
                     "tolerance_seconds": TOLERANCE_CS / 100, "tuning_scenes": tuning},
        "provenance": {"truth": "photoreal/marks: hand marks by one person, one pass",
                       "encoder_arguments": ENCODE},
        "open_label_questions": OPEN_LABEL_QUESTIONS,
        "videos": [videos[key] for key in sorted(videos)],
        "events": events,
        "quartets": quartets,
        "queries": queries,
        "exclusions": excluded,
    }
    manifest["counts"] = counts(manifest)
    return manifest


def counts(manifest):
    result = {}
    for split in ("tuning", "test"):
        events = [e for e in manifest["events"] if e["split"] == split]
        queries = [q for q in manifest["queries"] if q["split"] == split]
        result[split] = {
            "scenes": len({e["scene"] for e in events}),
            "events": len(events),
            "events_by_action": {a: sum(e["action"] == a for e in events) for a in VERBS},
            "quartets": sum(q["split"] == split for q in manifest["quartets"]),
            "queries": len(queries),
            "true_queries": sum(q["label"] for q in queries),
            "queries_by_gap_seconds": {str(g / FPS): sum(q["gap_seconds"] == g / FPS for q in queries)
                                       for g in GAP_FRAMES},
            "videos": sum(v["split"] == split for v in manifest["videos"]),
        }
    result["exclusion_records"] = len(manifest["exclusions"])
    return result


# ---------------------------------------------------------------- checking the manifest

def validate(manifest):
    """List of problems (empty if the manifest is sound). Looks at no files."""
    problems = []

    def need(condition, message):
        if not condition:
            problems.append(message)

    for key, field in (("videos", "video_id"), ("events", "event_id"), ("quartets", "quartet_id"),
                       ("queries", "query_id")):
        ids = [record[field] for record in manifest[key]]
        need(len(ids) == len(set(ids)), f"{key}: repeated {field}")
    videos = {v["video_id"]: v for v in manifest["videos"]}
    events = {e["event_id"]: e for e in manifest["events"]}
    tuning = set(manifest["settings"]["tuning_scenes"])
    for record in manifest["videos"] + manifest["events"] + manifest["quartets"] + manifest["queries"]:
        need(record["split"] == ("tuning" if record["scene"] in tuning else "test"),
             f"{record['scene']}: wrong split")
    for video in videos.values():
        start, end = video["source_start_frame"], video["source_end_frame_exclusive"]
        need(0 <= start and end <= SOURCE_FRAMES and end - start == video["frames"] == WINDOW_FRAMES,
             f"{video['video_id']}: bad frame range")
        need(not Path(video["path"]).is_absolute() and ".." not in video["path"], f"{video['video_id']}: bad path")
    for event_id in events:
        gaps = sorted(q["gap_seconds"] for q in manifest["quartets"] if q["event_id"] == event_id)
        need(gaps == [g / FPS for g in GAP_FRAMES], f"{event_id}: does not have every gap once")
    for quartet in manifest["quartets"]:
        name = quartet["quartet_id"]
        event = events[quartet["event_id"]]
        first, second = videos[quartet["videos"]["w0"]], videos[quartet["videos"]["w1"]]
        need(second["source_start_frame"] - first["source_start_frame"] == round(quartet["gap_seconds"] * FPS),
             f"{name}: windows are not one gap apart")
        need(first["scene"] == second["scene"] == quartet["scene"], f"{name}: windows from another scene")
        for video in (first, second):
            inside = event["source_frame"] - video["source_start_frame"]
            need(MARGIN_FRAMES <= inside <= WINDOW_FRAMES - MARGIN_FRAMES, f"{name}: event too near a window end")
        queries = [q for q in manifest["queries"] if q["quartet_id"] == name]
        need(len(queries) == 4 and len({(q["video_id"], q["claim"]) for q in queries}) == 4,
             f"{name}: not four different questions")
        for text in {q["claim"] for q in queries}:
            pair = [q for q in queries if q["claim"] == text]
            need(sorted(q["label"] for q in pair) == [False, True] and len({q["window"] for q in pair}) == 2,
                 f"{name}: a sentence is not true in exactly one window")
        for window in ("w0", "w1"):
            need(sorted(q["label"] for q in queries if q["window"] == window) == [False, True],
                 f"{name}: {window} does not have one true and one false sentence")
        claims = {c["claim_id"]: c for c in quartet["claims"]}
        for query in queries:
            claim = claims[query["claim_id"]]
            video = videos[query["video_id"]]
            seconds = (event["source_frame"] - video["source_start_frame"]) / FPS
            holds = claim["lower_seconds"] - 1e-9 <= seconds <= claim["upper_seconds"] + 1e-9
            need(query["label"] == holds, f"{query['query_id']}: label disagrees with the marked frame")
            need(query["claim"] == claim["text"] == claim_text(event["object_text"], event["action"],
                 round(claim["center_seconds"] * 100)), f"{query['query_id']}: wrong sentence")
            need(query["video_id"] == quartet["videos"][query["window"]] and query["video_path"] == video["path"],
                 f"{query['query_id']}: wrong video")
    need(len(manifest["queries"]) == 4 * len(manifest["quartets"]), "questions outside a quartet")
    need(manifest["counts"] == counts(manifest), "stored counts are stale")
    return problems


# ---------------------------------------------------------------- ffmpeg

def run_ffmpeg(arguments, check=True):
    """Runs ffmpeg from the repository root. Returns (stdout bytes, stderr text)."""
    done = subprocess.run([str(FFMPEG), "-hide_banner", "-nostdin", *arguments], cwd=ROOT, capture_output=True)
    errors = done.stderr.decode("utf-8", "replace")
    if check and done.returncode:
        raise RuntimeError("ffmpeg failed: " + errors.strip()[-500:])
    return done.stdout, errors


def shape(path):
    """(width, height, fps) as ffmpeg reports them, or None."""
    errors = run_ffmpeg(["-i", str(path)], check=False)[1]  # ffmpeg exits with an error when given no output
    line = next((text for text in errors.splitlines() if " Video: " in text), "")
    size, rate = re.search(r", (\d+)x(\d+)", line), re.search(r", ([\d.]+) fps", line)
    return (int(size[1]), int(size[2]), float(rate[1])) if size and rate else None


def thumbnails(path):
    """One small grey picture (bytes) for every frame of a video."""
    out = run_ffmpeg(["-loglevel", "error", "-i", str(path), "-an", "-vf",
                      f"scale={THUMB[0]}:{THUMB[1]}:flags=area,format=gray", "-f", "rawvideo", "pipe:1"])[0]
    size = THUMB[0] * THUMB[1]
    return [out[i:i + size] for i in range(0, len(out), size)]


def encode_window(source, target, start, frames=WINDOW_FRAMES):
    """Frames start .. start+frames-1 of source, re-encoded. Written under another name, then moved into place."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.stem + ".part.mp4")
    run_ffmpeg(["-y", "-loglevel", "error", "-i", str(source), "-map", "0:v:0", "-vf",
                f"trim=start_frame={start}:end_frame={start + frames},setpts=PTS-STARTPTS", *ENCODE, str(partial)])
    os.replace(partial, target)


def difference(first, second):
    """Mean absolute grey difference of two equally long lists of thumbnails."""
    total = sum(sum(map(abs, map(operator.sub, a, b))) for a, b in zip(first, second))
    return total / sum(map(len, first))


def window_problem(source_thumbs, clip_thumbs, start, frames=WINDOW_FRAMES):
    """None if the clip shows source frames start.. ; else why not. Shifts of one frame must not fit better."""
    if len(clip_thumbs) != frames:
        return f"{len(clip_thumbs)} frames instead of {frames}"
    worst = max(difference([source_thumbs[start + i]], [clip_thumbs[i]]) for i in range(frames))
    if worst > 4.0:
        return f"a frame differs from its source frame by {worst:.1f} grey levels"
    here = difference(source_thumbs[start:start + frames], clip_thumbs)
    for shift in (-1, 1):
        if 0 <= start + shift and start + shift + frames <= len(source_thumbs):
            there = difference(source_thumbs[start + shift:start + shift + frames], clip_thumbs)
            if here > there * 1.02 + 0.01:
                return f"fits better {shift:+d} frame away"
    return None


def bad_sources(scenes):
    """{scene: reason} for source videos that cannot be used, and thumbnails of the good ones."""
    bad, good = {}, {}
    for scene in scenes:
        path = source_path(scene)
        if not path.exists():
            bad[scene] = "source video missing"
        elif shape(relative(path)) != (WIDTH, HEIGHT, float(FPS)):
            bad[scene] = "source video is not 640x360 at 24 fps"
        else:
            thumbs = thumbnails(relative(path))
            if len(thumbs) != SOURCE_FRAMES:
                bad[scene] = f"source video has {len(thumbs)} frames instead of {SOURCE_FRAMES}"
            else:
                good[scene] = thumbs
    return bad, good


def verify_files(manifest, folder=FRESH):
    """List of problems with the clips on disk."""
    problems, sources = [], {}
    for video in manifest["videos"]:
        clip, source = folder / video["path"], ROOT / video["source_path"]
        if not clip.exists() or not source.exists():
            problems.append(f"{video['video_id']}: clip or source missing")
            continue
        if sha256(clip) != video["sha256"] or clip.stat().st_size != video["bytes"]:
            problems.append(f"{video['video_id']}: clip differs from the manifest")
        if sha256(source) != video["source_sha256"]:
            problems.append(f"{video['video_id']}: source video differs from the manifest")
        if shape(relative(clip)) != (WIDTH, HEIGHT, float(FPS)):
            problems.append(f"{video['video_id']}: wrong size or frame rate")
        if video["source_path"] not in sources:
            sources[video["source_path"]] = thumbnails(video["source_path"])
        reason = window_problem(sources[video["source_path"]], thumbnails(relative(clip)), video["source_start_frame"])
        if reason:
            problems.append(f"{video['video_id']}: {reason}")
    return problems


def stop_on(problems):
    if problems:
        raise SystemExit("NOT READY:\n" + "\n".join(problems))


def generate():
    if not FFMPEG.exists():
        raise SystemExit("ffmpeg not found")
    scenes = load_scenes()
    bad, _ = bad_sources(scenes)
    manifest = build_plan(scenes, bad)
    stop_on(validate(manifest))
    print(f"cutting {len(manifest['videos'])} clips ...", flush=True)
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        list(pool.map(lambda v: encode_window(ROOT / v["source_path"], FRESH / v["path"],
                                              v["source_start_frame"]), manifest["videos"]))
    hashes = {}
    for video in manifest["videos"]:
        clip = FRESH / video["path"]
        if video["source_path"] not in hashes:
            hashes[video["source_path"]] = sha256(ROOT / video["source_path"])
        video.update(source_sha256=hashes[video["source_path"]], sha256=sha256(clip), bytes=clip.stat().st_size)
    manifest["provenance"]["ffmpeg"] = run_ffmpeg(["-version"])[0].decode("utf-8", "replace").split(" Copyright")[0]
    print("checking every clip frame by frame ...", flush=True)
    stop_on(verify_files(manifest))
    FRESH.mkdir(parents=True, exist_ok=True)
    temporary = MANIFEST.with_suffix(".part")
    temporary.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, MANIFEST)
    return manifest


def report(manifest):
    print(json.dumps(manifest["counts"], indent=1))
    used = {e["scene"] for e in manifest["events"]}
    left = sorted({x["scene"] for x in manifest["exclusions"]} - used)
    print(f"scenes left out entirely ({len(left)}): {', '.join(left) or 'none'}")
    for record in manifest["exclusions"]:
        if record["scene"] in left:
            what = " ".join(str(record[k]) for k in ("object", "action", "source_frame") if record[k] is not None)
            print(f"  {record['scene']} {what}: {record['reason']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="plan and check in memory, write nothing")
    mode.add_argument("--verify", action="store_true", help="check the written manifest and clips")
    args = parser.parse_args()
    if args.check:
        scenes = load_scenes()
        manifest = build_plan(scenes, {s: "source video missing" for s in scenes if not source_path(s).exists()})
        stop_on(validate(manifest))
        report(manifest)
        print("Plan is sound. Nothing was written; the videos were not decoded.")
    elif args.verify:
        if not MANIFEST.exists():
            raise SystemExit("v2/fresh/manifest.json not found: run python v2/make_controls.py first")
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        stop_on(validate(manifest) + verify_files(manifest))
        report(manifest)
        print("READY: manifest and clips agree.")
    else:
        report(generate())
        print("READY: v2/fresh/manifest.json and v2/fresh/clips/ written and checked. No model was run.")


if __name__ == "__main__":
    main()
