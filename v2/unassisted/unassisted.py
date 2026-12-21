"""Unassisted start boxes for the photoreal tracker: YOLO finds, colour assigns, SAM follows.

v1 (track_clay.py) starts SAM 2.1 from one true, hand-drawn box per object. This script starts it
from YOLO detections instead: YOLO runs on every frame (v1 needs it for the count statements
anyway) and only the early frames are used to place the named objects. Each detection is given to
an object ("the person in the blue shirt") using nothing but its class and the colour of the
pixels inside the box. SAM 2.1 tiny then follows each object exactly as in v1 (forward and
backward from one start frame). check_tracks.doubt turns the tracks into one doubt per statement.

One JSON per scene is written under --out. A scene whose file exists is skipped, so a long run can
stop and start again without losing finished scenes.

--device runs YOLO and SAM on a GPU (default: cuda when torch finds one, else cpu). A scene folder
needs names.json and clay.mp4. boxes.json is used when it is there, for the printed summary and the
hand-box comparison; without it (the Colab bundle) the tracks are followed the same way and those
two comparisons are left empty.

Usage (from video-claim-verification/):
    python v2/unassisted/unassisted.py --only car_stop roles_5
    python v2/unassisted/unassisted.py             # all 40 photoreal scenes
    python v2/unassisted/unassisted.py --device cuda:0
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # v1 modules (track_clay, track_objects, check_tracks) live at the top
    sys.path.insert(0, str(ROOT))

# Reference hues in OpenCV units (0-180), and how far a pixel may be from one and still count.
HUES = {"red": 0.0, "orange": 15.0, "yellow": 25.0, "green": 65.0, "blue": 110.0, "purple": 140.0}
HUE_TOLERANCE = 22.0
YOLO_CLASS = {"person": "person", "car": "car", "ball": "sports ball"}


def find_scenes(folder):
    """Scene folders that have names.json, sorted by name (boxes.json is optional)."""
    return sorted(path.parent for path in Path(folder).glob("*/names.json"))


def video_info(video):
    """(width, height, fps) read from the video itself, for scenes without boxes.json."""
    reader = cv2.VideoCapture(str(video))
    if not reader.isOpened():
        raise RuntimeError(f"{video}: cannot be opened")
    width = int(round(reader.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(reader.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = int(round(reader.get(cv2.CAP_PROP_FPS)))
    reader.release()
    if not width or not height:
        raise RuntimeError(f"{video}: no picture size")
    return width, height, fps


def resolve_device(device, torch):
    """The device asked for, or cuda:0 when a GPU is there and none was asked for."""
    if device:
        return device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def parse_colour(phrase):
    """The colour word of a name like 'the person in the blue shirt' or 'the red car'."""
    for word in phrase.replace(",", " ").split():
        if word in HUES:
            return word
    return None


def hue_distance(hue, reference):
    """Distance between hues on the colour circle (0 and 180 are both red)."""
    gap = np.abs(np.asarray(hue, np.float32) - reference)
    return np.minimum(gap, 180.0 - gap)


def colour_share(frame, box, kind, colour, tolerance=HUE_TOLERANCE):
    """Share of the colourful pixels in a box that are close to this colour, 0 to 1.

    People are read on the torso only (the middle of the box, above the waist), because the
    shirt is there and legs, shoes and skin add other colours. Cars and balls use the whole box.
    """
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
    if x2 - x1 < 3 or y2 - y1 < 3 or colour not in HUES:
        return 0.0
    crop = frame[y1:y2, x1:x2]
    if kind == "person":
        h, w = crop.shape[:2]
        crop = crop[int(0.18 * h):int(0.55 * h), int(0.30 * w):int(0.70 * w)]
        if crop.size == 0:
            return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0].astype(np.float32), hsv[..., 1], hsv[..., 2]
    keep = (sat >= 40) & (val >= 30)
    if keep.sum() < 10:
        return 0.0
    return float(np.mean(hue_distance(hue[keep], HUES[colour]) <= tolerance))


def frame_assignment(frame, detections, objects, min_score=0.15, margin=0.05):
    """Give detections to named objects for one frame.

    objects: {name: {"kind": "person", "colour": "blue"}}. Returns {name: record}, where a record
    with box None means the object lost its best detection to another object. Records carry the
    reasons an assignment is not clear.
    """
    names = sorted(objects)
    scores = np.zeros((len(names), len(detections)))
    for i, name in enumerate(names):
        meta = objects[name]
        for j, detection in enumerate(detections):
            if detection["kind"] == YOLO_CLASS.get(meta["kind"]):
                scores[i, j] = colour_share(frame, detection["box"], meta["kind"], meta["colour"])
    found = {}
    if len(names) and len(detections):
        rows, columns = linear_sum_assignment(-scores)
        for r, c in zip(rows, columns):
            if scores[r, c] < min_score:
                continue
            flags = []
            rivals = [scores[r, j] for j in range(len(detections)) if j != c]
            if rivals and max(rivals) >= scores[r, c] - margin:
                flags.append(f"another box scores {max(rivals):.2f}")
            others = [(scores[i, c], names[i]) for i in range(len(names)) if i != r and scores[i, c] >= scores[r, c] - margin]
            if others:
                best = max(others)
                flags.append(f"also matches {best[1]} ({best[0]:.2f})")
            found[names[r]] = {"box": [round(float(v), 1) for v in detections[c]["box"]],
                               "kind": detections[c]["kind"], "score": round(float(scores[r, c]), 3),
                               "flags": flags}
    for i, name in enumerate(names):
        if name in found or not len(detections):
            continue
        best = int(np.argmax(scores[i]))
        if scores[i, best] >= min_score:
            found[name] = {"box": None, "kind": detections[best]["kind"], "score": round(float(scores[i, best]), 3),
                           "flags": [f"best box taken by another object ({scores[i, best]:.2f})"]}
    return found, scores


def apart(a, b):
    """True when two boxes do not overlap at all."""
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def choose_start(names, history, width, height):
    """First frame where each object is whole, alone and clearly assigned.

    history: one frame_assignment result per early frame. Falls back to the first frame with an
    accepted box when no frame is clean, and to frame None when the object was never assigned.
    """
    starts = {}
    for name in names:
        candidates = [(f, frame[name]) for f, frame in enumerate(history) if name in frame and frame[name]["box"]]
        clean = []
        for f, record in candidates:
            box = record["box"]
            whole = box[0] > 0 and box[1] > 0 and box[2] < width and box[3] < height
            alone = True
            for key in names:
                other = history[f].get(key, {}).get("box") if key != name else None
                if other is not None and not apart(box, other):
                    alone = False
                    break
            if whole and alone and not record["flags"]:
                clean.append(f)
        if clean:
            starts[name] = {"frame": clean[0], "reason": "clean"}
        elif candidates:
            f, record = candidates[0]
            why = "ambiguous" if record["flags"] else "not alone or at the edge"
            starts[name] = {"frame": f, "reason": f"fallback: {why}"}
        else:
            starts[name] = {"frame": None, "reason": "not found in the early frames"}
    return starts


def short(flags):
    return "; ".join(flags)


def hand_match(box, name, truth, frame, margin=0.1):
    """(hand_iou, best other object, its iou, wrong object) for one automatic start box.

    The hand box is the marked box of the named object at the same frame. A wrong object is
    returned when another object's box fits the automatic box clearly better than the named
    object's hand box does. Without a hand box, everything is None.
    """
    track = truth["objects"].get(name, [])
    hand = track[frame] if frame is not None and frame < len(track) else None
    if not hand or not box:
        return None, None, None, None
    hand_iou = round(iou(box, hand), 3)
    best = max(((iou(box, other_track[frame]), other) for other, other_track in truth["objects"].items()
                if other != name and frame < len(other_track) and other_track[frame]), default=(0.0, None))
    wrong = best[1] if best[1] is not None and best[0] > hand_iou + margin else None
    return hand_iou, best[1], round(best[0], 3), wrong


def run_scene(scene, yolo, assigner, args):
    """YOLO, assignment, SAM and the v1 summary for one scene. Returns the record to save."""
    from track_clay import follow
    from track_objects import compare

    begun = time.time()
    boxes = scene / "boxes.json"
    truth = json.loads(boxes.read_text(encoding="utf-8")) if boxes.exists() else None
    names = json.loads((scene / "names.json").read_text(encoding="utf-8"))
    width, height, fps = ((truth["width"], truth["height"], truth["fps"]) if truth
                          else video_info(scene / "clay.mp4"))
    objects = {name: {"phrase": phrase, "kind": kind, "colour": parse_colour(phrase)}
               for name, (phrase, kind) in names.items()}
    for name, meta in objects.items():
        if meta["colour"] is None:
            print(f"  {scene.name}/{name}: no colour in '{meta['phrase']}'", flush=True)

    reader = cv2.VideoCapture(str(scene / "clay.mp4"))
    detections, early, early_detections = [], [], []
    tracks, count = {}, 0
    with tempfile.TemporaryDirectory() as folder:
        files = []
        while True:
            ok, picture = reader.read()
            if not ok:
                break
            number = len(files)
            result = yolo.predict(picture, verbose=False, conf=0.25, device=args.device)[0]
            detections.append([{"kind": result.names[int(kind)], "conf": round(float(conf), 3),
                                "box": [round(float(v), 1) for v in box]}
                               for box, kind, conf in zip(result.boxes.xyxy.cpu().numpy(),
                                                          result.boxes.cls.cpu().numpy(),
                                                          result.boxes.conf.cpu().numpy())])
            if number < args.window:
                early.append(picture.copy())
                found = assigner.predict(picture, verbose=False, conf=0.25, device=args.device)[0]
                early_detections.append([{"kind": found.names[int(kind)], "conf": round(float(conf), 3),
                                          "box": [round(float(v), 1) for v in box]}
                                         for box, kind, conf in zip(found.boxes.xyxy.cpu().numpy(),
                                                                    found.boxes.cls.cpu().numpy(),
                                                                    found.boxes.conf.cpu().numpy())])
            path = Path(folder) / f"{number:05d}.png"
            cv2.imwrite(str(path), picture)
            files.append(path)
        reader.release()
        count = len(files)
        if not count:
            raise RuntimeError(f"{scene}: no frames read")
        if not early:
            raise RuntimeError(f"{scene}: no early frames for assignment (window {args.window})")
        if (width, height) != (early[0].shape[1], early[0].shape[0]):
            raise RuntimeError(f"{scene}: boxes.json says {width}x{height} but the video is another size")

        history = [frame_assignment(frame, early_detections[f], objects, args.min_score, args.margin)[0]
                   for f, frame in enumerate(early)]
        ambiguous = {name: [f for f, frame in enumerate(history) if name in frame and frame[name]["flags"]]
                     for name in objects}
        starts = choose_start(objects, history, width, height)

        for name in objects:
            start = starts[name]["frame"]
            if start is None:
                tracks[name] = [None] * count
                continue
            box = history[start][name]["box"]
            forward = follow(files[start:], box, args.sam, args.size, args.min_free_mb, args.device)
            backward = follow(files[start::-1], box, args.sam, args.size, args.min_free_mb, args.device) if start else [None]
            tracks[name] = backward[:0:-1] + forward
            print(f"  {scene.name}/{name}: SAM followed from frame {start} ({time.time() - begun:.0f} s so far)",
                  flush=True)

    # v1 summary: each box carries its object's own name, so the wrong person never counts as right
    rows = {}
    if truth is not None:  # the summary compares against the true boxes
        frames = [[{"id": name, "kind": name, "box": tracks[name][f]} for name in objects if tracks[name][f]]
                  for f in range(count)]
        rows = compare(truth, {name: name for name in objects}, frames, args.min_overlap)
        for name, row in rows.items():
            row["start_frame"] = starts[name]["frame"]
            row["ghost"] = sum(box is not None and true is None for box, true in zip(tracks[name], truth["objects"][name]))

    # was the automatic box the right object? Compare it with the hand boxes at the same frame
    for name, start in starts.items():
        record = {"phrase": objects[name]["phrase"], "kind": objects[name]["kind"],
                  "colour": objects[name]["colour"], **start, "score": None, "flags": [],
                  "ambiguous_frames": ambiguous[name],
                  "box": None, "hand_iou": None, "other": None, "other_iou": None, "wrong_object": None}
        frame = start["frame"]
        if frame is not None and name in history[frame]:
            record["score"] = history[frame][name]["score"]
            record["flags"] = history[frame][name]["flags"]
            record["box"] = history[frame][name]["box"]
            if truth is not None:  # the hand-box comparison needs the marks
                (record["hand_iou"], record["other"],
                 record["other_iou"], record["wrong_object"]) = hand_match(record["box"], name, truth, frame)
        starts[name].update(record)
        if record["frame"] is None or record["flags"] or record["wrong_object"]:
            print(f"  {scene.name}/{name}: start {record['frame']}, {record['reason']}"
                  + (f", flags: {short(record['flags'])}" if record["flags"] else "")
                  + (f", box fits {record['wrong_object']} better" if record["wrong_object"] else ""), flush=True)

    return {"scene": scene.name, "width": width, "height": height, "fps": fps, "frames": count,
            "yolo": args.yolo, "assign_yolo": args.assign_yolo, "sam": args.sam, "size": args.size,
            "window": args.window, "objects": tracks, "yolo_frames": detections, "assignments": starts,
            "summary": rows, "seconds": round(time.time() - begun, 1)}


def iou(a, b):
    """Shared area over total area: 0 = apart, 1 = identical."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def save_json(path, record):
    """Write a scene record so a stopped process cannot leave half a JSON file behind."""
    path = Path(path)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(record), encoding="utf-8")
    partial.replace(path)


def run_scenes(scenes, out, run_one, force=False, log=print):
    """Run each scene in turn; a failing scene is logged and the rest still run.

    run_one(scene) returns the record to save. A scene whose JSON already exists is skipped
    unless force is set. Returns {scene name: record, "saved" or "failed: ..."}.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    done = {}
    for number, scene in enumerate(scenes, 1):
        destination = out / f"{scene.name}.json"
        if destination.exists() and not force:
            log(f"[{number}/{len(scenes)}] {scene.name}: already saved, skipped")
            done[scene.name] = "saved"
            continue
        log(f"[{number}/{len(scenes)}] {scene.name}: start {time.strftime('%H:%M:%S')}")
        try:
            record = run_one(scene)
        except Exception as error:  # a scene that fails is retried on the next run
            log(f"[{number}/{len(scenes)}] {scene.name}: FAILED ({type(error).__name__}: {error})")
            done[scene.name] = f"failed: {type(error).__name__}: {error}"
            continue
        save_json(destination, record)
        log(f"[{number}/{len(scenes)}] {scene.name}: done in {record['seconds']} s")
        done[scene.name] = record
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, default=ROOT / "photoreal/scenes")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "runs")
    parser.add_argument("--only", nargs="+", default=[], help="scene names to run (default: all)")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many scenes")
    parser.add_argument("--force", action="store_true", help="run scenes that already have a saved file")
    parser.add_argument("--yolo", default=str(ROOT / "weights/yolo11n.pt"), help="detector for the count statements (v1 used yolo11n)")
    parser.add_argument("--assign-yolo", default=str(ROOT / "weights/yolo11s.pt"), help="detector for the start boxes")
    parser.add_argument("--sam", default=str(ROOT / "weights/sam2.1_t.pt"))
    parser.add_argument("--size", type=int, default=384, help="picture size inside SAM; v1 used 512")
    parser.add_argument("--device", default=None,
                        help="cpu, cuda:0, ... (default: cuda when a GPU is there, else cpu)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--window", type=int, default=48, help="early frames YOLO assigns objects on")
    parser.add_argument("--min-score", type=float, default=0.15)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--min-overlap", type=float, default=0.3)
    parser.add_argument("--min-free-mb", type=int, default=200)
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO
    torch.set_num_threads(args.threads)
    args.device = resolve_device(args.device, torch)
    yolo = YOLO(args.yolo)
    assigner = YOLO(args.assign_yolo)

    scenes = find_scenes(args.scenes)
    scenes = [scene for scene in scenes if not args.only or scene.name in args.only]
    if args.limit:
        scenes = scenes[:args.limit]
    print(f"{len(scenes)} scenes, YOLO {Path(args.yolo).name}, SAM {Path(args.sam).name} at {args.size} "
          f"on {args.device}", flush=True)
    run_scenes(scenes, args.out, lambda scene: run_scene(scene, yolo, assigner, args), args.force)


if __name__ == "__main__":
    main()
