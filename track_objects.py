"""Find and follow people and objects in a video with YOLO, then compare with the true boxes.

Run project_boxes.py on the scene first: it writes the true boxes this script compares with.
Writes <scene>/tracks_<video>.json (every detection) and <scene>/tracks_<video>.mp4 (drawn).

Words used in the printed table:
    in place   frames where YOLO has a box of the right kind that overlaps the true box enough
    ids        how many different track numbers those boxes carry (1 is perfect)
    followed   frames where the object's main track number is present, wherever it is
    off by     distance between that track's centre and the true centre, % of picture width

"followed" high but "in place" low means YOLO sees the object, but the video put it somewhere else.

Usage (from video-claim-verification/, with ffmpeg on PATH):
    python track_objects.py scenes/street_crossing clay
    python track_objects.py scenes/ball_kick clay --kind ball="sports ball"
"""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from project_boxes import draw


def overlap(a, b):
    """IoU: shared area divided by total area. 0 = apart, 1 = identical."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def track_video(video, model_name, width, height):
    """YOLO + tracker on every frame. Boxes are scaled to the size of the true boxes."""
    model = YOLO(model_name)
    frames = []
    for result in model.track(str(video), stream=True, persist=True, tracker="botsort.yaml", verbose=False):
        scale = np.array([width, height, width, height]) / np.array(result.orig_shape[::-1] * 2)
        found = result.boxes
        numbers = found.id.int().tolist() if found.id is not None else [None] * len(found)
        frames.append([{"id": number, "kind": result.names[int(kind)], "conf": round(float(conf), 3),
                        "box": [round(float(v), 1) for v in box * scale]}
                       for number, kind, conf, box in zip(numbers, found.cls, found.conf, found.xyxy.cpu().numpy())])
    return frames


def match(expected, kinds, detections, min_overlap):
    """Pair each true box with at most one detection of the same kind, best total overlap first."""
    names = [name for name, box in expected.items() if box]
    if not names or not detections:
        return {}
    scores = np.array([[overlap(expected[name], d["box"]) if d["kind"] == kinds[name] else 0.0
                        for d in detections] for name in names])
    rows, columns = linear_sum_assignment(-scores)
    return {names[r]: detections[c] for r, c in zip(rows, columns) if scores[r, c] >= min_overlap}


def compare(truth, kinds, frames, min_overlap):
    """One summary row per true object."""
    width, rows = truth["width"], {}
    matches = [match({name: track[f] for name, track in truth["objects"].items()}, kinds, detections, min_overlap)
               for f, detections in enumerate(frames)]
    for name, track in truth["objects"].items():
        numbers = Counter(m[name]["id"] for m in matches if name in m and m[name]["id"] is not None)
        main_id = numbers.most_common(1)[0][0] if numbers else None
        pairs = [(box, d["box"]) for box, detections in zip(track, frames) for d in detections
                 if box and main_id is not None and d["id"] == main_id]
        off = [100 * np.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]) / 2 / width for a, b in pairs]
        rows[name] = {"in_view": sum(box is not None for box in track), "in_place": sum(name in m for m in matches),
                      "ids": len(numbers), "main_id": main_id, "followed": len(pairs),
                      "off_median_pct": round(float(np.median(off)), 2) if off else None,
                      "off_max_pct": round(float(max(off)), 2) if off else None}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", type=Path)
    parser.add_argument("video", choices=["clay", "final"], help="which video in the scene folder")
    parser.add_argument("--model", default="weights/yolo11n.pt")
    parser.add_argument("--kind", action="append", default=[], metavar="NAME=KIND",
                        help="YOLO's word for an object, when the scene's own word differs")
    parser.add_argument("--min-overlap", type=float, default=0.3)
    args = parser.parse_args()

    truth = json.loads((args.scene / "boxes.json").read_text(encoding="utf-8"))
    trace = json.loads((args.scene / "render/trace.json").read_text(encoding="utf-8"))
    kinds = {name: "person" if name in trace["actors"] else trace["props"][name]["semantic"]
             for name in truth["objects"]} | dict(item.split("=", 1) for item in args.kind)

    width, height = truth["width"], truth["height"]
    video = args.scene / f"{args.video}.mp4"
    frames = track_video(video, args.model, width, height)
    count = len(next(iter(truth["objects"].values())))
    if len(frames) != count:
        raise SystemExit(f"{video} has {len(frames)} frames but the scene has {count}")

    rows = compare(truth, kinds, frames, args.min_overlap)
    (args.scene / f"tracks_{args.video}.json").write_text(json.dumps(
        {"model": args.model, "width": width, "height": height, "summary": rows, "frames": frames}), encoding="utf-8")

    drawn = {}
    for number, detections in enumerate(frames):
        for d in detections:
            drawn.setdefault(f"{d['kind']} {d['id']}", [None] * count)[number] = d["box"]
    draw(drawn or {"nothing": [None] * count}, video, args.scene / f"tracks_{args.video}.mp4", width, height, truth["fps"])

    print(f"{args.scene.name} / {args.video} / {args.model}")
    for name, row in rows.items():
        print(f"  {name}: in view {row['in_view']}, in place {row['in_place']}, ids {row['ids']}, followed "
              f"{row['followed']}, off by {row['off_median_pct']}% (most {row['off_max_pct']}%)")
    people = [sum(d["kind"] == "person" for d in detections) for detections in frames]
    print(f"  people detected per frame: median {int(np.median(people))}, most {max(people)}")


if __name__ == "__main__":
    main()
