"""Follow each object in the clay video with SAM 2.1 tiny, then compare with the true boxes.

YOLO does not recognise clay shapes (it never found the clay car). SAM 2 does not need to know what an
object is: it gets one box around the object in one frame, then follows those pixels.

That one box comes from the true boxes, so this tracker gets help that YOLO does not get. Say so in the report.
The start frame is the first one where the object is fully in the picture and apart from the other objects.
From there it is followed forwards to the end and backwards to the beginning.

Run project_boxes.py on the scene first. Writes <scene>/sam_clay.json and <scene>/sam_clay.mp4
(--out changes the name).

Words used in the printed table:
    in place   frames where the followed box overlaps that object's true box enough
    followed   frames in view where there is any box for the object
    ghost      frames where the object is out of view but there is still a box
    off by     distance between the two centres, % of picture width

It runs on a laptop without a GPU. It stops by itself when free memory falls below --min-free-mb.

Usage (from video-claim-verification/, with ffmpeg on PATH):
    python track_clay.py scenes/street_crossing
    python track_clay.py scenes/street_crossing --model weights/sam2.1_b.pt --out sam_clay_base
"""
import argparse
import json
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
import psutil
import torch
from ultralytics.models.sam import SAM2VideoPredictor

from project_boxes import draw
from track_objects import compare


def start_frame(name, objects, width, height, drawn=None):
    """First frame where the object is whole and alone, else first where it is whole, else its biggest.

    drawn: {object: frames whose box was drawn by hand}. Boxes between those frames are only a straight line
    between two drawn boxes, so they are not used to start from.
    """
    def whole(b):
        return b[0] > 0 and b[1] > 0 and b[2] < width and b[3] < height

    def apart(a, b):
        return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]

    track = objects[name]
    seen = [f for f, box in enumerate(track) if box and (drawn is None or f in drawn[name])]
    if not seen:
        return None
    inside = [f for f in seen if whole(track[f])]
    alone = [f for f in inside if all(apart(track[f], other[f]) for key, other in objects.items()
                                      if key != name and other[f])]
    if alone or inside:
        return (alone or inside)[0]
    return max(seen, key=lambda f: (track[f][2] - track[f][0]) * (track[f][3] - track[f][1]))


def follow(files, box, model, size, min_free_mb, device="cpu"):
    """Follow one object through the pictures in the given order. One box (or None) per picture."""
    predictor = SAM2VideoPredictor(overrides={"model": model, "imgsz": size, "device": device, "conf": 0.25,
                                              "save": False, "verbose": False, "task": "segment", "mode": "predict"})
    boxes = []
    for result in predictor(source=[str(f) for f in files], bboxes=[box], stream=True):
        found = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else []
        boxes.append([round(float(v), 1) for v in found[0]] if len(found) else None)
        free = psutil.virtual_memory().available / 1e6
        if free < min_free_mb:
            raise SystemExit(f"Stopped: only {free:.0f} MB of memory left. Close some programs or use a smaller --size.")
    return boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--model", default="weights/sam2.1_t.pt")
    parser.add_argument("--out", default="sam_clay", help="name of the files to write, so two models can be compared")
    parser.add_argument("--size", type=int, default=512, help="picture size inside the model; bigger needs more memory")
    parser.add_argument("--device", default="cpu", help="cpu, or cuda:0 on a machine with a GPU")
    parser.add_argument("--min-overlap", type=float, default=0.3)
    parser.add_argument("--min-free-mb", type=int, default=350)
    args = parser.parse_args()
    torch.set_num_threads(psutil.cpu_count(logical=False))

    truth = json.loads((args.scene / "boxes.json").read_text(encoding="utf-8"))
    objects, width, height = truth["objects"], truth["width"], truth["height"]
    count = len(next(iter(objects.values())))
    video = args.scene / "clay.mp4"
    tracks, starts, begun = {}, {}, time.time()

    with tempfile.TemporaryDirectory() as folder:
        reader, files = cv2.VideoCapture(str(video)), []
        while True:
            ok, picture = reader.read()
            if not ok:
                break
            files.append(Path(folder) / f"{len(files):05d}.png")
            cv2.imwrite(str(files[-1]), picture)
        reader.release()
        if len(files) != count or picture_size(files[0]) != (width, height):
            raise SystemExit(f"{video} does not match boxes.json ({count} frames of {width}x{height})")

        for name, track in objects.items():
            starts[name] = first = start_frame(name, objects, width, height, truth.get("drawn"))
            if first is None:
                tracks[name] = [None] * count
                continue
            forward = follow(files[first:], track[first], args.model, args.size, args.min_free_mb, args.device)
            backward = follow(files[first::-1], track[first], args.model, args.size, args.min_free_mb, args.device) if first else [None]
            tracks[name] = backward[:0:-1] + forward
            print(f"  {name} done, started from frame {first}, {time.time() - begun:.0f} s so far", flush=True)

    # Each box carries its object's own name, so following the wrong person never counts as correct.
    frames = [[{"id": name, "kind": name, "box": tracks[name][f]} for name in objects if tracks[name][f]]
              for f in range(count)]
    rows = compare(truth, {name: name for name in objects}, frames, args.min_overlap)
    for name, row in rows.items():
        row["start_frame"] = starts[name]
        row["ghost"] = sum(box is not None and true is None for box, true in zip(tracks[name], objects[name]))
    (args.scene / f"{args.out}.json").write_text(json.dumps(
        {"model": args.model, "size": args.size, "width": width, "height": height, "summary": rows, "objects": tracks}),
        encoding="utf-8")
    draw(tracks, video, args.scene / f"{args.out}.mp4", width, height, truth["fps"])

    print(f"{args.scene.name} / clay / {args.model} at {args.size}")
    for name, row in rows.items():
        print(f"  {name}: in view {row['in_view']}, in place {row['in_place']}, followed {row['followed']}, ghost "
              f"{row['ghost']}, off by {row['off_median_pct']}% (most {row['off_max_pct']}%)")
    memory = psutil.Process().memory_info()
    peak = getattr(memory, "peak_wset", memory.rss)  # Windows records the peak; elsewhere show current use
    print(f"  took {time.time() - begun:.0f} s, memory used {peak / 1e6:.0f} MB")


def picture_size(file):
    tall, wide = cv2.imread(str(file)).shape[:2]
    return wide, tall


if __name__ == "__main__":
    main()
