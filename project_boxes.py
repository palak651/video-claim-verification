"""True pixel boxes: where the scene says each person and moving object is, in every frame.

Reads <scene>/render/trace.json (3D positions in metres), projects them through the camera, then
writes <scene>/boxes.json and, if <scene>/clay.mp4 exists, draws the boxes on it as <scene>/boxes.mp4.
The maths is explained in docs/camera-projection.md.

Usage (from video-claim-verification/, with ffmpeg on PATH):
    python project_boxes.py scenes/street_crossing
"""
import argparse
import itertools
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

COLOURS = ["yellow", "lime", "red", "cyan", "magenta", "orange"]
NEAR = 0.05  # metres; the renderer draws nothing closer than this


def project(points, camera_matrix, focal_px, width, height):
    """3D points in metres -> pixel x, pixel y, and depth (metres in front of the camera)."""
    points = np.c_[np.asarray(points, float), np.ones(len(points))]
    x, y, z, _ = np.linalg.inv(camera_matrix) @ points.T  # world -> seen from the camera
    depth = -z                                            # the camera looks along its own -Z
    safe = np.maximum(depth, NEAR)
    return width / 2 + focal_px * x / safe, height / 2 - focal_px * y / safe, depth


def corners(prop, frame):
    """The 8 corners of an object's 3D box."""
    if "bbox_min_t" in prop:
        low, high = prop["bbox_min_t"][frame], prop["bbox_max_t"][frame]
    else:  # the trace keeps a single box for anything that never moves
        low, high = prop["bbox_min"], prop["bbox_max"]
    return list(itertools.product(*zip(low, high)))


def points_of(thing, frame):
    """3D points that enclose one person or object, each with a thickness (radius) in metres."""
    actor, parts = thing
    points, radii = [], []
    if actor and is_shown(actor, frame):
        for joint_a, joint_b, radius in actor["capsules"]:
            for joint in (joint_a, joint_b):
                points.append(actor["joints"][joint][frame])
                radii.append(radius)
    for part in parts:
        if is_shown(part, frame):
            points += corners(part, frame)
            radii += [0] * 8
    return points, np.array(radii, float)


def is_shown(thing, frame):
    """False while the scene hides this thing. Props only carry the flag if they are ever hidden."""
    return "visible" not in thing or thing["visible"][frame]


def is_part_of(name, prop, person):
    """Clothes and heads are separate props attached to their owner and named <person>_<thing>."""
    attached = any(holder["to"] == person for holder in prop.get("held_by", []))
    return attached and (prop["semantic"] == "person" or name.startswith(person + "_"))


def pixel_box(points, radii, camera_matrix, focal_px, width, height):
    """Smallest pixel rectangle around all points, cut at the picture edge. None if out of view."""
    if not points:
        return None
    x, y, depth = project(points, camera_matrix, focal_px, width, height)
    front = depth > NEAR
    if not front.any():
        return None
    x, y, r = x[front], y[front], focal_px * radii[front] / depth[front]
    left, right = max((x - r).min(), 0), min((x + r).max(), width)
    top, bottom = max((y - r).min(), 0), min((y + r).max(), height)
    if left >= right or top >= bottom:
        return None
    return [round(float(v), 1) for v in (left, top, right, bottom)]


def all_boxes(trace, width, height):
    """{object name: [box or None for each frame]}"""
    # everything that moves, and cars and balls even when they stand still (they must be counted)
    moving = {name: prop for name, prop in trace["props"].items()
              if prop["animated"] or prop["semantic"] == "car" or name.endswith("ball")}
    things = {}
    for person, actor in trace["actors"].items():
        parts = [name for name, prop in moving.items() if is_part_of(name, prop, person)]
        things[person] = (actor, [moving.pop(name) for name in parts])
    for name, prop in moving.items():
        if prop["semantic"] == "person":  # the trace holds no size for these, so no box is possible
            raise SystemExit(f"{name} is a person without a rig; add \"rig\": \"humanoid\" in make_spec.py")
        things[name] = (None, [prop])
    boxes = {name: [None] * trace["meta"]["frames"] for name in things}
    for shot in trace["shots"]:
        camera = trace["cameras"][shot["camera"]]
        for frame in range(shot["frames"][0], shot["frames"][1] + 1):
            # lens and sensor are in mm; the sensor spans the longer side of the picture
            focal_px = camera["lens"][frame] / camera["sensor_width"] * max(width, height)
            matrix = np.array(camera["matrix_world"][frame])
            for name, thing in things.items():
                boxes[name][frame] = pixel_box(*points_of(thing, frame), matrix, focal_px, width, height)
    return boxes


def draw(boxes, video_in, video_out, width, height, fps):
    """Decode the clay video, draw each frame's boxes, encode it again."""
    quiet = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24"]
    data = subprocess.run([*quiet, "-i", str(video_in), *raw, "-s", f"{width}x{height}", "-"],
                          capture_output=True, check=True).stdout
    frames = np.frombuffer(data, np.uint8).reshape(-1, height, width, 3)
    count = len(next(iter(boxes.values())))
    if len(frames) != count:
        raise SystemExit(f"{video_in} has {len(frames)} frames but the scene has {count}")
    out = []
    for number, pixels in enumerate(frames):
        image = Image.fromarray(pixels)
        pen = ImageDraw.Draw(image)
        for (name, track), colour in zip(boxes.items(), itertools.cycle(COLOURS)):
            if track[number]:
                pen.rectangle(track[number], outline=colour, width=2)
                pen.text((track[number][0] + 3, max(track[number][1] - 12, 0)), name, fill=colour)
        out.append(image.tobytes())
    subprocess.run([*quiet, *raw, "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(video_out)], input=b"".join(out), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", type=Path, help="scene folder, for example scenes/street_crossing")
    scene = parser.parse_args().scene
    trace = json.loads((scene / "render/trace.json").read_text(encoding="utf-8"))
    # The size really rendered; the trace holds the size asked for, which the renderer may round.
    width, height = json.loads((scene / "render/dsl/meta.json").read_text(encoding="utf-8"))["resolution"]
    boxes = all_boxes(trace, width, height)
    if not boxes:
        raise SystemExit("the scene has no people or moving objects")
    (scene / "boxes.json").write_text(json.dumps(
        {"width": width, "height": height, "fps": trace["meta"]["fps"],
         "box": "left, top, right, bottom in pixels; null = out of view or not shown", "objects": boxes}), encoding="utf-8")
    if (scene / "clay.mp4").exists():
        draw(boxes, scene / "clay.mp4", scene / "boxes.mp4", width, height, trace["meta"]["fps"])
    for name, track in boxes.items():
        print(f"{name}: in view in {sum(b is not None for b in track)} of {len(track)} frames")


if __name__ == "__main__":
    main()
