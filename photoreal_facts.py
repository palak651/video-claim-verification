"""Turn the hand marks of the photoreal clips into scene folders that the checkers can read.

For every marked clip this writes photoreal/scenes/<scene>/ with the same files as a clay scene:
    clay.mp4        the PHOTOREAL video (640x360, 144 frames, no sound). The name is kept so that the
                    checking scripts and the Kaggle notebook run unchanged; the picture is photoreal.
    boxes.json      a box per object per frame: the boxes drawn by hand, with a straight line between them
                    ("drawn" lists the frames drawn by hand; the tracker starts from one of those)
    facts.json      statements from make_facts.py, with times from the marked frames
    names.json      the same as the clay scene
    render/trace.json   only what kind each object is

A clip whose marks do not allow the statements (for example the video dropped an object, or nothing moves)
is listed at the end and left out. Say so in the report: it is a finding, not a mistake to hide.

Usage (from video-claim-verification/, with ffmpeg on PATH):
    python photoreal_facts.py                 # every clip in photoreal/marks/
    python photoreal_facts.py --marks <folder> --out <folder>    # other marks, other output
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from make_facts import facts_for

ROOT = Path(__file__).resolve().parent


def interpolate(drawn, frames):
    """One box (or None) per frame: the drawn boxes, and a straight line between neighbouring drawn boxes."""
    keys = sorted(int(k) for k in drawn)
    track = [None] * frames
    for first, second in zip(keys, keys[1:]):
        a, b = drawn[str(first)], drawn[str(second)]
        for f in range(first, second + 1):
            share = (f - first) / (second - first)
            track[f] = [round(x + share * (y - x), 1) for x, y in zip(a, b)] if a and b else None
    for key in keys:
        track[key] = drawn[str(key)]
    return track


def read_marks(marks):
    """(tracks, drawn frames, spans) from one marks file."""
    fps, frames = marks["fps"], marks["frames"]
    tracks, drawn, spans = {}, {}, {}
    for name, mark in marks["objects"].items():
        if not mark["present"]:
            tracks[name], drawn[name], spans[name] = [None] * frames, [], None
            continue
        tracks[name] = interpolate(mark["boxes"], frames)
        drawn[name] = sorted(int(k) for k, box in mark["boxes"].items() if box)
        spans[name] = (mark["start"] / fps, mark["stop"] / fps) if mark["moves"] else None
    return tracks, drawn, spans


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--marks", type=Path, default=ROOT / "photoreal/marks")
    parser.add_argument("--out", type=Path, default=ROOT / "photoreal/scenes")
    args = parser.parse_args()
    made, left_out, unfinished = [], [], []
    for file in sorted(args.marks.glob("*.json")):
        marks = json.loads(file.read_text(encoding="utf-8"))
        scene = marks["scene"]
        if not marks["complete"]:
            unfinished.append(scene)
            continue
        names = json.loads((ROOT / "scenes" / scene / "names.json").read_text(encoding="utf-8"))
        tracks, drawn, spans = read_marks(marks)
        truth = {"width": marks["width"], "height": marks["height"], "fps": marks["fps"], "objects": tracks}
        try:
            result = facts_for(scene, truth, names, None, spans, marks["extra_people"], marks["extra_other"])
        except SystemExit as reason:
            left_out.append(f"{scene}: {reason}")
            continue
        folder = args.out / scene
        (folder / "render").mkdir(parents=True, exist_ok=True)
        (folder / "boxes.json").write_text(json.dumps({**truth, "drawn": drawn}), encoding="utf-8")
        (folder / "facts.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        shutil.copyfile(ROOT / "scenes" / scene / "names.json", folder / "names.json")
        kinds = {"person": "person", "car": "car", "ball": "prop"}
        trace = {"actors": {n: {} for n, (_, kind) in names.items() if kind == "person"},
                 "props": {n: {"semantic": kinds[kind]} for n, (_, kind) in names.items() if kind != "person"}}
        (folder / "render/trace.json").write_text(json.dumps(trace), encoding="utf-8")
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(ROOT / "photoreal/done" / f"{scene}.mp4"),
                        "-vf", f"scale={marks['width']}:{marks['height']}", "-r", str(marks["fps"]), "-frames:v",
                        str(marks["frames"]), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(folder / "clay.mp4")], check=True)
        true = sum(f["holds"] for f in result["facts"])
        timing = sum(f["type"] == "timing" for f in result["facts"])
        note = f" (only {timing} timing statements: fewer than two movements start or stop inside the clip)" if timing < 6 else ""
        made.append(f"{scene}: {true} true, {len(result['facts']) - true} false{note}")
    print(f"{len(made)} clips written to {args.out}")
    print("\n".join(made))
    if unfinished:
        print(f"not complete yet ({len(unfinished)}): {', '.join(unfinished)}")
    if left_out:
        print("LEFT OUT (no statements possible):\n" + "\n".join(left_out))


if __name__ == "__main__":
    main()
