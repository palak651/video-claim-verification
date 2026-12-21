"""The tracker checker: compare each statement in facts.json with what the trackers saw.

Uses two files in each scene folder:
    sam_clay.json     SAM 2 boxes (track_clay.py) for timing, position and roles. SAM is given one true box
                      per object, so it knows which objects exist and which is which.
    tracks_clay.json  YOLO boxes (track_objects.py) for counting. SAM cannot count fairly, because the
                      number of boxes it starts from is already the answer. YOLO gets no help.

Writes results/checks/tracker.json: {fact id: how far the statement is from what was seen}.
0 means "exactly what I saw". score.py decides how far is too far.

Usage (from video-claim-verification/):
    python check_tracks.py scenes/car_stop [more scenes]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from make_facts import movement, place, relation

YOLO_KINDS = {"person": ["person"], "all": ["person", "car", "sports ball"]}
MISSING = 1e6  # the tracker never saw what the statement is about


def seen_count(frames, what):
    """Typical number of boxes of this kind in one frame."""
    return int(round(np.median([sum(d["kind"] in YOLO_KINDS[what] for d in frame) for frame in frames])))


def doubt(fact, tracks, yolo_frames, width, fps):
    check = fact["check"]
    if fact["type"] == "count":
        return abs(seen_count(yolo_frames, check["what"]) - check["value"])
    if fact["type"] == "roles":
        return 0 if relation(check, tracks, width, fps) else 1
    track = tracks[check["object"]]
    if fact["type"] == "timing":
        span = movement(track, width, fps)
        return abs(span[check["what"] == "stops"] - check["value"]) if span else MISSING
    seen = place(track, width, check["moment"] == "end")
    if seen is None:
        return MISSING
    return max(check["third"] * 100 / 3 - seen, seen - (check["third"] + 1) * 100 / 3, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("results/checks/tracker.json"))
    args = parser.parse_args()
    answers = {}
    for scene in args.scenes:
        facts = json.loads((scene / "facts.json").read_text(encoding="utf-8"))
        sam = json.loads((scene / "sam_clay.json").read_text(encoding="utf-8"))
        yolo = json.loads((scene / "tracks_clay.json").read_text(encoding="utf-8"))
        for fact in facts["facts"]:
            value = doubt(fact, sam["objects"], yolo["frames"], sam["width"], facts["fps"])
            answers[fact["id"]] = round(float(value), 4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(answers, indent=1), encoding="utf-8")
    print(f"{len(answers)} statements checked, written to {args.out}")


if __name__ == "__main__":
    main()
