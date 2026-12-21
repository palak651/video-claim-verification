"""Write true and false statements about a clay video, with the size of each error known exactly.

The video is never changed. Only the claim is changed: if the car stops at 3.5 s, one false fact says 4.0 s,
so its error is exactly 0.5 s. Times come from the 3D scene (render/trace.json), so they are exact. Positions
come from the true boxes (project_boxes.py), because a position in a video is a position in the picture.
Positions are asked in words (left, middle or right third): the video-language model tried could not judge
percentages.

Needs <scene>/boxes.json, <scene>/render/trace.json and a hand-written <scene>/names.json: {"object id": ["the red car", "car"]}
(how to say it in a sentence, and its kind: person, car or ball). Writes <scene>/facts.json.

Each clip gets:
    count     2 true, 2 false (off by 1 or 2)
    timing    2 true, 4 false (off by 0.25, 0.5, 1, 2 seconds)
    roles     2 true, 1 false (the two objects swapped)
    position  for every object at the start and at the end: 1 true, 2 false (the other two thirds). The error
              is how far the object is from the claimed third, in % of picture width. An object close to the
              line between two thirds is left out, because neither answer would be clearly right.

Usage (from video-claim-verification/):
    python make_facts.py scenes/car_stop [more scenes]
"""
import argparse
import itertools
import json
from pathlib import Path
import random

import numpy as np

TIME_ERRORS = [0.25, 0.5, 1.0, 2.0]  # seconds
THIRDS = ["left", "middle", "right"]
MARGIN = 4                           # % of width an object must be from the line between two thirds
MOVING_SPEED = 4.0                   # % of picture width per second; slower than this is standing still
MOVING_SPEED_3D = 0.15               # metres per second, the same limit for the 3D scene
PLURALS = {"person": "people", "car": "cars", "ball": "balls"}


def centres(track, width):
    """Horizontal centre of the box in every frame, % of picture width. NaN where out of view."""
    return np.array([100 * (b[0] + b[2]) / 2 / width if b else np.nan for b in track])


def movement(track, width, fps):
    """(time it starts moving, time it stops) in seconds, or None if it never moves.

    Speed is measured over half a second, so that swinging arms and legs do not count as moving.
    """
    x = centres(track, width)
    half = int(fps // 4)
    speed = np.zeros(len(x))
    speed[half:-half] = np.abs(x[2 * half:] - x[:-2 * half]) / (2 * half / fps)
    moving = np.nan_to_num(speed) > MOVING_SPEED
    runs = [list(group) for on, group in itertools.groupby(range(len(x)), key=lambda f: moving[f]) if on]
    runs = [run for run in runs if len(run) >= fps // 3]
    if not runs:
        return None
    return runs[0][0] / fps, (runs[-1][-1] + 1) / fps


def scene_movement(trace, name, fps):
    """(starts, stops) in seconds from the 3D scene: a person's hips or an object's centre."""
    if name in trace["actors"]:
        path = np.array(trace["actors"][name]["joints"]["hips"])
    else:
        prop = trace["props"][name]
        if "bbox_min_t" not in prop:  # never moves
            return None
        path = (np.array(prop["bbox_min_t"]) + np.array(prop["bbox_max_t"])) / 2
    moving = np.flatnonzero(np.linalg.norm(np.diff(path, axis=0), axis=1) * fps > MOVING_SPEED_3D)
    return (float(moving[0]) / fps, float(moving[-1] + 1) / fps) if len(moving) else None


def place(track, width, last):
    """Horizontal position in the last (or first) half second in view, % of picture width."""
    x = centres(track, width)
    x = x[~np.isnan(x)]
    return float(np.median(x[-12:] if last else x[:12])) if len(x) else None


def relation(check, tracks, width, fps):
    """Is this "who does what" statement true of these tracks?"""
    first, second = tracks.get(check["first"]), tracks.get(check["second"])
    if not first or not second or not any(first) or not any(second):
        return False
    if check["what"] == "moves":
        return movement(first, width, fps) is not None and movement(second, width, fps) is None
    last = check["what"] == "ends_left"
    return place(first, width, last) < place(second, width, last)


def sentence(text):
    return text[0].upper() + text[1:]


def relation_text(check, names):
    first, second = names[check["first"]][0], names[check["second"]][0]
    if check["what"] == "moves":
        return sentence(f"{first} moves from one place to another, while {second} stays in one place.")
    moment = "At the end of the video" if check["what"] == "ends_left" else "At the start of the video"
    return f"{moment}, {first} is to the left of {second}."


def shift(value, size, low, high, chooser):
    """value + size or value - size, whichever stays between low and high (random if both do)."""
    options = [v for v in (value - size, value + size) if low <= v <= high]
    if not options:
        options = [max((value - size, value + size), key=lambda v: min(v - low, high - v))]
    return chooser.choice(options)


def facts_for(scene, truth, names, trace, spans=None, extra_people=0, extra_other=0):
    """Statements about one video.

    spans: {object: (starts, stops) in seconds, or None}, marked by hand for a photoreal video. Without it the
    times come from the 3D scene in trace. extra_*: people, cars or balls in the video that are not in tracks.
    """
    width, fps, tracks = truth["width"], truth["fps"], truth["objects"]
    duration = len(next(iter(tracks.values()))) / fps
    chooser = random.Random(scene)  # the same scene always gives the same facts
    facts = []

    def add(kind, holds, error, text, **check):
        facts.append({"id": f"{scene}-{len(facts):02d}", "type": kind, "holds": holds, "error": error,
                      "text": text, "check": check})

    seen = [name for name, track in tracks.items() if any(track)]
    people = sum(names[name][1] == "person" for name in seen) + extra_people
    total = len(seen) + extra_people + extra_other

    # count: how many people, and how many people, cars and balls together
    def count_fact(what, number, holds, error):
        one, many = ("person", "people") if what == "person" else ("object", "objects")
        note = "" if what == "person" else " (counting every person, car and ball)"
        text = f"Exactly {number} {one if number == 1 else many}{note} {'appears' if number == 1 else 'appear'} in the video."
        add("count", holds, error, text, what=what, value=number)

    count_fact("person", people, True, 0)
    count_fact("all", total, True, 0)
    count_fact("person", people - 1 if people >= 2 else people + 1, False, 1)
    count_fact("all", total + 2, False, 2)

    # timing: when the first two movements start or stop
    events = []
    for name in seen:
        span = spans.get(name) if spans is not None else scene_movement(trace, name, fps)
        if span:
            events += [(name, "starts", span[0]), (name, "stops", span[1])]
    usable = [e for e in events if 0.3 <= e[2] <= duration - 0.3]
    if len(usable) < 2 and spans is None:  # a marked photoreal clip may have fewer: it then gets fewer timing statements
        raise SystemExit(f"{scene}: fewer than two start or stop events inside the clip")
    # two events, from two different objects when there are two
    pair = [usable[0], next((e for e in usable if e[0] != usable[0][0]), usable[1])] if len(usable) >= 2 else usable

    def time_fact(event, value, holds, error):
        name, what, _ = event
        verb = "starts moving" if what == "starts" else "comes to a stop"
        add("timing", holds, error, sentence(f"{names[name][0]} {verb} about {value:.2f} seconds into the video."),
            object=name, what=what, value=round(value, 3))

    for event in pair:
        time_fact(event, event[2], True, 0)
    for number, size in enumerate(TIME_ERRORS if pair else []):
        event = pair[number % len(pair)]
        time_fact(event, shift(event[2], size, 0, duration, chooser), False, size)

    # position: which third of the picture each object is in, at the start and at the end
    for name in seen:
        for moment, last in (("start", False), ("end", True)):
            if not tracks[name][-1 if last else 0]:
                continue
            x = place(tracks[name], width, last)
            if min(abs(x - 100 / 3), abs(x - 200 / 3)) < MARGIN:
                continue
            for third, word in enumerate(THIRDS):
                away = max(third * 100 / 3 - x, x - (third + 1) * 100 / 3, 0)
                add("position", away == 0, round(away, 1), f"At the {moment} of the video, {names[name][0]} is "
                    f"in the {word} third of the picture.", object=name, moment=moment, third=third)
    if not any(fact["type"] == "position" for fact in facts):
        raise SystemExit(f"{scene}: every object is on a line between two thirds")

    # roles: who moves, and who is left of whom
    statements = []
    for first, second in itertools.permutations(seen, 2):
        check = {"what": "moves", "first": first, "second": second}
        if relation(check, tracks, width, fps):
            statements.append(check)
    for what, last in (("ends_left", True), ("starts_left", False)):
        places = sorted((place(tracks[name], width, last), name) for name in seen if tracks[name][-1 if last else 0])
        if len(places) >= 2 and places[-1][0] - places[0][0] >= 10:
            statements.append({"what": what, "first": places[0][1], "second": places[-1][1]})
    if len(statements) < 2:
        raise SystemExit(f"{scene}: not enough clear who-does-what statements")
    chosen = [statements[0], statements[-1]]
    for check in chosen:
        add("roles", True, 0, relation_text(check, names), **check)
    swapped = dict(chosen[0], first=chosen[0]["second"], second=chosen[0]["first"])
    add("roles", False, 1, relation_text(swapped, names), **swapped)

    return {"scene": scene, "fps": fps, "frames": len(next(iter(tracks.values()))), "facts": facts}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", type=Path, nargs="+")
    for scene in parser.parse_args().scenes:
        truth = json.loads((scene / "boxes.json").read_text(encoding="utf-8"))
        names = json.loads((scene / "names.json").read_text(encoding="utf-8"))
        if set(names) != set(truth["objects"]):
            raise SystemExit(f"{scene}: names.json lists {sorted(names)}, the boxes hold {sorted(truth['objects'])}")
        trace = json.loads((scene / "render/trace.json").read_text(encoding="utf-8"))
        result = facts_for(scene.name, truth, names, trace)
        (scene / "facts.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        true = sum(fact["holds"] for fact in result["facts"])
        print(f"{scene.name}: {true} true, {len(result['facts']) - true} false")


if __name__ == "__main__":
    main()
