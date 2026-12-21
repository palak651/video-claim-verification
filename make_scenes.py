"""Make the clay scenes of the study: 7 more in each of the 5 categories (the first 5 already exist).

For each request the model writes the scene script, the script is run and checked, the 3D positions are
worked out, then boxes.json, names.json and facts.json are written. Nothing is drawn here: the Kaggle notebook
renders clay.mp4 (scenes that already have a video keep it).

Object ids are fixed in the request ("red_person", "blue_car"), so the words used in the statements follow
from the ids. A failed script, other objects than asked for, or too little happening for the statements is
sent back to the model, up to 3 tries. Several scripts are written at once.

It can be stopped and started again: scenes that already have facts.json are skipped.

Usage (from video-claim-verification/):
    python make_scenes.py
    python make_scenes.py roles_3 cross_4
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys

import previs

AT_ONCE = 6  # the key allows 10; more at once needs more memory for the checks

CAMERA = ("Camera: one fixed wide shot from the side at 1.6 m height with a 35 mm lens, far enough back that "
          "every person, car and ball stays fully inside the picture for the whole 6 seconds. The camera never "
          "moves, never turns and never zooms.")

REQUESTS = {
    # count: several things, some standing still
    "count_2": "A plain floor. red_person, blue_person, green_person and yellow_person stand in a loose row, far apart. 0-1 s: nobody moves. 1-3.5 s: red_person and blue_person walk to the right. 3.5-6 s: everyone stands still.",
    "count_3": "A plain floor. blue_person stands near the left and orange_person near the right. red_ball and green_ball lie on the floor between them, well apart. 0-2 s: nothing moves. 2-4 s: blue_person walks toward the middle. 4-6 s: everything stands still.",
    "count_4": "A straight road with a pavement behind it. blue_car is parked on the road at the left. red_person, green_person and purple_person stand on the pavement, far apart. 0-1.5 s: nobody moves. 1.5-4 s: green_person walks to the right. 4-6 s: everyone stands still.",
    "count_5": "A plain floor. Only two people: green_person on the left and yellow_person on the right. 0-0.5 s: both stand still. 0.5-2.5 s: yellow_person walks to the left. 3-5 s: green_person walks to the right but stays left of the middle. 5-6 s: both stand still.",
    "count_6": "A plain floor. red_person, blue_person, green_person, yellow_person and purple_person stand at different places and distances, none hiding another. 0-2.5 s: nobody moves. 2.5-4.5 s: purple_person walks to the left. 4.5-6 s: everyone stands still.",
    "count_7": "A plain floor. red_ball, blue_ball and yellow_ball lie far apart and green_person stands at the far left. 0-1 s: nothing moves. 1-3 s: blue_ball rolls to the right and stops. 3.5-5 s: green_person walks to the right. 5-6 s: everything stands still.",
    "count_8": "A straight road. red_car is parked at the left and blue_car is parked at the right, with a gap between them. yellow_person stands on the pavement behind the road, between the cars. 0-2 s: nothing moves. 2-4.5 s: yellow_person walks to the right. 4.5-6 s: everything stands still.",
    # timing: when something starts and stops
    "timing_2": "A plain floor. red_person stands at the left and blue_person at the right. 0-2 s: both stand still. 2-4.5 s: red_person walks to the right and then stands still until the end. blue_person never moves.",
    "timing_3": "A straight road. blue_car starts at the left. red_person stands on the pavement behind, at the right. 0-0.5 s: the car waits. 0.5-4.5 s: the car drives right and slows down, stopping in the middle. 4.5-6 s: nothing moves.",
    "timing_4": "A plain floor. red_ball lies at the left and green_person stands at the right. 0-1.5 s: nothing moves. 1.5-3.5 s: the ball rolls to the right and stops in the middle. 3.5-4.5 s: nothing moves. 4.5-5.5 s: green_person walks a short way to the left. 5.5-6 s: nothing moves.",
    "timing_5": "A plain floor. yellow_person stands left of the middle and purple_person at the right. 0-3 s: nobody moves. 3-5.5 s: yellow_person walks to the far left and stops. purple_person never moves.",
    "timing_6": "A plain floor. blue_person starts at the left and orange_person at the right. 0-1 s: both stand still. 1-2.5 s: blue_person walks toward the middle and stops. 3.5-5 s: orange_person walks toward the middle and stops well short of blue_person. 5-6 s: both stand still.",
    "timing_7": "A straight road. green_car starts at the right. blue_person stands on the pavement behind, at the left. 0-2.5 s: the car waits. 2.5-5 s: the car drives left and stops in the middle. 5-6 s: nothing moves.",
    "timing_8": "A plain floor. red_person stands at the left and yellow_ball lies in the middle, green_person stands at the right. 0-0.8 s: nothing moves. 0.8-2 s: green_person walks a short way left. 3-5.2 s: red_person walks toward the ball and stops before it. The ball never moves.",
    # position: where things start and end
    "place_2": "A plain floor. red_person starts at the far left and blue_person in the middle. 0-1 s: both stand still. 1-4 s: red_person walks to the far right, passing behind blue_person, then stands still. blue_person never moves.",
    "place_3": "A plain floor. yellow_ball starts at the far right and green_person stands at the far left. 0-1 s: nothing moves. 1-3.5 s: the ball rolls left and stops in the middle. 3.5-6 s: everything stands still.",
    "place_4": "A straight road. red_car starts at the far left. purple_person stands on the pavement behind, in the middle. 0-1 s: the car waits. 1-4 s: the car drives to the far right and stops. 4-6 s: nothing moves.",
    "place_5": "A plain floor. blue_person starts in the middle and red_person at the far right. 0-1.5 s: both stand still. 1.5-4 s: blue_person walks to the far left and stops. 4-6 s: both stand still.",
    "place_6": "A plain floor. green_person starts at the far right and orange_person at the far left. 0-0.5 s: both stand still. 0.5-3 s: green_person walks to the middle and stops. 3-5 s: orange_person takes a few steps right but stays in the left part. 5-6 s: both stand still.",
    "place_7": "A plain floor. red_ball and blue_ball lie at the far left, one farther from the camera than the other, and yellow_person stands in the middle. 0-1 s: nothing moves. 1-4 s: red_ball rolls to the far right and stops. blue_ball and yellow_person never move.",
    "place_8": "A plain floor. purple_person starts at the far left, red_person at the far right and green_ball lies in the middle. 0-1 s: nothing moves. 1-3 s: purple_person walks to just left of the ball. 3-5 s: red_person walks to just right of the ball. 5-6 s: everything stands still.",
    # who does what
    "roles_2": "A plain floor. green_person stands at the left and yellow_person at the right. 0-1 s: both stand still. 1-3.5 s: yellow_person walks left toward the middle and stops. green_person never moves.",
    "roles_3": "A plain floor. blue_person stands at the left with red_ball in front, orange_person stands at the right. 0-1.5 s: blue_person walks to the ball. 1.5-2.5 s: blue_person kicks it and it rolls toward orange_person, stopping short. 2.5-6 s: blue_person stands still. orange_person never moves.",
    "roles_4": "A plain floor. red_person stands at the left and purple_person at the right. 0-1 s: both stand still. 1-3 s: purple_person walks to the right edge area. red_person crouches down in place without walking. 3-6 s: both stay still.",
    "roles_5": "A straight road. red_car starts at the left and blue_car is parked at the right. green_person stands on the pavement behind, in the middle. 0-1 s: nothing moves. 1-3.5 s: red_car drives toward the middle and stops. blue_car and green_person never move.",
    "roles_6": "A plain floor. yellow_person stands at the left, red_person in the middle and blue_person at the right. 0-1 s: nobody moves. 1-4 s: only the person in the middle walks, toward the right, stopping short of blue_person. The other two never move.",
    "roles_7": "A plain floor. orange_person stands at the right with green_ball in front, blue_person stands at the left. 0-1.5 s: blue_person walks to the middle and stops. 2.5-4 s: orange_person walks to the ball and kicks it a short way left. 4-6 s: everyone stands still.",
    "roles_8": "A plain floor. green_person and purple_person stand at the left, one farther from the camera than the other, and red_person at the right. 0-1 s: nobody moves. 1-4 s: purple_person walks to the middle and stops. green_person and red_person never move.",
    # crossing and hiding
    "cross_2": "A plain floor. green_person starts at the left and yellow_person at the right, yellow_person on a line slightly farther from the camera. 0-0.5 s: both stand still. 0.5-4 s: they walk in opposite directions, pass each other and reach the other side. 4-6 s: both stand still.",
    "cross_3": "A plain floor. purple_person stands in the middle, slightly nearer the camera. orange_person starts at the left on a farther line. 0-1 s: both stand still. 1-4.5 s: orange_person walks to the far right, hidden for a moment behind purple_person. purple_person never moves.",
    "cross_4": "A straight road with a pavement behind it. red_car starts at the left. blue_person stands on the pavement at the right. 0-1 s: nothing moves. 1-4.5 s: the car drives to the right and passes in front of blue_person, stopping at the far right. 4.5-6 s: nothing moves.",
    "cross_5": "A plain floor. red_ball starts at the left. green_person stands in the middle on a line nearer the camera than the ball. 0-1 s: nothing moves. 1-4 s: the ball rolls to the right, passing behind the person, and stops at the far right. The person never moves.",
    "cross_6": "A plain floor. blue_person starts at the right and red_person at the left, red_person on a line nearer the camera. 0-2 s: both stand still. 2-5.5 s: they walk in opposite directions, pass each other and reach the other side.",
    "cross_7": "A plain floor. yellow_person starts at the left and walks on a farther line. green_person starts at the right on a nearer line. 0-1 s: both stand still. 1-3 s: green_person walks to the middle and stops. 1.5-5 s: yellow_person walks to the far right, passing behind green_person. 5-6 s: both stand still.",
    "cross_8": "A plain floor. orange_person starts at the far left and purple_person at the far right, on lines at different distances from the camera. 0-1 s: both stand still. 1-5 s: they walk toward each other, pass, and swap sides. 5-6 s: both stand still.",
}

PLURAL_CHECK = ("person", "car", "ball")


def names_for(ids):
    """{"red_person": ["the person in the red shirt", "person"], ...}"""
    words = {"person": "the person in the {} shirt", "car": "the {} car", "ball": "the {} ball"}
    return {name: [words[kind].format(colour), kind] for name in ids for colour, kind in [name.split("_")]}


def wanted_ids(request):
    words = request.replace(",", " ").replace(".", " ").replace(":", " ").split()
    return sorted({w for w in words if "_" in w and w.split("_")[-1] in PLURAL_CHECK})


def make(name, text):
    """None when the scene, its boxes and its facts are there, else why it failed."""
    scene = (Path("scenes") / name).resolve()
    scene.mkdir(parents=True, exist_ok=True)
    (scene / "clay.mp4").unlink(missing_ok=True)  # a video from an unfinished try would not match
    ids = wanted_ids(text)
    request = (f"{text} Use exactly these entity ids: {', '.join(ids)}. The first word of an id is the colour of "
               f"its shirt, car or ball. Every person uses \"rig\": \"humanoid\". Add no other person, car or "
               f"ball. {CAMERA}\n")
    (scene / "request.txt").write_text(request, encoding="utf-8")
    code = error = None
    for attempt in range(3):
        try:
            code = previs.ask_model(previs.build_prompt(request, 6.0, 640, 360, code, error),
                                    previs.DEFAULT_MODEL, scene)
            spec, error = previs.run_script(code, scene)
            if spec:
                error = previs.bake_check(spec, scene)
            if not error:
                previs.bake(spec, scene)
                error = describe(scene, ids)
        except (RuntimeError, OSError, subprocess.SubprocessError) as problem:
            error = str(problem)
        if not error:
            return None
        (scene / "run.log").write_text(error, encoding="utf-8")
    return error.strip().splitlines()[-1][:200]


def describe(scene, ids):
    """Write boxes.json, names.json and facts.json. Returns what is wrong, or None."""
    def step(*command):
        done = subprocess.run([sys.executable, *command], capture_output=True, text=True, encoding="utf-8",
                              errors="replace")
        return None if done.returncode == 0 else (done.stderr or done.stdout)[-1500:]

    error = step("project_boxes.py", str(scene))
    if error:
        return error
    found = sorted(json.loads((scene / "boxes.json").read_text(encoding="utf-8"))["objects"])
    if found != ids:
        return f"the scene must hold exactly the people, cars and balls {ids}; it holds {found}"
    (scene / "names.json").write_text(json.dumps(names_for(ids)), encoding="utf-8")
    return step("make_facts.py", str(scene))


def main():
    todo = [name for name in sys.argv[1:] or REQUESTS if not (Path("scenes") / name / "facts.json").exists()]
    print(f"{len(todo)} scenes to make with {previs.DEFAULT_MODEL}", flush=True)
    failed = {}
    with ThreadPoolExecutor(AT_ONCE) as pool:
        jobs = {pool.submit(make, name, REQUESTS[name]): name for name in todo}
        for job in as_completed(jobs):
            problem = job.result()
            if problem:
                failed[jobs[job]] = problem
            print(f"  {jobs[job]}: {problem or 'ready'}", flush=True)
    done = sum((Path("scenes") / name / "facts.json").exists() for name in REQUESTS)
    print(f"{done} of {len(REQUESTS)} scenes ready; failed now: {sorted(failed) or 'none'}")


if __name__ == "__main__":
    main()
