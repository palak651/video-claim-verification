"""One shared definition of when an object starts and stops moving.

Three sources are compared for every object of the 40 study scenes:

  script   the authored motion in ``scenes/<scene>/scene.json`` (per-frame ``track`` positions)
  clay     the speed threshold in ``make_facts.py`` (``scene_movement``, which writes the clay
           timing statements)
  mark     the hand marks on the photoreal redraw, ``photoreal/marks/<scene>.json`` (frames at 24 fps)

A candidate rule reads the clay box track in ``scenes/<scene>/boxes.json`` and gives one start and
one stop per object. Two families are tried:

  displacement  at rest while the centre stays within FRACTION of its own width of one position,
                for HOLD seconds
  speed         moving while the centre moves more than f % of the object's width per frame,
                measured over k frames on each side; a run must last MIN_RUN seconds

The candidate is chosen on the 10 tuning scenes of ``score.py`` by the median absolute difference
to the script times, which are the authored truth for the clay render. The choice, the tables and
the limits are written out in ``timing_defs.md``.

Run from ``video-claim-verification/``::

    python v2/timing_defs.py

It reads the scenes, the marks and the saved v1 statements, and writes ``v2/timing_defs.json``.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from make_facts import scene_movement  # noqa: E402  (v1 code, read only)
from score import TUNING  # noqa: E402  (the tuning/test split is defined there)

FPS = 24.0
FRACTION = 0.05     # of the object's own width, for the displacement candidate
HOLD = 0.5          # seconds the displacement must persist
REST = 0.5          # seconds used to estimate a rest position
TOLERANCE = 0.125   # seconds; half the smallest v1 timing error (0.25 s)
MIN_RUN = 0.25      # seconds a moving run must last under the speed rules
GRID_F = (0.0025, 0.005, 0.01, 0.02)  # of width per frame
GRID_K = (1, 3, 6)  # frames on each side, for the speed window
FACT_SOURCES = {  # saved v1 statements
    "clay": ROOT / "results/kaggle_run2/files/scenes",
    "photoreal": ROOT / "results/colab_photoreal/files/scenes",
}
SOURCES = ("script", "clay", "mark")


def percent(value):
    """0.0025 as '0.25%'."""
    return f"{value * 100:g}%"


def candidates():
    """The rules compared: the old displacement rule first, then the speed grid."""
    rows = [{"rule": "displacement", "fraction": FRACTION, "hold": HOLD}]
    rows += [{"rule": "speed", "fraction": f, "window": k} for f in GRID_F for k in GRID_K]
    return rows


CANDIDATES = candidates()

# The tuning-scene selection of this run, kept as a named rule for the tests and the docs.
CHOSEN = {"rule": "speed", "fraction": 0.0025, "window": 1}


def candidate_name(candidate):
    """Short name used in the JSON, the tables and the tests."""
    if candidate["rule"] == "displacement":
        return f"disp {percent(candidate['fraction'])} hold {candidate['hold']:g}s"
    return f"speed {percent(candidate['fraction'])} k={candidate['window']}"


def fill(values):
    """The values with gaps joined by straight lines, or None if nothing is there."""
    values = np.asarray(values, float)
    known = np.isfinite(values)
    if not known.any():
        return None
    return np.interp(np.arange(len(values)), np.flatnonzero(known), values[known])


def box_track(track):
    """(centres (N, 2) in pixels, widths (N,) in pixels) of a box per frame, NaN where no box."""
    centres = np.array([((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) if b else (np.nan, np.nan) for b in track])
    widths = np.array([b[2] - b[0] if b else np.nan for b in track])
    return centres, widths


def runs_of(mask, minimum=1):
    """(first, last + 1) frames of every run of True in mask that is at least minimum long."""
    out = []
    for on, group in itertools.groupby(range(len(mask)), key=lambda f: bool(mask[f])):
        run = list(group)
        if on and len(run) >= minimum:
            out.append((run[0], run[-1] + 1))
    return out


def shared_span(centres, widths, fps=FPS, fraction=FRACTION, hold=HOLD, rest=REST):
    """(start, stop) in seconds under the displacement rule, or None if the object never moves.

    centres: (N,) or (N, D) centre per frame. widths: (N,) object width per frame, same unit.
    Frames with no box are joined by straight lines. start is a frame time and stop is a frame
    time (the first frame at rest), so the moving frames are start <= f < stop. stop is None when
    the object is still moving in the last frames.
    """
    centres = np.asarray(centres, float)
    if centres.ndim == 1:
        centres = centres[:, None]
    columns = [fill(centres[:, d]) for d in range(centres.shape[1])]
    widths = fill(widths)
    if any(c is None for c in columns) or widths is None:
        return None
    centres = np.column_stack(columns)
    known = np.isfinite(widths) & (widths > 0)
    if not known.any():
        return None
    widths = np.where(known, widths, np.median(widths[known]))
    frames = len(centres)
    settle = max(1, round(rest * fps))
    persist = max(1, round(hold * fps))
    first = np.median(centres[:settle], axis=0)
    last = np.median(centres[-settle:], axis=0)
    left = np.linalg.norm(centres - first, axis=1) / widths
    back = np.linalg.norm(centres - last, axis=1) / widths

    def away(frame):
        return bool(np.all(left[frame:frame + persist] > fraction))

    def still(frame):
        return bool(np.all(back[frame:frame + persist] <= fraction))

    if np.max(left[:settle]) > fraction:  # already moving at the first frame
        start = 0.0
    else:
        start = next((f / fps for f in range(frames) if away(f)), None)
    if start is None:
        return None
    if np.max(back[-settle:]) > fraction:  # still moving at the last frame
        return start, None
    moving = [f for f in range(frames) if back[f] > fraction]
    if not moving:
        return start, start
    end = moving[-1] + 1
    return start, (end / fps if end < frames and still(end) else None)


def speed_span(centres, widths, fps=FPS, fraction=0.0025, window=1, min_run=MIN_RUN):
    """(start, stop) in seconds under a speed rule, or None if the object never moves.

    centres: (N,) or (N, D) centre per frame. widths: (N,) object width per frame, same unit.
    Frames with no box are joined by straight lines. Speed at frame f is the distance between
    the centres at f - window and f + window (clipped at the ends), divided by the number of
    frames between them and by the object's width at f. Frame f is moving when this is more than
    fraction. Runs shorter than min_run are dropped. start is the first frame of the first run
    and stop is the frame after the last run, so the moving frames are start <= f < stop. stop is
    None when the last run reaches the last frame.
    """
    centres = np.asarray(centres, float)
    if centres.ndim == 1:
        centres = centres[:, None]
    columns = [fill(centres[:, d]) for d in range(centres.shape[1])]
    widths = fill(widths)
    if any(c is None for c in columns) or widths is None:
        return None
    centres = np.column_stack(columns)
    known = np.isfinite(widths) & (widths > 0)
    if not known.any():
        return None
    widths = np.where(known, widths, np.median(widths[known]))
    frames = len(centres)
    half = max(1, int(window))
    index = np.arange(frames)
    low = np.clip(index - half, 0, frames - 1)
    high = np.clip(index + half, 0, frames - 1)
    speed = np.linalg.norm(centres[high] - centres[low], axis=1) / np.maximum(high - low, 1) / widths
    runs = runs_of(speed > fraction, max(1, round(min_run * fps)))
    if not runs:
        return None
    return runs[0][0] / fps, (None if runs[-1][1] >= frames else runs[-1][1] / fps)


def span(centres, widths, candidate, fps=FPS):
    """(start, stop) for one candidate rule, or None."""
    if candidate["rule"] == "displacement":
        return shared_span(centres, widths, fps, fraction=candidate["fraction"], hold=candidate["hold"])
    return speed_span(centres, widths, fps, fraction=candidate["fraction"], window=candidate["window"])


def drawn_bounds(marks, name, fraction=FRACTION):
    """Where the displacement rule would put start and stop, from the boxes a person drew.

    Only the drawn frames hold real positions; between them the boxes are a straight line. The
    crossing of the fraction therefore lies between two drawn frames, and the result is a bound
    (low, high) in seconds, not one time. {"start": bound or None, "stop": bound or None}.
    A None bound means no such event: no movement, or the person marked it as never stopping.
    """
    mark = marks["objects"].get(name, {})
    fps = marks["fps"]
    boxes = {int(k): v for k, v in mark.get("boxes", {}).items() if v}
    keys = sorted(boxes)
    if not mark.get("moves") or len(keys) < 2:
        return {"start": None, "stop": None}
    pos = {k: np.array([(boxes[k][0] + boxes[k][2]) / 2, (boxes[k][1] + boxes[k][3]) / 2]) for k in keys}
    width = {k: boxes[k][2] - boxes[k][0] for k in keys}
    left = {k: np.linalg.norm(pos[k] - pos[keys[0]]) / width[k] for k in keys}
    back = {k: np.linalg.norm(pos[k] - pos[keys[-1]]) / width[k] for k in keys}
    if mark.get("start") == 0:  # moving from the first frame: no rest position to measure from
        start = (0.0, 0.0)
    else:
        start = next(((a / fps, b / fps) for a, b in zip(keys, keys[1:]) if left[b] > fraction), None)
    if mark.get("stop") is not None and mark["stop"] >= marks["frames"]:  # the person said it never stops
        stop = None
    else:
        stop = next(((b / fps, a / fps) for a, b in zip(keys[::-1], keys[-2::-1]) if back[b] > fraction), None)
    return {"start": start, "stop": stop}


def script_span(track, fps=FPS):
    """(start, stop) from authored per-frame positions.

    start is the last frame at the first position and stop is the first frame at the last position,
    the same convention as the clay threshold. The marks record the first moving frame instead, so
    a marked start is one frame later than a script start by convention.
    """
    positions = np.array([key["pos"] for key in track], float)
    moved = np.linalg.norm(positions - positions[0], axis=1) > 1e-9
    if not moved.any():
        return None
    start = max(int(np.argmax(moved)) - 1, 0)
    away = np.linalg.norm(positions - positions[-1], axis=1) > 1e-9
    stop = len(positions) - int(np.argmax(away[::-1]))
    return start / fps, stop / fps


def clay_span(trace, name, fps=FPS):
    """The speed threshold of make_facts.scene_movement, which writes the clay timing statements."""
    return scene_movement(trace, name, fps)


def mark_span(marks, name):
    """(start, stop) in seconds from a marks file, or None.

    stop == clip length means "never stops inside the clip"; callers can treat it as censored.
    """
    mark = marks["objects"].get(name, {})
    if not mark.get("moves"):
        return None
    return mark["start"] / marks["fps"], mark["stop"] / marks["fps"]


def scene_names(root=ROOT):
    return sorted(p.name for p in (root / "scenes").iterdir() if (p / "names.json").exists())


def read_scene(root, scene):
    """Everything one scene offers, keyed by object name."""
    folder = root / "scenes" / scene
    names = json.loads((folder / "names.json").read_text(encoding="utf-8"))
    spec = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
    trace = json.loads((folder / "render/trace.json").read_text(encoding="utf-8"))
    boxes = json.loads((folder / "boxes.json").read_text(encoding="utf-8"))
    marks = json.loads((root / "photoreal/marks" / f"{scene}.json").read_text(encoding="utf-8"))
    entities = {entity["id"]: entity for entity in spec["entities"]}
    fps = spec["fps"]
    objects = {}
    for name, (label, kind) in names.items():
        centres, widths = box_track(boxes["objects"][name])
        entity = entities.get(name, {})
        objects[name] = {
            "label": label,
            "kind": kind,
            "script": script_span(entity["track"], fps) if "track" in entity else None,
            "clay": clay_span(trace, name, fps),
            "mark": mark_span(marks, name),
            "spans": {candidate_name(c): span(centres, widths, c, fps) for c in CANDIDATES},
            "centres": centres,
            "widths": widths,
        }
    return {"names": names, "fps": fps, "marks": marks, "objects": objects}


def scene_sets(root=ROOT, tuning=TUNING):
    """(tuning scenes, test scenes) among the scenes present."""
    scenes = scene_names(root)
    chosen = [s for s in scenes if s in set(tuning)]
    return chosen, [s for s in scenes if s not in set(tuning)]


def compare_events(obj, name, source, fps=FPS):
    """Absolute differences between matching events of a candidate and a source.

    A mark stop at the clip end means "never stops" and is left out.
    """
    rule, other = obj["spans"][name], obj[source]
    if not rule or not other:
        return []
    out = []
    for what, a, b in zip(("start", "stop"), rule, other):
        if a is None or b is None:
            continue
        if source == "mark" and what == "stop" and b >= len(obj["centres"]) / fps - 1e-9:
            continue
        out.append(abs(a - b))
    return out


def event_count(data):
    """Number of script start and stop times over the scenes given."""
    return sum(t is not None for item in data.values() for obj in item["objects"].values()
               if obj["script"] for t in obj["script"])


def summary(values):
    """n, signed median and median / 90th percentile / max of the absolute differences."""
    diff = np.asarray(values, float)
    size = np.abs(diff)
    return {"n": int(len(diff)), "median_signed": round(float(np.median(diff)), 3),
            "median": round(float(np.median(size)), 3),
            "p90": round(float(np.percentile(size, 90)), 3), "max": round(float(np.max(size)), 3)}


def rank(table):
    """Candidates ordered by coverage, median, 90th percentile, max and name.

    table: {candidate name: (differences, number of reference events)}. A candidate that does
    not report every reference event is ranked after all that do.
    """
    rows = []
    for name, (values, reference) in table.items():
        size = np.abs(np.asarray(values, float))
        rows.append({
            "name": name, "n": int(len(size)),
            "coverage": round(len(size) / reference, 3) if reference else 0.0,
            "median": round(float(np.median(size)), 4) if len(size) else None,
            "p90": round(float(np.percentile(size, 90)), 4) if len(size) else None,
            "max": round(float(np.max(size)), 4) if len(size) else None,
        })
    rows.sort(key=lambda r: (r["coverage"] < 1, r["median"] is None, r["median"] or 0,
                             r["p90"] or 0, r["max"] or 0, r["name"]))
    return rows


def tuning_table(data, tuning=TUNING):
    """{candidate name: (differences to script, script events)} on the tuning scenes."""
    subset = {s: data[s] for s in tuning if s in data}
    reference = event_count(subset)
    table = {}
    for candidate in CANDIDATES:
        name = candidate_name(candidate)
        values = []
        for item in subset.values():
            for obj in item["objects"].values():
                values += compare_events(obj, name, "script")
        table[name] = (values, reference)
    return table


def test_differences(data, scenes):
    """{candidate name: {source: summary}} on the test scenes."""
    out = {}
    for candidate in CANDIDATES:
        name = candidate_name(candidate)
        out[name] = {}
        for source in SOURCES:
            values = []
            for scene in scenes:
                for obj in data[scene]["objects"].values():
                    values += compare_events(obj, name, source)
            out[name][source] = summary(values) if values else None
    return out


def event_rows(data):
    """One row per scene, object, fixed source and event."""
    rows = []
    for scene, item in data.items():
        for name, obj in item["objects"].items():
            for source in SOURCES:
                found = obj[source]
                if not found:
                    continue
                for what, time in zip(("start", "stop"), found):
                    if time is None:
                        continue
                    rows.append({"scene": scene, "object": name, "kind": obj["kind"], "source": source,
                                 "what": what, "time": round(float(time), 4),
                                 "censored": source == "mark" and what == "stop"
                                 and time >= len(obj["centres"]) / item["fps"] - 1e-9})
    return rows


def pairs(rows, a, b):
    """(x, y, what, kind) for events both sources give and that are not censored."""
    times = {(r["scene"], r["object"], r["source"], r["what"]): r for r in rows}
    keys = sorted({(s, o, w) for s, o, _, w in times})
    out = []
    for s, o, w in keys:
        one, two = times.get((s, o, a, w)), times.get((s, o, b, w))
        if one and two and not one["censored"] and not two["censored"]:
            out.append((one["time"], two["time"], w, one["kind"]))
    return out


def differences(rows):
    """Differences between every pair of the fixed sources, overall, by event and kind."""
    out = {}
    for a, b in itertools.combinations(SOURCES, 2):
        found = pairs(rows, a, b)
        if not found:
            continue
        groups = {"all": found}
        for what in ("start", "stop"):
            groups[what] = [p for p in found if p[2] == what]
        for kind in ("person", "car", "ball"):
            groups[kind] = [p for p in found if p[3] == kind]
        out[f"{a}-{b}"] = {name: summary([y - x for x, y, *_ in group])
                          for name, group in groups.items() if group}
    return out


def label(claimed, time, tolerance=TOLERANCE):
    """True if a statement about an event at `time` is right, with half the smallest v1 error as slack."""
    return time is not None and abs(claimed - time) <= tolerance + 1e-9


def bound_label(claimed, bound, tolerance=TOLERANCE):
    """True or False if every time inside the bound gives that label, else None (uncertain)."""
    if bound is None:
        return False
    low, high = bound
    nearest = 0.0 if low <= claimed <= high else min(abs(claimed - low), abs(claimed - high))
    farthest = max(abs(claimed - low), abs(claimed - high))
    if farthest <= tolerance:
        return True
    return False if nearest > tolerance else None


def clay_statements(data, candidate):
    """Saved clay timing statements with the candidate's time and both labels."""
    name = candidate_name(candidate)
    out = []
    for scene, item in data.items():
        path = FACT_SOURCES["clay"] / scene / "facts.json"
        if not path.exists():
            continue
        facts = json.loads(path.read_text(encoding="utf-8"))["facts"]
        for fact in facts:
            if fact["type"] != "timing":
                continue
            obj = item["objects"][fact["check"]["object"]]
            index = 0 if fact["check"]["what"] == "starts" else 1
            found = obj["spans"][name]
            time = found[index] if found else None
            holds = label(fact["check"]["value"], time)
            out.append({"scene": scene, "id": fact["id"], "object": fact["check"]["object"],
                        "kind": obj["kind"], "what": fact["check"]["what"],
                        "claimed": fact["check"]["value"],
                        "rule_time": None if time is None else round(float(time), 3),
                        "old": fact["holds"], "new": holds, "flip": holds != fact["holds"]})
    return out


def photoreal_statements(data):
    """Saved photoreal timing statements under the displacement bound of drawn_bounds.

    Only 3 to 6 boxes per object were drawn, so a speed threshold cannot be measured from them.
    This section is the same for every candidate.
    """
    out = []
    for scene, item in data.items():
        path = FACT_SOURCES["photoreal"] / scene / "facts.json"
        if not path.exists():
            continue
        facts = json.loads(path.read_text(encoding="utf-8"))["facts"]
        for fact in facts:
            if fact["type"] != "timing":
                continue
            index = 0 if fact["check"]["what"] == "starts" else 1
            bound = drawn_bounds(item["marks"], fact["check"]["object"])["start" if index == 0 else "stop"]
            holds = bound_label(fact["check"]["value"], bound)
            out.append({"scene": scene, "id": fact["id"], "object": fact["check"]["object"],
                        "what": fact["check"]["what"], "claimed": fact["check"]["value"],
                        "low": None if bound is None else round(bound[0], 3),
                        "high": None if bound is None else round(bound[1], 3),
                        "old": fact["holds"], "new": holds,
                        "state": "uncertain" if holds is None else ("true" if holds else "false"),
                        "flip": holds is not None and holds != fact["holds"]})
    return out


def timing_3_case(data):
    """The blue car of timing_3: the existing times and every candidate's stop."""
    car = data["timing_3"]["objects"]["blue_car"]
    stops = {}
    for candidate in CANDIDATES:
        found = car["spans"][candidate_name(candidate)]
        stops[candidate_name(candidate)] = None if not found or found[1] is None else round(found[1], 3)
    known = {k: v for k, v in stops.items() if v is not None}
    if car["script"] is None or not known:
        return {"script": car["script"], "clay": car["clay"], "mark": car["mark"], "stops": stops,
                "best": None, "best_gap_s": None, "within_0.25_s": []}
    best = min(known, key=lambda k: abs(known[k] - car["script"][1]))
    return {"script": car["script"], "clay": car["clay"], "mark": car["mark"], "stops": stops,
            "best": best, "best_gap_s": round(abs(known[best] - car["script"][1]), 3),
            "within_0.25_s": [k for k in known if abs(known[k] - car["script"][1]) <= 0.25]}


def number(value):
    return "-" if value is None else f"{value:.3f}"


def main():
    data = {scene: read_scene(ROOT, scene) for scene in scene_names()}
    tuning, testing = scene_sets()
    ranked = rank(tuning_table(data))
    chosen_name = ranked[0]["name"]
    chosen = next(c for c in CANDIDATES if candidate_name(c) == chosen_name)
    if chosen_name != candidate_name(CHOSEN):
        print(f"note: the tuning scenes now select {chosen_name}, not {candidate_name(CHOSEN)}")
    test = test_differences(data, testing)
    base = differences(event_rows(data))
    statement_rows = {candidate_name(c): clay_statements(data, c) for c in CANDIDATES}
    grid = {name: sum(row["flip"] for row in rows) for name, rows in statement_rows.items()}
    flips = [row for row in statement_rows[chosen_name] if row["flip"]]
    photo = photoreal_statements(data)
    case = timing_3_case(data)

    result = {
        "definition": {
            "chosen": chosen_name,
            "moving": (f"centre moves more than {percent(chosen['fraction'])} of the object's width per frame"
                       if chosen["rule"] == "speed" else
                       f"centre stays within {percent(chosen['fraction'])} of the object's width of one position"),
            "window_frames_each_side": chosen.get("window"),
            "start": f"first frame of the first moving run at least {MIN_RUN:g} s long",
            "stop": "frame after the last moving run; none if it reaches the last frame",
            "fps": FPS,
            "label_tolerance_s": TOLERANCE,
            "displacement_candidate": {"fraction_of_width": FRACTION, "hold_s": HOLD, "rest_s": REST},
        },
        "selection": {
            "tuning_scenes": tuning,
            "grid": {"f_percent": [round(f * 100, 4) for f in GRID_F], "k": list(GRID_K),
                     "min_run_s": MIN_RUN},
            "metric": "median absolute difference to the script times on clay boxes",
            "tie_break": "90th percentile, then max, then name; a candidate must report every script event",
            "candidates": ranked,
        },
        "test_differences": test,
        "source_differences": base,
        "statements": {
            "clay": {"total": len(statement_rows[chosen_name]), "chosen": chosen_name,
                     "chosen_flips": len(flips), "grid": grid, "rows": flips},
            "photoreal": {"total": len(photo), "certain_flips": sum(r["flip"] for r in photo),
                          "uncertain": sum(r["state"] == "uncertain" for r in photo), "rows": photo},
        },
        "timing_3_blue_car": case,
    }
    (ROOT / "v2/timing_defs.json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    print(f"chosen on {len(tuning)} tuning scenes: {chosen_name}")
    for row in ranked:
        print(f"  {row['name']:18s} n={row['n']:3d} coverage={row['coverage']:.2f} "
              f"median={number(row['median'])} p90={number(row['p90'])} max={number(row['max'])}")
    print(f"test scenes ({len(testing)}): median / p90 / max")
    for name, sources in test.items():
        parts = [f"{source} " + (f"{s['median']:.3f}/{s['p90']:.3f}/{s['max']:.3f}" if s else "-")
                 for source, s in sources.items()]
        print(f"  {name:18s} " + "  ".join(parts))
    print("fixed sources, all scenes:")
    for key, groups in base.items():
        found = groups["all"]
        print(f"  {key:12s} n={found['n']:3d} median={found['median']:.3f} "
              f"p90={found['p90']:.3f} max={found['max']:.3f}")
    print(f"clay statements: {len(flips)} of {len(statement_rows[chosen_name])} change label "
          f"with {chosen_name}; grid range {min(grid.values())} to {max(grid.values())}")
    for name, count in grid.items():
        print(f"  {name:18s} {count:3d}")
    for row in flips:
        print(f"  {row['scene']:12s} {row['id']:16s} {row['object']:14s} {row['what']:5s} "
              f"claimed={row['claimed']:.2f} rule={number(row['rule_time'])} {row['old']}->{row['new']}")
    print(f"photoreal statements: {sum(r['flip'] for r in photo)} certain changes, "
          f"{sum(r['state'] == 'uncertain' for r in photo)} uncertain of {len(photo)}")
    print(f"timing_3 blue car: script={case['script']} clay={case['clay']} mark={case['mark']}")
    print(f"  best candidate {case['best']} stop={case['stops'][case['best']]} gap={case['best_gap_s']} s; "
          f"candidates within 0.25 s: {len(case['within_0.25_s'])}")


if __name__ == "__main__":
    main()
