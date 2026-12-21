"""Audit the saved v1 timing answers. Reads saved records only; runs no model.

    python v2/audit_timing.py

Writes v2/audit.json, v2/pairs.csv and v2/findings.md. Standard library only.

audit.json (schema_version "2.0"), for the offline demo:
  sizes_s, rules {name: description}, status, sources {relative path: sha256}, review_flags [...]
  datasets.<clay|photoreal>
    cutoffs, tuning_scenes, test_scenes
    events [ {event_id, scene, split "tuning"|"test", object, action "start"|"stop",
              claims [ {id, text, label, time_text, time_s, signed_error_s, size_s,
                        direction "early"|"late"|null, qwen_yes, sam_gap_s, time_distance_s,
                        accept {rule name: bool}} ]} ]     claims are sorted by time, not by label
    pairs  [ {pair_id, scene, split, object, action, event_id, size_s, direction, direction_forced,
              true_id, false_id, outcome {qwen|tracker|time_only: "win"|"tie"|"loss"},
              both_correct {rule name: bool}} ]            "win" = the true claim ranked strictly better
    summary (test scenes only): counts, pairs, rules, comparisons
    tuning_summary (tuning scenes only): counts per rule
Look up a pair's claims by event_id, then by claim id.
sam_gap_s = 1000000 is check_tracks.py's marker for "the tracker never saw this movement".
"""
import csv
import hashlib
import io
import json
import math
import random
import re
import sys
from pathlib import Path
from statistics import median

V2 = Path(__file__).resolve().parent
ROOT = V2.parent

SCHEMA_VERSION = "2.0"
# Same ten scenes as TUNING in score.py.
TUNING = ["count_walkers", "car_stop", "walk_and_roll", "kick_roles", "passing",
          "count_2", "timing_2", "place_2", "roles_2", "cross_2"]
DATASETS = {"clay": "results/kaggle_run2/files", "photoreal": "results/colab_photoreal/files"}
SIZES = [0.25, 0.5, 1.0, 2.0]
ACTIONS = {"starts": ("start", "starts moving"), "stops": ("stop", "comes to a stop")}
PAIR_CHECKERS = ["qwen", "tracker", "time_only"]
RULES = {
    "qwen": "Qwen Yes score passes the cutoff set on tuning scenes (v1 rule).",
    "tracker": "SAM time difference is within the cutoff set on tuning scenes (v1 rule).",
    "time_only": "Never sees the video. Displayed time is close to the typical tuning start or stop time.",
    "qwen_relative": "Qwen passes its cutoff AND has the highest Yes score among the times asked about "
                     "the same event. Tied top scores are all kept. Needs the whole set of candidate times.",
    "middle_time": "Never sees the video. Keeps the middle one of the times asked about the event.",
    "middle_time_cutoff": "middle_time AND time_only.",
    "spacing": "Never sees the video. Keeps the time whose gaps to the other asked times are all error "
               "sizes used by the generator. Exploits how the wrong times were made.",
}
TOLERANCE = 1e-9
SPACING_TOLERANCE = 0.0101  # seconds: displayed times are rounded to hundredths
DRAWS = 5000
SEED = 0


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_time(text):
    """The time shown to Qwen, in whole hundredths of a second."""
    found = re.findall(r" about (\d+)\.(\d{2}) seconds into the video\.$", text)
    require(len(found) == 1, f"unexpected timing wording: {text!r}")
    return int(found[0][0]) * 100 + int(found[0][1])


def cutoff(values):
    """Smallest limit that rejects at most 10 % of these true statements (score.py limit_for)."""
    require(values, "no tuning values")
    ordered = sorted(values)
    return ordered[len(ordered) - 1 - len(ordered) // 10]


def number(value, low, high, what):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and low <= value <= high, f"bad {what}: {value!r}")
    return value


def make_events(scene, duration, facts, qwen, tracker):
    """Group one scene's timing claims by (object, action) and check them strictly."""
    groups = {}
    for fact in facts:
        if fact["type"] != "timing":
            continue
        ident, check = fact["id"], fact["check"]
        require(ident in qwen and ident in tracker, f"{ident}: missing checker answer")
        require(check["what"] in ACTIONS, f"{ident}: unknown action")
        action, verb = ACTIONS[check["what"]]
        require(f" {verb} about " in fact["text"], f"{ident}: wording does not match action")
        shown = read_time(fact["text"])
        require(abs(shown / 100 - check["value"]) <= 0.0051, f"{ident}: text and value differ")
        require(isinstance(fact["holds"], bool), f"{ident}: label is not true/false")
        require((fact["error"] == 0) if fact["holds"] else (fact["error"] in SIZES), f"{ident}: bad error size")
        groups.setdefault((check["object"], action), []).append({
            "id": ident, "text": fact["text"], "label": fact["holds"],
            "time_text": f"{shown // 100}.{shown % 100:02d}", "hundredths": shown, "value": check["value"],
            "size_s": fact["error"],
            "qwen_yes": number(qwen[ident], 0, 1, f"{ident} Yes score"),
            "sam_gap_s": number(tracker[ident], 0, math.inf, f"{ident} tracker gap"),
        })
    events = []
    for (name, action), claims in sorted(groups.items()):
        where = f"{scene}/{name}/{action}"
        true = [c for c in claims if c["label"]]
        require(len(true) == 1, f"{where}: needs exactly one true claim")
        require(len({c["hundredths"] for c in claims}) == len(claims), f"{where}: repeated time")
        require(len({c["size_s"] for c in claims}) == len(claims), f"{where}: repeated error size")
        for claim in claims:
            signed = claim["value"] - true[0]["value"]
            require(abs(abs(signed) - claim["size_s"]) <= 0.002, f"{claim['id']}: error size does not match time")
            claim["signed_error_s"] = round(signed, 3)
            claim["direction"] = None if claim["label"] else ("late" if signed > 0 else "early")
        claims.sort(key=lambda c: c["hundredths"])
        events.append({"event_id": where, "scene": scene, "split": "tuning" if scene in TUNING else "test",
                       "object": name, "action": action, "duration_s": duration, "claims": claims})
    return events


def spacing_match(claim, claims):
    gaps = [abs(claim["hundredths"] - other["hundredths"]) / 100 for other in claims if other is not claim]
    sizes = [next((s for s in SIZES if abs(gap - s) <= SPACING_TOLERANCE), None) for gap in gaps]
    return bool(sizes) and None not in sizes and len(set(sizes)) == len(sizes)


def decide(events):
    """Set the cutoffs from tuning scenes only, then apply every rule to every claim."""
    tune = [(e, c) for e in events if e["split"] == "tuning" for c in e["claims"] if c["label"]]
    typical = {}
    for action in ("start", "stop"):
        times = [c["hundredths"] for e, c in tune if e["action"] == action]
        require(times, f"no tuning {action} times")
        typical[action] = median(times)
    limits = {
        "qwen_max_doubt": cutoff([1 - c["qwen_yes"] for e, c in tune]),
        "tracker_max_gap_s": max(0.125, cutoff([c["sam_gap_s"] for e, c in tune])),
        "time_only_max_distance": cutoff([abs(c["hundredths"] - typical[e["action"]]) for e, c in tune]),
    }
    for event in events:
        claims = event["claims"]
        top = max(c["qwen_yes"] for c in claims)
        middle = median(c["hundredths"] for c in claims)
        nearest = min(abs(c["hundredths"] - middle) for c in claims)
        for c in claims:
            distance = abs(c["hundredths"] - typical[event["action"]])
            c["distance"] = distance
            c["time_distance_s"] = round(distance / 100, 4)
            accept = {
                "qwen": 1 - c["qwen_yes"] <= limits["qwen_max_doubt"] + TOLERANCE,
                "tracker": c["sam_gap_s"] <= limits["tracker_max_gap_s"] + TOLERANCE,
                "time_only": distance <= limits["time_only_max_distance"],
                "middle_time": abs(c["hundredths"] - middle) == nearest,
                "spacing": spacing_match(c, claims),
            }
            accept["qwen_relative"] = accept["qwen"] and c["qwen_yes"] == top
            accept["middle_time_cutoff"] = accept["middle_time"] and accept["time_only"]
            c["accept"] = accept
    return {
        "qwen_min_yes": round(1 - limits["qwen_max_doubt"], 6),
        "tracker_max_gap_s": round(limits["tracker_max_gap_s"], 6),
        "time_only_typical_s": {a: round(v / 100, 4) for a, v in typical.items()},
        "time_only_max_distance_s": round(limits["time_only_max_distance"] / 100, 4),
    }


def outcome(true_score, false_score):
    """Scores where higher is better."""
    return "win" if true_score > false_score else "tie" if true_score == false_score else "loss"


def make_pairs(events):
    pairs = []
    for event in events:
        true = next(c for c in event["claims"] if c["label"])
        for false in sorted((c for c in event["claims"] if not c["label"]), key=lambda c: c["size_s"]):
            size = false["size_s"]
            inside = (true["value"] - size >= -0.001, true["value"] + size <= event["duration_s"] + 0.001)
            pairs.append({
                "pair_id": f"{true['id']}|{false['id']}", "scene": event["scene"], "split": event["split"],
                "object": event["object"], "action": event["action"], "event_id": event["event_id"],
                "size_s": size, "direction": false["direction"], "direction_forced": sum(inside) < 2,
                "true_id": true["id"], "false_id": false["id"],
                "outcome": {"qwen": outcome(true["qwen_yes"], false["qwen_yes"]),
                            "tracker": outcome(-true["sam_gap_s"], -false["sam_gap_s"]),
                            "time_only": outcome(-true["distance"], -false["distance"])},
                "both_correct": {r: true["accept"][r] and not false["accept"][r] for r in RULES},
            })
    return pairs


def sign_test(wins, losses):
    """Exact two-sided sign test against 50 %, ties left out. None if nothing is left."""
    n = wins + losses
    if not n:
        return None
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n)


def percentile(ordered, share):
    place = share * (len(ordered) - 1)
    low = math.floor(place)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (place - low) * (ordered[high] - ordered[low])


class Bootstrap:
    """Resample whole scenes. Every statistic uses the same draws, so differences are paired."""

    def __init__(self, scenes, draws=DRAWS, seed=SEED):
        chooser = random.Random(seed)
        self.scenes = list(scenes)
        n = len(self.scenes)
        self.picks = [chooser.choices(range(n), k=n) for _ in range(draws)]

    def shares(self, rows, value):
        """rows: [(scene, row)]. Returns (count, total, share of each draw or None)."""
        top = dict.fromkeys(self.scenes, 0.0)
        bottom = dict.fromkeys(self.scenes, 0)
        for scene, row in rows:
            top[scene] += value(row)
            bottom[scene] += 1
        top, bottom = [top[s] for s in self.scenes], [bottom[s] for s in self.scenes]
        samples = []
        for pick in self.picks:
            below = sum(bottom[i] for i in pick)
            samples.append(sum(top[i] for i in pick) / below if below else None)
        return sum(top), sum(bottom), samples

    @staticmethod
    def interval(samples):
        ordered = sorted(x for x in samples if x is not None)
        if not ordered:
            return None
        return [round(percentile(ordered, 0.025), 4), round(percentile(ordered, 0.975), 4)]

    def rate(self, rows, value):
        count, total, samples = self.shares(rows, value)
        return {"count": int(count), "n": total, "share": round(count / total, 4) if total else None,
                "ci95": self.interval(samples)}

    def difference(self, rows_a, value_a, rows_b, value_b):
        a, b = self.shares(rows_a, value_a), self.shares(rows_b, value_b)
        if not a[1] or not b[1]:
            return None
        samples = [x - y for x, y in zip(a[2], b[2]) if x is not None and y is not None]
        return {"difference": round(a[0] / a[1] - b[0] / b[1], 4), "ci95": self.interval(samples)}


def label_of(size):
    return f"{size:g}"


def summarise(events, pairs, scenes):
    """Test-scene results."""
    boot = Bootstrap(scenes)
    events = [e for e in events if e["split"] == "test"]
    pairs = [p for p in pairs if p["split"] == "test"]
    claims = [(e["scene"], c) for e in events for c in e["claims"]]
    by_size = {label_of(s): [(p["scene"], p) for p in pairs if p["size_s"] == s] for s in SIZES}
    for size, rows in by_size.items():
        require(len(rows) == len({scene for scene, p in rows}) == len(scenes),
                f"expected one {size} s pair per test scene")
    by_size["all"] = [(p["scene"], p) for p in pairs]

    def win(name):
        return lambda p: p["outcome"][name] == "win"

    pair_summary = {}
    for size, rows in by_size.items():
        group = [p for scene, p in rows]
        entry = {
            "n": len(group),
            "direction": {d: sum(p["direction"] == d for p in group) for d in ("early", "late")},
            "action": {a: sum(p["action"] == a for p in group) for a in ("start", "stop")},
            "direction_forced": sum(p["direction_forced"] for p in group),
            "checkers": {},
        }
        failed = [(s, p) for s, p in rows if p["outcome"]["time_only"] != "win"]
        for name in PAIR_CHECKERS:
            tally = {kind: sum(p["outcome"][name] == kind for p in group) for kind in ("win", "tie", "loss")}
            p_value = None if size == "all" else sign_test(tally["win"], tally["loss"])
            entry["checkers"][name] = {
                "wins": tally["win"], "ties": tally["tie"], "losses": tally["loss"],
                "win_share": boot.rate(rows, win(name)),
                "win_or_half_tie_share": boot.rate(
                    rows, lambda p: {"win": 1, "tie": 0.5, "loss": 0}[p["outcome"][name]]),
                "sign_test_p": None if p_value is None else float(f"{p_value:.4g}"),
                "both_correct": boot.rate(rows, lambda p: p["both_correct"][name]),
                "by_direction": {d: {"wins": sum(p["outcome"][name] == "win" for p in group if p["direction"] == d),
                                     "n": sum(p["direction"] == d for p in group)} for d in ("early", "late")},
                "by_action": {a: {"wins": sum(p["outcome"][name] == "win" for p in group if p["action"] == a),
                                  "n": sum(p["action"] == a for p in group)} for a in ("start", "stop")},
            }
        entry["qwen_minus_time_only_win_share"] = boot.difference(rows, win("qwen"), rows, win("time_only"))
        # Pairs on which this one time-only rule tied or ranked the wrong claim higher.
        entry["where_time_only_did_not_win"] = {
            "n": len(failed),
            "qwen_wins": sum(p["outcome"]["qwen"] == "win" for s, p in failed),
            "qwen_ties": sum(p["outcome"]["qwen"] == "tie" for s, p in failed),
            "qwen_win_share": boot.rate(failed, win("qwen")),
        }
        pair_summary[size] = entry

    truths = [(s, c) for s, c in claims if c["label"]]
    wrongs = {label_of(z): [(s, c) for s, c in claims if not c["label"] and c["size_s"] == z] for z in SIZES}

    def rejects(rule):
        return lambda c: not c["accept"][rule]

    rules = {}
    for rule in RULES:
        rules[rule] = {
            "true_rejected": boot.rate(truths, rejects(rule)),
            "wrong_rejected": {size: boot.rate(rows, rejects(rule)) for size, rows in wrongs.items()},
            "both_correct": {size: boot.rate(rows, lambda p: p["both_correct"][rule])
                             for size, rows in by_size.items()},
            "events_only_truth_accepted": boot.rate(
                [(e["scene"], e) for e in events],
                lambda e: all(c["accept"][rule] == c["label"] for c in e["claims"])),
        }

    comparisons = {}
    for first, second in (("qwen_relative", "qwen"), ("qwen_relative", "middle_time"),
                          ("qwen_relative", "middle_time_cutoff")):
        def both(rule):
            return lambda p: p["both_correct"][rule]
        comparisons[f"{first}_minus_{second}"] = {
            "true_rejected": boot.difference(truths, rejects(first), truths, rejects(second)),
            "wrong_rejected": {size: boot.difference(rows, rejects(first), rows, rejects(second))
                               for size, rows in wrongs.items()},
            "both_correct": {size: boot.difference(rows, both(first), rows, both(second))
                             for size, rows in by_size.items()},
        }

    counts = {"scenes": len(scenes), "events": len(events), "true_claims": len(truths),
              "wrong_claims": len(claims) - len(truths), "pairs": len(pairs),
              "events_by_candidates": {str(n): sum(len(e["claims"]) == n for e in events)
                                       for n in sorted({len(e["claims"]) for e in events})},
              "events_with_tied_top_yes": sum(
                  sum(c["qwen_yes"] == max(x["qwen_yes"] for x in e["claims"]) for c in e["claims"]) > 1
                  for e in events)}
    return {"counts": counts, "pairs": pair_summary, "rules": rules, "comparisons": comparisons}


def tuning_summary(events, pairs):
    events = [e for e in events if e["split"] == "tuning"]
    pairs = [p for p in pairs if p["split"] == "tuning"]
    claims = [c for e in events for c in e["claims"]]
    return {rule: {
        "true_rejected": sum(not c["accept"][rule] for c in claims if c["label"]),
        "true_n": sum(c["label"] for c in claims),
        "wrong_rejected": sum(not c["accept"][rule] for c in claims if not c["label"]),
        "wrong_n": sum(not c["label"] for c in claims),
        "both_correct": sum(p["both_correct"][rule] for p in pairs),
        "pairs": len(pairs),
    } for rule in RULES}


class Sources:
    def __init__(self):
        self.hashes = {}

    def read(self, relative):
        path = ROOT / relative
        self.hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        return read_json(path)


def scene_files(base):
    found = sorted((ROOT / base / "scenes").glob("*/facts.json"))
    require(found, f"no scenes under {base}")
    return [path.relative_to(ROOT).as_posix() for path in found]


def build_dataset(base, sources):
    qwen = sources.read(f"{base}/results/checks/vlm.json")
    tracker = sources.read(f"{base}/results/checks/tracker.json")
    events, scenes, seen = [], [], set()
    for relative in scene_files(base):
        data = sources.read(relative)
        require(data["scene"] == Path(relative).parent.name, f"{relative}: scene name differs from folder")
        for fact in data["facts"]:
            require(fact["id"] not in seen, f"repeated fact ID {fact['id']}")
            seen.add(fact["id"])
        scenes.append(data["scene"])
        events += make_events(data["scene"], data["frames"] / data["fps"], data["facts"], qwen, tracker)
    tuning = sorted(s for s in scenes if s in TUNING)
    testing = sorted(s for s in scenes if s not in TUNING)
    require(len(tuning) == 10 and len(testing) == 30, "expected 10 tuning and 30 test scenes")
    cutoffs = decide(events)
    pairs = make_pairs(events)
    return {"cutoffs": cutoffs, "tuning_scenes": tuning, "test_scenes": testing,
            "events": events, "pairs": pairs, "summary": summarise(events, pairs, testing),
            "tuning_summary": tuning_summary(events, pairs)}


def review_flags(sources):
    """True 'moves / stays' claims that disagree with the hand marks. Labels are left unchanged."""
    base = DATASETS["photoreal"]
    qwen = sources.read(f"{base}/results/checks/vlm.json")
    tracker = sources.read(f"{base}/results/checks/tracker.json")
    flags = []
    for relative in scene_files(base):
        data = sources.read(relative)
        marks = sources.read(f"photoreal/marks/{data['scene']}.json")["objects"]
        for fact in data["facts"]:
            check = fact["check"]
            if fact["type"] != "roles" or not fact["holds"] or check["what"] != "moves":
                continue
            first, second = marks[check["first"]]["moves"], marks[check["second"]]["moves"]
            if first and not second:
                continue
            flags.append({
                "id": fact["id"], "scene": data["scene"], "text": fact["text"], "original_label": True,
                "claimed_moving": check["first"], "claimed_still": check["second"],
                "hand_mark_moves": {check["first"]: first, check["second"]: second},
                "qwen_yes": qwen[fact["id"]], "tracker_doubt": tracker[fact["id"]],
                "note": "The claim and the hand marks disagree about movement. The label rule measures sideways "
                        "movement of the box; the marker judged motion. A person should recheck the clip.",
            })
    return flags


def build():
    sources = Sources()
    datasets = {name: build_dataset(base, sources) for name, base in DATASETS.items()}
    flags = review_flags(sources)
    for data in datasets.values():  # drop working fields
        for event in data["events"]:
            del event["duration_s"]
            for claim in event["claims"]:
                claim["time_s"] = claim.pop("hundredths") / 100
                del claim["value"], claim["distance"]
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "v2/audit_timing.py",
        "status": {
            "analysis": "Post hoc and exploratory. The test results had been seen before these analyses were chosen; "
                        "nothing here was preregistered.",
            "cutoffs": "Cutoffs and typical times are computed from the 10 tuning scenes only.",
            "intervals": f"95 % percentile bootstrap over whole test scenes, {DRAWS} draws, seed {SEED}. "
                         "Cutoffs stay fixed, so the intervals leave out uncertainty from the tuning scenes.",
            "not_done": ["No refit of cutoffs on resampled tuning scenes.",
                         "No correction for multiple sign tests.",
                         "Flagged role labels were not rechecked against the videos.",
                         "No model was run."],
        },
        "sizes_s": SIZES,
        "rules": RULES,
        "datasets": datasets,
        "review_flags": flags,
        "sources": sources.hashes,
    }


def to_json(audit):
    return json.dumps(audit, indent=1, sort_keys=True, allow_nan=False) + "\n"


def to_csv(audit):
    fields = ["dataset", "split", "scene", "object", "action", "size_s", "direction", "direction_forced",
              "true_id", "false_id", "true_text", "false_text", "true_time_s", "false_time_s", "signed_error_s"]
    for side in ("true", "false"):
        fields += [f"{side}_{k}" for k in ("qwen_yes", "sam_gap_s", "time_distance_s")]
        fields += [f"{side}_accept_{rule}" for rule in RULES]
    fields += [f"outcome_{name}" for name in PAIR_CHECKERS] + [f"both_correct_{rule}" for rule in RULES]
    out = io.StringIO()
    writer = csv.DictWriter(out, fields, lineterminator="\n")
    writer.writeheader()
    for dataset, data in audit["datasets"].items():
        claims = {c["id"]: c for e in data["events"] for c in e["claims"]}
        for pair in data["pairs"]:
            true, false = claims[pair["true_id"]], claims[pair["false_id"]]
            row = {k: pair[k] for k in fields if k in pair}
            row.update(dataset=dataset, true_text=true["text"], false_text=false["text"],
                       true_time_s=true["time_text"], false_time_s=false["time_text"],
                       signed_error_s=false["signed_error_s"])
            for side, claim in (("true", true), ("false", false)):
                for key in ("qwen_yes", "sam_gap_s", "time_distance_s"):
                    row[f"{side}_{key}"] = claim[key]
                for rule in RULES:
                    row[f"{side}_accept_{rule}"] = claim["accept"][rule]
            row.update({f"outcome_{k}": v for k, v in pair["outcome"].items()})
            row.update({f"both_correct_{k}": v for k, v in pair["both_correct"].items()})
            writer.writerow(row)
    return out.getvalue()


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(x) for x in row) + " |" for row in rows] + [""]


def shown(rate):
    if not rate["n"]:
        return "none"
    low, high = rate["ci95"]
    return f"{rate['count']}/{rate['n']} [{low:.0%}, {high:.0%}]"


def points(diff):
    low, high = diff["ci95"]
    return f"{100 * diff['difference']:+.0f} [{100 * low:+.0f}, {100 * high:+.0f}]"


def to_findings(audit):
    sizes = [label_of(s) for s in SIZES]
    lines = ["# Audit of the saved timing answers", "",
             "Generated by `v2/audit_timing.py` from saved records.", "",
             audit["status"]["analysis"] + " " + audit["status"]["cutoffs"], "",
             "Counts are on the 30 test scenes. Square brackets: " + audit["status"]["intervals"], ""]
    for name, data in audit["datasets"].items():
        summary, limits = data["summary"], data["cutoffs"]
        typical = limits["time_only_typical_s"]
        lines += [f"## {name.capitalize()}", "",
                  f"Cutoffs: Qwen Yes at least {limits['qwen_min_yes']:.4f}; tracker difference at most "
                  f"{limits['tracker_max_gap_s']:.4f} s; time-only typical start {typical['start']:.3f} s, stop "
                  f"{typical['stop']:.3f} s, distance at most {limits['time_only_max_distance_s']:.3f} s.", "",
                  "### Same-event pairs", "",
                  "A win means the true time ranked strictly better than the wrong one.", ""]
        rows = []
        for size in sizes:
            entry = summary["pairs"][size]
            for checker, r in entry["checkers"].items():
                rows.append([size, checker, r["wins"], r["ties"], r["losses"], shown(r["win_share"]),
                             "none" if r["sign_test_p"] is None else f"{r['sign_test_p']:.3g}",
                             r["both_correct"]["count"]])
        lines += table(["Error (s)", "Checker", "Wins", "Ties", "Losses", "Win share", "Sign test p",
                        "Both decisions correct"], rows)
        rows = []
        for size in sizes:
            entry = summary["pairs"][size]
            failed = entry["where_time_only_did_not_win"]
            rows.append([size, entry["direction"]["early"], entry["direction"]["late"], entry["direction_forced"],
                         entry["action"]["start"], entry["action"]["stop"],
                         points(entry["qwen_minus_time_only_win_share"]),
                         f"{failed['qwen_wins']}/{failed['n']} (ties {failed['qwen_ties']})"])
        lines += table(["Error (s)", "Early", "Late", "Only one direction fits", "Start", "Stop",
                        "Qwen minus time-only, points", "Qwen wins where time-only tied or lost"], rows)
        lines += ["The last column describes pairs on which this one rule failed. It is a subset chosen after "
                  "the fact and can still contain other wording clues.", ""]
        for size in sizes:
            diff = summary["pairs"][size]["qwen_minus_time_only_win_share"]
            low, high = diff["ci95"]
            reading = ("Qwen ranked better than the time-only rule" if low > 0 else
                       "the time-only rule ranked better than Qwen" if high < 0 else
                       "the data do not separate Qwen from the time-only rule")
            lines.append(f"- {size} s: {reading} ({points(diff)} points).")
        lines += ["", "### Decision rules, including blind baselines", ""]
        rows = []
        for rule, r in summary["rules"].items():
            rows.append([rule, shown(r["true_rejected"])]
                        + [r["wrong_rejected"][s]["count"] for s in sizes]
                        + [r["both_correct"][s]["count"] for s in sizes]
                        + [f"{r['events_only_truth_accepted']['count']}/{r['events_only_truth_accepted']['n']}"])
        lines += table(["Rule", "True claims rejected"] + [f"Wrong rejected {s}" for s in sizes]
                       + [f"Both correct {s}" for s in sizes] + ["Events fully right"], rows)
        rules = summary["rules"]
        relative, middle, plain = (rules[r]["both_correct"]["all"]["count"]
                                   for r in ("qwen_relative", "middle_time", "qwen"))
        total = rules["qwen"]["both_correct"]["all"]["n"]
        verdict = ("The blind middle-time rule does at least as well as relative scoring, so relative scoring is not "
                   "evidence of better use of the video."
                   if middle >= relative else
                   "Relative scoring beats the blind middle-time rule in this total. It still needs the candidate set.")
        lines += [f"Both decisions correct over all pairs: Qwen {plain}/{total}, relative Qwen {relative}/{total}, "
                  f"middle time {middle}/{total}. {verdict}", "",
                  "Relative scoring minus the other rule, in percentage points:", ""]
        rows = []
        for key, c in summary["comparisons"].items():
            rows.append([key.replace("qwen_relative_minus_", ""), points(c["true_rejected"]),
                         points(c["both_correct"]["all"])] + [points(c["wrong_rejected"][s]) for s in sizes])
        lines += table(["Compared with", "True rejected", "Both correct, all"]
                       + [f"Wrong rejected {s}" for s in sizes], rows)
        tuned = data["tuning_summary"]
        lines += ["On the tuning scenes (used to set cutoffs, not test evidence): " + "; ".join(
            f"{r} rejected {tuned[r]['true_rejected']}/{tuned[r]['true_n']} true and "
            f"{tuned[r]['wrong_rejected']}/{tuned[r]['wrong_n']} wrong" for r in ("qwen", "qwen_relative")) + ".", ""]
    spacing = {n: d["summary"]["rules"]["spacing"]["events_only_truth_accepted"] for n, d in audit["datasets"].items()}
    lines += ["## The wrong times give the answer away", "",
              "Each wrong time is the true time plus or minus a fixed error size. Looking only at the gaps between "
              "the times asked about one event, the `spacing` rule picks out exactly the true time in "
              + " and ".join(f"{r['count']}/{r['n']} {n} test events" for n, r in spacing.items()) + ".",
              "This shows what the question set reveals to anyone who sees all candidates. Qwen scored each claim "
              "in a separate prompt, so this does not show that Qwen used it. Comparisons that use the candidate "
              "set, including relative scoring, should be read with this in mind.", "",
              "## Role labels to review", "",
              "Original labels are unchanged. These flags do not affect the timing results.", ""]
    for flag in audit["review_flags"]:
        marks = ", ".join(f"{k} {'moves' if v else 'still'}" for k, v in flag["hand_mark_moves"].items())
        lines.append(f"- `{flag['id']}` (labelled true): {flag['text']} Hand marks: {marks}.")
    lines += ["", "## Limits", "",
              "- One small model, one prompt and one set of 30 test scenes. The sign tests are exploratory, there are "
              "many of them, and a large p value does not show that there is no effect.",
              "- The tracker was given one true box per object.",
              "- Relative scoring is not a better standalone checker: it cannot judge a single claim on its own."]
    lines += [f"- {item}" for item in audit["status"]["not_done"]]
    return "\n".join(lines) + "\n"


def main():
    try:
        audit = build()
    except (OSError, KeyError, ValueError) as problem:
        sys.exit(f"Audit stopped: {type(problem).__name__}: {problem}")
    for name, text in (("audit.json", to_json(audit)), ("pairs.csv", to_csv(audit)),
                       ("findings.md", to_findings(audit))):
        (V2 / name).write_bytes(text.encode("utf-8"))
        print(f"wrote v2/{name}")
    for name, data in audit["datasets"].items():
        print(f"\n{name} (30 test scenes)")
        print("error  pairs  Qwen wins  time-only wins  Qwen both correct")
        for size in SIZES:
            entry = data["summary"]["pairs"][label_of(size)]
            print(f"{size:>5g}  {entry['n']:5}  {entry['checkers']['qwen']['wins']:9}  "
                  f"{entry['checkers']['time_only']['wins']:14}  {entry['checkers']['qwen']['both_correct']['count']:17}")


if __name__ == "__main__":
    main()
