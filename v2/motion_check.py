"""Training-free motion baseline on the same-sentence video pairs. No model, CPU only.

The rule reads two things: the pixels of one 4 s clip and the claim sentence (action verb and time interval).
It is described in v2/motion_method.md and was written before any score on the clips was computed.

Usage (from video-claim-verification/, after v2/make_controls.py has written v2/fresh/):
    python v2\\motion_check.py
Writes v2/motion.json and v2/motion.md. Needs NumPy and ffmpeg.
"""
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

V2 = Path(__file__).resolve().parent
MANIFEST = V2 / "fresh" / "manifest.json"
FFMPEG = V2.parent / "tools" / "ffmpeg.exe"

# The fixed rule. Do not change these after looking at scores.
FPS, FRAMES = 24, 96
WIDTH, HEIGHT = 160, 90          # grey picture the clip is reduced to
PIXEL_THRESHOLD = 10             # a pixel "changed" if it differs by more than this many grey levels
HALF_WINDOW = 12                 # frame steps (0.5 s) compared before and after the claimed time

BOOTSTRAP_SAMPLES, SEED = 10000, 0
TIE = 1e-9
CLAIM = re.compile(r" (starts moving|comes to a stop) between (\d+\.\d+) and (\d+\.\d+) seconds into the video\.$")


# ---------------------------------------------------------------- prediction: pixels and claim text only

def load_frames(path):
    """(n, HEIGHT, WIDTH) grey frames of a video."""
    done = subprocess.run(
        [str(FFMPEG), "-hide_banner", "-nostdin", "-loglevel", "error", "-threads", "1", "-i", str(path), "-an",
         "-vf", f"scale={WIDTH}:{HEIGHT}:flags=area,format=gray", "-f", "rawvideo", "pipe:1"],
        capture_output=True, timeout=120)
    if done.returncode or not done.stdout or len(done.stdout) % (WIDTH * HEIGHT):
        raise RuntimeError("ffmpeg could not decode a clip: " + done.stderr.decode("utf-8", "replace")[-300:])
    return np.frombuffer(done.stdout, np.uint8).reshape(-1, HEIGHT, WIDTH)


def motion_signal(frames):
    """Percent of pixels that changed, for each step from one frame to the next. Item i is frame i to i+1."""
    frames = frames.astype(np.int16)
    return (np.abs(np.diff(frames, axis=0)) > PIXEL_THRESHOLD).mean(axis=(1, 2)) * 100.0


def parse_claim(claim):
    """(action, centre of the claimed interval in seconds). The object named in the sentence is not used."""
    found = CLAIM.search(claim)
    if not found:
        raise ValueError(f"claim not understood: {claim!r}")
    action = "starts" if found[1] == "starts moving" else "stops"
    return action, (float(found[2]) + float(found[3])) / 2


def score_signal(signal, claim):
    """Start: motion after the claimed time minus motion before it. Stop: the reverse. Percentage points."""
    action, centre = parse_claim(claim)
    frame = int(round(centre * FPS))
    before = signal[max(0, frame - HALF_WINDOW):max(0, frame)]
    after = signal[max(0, frame):max(0, frame + HALF_WINDOW)]
    if not len(before) or not len(after):
        raise ValueError(f"claimed time has no video on one side: {claim!r}")
    rise = float(after.mean() - before.mean())
    return rise if action == "starts" else -rise


# ---------------------------------------------------------------- manifest

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clip_path(folder, relative):
    path = (folder / relative).resolve()
    if folder.resolve() not in path.parents:
        raise ValueError("a clip path leaves the manifest folder")
    return path


def check_manifest(manifest, folder):
    """Stops on anything that would make the pairs or the scores wrong."""
    if manifest.get("schema") != "fresh-windows-1":
        raise ValueError("unknown manifest schema")
    videos = {v["video_id"]: v for v in manifest["videos"]}
    queries = manifest["queries"]
    if not queries or len({q["query_id"] for q in queries}) != len(queries) or len(videos) != len(manifest["videos"]):
        raise ValueError("no queries, or repeated ids")
    for video in videos.values():
        path = clip_path(folder, video["path"])
        if not path.is_file():
            raise ValueError(f"clip missing: {video['path']}")
        if sha256(path) != video["sha256"]:
            raise ValueError(f"clip differs from the manifest: {video['path']}")
    pairs, quartets = {}, {}
    for query in queries:
        video = videos[query["video_id"]]
        if query["video_path"] != video["path"] or query["scene"] != video["scene"] or query["split"] != video["split"]:
            raise ValueError(f"query and video disagree: {query['query_id']}")
        parse_claim(query["claim"])
        pairs.setdefault((query["quartet_id"], query["claim"]), []).append(query)
        quartets.setdefault(query["quartet_id"], []).append(query)
    for (quartet_id, _), pair in pairs.items():
        if (len(pair) != 2 or sorted(q["label"] for q in pair) != [False, True]
                or pair[0]["video_id"] == pair[1]["video_id"]):
            raise ValueError(f"not a same-sentence pair with one true and one false video: {quartet_id}")
    for quartet_id, group in quartets.items():
        same = {(q["scene"], q["split"], q["action"], q["gap_seconds"]) for q in group}
        if len(group) != 4 or len(same) != 1 or len({q["video_id"] for q in group}) != 2:
            raise ValueError(f"not a quartet of two videos and two sentences: {quartet_id}")


# ---------------------------------------------------------------- summaries

def make_pairs(rows):
    """One record per identical sentence: its score on the true video minus its score on the false video."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row["quartet_id"], row["claim_id"]), {})[row["label"]] = row
    pairs = []
    for (quartet_id, claim_id), both in sorted(grouped.items()):
        true, false = both[True], both[False]
        difference = true["score"] - false["score"]
        pairs.append({
            "quartet_id": quartet_id, "claim_id": claim_id, "claim": true["claim"], "scene": true["scene"],
            "split": true["split"], "action": true["action"], "gap_seconds": true["gap_seconds"],
            "true_window": true["window"], "score_true_video": true["score"], "score_false_video": false["score"],
            "difference": difference,
            "outcome": "tie" if abs(difference) <= TIE else "win" if difference > 0 else "loss"})
    return pairs


def summarise(pairs):
    """Equal weight per scene. Inside a scene, every quartet (mean of its two sentences) weighs the same."""
    if not pairs:
        return None
    tree = {}
    for pair in pairs:
        won = {"win": 1.0, "tie": 0.5, "loss": 0.0}[pair["outcome"]]
        tree.setdefault(pair["scene"], {}).setdefault(pair["quartet_id"], []).append((pair["difference"], won))
    scenes = sorted(tree)
    values = np.array([np.mean([np.mean(items, axis=0) for _, items in sorted(tree[s].items())], axis=0)
                       for s in scenes])   # columns: difference, win score
    draws = np.random.default_rng(SEED).integers(0, len(scenes), (BOOTSTRAP_SAMPLES, len(scenes)))
    low, high = np.percentile(values[draws].mean(axis=1), [2.5, 97.5], axis=0)
    mean = values.mean(axis=0)
    interval = len(scenes) > 1     # one scene gives no information about variation between scenes
    return {
        "scenes": len(scenes), "pairs": len(pairs),
        "wins": sum(p["outcome"] == "win" for p in pairs),
        "ties": sum(p["outcome"] == "tie" for p in pairs),
        "losses": sum(p["outcome"] == "loss" for p in pairs),
        "mean_difference": float(mean[0]),
        "mean_difference_ci95": [float(low[0]), float(high[0])] if interval else None,
        "win_rate_ties_half": float(mean[1]),
        "win_rate_ci95": [float(low[1]), float(high[1])] if interval else None,
        "scenes_positive": int((values[:, 0] > TIE).sum()),
        "scenes_zero": int((np.abs(values[:, 0]) <= TIE).sum()),
        "scenes_negative": int((values[:, 0] < -TIE).sum()),
        "scene_mean_difference": {s: float(v) for s, v in zip(scenes, values[:, 0])},
    }


def split_results(pairs):
    def by(key, names=None):
        return {str(v): summarise([p for p in pairs if p[key] == v])
                for v in (names or sorted({p[key] for p in pairs}))}

    return {"overall": summarise(pairs), "by_gap_seconds": by("gap_seconds"), "by_action": by("action"),
            "by_true_window": by("true_window", ["w0", "w1"])}


# ---------------------------------------------------------------- run

LIMITS = [
    "The signal is motion over the whole picture. It cannot tell which object moved; the named object is ignored.",
    "Another object starting or stopping, camera motion, lighting changes or generator flicker change the score.",
    "Slow, small or low-contrast movement may stay under the pixel threshold.",
    "Only the middle of the claimed interval is used, with 0.5 s on each side (less if the clip ends first).",
    "The score has no true/false cutoff and is not comparable with a language model's score. Only its sign and "
    "size within this rule mean anything.",
    "Truth comes from one person's hand marks. Events in a scene are related and paired windows overlap.",
    "The pair design and this rule were chosen after the first audit of the earlier study. This is a preliminary "
    "result, not a registered confirmatory test.",
    "The resampling interval reflects variation between these scenes only. It adds no new observations.",
]


def build_results(manifest, folder):
    check_manifest(manifest, folder)
    # Prediction. Only the clip's pixels and the claim string go into a score.
    signals, static, rows = {}, {}, []
    for query in manifest["queries"]:
        path = query["video_path"]
        if path not in signals:
            frames = load_frames(clip_path(folder, path))
            if len(frames) != FRAMES:
                raise ValueError(f"{path}: {len(frames)} frames instead of {FRAMES}")
            signals[path] = motion_signal(frames)
            static[path] = motion_signal(np.repeat(frames[:1], FRAMES, axis=0))
        score = score_signal(signals[path], query["claim"])
        # Bookkeeping fields are attached only after the score exists.
        row = {key: query[key] for key in ("query_id", "quartet_id", "claim_id", "claim", "video_id", "scene",
                                           "split", "action", "gap_seconds", "window", "label")}
        row.update(score=score, static_video_score=score_signal(static[path], query["claim"]))
        rows.append(row)
    pairs = make_pairs(rows)
    static_pairs = make_pairs([{**row, "score": row["static_video_score"]} for row in rows])
    text_pairs = make_pairs([{**row, "score": 0.0} for row in rows])
    splits = ("test", "tuning")
    return {
        "schema": "motion-results-1",
        "status": "preliminary; training-free motion baseline; no model was run",
        "rule": {"input": "pixels of one clip and the claim sentence", "grey_size": [WIDTH, HEIGHT],
                 "pixel_threshold": PIXEL_THRESHOLD, "half_window_frames": HALF_WINDOW, "fps": FPS,
                 "score_unit": "percentage points of changed pixels (after minus before for starts, reversed "
                               "for stops)", "tuned_on_any_data": False},
        "statistics": {"primary": "test: mean(score on true video - score on false video), same sentence; "
                                  "quartets averaged within scene, then scenes equally",
                       "interval": "95 % percentile bootstrap over scenes", "bootstrap_samples": BOOTSTRAP_SAMPLES,
                       "seed": SEED, "chance_reference": {"mean_difference": 0.0, "win_rate_ties_half": 0.5}},
        "results": {s: split_results([p for p in pairs if p["split"] == s]) for s in splits},
        "controls": {
            "static_video": {"what": "first frame repeated, same rule; zero by construction",
                             **{s: summarise([p for p in static_pairs if p["split"] == s]) for s in splits}},
            "claim_only": {"what": "a score that ignores the video (here 0); zero paired difference by construction",
                           **{s: summarise([p for p in text_pairs if p["split"] == s]) for s in splits}},
        },
        "limits": LIMITS,
        "incomplete": [],
        "manifest_exclusion_records": len(manifest.get("exclusions", [])),
        "queries": rows,
        "pairs": pairs,
    }


def reading(overall):
    interval = overall["mean_difference_ci95"]
    if interval is None:
        return "There are too few test scenes for an interval, so no reading is given."
    if interval[0] > TIE:
        return ("On average, a sentence scored higher on the video where it is true than on the video where it is "
                "false, and the interval over scenes is above zero.")
    if interval[1] < -TIE:
        return ("On average, a sentence scored lower on the video where it is true, and the interval over scenes is "
                "below zero.")
    return ("The interval over scenes includes zero, so this run does not show that the motion score separates the "
            "two videos.")


def table(entries):
    lines = ["| group | scenes | wins / ties / losses (pairs) | mean difference (95 % interval) "
             "| win rate, ties half (95 % interval) |", "|---|---|---|---|---|"]
    for name, s in entries:
        if s is None:
            lines.append(f"| {name} | 0 | - | - | - |")
            continue
        difference, rate = s["mean_difference_ci95"], s["win_rate_ci95"]
        difference = f" ({difference[0]:+.3f} to {difference[1]:+.3f})" if difference else ""
        rate = f" ({rate[0]:.2f} to {rate[1]:.2f})" if rate else ""
        lines.append(f"| {name} | {s['scenes']} | {s['wins']} / {s['ties']} / {s['losses']} of {s['pairs']} "
                     f"| {s['mean_difference']:+.3f}{difference} | {s['win_rate_ties_half']:.2f}{rate} |")
    return lines


def markdown(results):
    test = results["results"]["test"]
    overall = test["overall"]
    lines = ["# Motion baseline on same-sentence video pairs", "",
             "Preliminary. A fixed frame-difference rule, not a model. It reads one clip and one sentence. "
             "Details: `motion_method.md`.", ""]
    if overall is None:
        lines += ["There are no test pairs.", ""]
    else:
        lines += [reading(overall),
                  f"Scenes with a positive / zero / negative mean: {overall['scenes_positive']} / "
                  f"{overall['scenes_zero']} / {overall['scenes_negative']}. A mean near zero can hide gains and "
                  "losses that cancel, so read the counts too.", ""]
    lines += ["## Test scenes", "",
              "Difference unit: percentage points of changed pixels. Chance reference: difference 0, win rate 0.50.",
              ""]
    entries = [("all", overall)]
    entries += [(f"gap {k} s", v) for k, v in test["by_gap_seconds"].items()]
    entries += [(k, v) for k, v in test["by_action"].items()]
    entries += [(f"sentence true in {k}", v) for k, v in test["by_true_window"].items()]
    entries += [("control: static video", results["controls"]["static_video"]["test"]),
                ("control: claim only", results["controls"]["claim_only"]["test"])]
    lines += table(entries)
    lines += ["", "Both controls are zero by construction. They check the bookkeeping and are not findings.", "",
              "## Tuning scenes (shown for completeness; nothing was tuned on them)", ""]
    lines += table([("all", results["results"]["tuning"]["overall"])])
    lines += ["", "## Limits", ""] + [f"- {text}" for text in results["limits"]]
    lines += ["", f"Manifest SHA-256: `{results['fingerprints']['manifest']['sha256']}`", ""]
    return "\n".join(lines)


def write(path, text):
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def run(manifest_path=MANIFEST, out=V2):
    if not manifest_path.is_file():
        raise SystemExit("v2/fresh/manifest.json not found: run v2/make_controls.py first")
    if not FFMPEG.is_file():
        raise SystemExit("ffmpeg not found")
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw.decode("utf-8"))
    results = build_results(manifest, manifest_path.parent)
    results["fingerprints"] = {
        "manifest": {"path": "v2/fresh/manifest.json", "sha256": hashlib.sha256(raw).hexdigest()},
        "script": {"path": "v2/motion_check.py", "sha256": sha256(__file__)},
        "videos": {v["video_id"]: v["sha256"] for v in manifest["videos"]},
        "numpy": np.__version__,
    }
    write(out / "motion.json", json.dumps(results, indent=1, allow_nan=False) + "\n")
    write(out / "motion.md", markdown(results))
    return results


if __name__ == "__main__":
    print(markdown(run()))
    print("Wrote v2/motion.json and v2/motion.md")
