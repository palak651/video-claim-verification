# v2: does the video or the wording decide a timing answer?

v2 follows the original study (v1, `../README.md`) and leaves its code, data and results unchanged. Its local
analyses make no model calls: they re-read the saved v1 answers, cut new question windows from the v1 photoreal
videos and measure one fixed pixel rule that needs no model. Later Colab runs asked Qwen3-VL-4B the new windows in
five variants and reran the tracker without hand start boxes; see `What is measured`.

## Start here

Run these from the release root. NumPy is needed; ffmpeg handles video.

```
python v2/test_audit.py
python v2/test_fresh_eval.py
python v2/fresh_eval.py verify-motion
python v2/variants/compare_variants.py
python v2/position_split.py
python v2/count_audit.py
```

`test_audit`, `test_position_split` and `test_count_audit` read the saved text records that are part of this
release. Tests that need clips, ffmpeg or the scene scripts skip or do not run; `REPRODUCIBILITY.md` gives the
details. Then read `findings.md` (timing audit) and `motion.md` (pixel rule).

## Files

| File | Reads | Writes | Status |
|---|---|---|---|
| `audit_timing.py` | saved v1 answers in `results/kaggle_run2/files` (clay) and `results/colab_photoreal/files` (photoreal) | `audit.json`, `pairs.csv`, `findings.md` | ran, 15 tests passed |
| `count_audit.py` | saved v1 answers, photoreal hand marks | `count.md`, `count_balanced.json` | ran, 30 test scenes per run |
| `position_split.py` | `score.py`, saved v1 answers | `position_split.md` | ran |
| `timing_defs.py` | scene scripts, `photoreal/marks/`, saved v1 statements | `timing_defs.json` (report `timing_defs.md`) | ran, 51 tests passed |
| `make_controls.py` | `photoreal/marks/`, `photoreal/scenes/<scene>/clay.mp4`, `scenes/*/names.json`, `TUNING` in `score.py` | `fresh/manifest.json`, `fresh/clips/` | ran, frame check passed, 179 clips and 376 questions |
| `motion_check.py` | manifest and clips | `motion.json`, `motion.md` | ran on the real clips, 9 tests passed |
| `fresh_eval.py` | manifest and a score file, or `motion.json` for `verify-motion` | `outputs/` (`verify-motion` writes nothing) | 22 tests passed, `verify-motion` agrees, five Qwen runs scored |
| `pack_fresh.py` | manifest and clips | `bundles/Timing-Inputs.zip`, `bundles/Timing-Run.ipynb` | built; the fresh questions ran in Colab in five variants (`variants/`) |
| `variants/compare_variants.py` | five Colab runs in `variants/runs/`, `motion.json` | `variants/results.md` | ran, five Qwen3-VL-4B runs compared |
| `unassisted/unassisted.py`, `unassisted/score_unassisted.py` | clips and detections, Colab files in `unassisted/downloads/` and `runs/` | `unassisted/unassisted.md`, `unassisted/tracker_unassisted.json` | ran, all 40 scenes |

Clips, bundles and Colab downloads are not part of this release. The manifest stores a SHA-256 for every clip.

## What is measured

- From saved v1 records, the audit in `findings.md` (30 test and 10 tuning scenes for clay and for photoreal).
- On the new windows, the whole-frame motion rule in `motion.md`, which uses no model.
- Qwen3-VL-4B on the new windows: five Colab T4 runs, one per condition, 148 test pairs each
  (`variants/results.md`). The same-sentence difference on the 25 test scenes is +0.0899 [+0.0593, +0.1237] at
  4 fps (c0, 96/0/52 wins/ties/losses), +0.1554 [+0.1142, +0.1967] at 8 fps (c1, 103/0/45), +0.0826 for burned-in
  time (c2, 94/0/54), +0.0777 for precise wording (c3, 93/1/54) and +0.0747 for few-shot (c4, 92/0/56). Against c0,
  only 8 fps is clearly better: +0.0655 [+0.0310, +0.1023], with 20 of 25 scenes higher; the paired differences
  for c2 to c4 are -0.0073 [-0.0388, +0.0220], -0.0122 [-0.0220, -0.0027] and -0.0152 [-0.0606, +0.0341], and their
  Bonferroni intervals include 0. Qwen still trails the motion rule on win rate, even at 8 fps (0.715 against 0.870).
- Unassisted tracker, with no hand start boxes, on all 40 scenes (30 test; `unassisted/unassisted.md`): nearly
  the same results as the assisted tracker. The smallest timing error caught at least 80 % of the time is 1.0 s
  for both, every wrong position claim is caught (start and end), count is 29/30 and 30/30, roles 30/30 (original role-swap scores, frozen), and false
  alarms are 21/315 [3 %-11 %] unassisted against 20/315 [3 %-10 %] assisted.
- `verify-motion` recomputes the motion test results from the per-query scores in `motion.json` with the scorer in
  `fresh_eval.py`. It checks the manifest hash, query IDs and numeric scores, then scene and pair counts, wins, ties,
  losses, win rates and equal-scene mean differences. It agrees on all of these (128 wins, 0 ties and 20 losses
  across 25 test scenes). These are pixel-rule results, not model results.

## Privacy

The study's upload files did not carry labels, true event times, scene names or splits. Nothing here uploads
anything.

## The blue car in `timing_3`

`timing_3` is an old v1 test clip. v2 leaves it out because the car's marked start (frame 10) and stop (frame 115)
fall outside frames 36 to 108 (see `exclusions` in `fresh/manifest.json`). Three stop times exist for it. The scene
script slows the car until 4.50 s, the clay speed threshold in `make_facts.py` gives 3.75 s, and the hand mark on
the photoreal clip gives 4.79 s (115 / 24). The gap between them comes partly from these definitions and partly
from the redraw.

## Records to read with care

- The frozen manifest describes the marks as "one pass". The v1 README is more precise: it says the first ten
  clips were marked twice by the same person and the later marks are used. The manifest is left as it is.
- One photoreal event has five candidate times. It is in `timing_5`, which has only one eligible event and so got
  all four wrong times for it, as `make_facts.py` allows.

## Credits

- Human labels and all project decisions were made by the student.
- Photoreal redraws were made with a Google video-editing tool. The v1 report names a product, but the exact
  product is unconfirmed.
- Clay clips come from the CodeV scene renderer (a Tencent project). v1 also used YOLO11n, SAM 2.1 tiny and
  Qwen3-VL-4B-Instruct. v2 uses ffmpeg and NumPy locally, and its Colab runs used Qwen3-VL-4B-Instruct, YOLO11n
  and SAM 2.1 tiny.
