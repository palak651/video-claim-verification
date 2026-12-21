# Reproducibility

This release contains first-party code, tests, documentation and text records, plus the edited
explainer video and its thumbnail (`media/explainer.mp4`, `media/preview.jpg`), which include selected
excerpts. It does not contain the raw study videos, frames, model weights, third-party renderer code or the raw outputs of the Colab runs that are
not listed below. No network, GPU or model call is needed for anything marked as running here.

## What runs

Checked on Windows with Python 3.13.14 and NumPy 2.5.2. Numbers are test counts from `unittest`.

| Command | Result | Why |
|---|---|---|
| `python v2/test_audit.py` | 15 tests, OK | Rebuilds the timing audit from the included statements, hand marks and checker answers, and checks `v2/audit.json` byte for byte. |
| `python v2/test_position_split.py` | 15 tests, OK | Recomputes the position split from the included records. |
| `python v2/test_count_audit.py` | 23 tests, OK | Recomputes the count audit and the balanced set from the included records, marks and names. |
| `python v2/integrity/test_check.py` | 19 tests, OK | Checks the integrity checker on temporary fixtures. |
| `python v2/variants/test_compare_variants.py` | 20 tests, OK | Includes the comparison of the five included variant runs. |
| `python v2/unassisted/test_summarise.py` | 5 tests, OK | Unit tests with temporary fixtures. |
| `python v2/unassisted/test_unassisted.py` | 18 tests, OK | Unit tests with temporary fixtures. |
| `python v2/test_motion.py` | 9 tests, OK (2 skipped) | The two real-clip tests skip because there is no ffmpeg or clip in the release. |
| `python v2/fresh_eval.py verify-motion` | AGREES, exit 0 | Recomputes the motion results from `v2/motion.json` and `v2/fresh/manifest.json`; writes nothing. |
| `python score.py results/kaggle_run2/files/scenes/* --checks results/kaggle_run2/files/results/checks` | identical to `results/kaggle_run2/score.txt` | Needs the scene folders as separate arguments (PowerShell does not expand the `*` for a native command; build the list with `Get-ChildItem`). |
| `python score.py results/colab_photoreal/files/scenes/* --checks results/colab_photoreal/files/results/checks` | identical to `results/colab_photoreal/score.txt` | Same note. |

## What runs in part

| Command | Result | Missing piece |
|---|---|---|
| `python v2/test_fresh_eval.py` | 22 tests: 21 OK, 1 error | `RealManifest` needs the 179 fresh clips to pack. |
| `python v2/test_controls.py` | 12 tests: 1 skipped, 3 failures, 1 error | The manifest is present but the clips and ffmpeg are not; the tests that read them fail rather than skip. |
| `python v2/unassisted/test_pack_unassisted.py` | 14 tests: 13 OK, 1 failure | The packed run cell is imported with PyTorch, which is not installed here. |
| `python v2/unassisted/test_unassisted_device.py` | 9 tests: 8 OK, 1 error | One test opens a photoreal clip. |

## What cannot run here

| Command | Needs |
|---|---|
| `python v2/test_timing_defs.py`, `python v2/timing_defs.py` | The scene scripts (`scenes/*/scene.json`) and the photoreal clips behind the marks. |
| `python v2/make_controls.py`, `python v2/test_controls.py`, `python v2/motion_check.py`, `python v2/test_motion.py` real-clip tests | The 40 videos and ffmpeg. |
| `python v2/pack_fresh.py`, `python v2/variants/pack_variants.py`, `python v2/variants/test_pack_variants.py` | The fresh clips. |
| `python v2/unassisted/score_unassisted.py`, `python v2/unassisted/test_score_unassisted.py` | The unassisted Colab run files (`v2/unassisted/downloads/`, `runs/`) and the assisted tracker answers. |
| `python make_scenes.py`, `python previs.py`, `python track_objects.py`, `python track_clay.py` | A model endpoint, the CodeV renderer, YOLO/SAM weights and the videos. |
| `python plots.py`, `python failure_study.py` | The full saved results tree; the aggregate outputs are already included. |

The v2 transfer, review and failure-study folders are not part of this release.

## What is included

- v1: the source scripts at the root, `kaggle/pack.py`, `docs/`, the curated `README.md`,
  `results/failure_study.md`, `results/figures/` (two figures and `numbers.json`), `results/words/`,
  both `score.txt` files, per-scene `facts.json` and `names.json`, both `checks/` folders, and
  `photoreal/marks/`.
- v2: the core analysis scripts and their tests, the variant and unassisted scripts and tests, the
  integrity checker, the aggregate reports in Markdown, `audit.json`, `count_balanced.json`,
  `motion.json`, `timing_defs.json`, `fresh/manifest.json`, the five variant run files, the six
  model score summaries in `outputs/`, and the unassisted summary and tracker answers.
- `media/explainer.mp4` and `media/preview.jpg`: the edited explainer and its thumbnail, which include
  selected excerpts of study material. Nothing in the study depends on them.
- `LICENSE`, `THIRD_PARTY.md`, `.gitignore` and `.gitattributes`.

## What is excluded

- All raw study videos and frames (`*.mp4` clips, render frames, contact sheets), other than the edited
  explainer and thumbnail named above, because the photoreal clips are
  outputs of a proprietary video model and the clay clips are renders made with third-party code.
- Model weights (`yolo*.pt`, `sam2.1_*.pt`, Qwen3-VL), the CodeV renderer and its dependencies, and
  the downloaded ffmpeg binary.
- `.env` and any local environment. No secret is part of this release.
- Logs, scratch folders, bundles, zip files and the raw per-clip tracker dumps.
- Application, CV and personal material from the surrounding workspace.

## Environment

The code expects Python 3 with NumPy. ffmpeg is needed for the clip tests, and PyTorch (plus
Ultralytics and the SAM 2 and Qwen3-VL stacks) only for the steps that run models. Nothing here pins
versions; the Colab runs used the versions recorded in `v2/outputs/`.
