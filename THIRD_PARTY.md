# Third-party credits and licence scope

The MIT licence in `LICENSE` covers only the first-party material in this release (code, text and
records written by Palak Rawat). It does not cover any third-party tool, model or asset, and nothing
in this release relicenses them. No third-party code is included here. The edited explainer
(`media/explainer.mp4`) and thumbnail (`media/preview.jpg`) include selected excerpts of clay renders
and photoreal redraws; the MIT licence covers only their first-party parts, and the excerpts stay
subject to the terms of the tools that produced them, as credited below.

## Tools and models used in the study

| Name | What it did | Terms | Included here? |
|---|---|---|---|
| CodeV scene renderer (Tencent) | drew the clay videos from the 3D scenes; [paper](https://codev-project.github.io/paper.pdf) | The copy used had no licence file. Its terms are set by its authors. | No code. Expected locally under `third_party/`, which is ignored. |
| YOLO11n (Ultralytics) | object counting in the tracker | AGPL-3.0 (or a commercial Ultralytics licence) | No code, no weights. |
| SAM 2.1 tiny (Meta) | object tracking for timing, position and roles | Apache-2.0 | No code, no weights. |
| Qwen3-VL-4B-Instruct (Alibaba Qwen) | video-language checker | See its model card for the terms that apply to the weights and code. | No code, no weights. |
| SubQ savant 1.4 | language model that drafted scene code in v1 | Proprietary service terms | No code, no weights. |
| ffmpeg | cutting, encoding and reading video | LGPL-2.1-or-later; a given build may include GPL parts | No binary. Install your own build. |
| NumPy | numerical work in v2 | BSD-3-Clause | No code. Install from your package index. |
| Google video-editing tool (named as Gemini Omni in the v1 report) | redrew the clay clips as photoreal clips | Proprietary | No model, no output videos. |
| Python standard library | everything else | PSF licence | No code. |

The exact product behind the photoreal redraws is unconfirmed; the v1 report names Gemini Omni.

## Media and model dependencies deliberately excluded

- All raw clay and photoreal study videos, frames and contact sheets (the selected excerpts in the
  edited explainer and thumbnail are the only exception). The photoreal clips are outputs of a
  proprietary video model and the clay clips are renders made with third-party code.
- Model weights (`yolo*.pt`, `sam2.1_*.pt`, Qwen3-VL weights).
- The CodeV renderer and its dependencies (`third_party/`).
- Downloaded tools such as the ffmpeg binary.

The text records that remain (statements, hand marks, saved checker answers, manifests and scores)
are first-party.

## Citation

The study builds on the published work of CodeV, Ultralytics YOLO, Segment Anything 2, Qwen3-VL and
ffmpeg. If you reuse this material, cite those projects as their authors ask, alongside this release.
