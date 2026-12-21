"""Get the clay clips and one prompt per clip ready for making the photoreal videos by hand.

Writes photoreal/upload/NN_<scene>.mp4 and photoreal/prompts.md, the ten tuning clips first.
The prompt names what must stay, and says nothing about the action, so the motion can only come from the clay video.

Usage (from video-claim-verification/):
    python photoreal_pack.py results/kaggle_run2/files/scenes
"""
import argparse
import json
import shutil
from pathlib import Path

from score import TUNING

PROMPT = ("Turn this clay animation into a photorealistic video. Keep the same camera, framing and length. "
          "Keep every person and object in the same place, moving at the same moments along the same path. "
          "The video contains only {things}. Keep these colours. Do not add, remove or copy any person, vehicle, "
          "animal or ball. The background stays empty. No cuts, no camera movement, no text.")


def listing(names):
    """'a, b and c' from the display names of one scene."""
    words = [display for display, _ in names.values()]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", type=Path, help="folder with one folder per scene, each with clay.mp4 and names.json")
    args = parser.parse_args()
    scenes = sorted((p for p in args.scenes.iterdir() if (p / "clay.mp4").exists()),
                    key=lambda p: (p.name not in TUNING, p.name))
    upload = Path("photoreal/upload")
    upload.mkdir(parents=True, exist_ok=True)
    lines = ["# Photoreal clips", "",
             "Upload the clay clip as the video to edit (not as a reference), paste its prompt, and save the result "
             "as `photoreal/done/<scene>.mp4`. Do not change the prompt between clips.", ""]
    for number, scene in enumerate(scenes, 1):
        target = upload / f"{number:02d}_{scene.name}.mp4"
        shutil.copyfile(scene / "clay.mp4", target)
        names = json.loads((scene / "names.json").read_text(encoding="utf-8"))
        role = "tuning" if scene.name in TUNING else "test"
        lines += [f"## {number:02d} {scene.name} ({role})", "", f"Upload `{target.name}`", "",
                  "```", PROMPT.format(things=listing(names)), "```", ""]
    Path("photoreal/done").mkdir(exist_ok=True)
    Path("photoreal/prompts.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(scenes)} clips and prompts in photoreal/")


if __name__ == "__main__":
    main()
