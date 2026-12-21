"""Position statements in words, to see whether the model cannot see position or cannot judge percentages.

For every object, at the start and at the end of each clip: one true statement ("in the middle third of the
picture") and two false ones (the other thirds). An object close to the line between two thirds is left out,
because neither answer would be clearly right.

Writes kaggle/words.zip (videos and statements, without the answers; upload this) and
results/words/key.json (the answers, stays here).

Usage (from video-claim-verification/):
    python make_word_facts.py scenes/car_stop [more scenes]
"""
import argparse
import json
from pathlib import Path
import zipfile

from make_facts import place

THIRDS = ["left", "middle", "right"]
MARGIN = 4  # % of picture width an object must be away from the line between two thirds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", type=Path, nargs="+")
    questions, key, skipped = [], {}, []
    Path("results/words").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("kaggle/words.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for scene in parser.parse_args().scenes:
            truth = json.loads((scene / "boxes.json").read_text(encoding="utf-8"))
            names = json.loads((scene / "names.json").read_text(encoding="utf-8"))
            archive.write(scene / "clay.mp4", f"{scene.name}.mp4")
            for name, track in truth["objects"].items():
                for moment, last in (("start", False), ("end", True)):
                    if not track[-1 if last else 0]:
                        continue
                    x = place(track, truth["width"], last)
                    if min(abs(x - 100 / 3), abs(x - 200 / 3)) < MARGIN:
                        skipped.append(f"{scene.name} {name} {moment} ({x:.0f} %)")
                        continue
                    real = min(int(x // (100 / 3)), 2)
                    for third, word in enumerate(THIRDS):
                        number = f"{scene.name}-{name}-{moment}-{word}"
                        questions.append({"id": number, "video": f"{scene.name}.mp4",
                                          "text": f"At the {moment} of the video, {names[name][0]} is in the "
                                                  f"{word} third of the picture."})
                        key[number] = {"group": f"{scene.name}-{name}-{moment}", "scene": scene.name,
                                       "holds": third == real, "away": abs(third - real), "position": round(x, 1)}
        archive.writestr("words.json", json.dumps(questions, indent=1))
    Path("results/words/key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"{len(questions)} statements ({sum(k['holds'] for k in key.values())} true)")
    print("left out, too close to a line:", skipped or "none")


if __name__ == "__main__":
    main()
