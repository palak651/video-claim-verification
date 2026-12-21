"""Build the zip to upload to Kaggle: scenes, statements and the checking scripts.

A scene that already has clay.mp4 goes in with its video. A scene without one goes in with its baked 3D data,
and CodeV's renderer is added so that Kaggle can draw it. CodeV has no licence: keep the dataset PRIVATE.

Usage (from video-claim-verification/):
    python kaggle/pack.py scenes/car_stop [more scenes]
"""
import argparse
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent
RENDERER = ROOT / "third_party/codev/harness/pvgharness/render/threejs"
RENDER_FILES = ["runner.mjs", "dsl.html", "dsl.js", "harness.html", "harness.js", "labels.js", "geom.js",
                "prims.json", "worldstate.js", "package.json", "package-lock.json"]
SCRIPTS = ["project_boxes.py", "track_objects.py", "track_clay.py", "make_facts.py", "check_tracks.py", "score.py"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=ROOT / "kaggle/clay_scenes.zip")
    args = parser.parse_args()
    out, scenes = args.out, args.scenes
    unrendered = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for script in SCRIPTS:
            archive.write(ROOT / script, f"code/{script}")
        for scene in scenes:
            for name in ("boxes.json", "facts.json", "names.json"):
                archive.write(scene / name, f"scenes/{scene.name}/{name}")
            if not (scene / "clay.mp4").exists():
                unrendered += 1
                for path in [scene / "render/trace.json", *(scene / "render/dsl").iterdir()]:
                    archive.write(path, f"scenes/{scene.name}/{path.relative_to(scene).as_posix()}")
                continue
            archive.write(scene / "clay.mp4", f"scenes/{scene.name}/clay.mp4")
            # track_objects.py only needs to know what kind of thing each object is
            trace = json.loads((scene / "render/trace.json").read_text(encoding="utf-8"))
            small = {"actors": {name: {} for name in trace["actors"]},
                     "props": {name: {"semantic": prop["semantic"]} for name, prop in trace["props"].items()}}
            archive.writestr(f"scenes/{scene.name}/render/trace.json", json.dumps(small))
        if unrendered:
            files = [RENDERER / name for name in RENDER_FILES] + [p for p in (RENDERER / "kit").rglob("*") if p.is_file()]
            for path in files:
                archive.write(path, f"renderer/{path.relative_to(RENDERER).as_posix()}")
    print(f"{out}: {len(scenes)} scenes ({unrendered} to render), {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
