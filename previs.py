"""Text request -> clay video, locally.

1. A model (SubQ's API if .env holds a key, else a free OpenCode model) writes a CodeV scene script (make_spec.py) from the request.
2. The script is run and checked (CodeV's baker); errors go back to the model, up to --tries times.
3. CodeV's Three.js renderer draws the clay video.

Usage (from video-claim-verification/):
    python previs.py scenes/ball_toss/request.txt --seconds 5
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import json
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
HARNESS = ROOT / "third_party/codev/harness"
ENGINE = HARNESS / "pvgharness/render/threejs"
SCENE_DSL = HARNESS / "pvgharness/render/scene_dsl"


def settings():
    """KEY=value lines of .env (git ignores it)."""
    path = ROOT / ".env"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return dict(line.strip().split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


DEFAULT_MODEL = "subq-savant-1.4" if settings().get("SUBQ_API_KEY") else "opencode/subq-savant-1.4-free"


def ask_api(prompt, model):
    """One chat request over HTTP. Waits and retries when the server says it is busy."""
    env = settings()
    body = json.dumps({"model": model, "max_tokens": 32000,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    request = urllib.request.Request(env["SUBQ_BASE_URL"] + "/chat/completions", data=body, headers={
        "Authorization": "Bearer " + env["SUBQ_API_KEY"], "Content-Type": "application/json",
        "User-Agent": "previs-client"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=900) as reply:
                return json.load(reply)["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as error:
            problem = f"HTTP {error.code}: {error.read()[:300].decode(errors='replace')}"
            if error.code not in (429, 500, 502, 503, 504):
                break
        except OSError as error:  # dropped connection or timeout
            problem = str(error)
        time.sleep(20 * (attempt + 1))
    raise RuntimeError("model request failed: " + problem.replace(env["SUBQ_API_KEY"], "***"))


def dsl_doc():
    tpl = (ENGINE / "dsl_template/make_spec.py").read_text(encoding="utf-8")
    return (ENGINE / "dsl_api.md").read_text(encoding="utf-8").replace("{TEMPLATE}", tpl.strip())


def build_prompt(request, seconds, width, height, code=None, error=None):
    n = round(seconds * 24)
    head = (
        "You are the scene coder of a previs unit. Write ONE Python file, make_spec.py, that builds a "
        "grey-clay 3D scene for the request below, using the proxy DSL documented under REFERENCE.\n\n"
        "HARD RULES\n"
        f"- fps 24, duration {seconds} s, nframes = {n}, preview_resolution [{width}, {height}].\n"
        "- The file must end with json.dump(spec, open(os.environ['PVG_CWM_SCENE_OUT'], 'w')).\n"
        "- Every moving thing needs one track key per frame, built in a for-loop.\n"
        "- Give each person and key prop its own colour. Keep the camera at least 0.3 m away from every object.\n"
        "- Follow the request's timing, counts and paths exactly. Add nothing the request does not ask for.\n"
        "- Do not use tools, do not read or write files. Reply with exactly one ```python code block "
        "holding the whole make_spec.py, and nothing else.\n\n"
    )
    body = f"REQUEST\n{request.strip()}\n\n"
    if code and error:
        body += ("YOUR PREVIOUS make_spec.py FAILED. Fix it and send the whole corrected file.\n"
                 f"ERROR\n{error.strip()[-3500:]}\n\nPREVIOUS CODE\n```python\n{code}\n```\n\n")
    return head + body + "REFERENCE\n" + dsl_doc()


def ask_model(prompt, model, workdir):
    pfile = workdir / "prompt.md"
    pfile.write_text(prompt, encoding="utf-8")
    if not model.startswith("opencode/"):
        text = ask_api(prompt, model)
        (workdir / "reply.txt").write_text(f"model: {model} (API)\n{text}", encoding="utf-8")
        return longest_block(text)
    cmd = ["opencode", "run", "-m", model, "--archived", "-f", str(pfile),
           "Follow the instructions in the attached prompt.md. Reply with the python code block only."]
    out = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=900, shell=(os.name == "nt"), stdin=subprocess.DEVNULL)
    (workdir / "reply.txt").write_text(out.stdout + "\n--stderr--\n" + out.stderr, encoding="utf-8")
    return longest_block(out.stdout)


def longest_block(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if not blocks:
        raise RuntimeError("model reply held no python code block; see reply.txt")
    return max(blocks, key=len)


def run_script(code, workdir):
    script = workdir / "make_spec.py"
    script.write_text(code, encoding="utf-8")
    scene = workdir / "scene.json"
    scene.unlink(missing_ok=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (HARNESS, SCENE_DSL))),
               PVG_CWM_SCENE_OUT=str(scene), PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "make_spec.py"], cwd=workdir, env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=300)
    if r.returncode != 0 or not scene.is_file():
        return None, (r.stderr or r.stdout or "no scene written")
    return scene, None


def bake_check(scene, workdir):
    env = dict(os.environ, PYTHONPATH=str(HARNESS), PYTHONIOENCODING="utf-8")
    tmp = workdir / "check"
    tmp.mkdir(exist_ok=True)
    r = subprocess.run([sys.executable, str(ENGINE / "dsl_bake.py"), "--scene", str(scene),
                        "--out", str(tmp), "--no-render-data"], env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=600)
    return None if r.returncode == 0 else (r.stderr or r.stdout)[-3500:]


def bake(scene, workdir):
    """Work out every 3D position: writes <workdir>/render/trace.json and the data the renderer draws."""
    env = dict(os.environ, PYTHONPATH=str(HARNESS), PYTHONIOENCODING="utf-8")
    out = workdir / "render"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    subprocess.run([sys.executable, str(ENGINE / "dsl_bake.py"), "--scene", str(scene), "--out", str(out)],
                   env=env, check=True)


def render(scene, workdir, target):
    bake(scene, workdir)
    env = dict(os.environ, PYTHONPATH=str(HARNESS))
    out = workdir / "render"
    gl = os.environ.get("PVG_THREEJS_GL", "auto").strip() or "auto"
    workers = os.environ.get("PVG_THREEJS_WORKERS", "1").strip() or "1"
    subprocess.run(["node", str(ENGINE / "runner.mjs"), "--code", str(workdir), "--out", str(out),
                    "--dsl", str(out / "dsl"), "--gl", gl, "--workers", workers], check=True)
    meta = json.loads((out / "dsl/meta.json").read_text())
    if len(list((out / "frames").glob("*.png"))) != meta["nframes"]:
        raise RuntimeError("renderer returned an incomplete frame sequence")
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-framerate", str(meta["fps"]),
                    "-i", str(out / "frames/%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(target)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("request", type=Path, help="text file with the request")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--size", default="640x360")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--no-render", action="store_true", help="write and check the scene, skip rendering")
    args = ap.parse_args()
    width, height = map(int, args.size.lower().split("x"))
    request = args.request.read_text(encoding="utf-8")
    workdir = args.request.resolve().parent
    target = workdir / "clay.mp4"
    code = error = None
    scene = None
    for attempt in range(1, args.tries + 1):
        print(f"[try {attempt}] asking {args.model}", flush=True)
        code = ask_model(build_prompt(request, args.seconds, width, height, code, error), args.model, workdir)
        scene, error = run_script(code, workdir)
        if scene:
            error = bake_check(scene, workdir)
            if not error:
                break
        print(f"[try {attempt}] failed: {error.strip().splitlines()[-1] if error else '?'}", flush=True)
        scene = None
    if not scene:
        sys.exit("no working scene after retries; see make_spec.py and reply.txt in " + str(workdir))
    print("scene ok:", scene, flush=True)
    if args.no_render:
        return
    render(scene, workdir, target)
    print("clay video:", target)


if __name__ == "__main__":
    main()
