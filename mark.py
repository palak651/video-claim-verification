"""Serve the page where the photoreal clips are marked by hand.

The page shows only the photoreal video: no clay video, true boxes or statements, so they cannot sway the marks.
Every change is saved at once to photoreal/marks/<scene>.json (second pass: photoreal/marks2/<scene>.json).

Usage (from video-claim-verification/):
    python mark.py
Stop it with Ctrl+C. Only the standard library is needed.
"""
import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import webbrowser

ROOT = Path(__file__).resolve().parent
# Clips offered for a second pass (the page still has the option; no second person marked any clip in the study).
TWICE = ["count_3", "count_4", "timing_3", "timing_4", "place_3", "place_4", "roles_3", "roles_4",
         "cross_3", "cross_4"]
FOLDERS = {"1": "marks", "2": "marks2"}
SAVING = threading.Lock()  # one save at a time


def clips():
    """Clips in upload order, with what the page needs to know about each."""
    found = []
    for upload in sorted((ROOT / "photoreal/upload").glob("*.mp4")):
        number, scene = upload.stem.split("_", 1)
        names = json.loads((ROOT / "scenes" / scene / "names.json").read_text(encoding="utf-8"))
        found.append({"number": number, "scene": scene, "objects": {key: value[0] for key, value in names.items()},
                      "video": (ROOT / "photoreal/done" / f"{scene}.mp4").exists(), "twice": scene in TWICE})
    return found


def read_complete(file):
    """True if the marks file holds a finished clip; a damaged file counts as not finished."""
    try:
        return bool(json.loads(file.read_text(encoding="utf-8"))["complete"])
    except (ValueError, KeyError, TypeError):
        return False


def save_file(file, value):
    """Write the whole file or nothing: a kill in the middle leaves the old file, not half a new one."""
    with SAVING:
        file.parent.mkdir(parents=True, exist_ok=True)
        temporary = file.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=1), encoding="utf-8")
        os.replace(temporary, file)


def handler(marks_root):
    class Handler(BaseHTTPRequestHandler):
        def send(self, body, kind, status=200):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value, status=200):
            self.send(json.dumps(value).encode(), "application/json", status)

        def marks_file(self, parts):
            """The file behind /marks/<pass>/<scene>, or None if either part is unknown."""
            if len(parts) == 3 and parts[1] in FOLDERS and parts[2] in {c["scene"] for c in clips()}:
                return marks_root / FOLDERS[parts[1]] / f"{parts[2]}.json"
            return None

        def do_GET(self):
            parts = self.path.strip("/").split("/")
            if self.path == "/":
                return self.send((ROOT / "mark.html").read_bytes(), "text/html; charset=utf-8")
            if self.path == "/clips":
                listed = clips()
                for clip in listed:
                    for number, folder in FOLDERS.items():
                        file = marks_root / folder / f"{clip['scene']}.json"
                        clip[f"done{number}"] = file.exists() and read_complete(file)
                return self.send_json(listed)
            if parts[0] == "video" and len(parts) == 2 and parts[1] in {c["scene"] for c in clips() if c["video"]}:
                return self.send((ROOT / "photoreal/done" / f"{parts[1]}.mp4").read_bytes(), "video/mp4")
            if parts[0] == "marks" and (file := self.marks_file(parts)):
                return self.send_json(json.loads(file.read_text(encoding="utf-8")) if file.exists() else None)
            self.send_json({"error": "not found"}, 404)

        def do_POST(self):
            parts = self.path.strip("/").split("/")
            file = self.marks_file(parts) if parts[0] == "marks" else None
            length = int(self.headers.get("Content-Length") or 0)
            # the JSON type stops other web pages from writing here
            if not file or self.headers.get("Content-Type") != "application/json" or not 0 < length < 1_000_000:
                return self.send_json({"error": "refused"}, 400)
            try:
                value = json.loads(self.rfile.read(length))
            except ValueError:
                return self.send_json({"error": "refused"}, 400)
            if not isinstance(value, dict) or value.get("scene") != parts[2]:
                return self.send_json({"error": "refused"}, 400)  # marks of one clip never go into another clip's file
            save_file(file, value)
            self.send_json({"saved": True})

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--marks", type=Path, default=ROOT / "photoreal", help="folder that holds marks/ and marks2/")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(args.marks))
    address = f"http://127.0.0.1:{args.port}/"
    print(f"Marking page: {address}   (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
