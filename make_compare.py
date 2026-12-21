"""Slider comparison video: clay on the left of a moving line, real on the right."""
import subprocess, sys
from pathlib import Path

clay, real, out = map(Path, sys.argv[1:4])
W, H, D = 1280, 720, 6.0
X = f"({W}*(0.5-0.5*cos(2*PI*T/{D})))"
Xd = f"({W}*(0.5-0.5*cos(2*PI*t/{D})))"
font = "C\\:/Windows/Fonts/arialbd.ttf"
fc = (
    f"[1:v]scale={W}:{H}:flags=lanczos,format=rgba[c];"
    f"color=c=black:s={W}x{H}:r=24,format=gray,geq=lum='if(lt(X,{X}),255,0)'[m];"
    f"[c][m]alphamerge[cm];"
    f"[0:v]scale={W}:{H},format=rgba[r];"
    f"[r][cm]overlay=0:0:format=auto,"
    f"drawbox=x='{Xd}-2':y=0:w=4:h={H}:color=white:t=fill,"
    f"drawbox=x='{Xd}-16':y={H//2-30}:w=32:h=60:color=white:t=fill,"
    f"drawbox=x='{Xd}-4':y={H//2-12}:w=8:h=24:color=0x444444:t=fill,"
    f"drawtext=fontfile='{font}':text='CLAY (CodeV scene)':fontsize=30:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8:x=24:y=24,"
    f"drawtext=fontfile='{font}':text='REAL (video model)':fontsize=30:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8:x=w-tw-24:y=24,"
    f"format=yuv420p[v]"
)
subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(real), "-i", str(clay),
                "-filter_complex", fc, "-map", "[v]", "-t", str(D), "-r", "24", "-c:v", "libx264",
                "-crf", "18", "-movflags", "+faststart", str(out)], check=True)
print(out)
