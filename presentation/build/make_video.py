"""Build the narrated progress video: slides -> PNG (headless Chrome), narration -> audio (macOS say),
replay -> MP4 (matplotlib), then ffmpeg joins everything."""
import os
import subprocess
import sys

from slides import CSS, FOOT, SLIDES

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
VOICE, RATE = "Samantha", "172"
PAD = 0.9   # seconds of silence after each narration


def run(*cmd, timeout=None):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout)


def screenshot(html, png):
    """Headless Chrome can hang; give each try its own profile and a time limit."""
    for attempt in range(3):
        try:
            run(CHROME, "--headless=new", "--hide-scrollbars", "--window-size=1920,1080", "--force-device-scale-factor=1",
                f"--user-data-dir={OUT}/chrome-{attempt}", "--virtual-time-budget=4000", f"--screenshot={png}",
                "file://" + html, timeout=60)
            if os.path.exists(png):
                return
        except subprocess.TimeoutExpired:
            subprocess.run(["pkill", "-f", f"user-data-dir={OUT}/chrome-{attempt}"])
    raise RuntimeError(f"screenshot failed: {html}")


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True, check=True)
    return float(r.stdout)


def main(only=None):
    os.makedirs(OUT, exist_ok=True)
    segs = []
    n = len(SLIDES)
    for k, (body, text) in enumerate(SLIDES, 1):
        stem = os.path.join(OUT, f"s{k:02d}")
        segs.append(stem + ".mp4")
        if only and k not in only:
            continue
        run("say", "-v", VOICE, "-r", RATE, "-o", stem + ".aiff", text)
        dur = duration(stem + ".aiff") + PAD
        if body is None:   # the replay animation
            run(sys.executable, os.path.join(HERE, "replay.py"), os.path.join(HERE, "trace_chaos7.json"),
                stem + "_v.mp4", f"{dur + 0.6:.2f}")
            video = ["-i", stem + "_v.mp4"]
        else:
            with open(stem + ".html", "w") as f:
                f.write(f"<!doctype html><meta charset='utf-8'>{CSS}<body>{body}{FOOT.format(n=k, total=n)}</body>")
            screenshot(stem + ".html", stem + ".png")
            video = ["-loop", "1", "-framerate", "30", "-i", stem + ".png"]
        total = dur + 0.6
        run("ffmpeg", "-y", *video, "-i", stem + ".aiff",
            "-filter_complex", f"[0:v]scale=1920:1080,fps=30,format=yuv420p,fade=in:st=0:d=0.35,fade=out:st={total - 0.35:.2f}:d=0.35[v];"
                               f"[1:a]adelay=300|300,apad,aresample=48000[a]",
            "-map", "[v]", "-map", "[a]", "-t", f"{total:.2f}",
            "-c:v", "libx264", "-crf", "20", "-preset", "medium", "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
            stem + ".mp4")
        print(f"slide {k}: {total:.1f} s", flush=True)
    with open(os.path.join(OUT, "list.txt"), "w") as f:
        f.writelines(f"file '{s}'\n" for s in segs)
    final = os.path.join(HERE, "..", "self_healing_training_progress.mp4")
    run("ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", os.path.join(OUT, "list.txt"), "-c", "copy",
        "-movflags", "+faststart", final)
    print("video:", os.path.abspath(final), f"{duration(final):.1f} s")


if __name__ == "__main__":
    main({int(a) for a in sys.argv[1:]} or None)
