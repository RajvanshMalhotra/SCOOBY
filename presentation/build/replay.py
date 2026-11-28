"""Animate a recorded chaos episode: progress race on the left, the RL agent's machines on the right."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.animation import FFMpegWriter

import glob, os
for _f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "*.ttf")):
    font_manager.fontManager.addfont(_f)

PAPER, INK, MUTED, RULE, CARD = "#F2F4F6", "#0F1A24", "#556270", "#CFD7DF", "#FFFFFF"
COL = {"Perfect player": INK, "Our agent": "#2a78d6", "Simple fixed rule": "#eb6834", "Do nothing": "#9AA4AE"}
STATUS = {"healthy": "#1baf7a", "slow": "#d99400", "down": "#e34948", "removed": "#9AA4AE"}
LABEL = {"mac-m2": "Apple Mac", "win-gpu-0": "Windows laptop 1", "win-gpu-1": "Windows laptop 2"}
plt.rcParams.update({"font.family": "IBM Plex Sans", "font.size": 15})


def status(m):
    alive, evicted, ratio, _ = m
    if evicted:
        return "removed"
    if not alive:
        return "down"
    return "slow" if ratio < 0.85 else "healthy"


def main(trace_path, out_path, seconds, fps=30):
    d = json.load(open(trace_path))
    names = ["Perfect player", "Our agent", "Simple fixed rule", "Do nothing"]
    d = {**d, "Perfect player": d["Oracle"], "Our agent": d["RL agent"], "Simple fixed rule": d["Best simple rule"]}
    T = {n: np.array([x["t"] for x in d[n]]) for n in names}
    P = {n: np.array([x["p"] for x in d[n]]) for n in names}
    rl = d["Our agent"]
    t_end = max(T["Perfect player"][-1], T["Our agent"][-1]) * 1.01
    final = {n: P[n][-1] / T[n][-1] for n in names}
    pct = {n: final[n] / final["Perfect player"] * 100 for n in names}
    log_events = [(i, x) for i, x in enumerate(rl) if x["a"] in ("EVICT", "READMIT")]

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=PAPER)
    n_frames = int(seconds * fps)
    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    with writer.saving(fig, out_path, dpi=100):
        for f in range(n_frames):
            # Play the episode over the first 85% of the clip, then hold the final frame.
            t = min(1.0, f / (n_frames * 0.85)) * t_end
            fig.clf()
            fig.text(0.0625, 0.91, "REPLAY · HARDEST LEVEL · ONE TEST ROUND · PRACTICE WORLD", color="#2a78d6",
                     fontsize=17, family="IBM Plex Mono")
            fig.text(0.0625, 0.845, "Training progress while faults hit", color=INK, fontsize=38,
                     weight="bold", family="Instrument Sans")
            ax = fig.add_axes([0.0625, 0.12, 0.44, 0.66], facecolor=PAPER)
            for n in names:
                k = np.searchsorted(T[n], t)
                ls = "--" if n == "Perfect player" else "-"
                ax.plot(T[n][:k] / 60, P[n][:k], ls, color=COL[n], lw=3 if n == "Our agent" else 2.2)
                if k:
                    ax.plot(T[n][k - 1] / 60, P[n][k - 1], "o", color=COL[n], ms=9, mec=PAPER, mew=2)
                    done = t >= t_end * 0.999
                    lab = f"{n}" + (f"  {pct[n]:.0f}% of perfect" if done and n != "Perfect player" else "")
                    off, ha = ((-14, 10), "right") if n == "Perfect player" else ((12, -14 if n == "Our agent" else -5), "left")
                    ax.annotate(lab, (T[n][k - 1] / 60, P[n][k - 1]), xytext=off, textcoords="offset points", ha=ha,
                                color=INK, fontsize=15, weight="bold" if n == "Our agent" else "normal")
            for e in d["events"]:
                if e["kind"] == "crash" and e["step"] < len(rl) and rl[e["step"]]["t"] <= t:
                    x = rl[e["step"]]["t"] / 60
                    ax.axvline(x, color=STATUS["down"], lw=1.2, alpha=0.5, zorder=0)
                    ax.text(x, 1010, "crash", color=STATUS["down"], fontsize=12, ha="center", family="IBM Plex Mono")
            ax.set_xlim(0, t_end / 60 * 1.22)
            ax.set_ylim(0, 1040)
            ax.set_xlabel("simulated minutes", color=MUTED)
            ax.set_ylabel("training steps done", color=MUTED)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(RULE)
            ax.tick_params(colors=MUTED)
            ax.grid(axis="y", color=RULE, lw=1)

            # Right: what the RL agent sees and does.
            i = min(len(rl) - 1, int(np.searchsorted(T["Our agent"], t)))
            fig.text(0.64, 0.75, "OUR AGENT'S LAPTOPS", color=MUTED, fontsize=15, family="IBM Plex Mono")
            for j, (mid, m) in enumerate(rl[i]["m"].items()):
                st = status(m)
                y = 0.63 - j * 0.125
                box = fig.add_axes([0.64, y, 0.30, 0.1])
                box.set_xlim(0, 1)
                box.set_ylim(0, 1)
                box.axis("off")
                box.add_patch(plt.Rectangle((0, 0), 1, 1, fc=CARD, ec=RULE, lw=2))
                box.add_patch(plt.Rectangle((0, 0), 0.018, 1, fc=STATUS[st], ec="none"))
                box.text(0.05, 0.62, LABEL[mid], fontsize=19, weight="bold", color=INK, family="Instrument Sans")
                box.text(0.05, 0.22, st.upper(), fontsize=14, color=STATUS[st], family="IBM Plex Mono", weight="bold")
                box.text(0.62, 0.22, f"share {m[3] * 100:3.0f}%", fontsize=14, color=MUTED, family="IBM Plex Mono")
                box.add_patch(plt.Rectangle((0.62, 0.6), 0.33, 0.14, fc=RULE, ec="none"))
                box.add_patch(plt.Rectangle((0.62, 0.6), 0.33 * m[3], 0.14, fc="#2a78d6", ec="none"))
            fig.text(0.64, 0.235, "AGENT'S DECISIONS", color=MUTED, fontsize=15, family="IBM Plex Mono")
            recent = [(k, x) for k, x in log_events if k <= i][-4:]
            for r, (k, x) in enumerate(reversed(recent)):
                verb = "removes" if x["a"] == "EVICT" else "brings back"
                fig.text(0.64, 0.195 - r * 0.033, f"{x['t'] / 60:4.1f} min  {verb} {LABEL[x['tgt']]}",
                         color=INK if r == 0 else MUTED, fontsize=16, family="IBM Plex Mono")
            writer.grab_frame(facecolor=PAPER)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]))
