"""Figures for the final report -> results/figures/*.png
  1. accuracy_vs_latency.png   every system on one accuracy-latency plane (+ hybrid curve)
  2. ablation.png              Direct variants, mean ± std over seeds
  3. noise_robustness.png      accuracy under additive white noise
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS  # noqa: E402

FIG = RESULTS / "figures"
GREY, BLUE, ORANGE = "#8a8a92", "#3b4cca", "#e0562f"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def accuracy_vs_latency():
    ms = {json.loads(p.read_text())["system"]: json.loads(p.read_text()) for p in RESULTS.glob("metrics_*.json")}
    fig, ax = plt.subplots(figsize=(8, 5))
    hc = RESULTS / "hybrid_curve.json"
    if hc.exists():
        h = json.loads(hc.read_text())
        ax.plot([p["latency_ms_mean"] for p in h["curve"]], [p["accuracy"] * 100 for p in h["curve"]],
                color=BLUE, alpha=0.35, lw=1.5, label="hybrid (sweep of threshold)")
    style = {"Cascade": (GREY, "s"), "Direct": (ORANGE, "o"), "Proposed": (ORANGE, "D"),
             "Hybrid": (BLUE, "*"), "Oracle": ("0.6", "x")}
    for s, m in ms.items():
        if s in ("direct_base",):
            continue
        c, mk = style.get(m["track"], (GREY, "o"))
        x, y = m.get("latency_ms_mean", m["latency_ms_median"]), m["accuracy"] * 100
        ax.scatter(x, y, color=c, marker=mk, s=110 if mk == "*" else 55, zorder=3)
        if s not in ("direct_aug", "direct_kd"):      # clustered at the same latency: legend instead
            ax.annotate(m["description"], (x, y), textcoords="offset points",
                        xytext=(6, -12 if y > 80 else 6), fontsize=8.5, color="0.25")
    ax.set_xscale("log")
    ax.set_xlabel("mean latency per utterance (ms, log scale, T4 GPU)")
    ax.set_ylabel("intent accuracy (%)")
    ax.set_title("Accuracy vs latency (upper-left is better)", loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "accuracy_vs_latency.png", dpi=160); plt.close(fig)


def ablation():
    p = RESULTS / "ablation.json"
    if not p.exists():
        return
    a = json.loads(p.read_text())["variants"]
    names = {"base": "Direct", "aug": "+ augmentation", "kd": "+ distillation", "aug_kd": "+ both"}
    keys = [k for k in names if k in a]
    mean = [a[k]["accuracy"]["mean"] * 100 for k in keys]
    std = [a[k]["accuracy"]["std"] * 100 for k in keys]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar([names[k] for k in keys], mean, yerr=std, capsize=4,
                  color=[GREY] + [ORANGE] * (len(keys) - 1))
    for b, m in zip(bars, mean):
        ax.text(b.get_x() + b.get_width() / 2, m + 1.2, f"{m:.1f}", ha="center", fontsize=10)
    ax.set_ylim(0, 100); ax.set_ylabel("eval accuracy (%), mean ± std over seeds")
    ax.set_title("Direct model: effect of each component", loc="left")
    fig.tight_layout(); fig.savefig(FIG / "ablation.png", dpi=160); plt.close(fig)


def noise():
    p = RESULTS / "noise_robustness.json"
    if not p.exists():
        return
    n = json.loads(p.read_text())
    order = ["clean", "snr20", "snr10", "snr0"]
    label = {"cascade_whisper-large-v3-turbo": ("Cascade (turbo)", GREY, "-"),
             "cascade_whisper-small": ("Cascade (small)", GREY, "--"),
             "direct_whisper-small": ("Direct (baseline)", ORANGE, "--"),
             "direct_aug_kd": ("Direct + aug + KD", ORANGE, "-")}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for s, (lab, c, ls) in label.items():
        if s in n:
            xs = [o for o in order if o in n[s]]
            ax.plot(xs, [n[s][o] * 100 for o in xs], marker="o", color=c, ls=ls, label=lab)
    ax.set_ylabel("accuracy (%)"); ax.set_xlabel("white-noise level (SNR, dB)")
    ax.set_title("Robustness to additive noise", loc="left")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "noise_robustness.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    accuracy_vs_latency(); ablation(); noise()
    print("figures ->", sorted(x.name for x in FIG.glob("*.png")))
