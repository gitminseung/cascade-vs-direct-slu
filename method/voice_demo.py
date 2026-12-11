"""Demo on the author's own voice (not part of the benchmark: a qualitative check).

  python method/voice_demo.py --voice_dir voice

voice/01.* ... voice/06.* = recordings of the sentences in SENTENCES (any format ffmpeg reads,
e.g. iPhone .m4a). Each file is converted to 16 kHz mono and run through
  * Cascade  : Whisper-large-v3-turbo -> KLUE-RoBERTa  (shows what was transcribed)
  * Direct   : baseline head and the proposed (aug + KD) head, with their attention weights
Outputs results/voice_demo/{voice_demo.json, attn_<id>.png, attention_all.png, wav/<id>.wav}
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baseline"))
from common import CKPT, RESULTS, SR, load_audio, load_labels, normalize_text  # noqa
from direct_model import AttentivePoolingHead, encode  # noqa

SENTENCES = {
    "01": ("내일 아침 일곱 시에 알람 맞춰줘", "alarm_set"),
    "02": ("오늘 서울 날씨 어때", "weather_query"),
    "03": ("신나는 노래 틀어줘", "play_music"),
    "04": ("거실 불 꺼줘", "iot_hue_lightoff"),
    "05": ("이번 주 금요일 일정 알려줘", "calendar_query"),
    "06": ("지금 몇 시야", "datetime_query"),
}


def to_wav(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", str(SR),
                    # trim leading and trailing silence only (never pauses inside the sentence)
                    "-af", "silenceremove=start_periods=1:start_threshold=-40dB,areverse,"
                           "silenceremove=start_periods=1:start_threshold=-40dB,areverse",
                    str(dst)], check=True)


def timed(fn, device):
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter(); out = fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return out, (time.perf_counter() - t0) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice_dir", default=str(ROOT / "voice"))
    ap.add_argument("--asr", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--clf", default=str(CKPT / "text_clf"))
    ap.add_argument("--direct", nargs="+", default=[f"baseline={CKPT / 'direct_whisper-small'}",
                                                    f"proposed={CKPT / 'direct_aug_kd_s42'}"])
    ap.add_argument("--out", default=str(RESULTS / "voice_demo"))
    args = ap.parse_args()
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, WhisperModel,
                              WhisperForConditionalGeneration, WhisperProcessor)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    labels, l2i = load_labels()
    out_dir = Path(args.out)

    files = sorted(p for p in Path(args.voice_dir).iterdir() if p.stem[:2] in SENTENCES)
    if not files:
        sys.exit(f"no recordings named 01..06 found in {args.voice_dir}")
    for k, (_, intent) in SENTENCES.items():
        assert intent in l2i, f"{intent} is not one of the 60 intents"
    wavs = {}
    for p in files:
        dst = out_dir / "wav" / f"{p.stem[:2]}.wav"
        to_wav(p, dst)
        wavs[p.stem[:2]] = load_audio(str(dst))

    # ---- Cascade ----
    tok = AutoTokenizer.from_pretrained(args.clf)
    clf = AutoModelForSequenceClassification.from_pretrained(args.clf, torch_dtype=dtype).to(device).eval()
    proc_l = WhisperProcessor.from_pretrained(args.asr)
    asr = WhisperForConditionalGeneration.from_pretrained(args.asr, torch_dtype=dtype).to(device).eval()

    @torch.no_grad()
    def cascade(w):
        feats = proc_l(w, sampling_rate=SR, return_tensors="pt").input_features.to(device, dtype)
        ids = asr.generate(feats, language="ko", task="transcribe", max_new_tokens=128)
        hyp = proc_l.batch_decode(ids, skip_special_tokens=True)[0].strip()
        enc = tok(normalize_text(hyp), truncation=True, max_length=64, return_tensors="pt").to(device)
        return hyp, torch.softmax(clf(**enc).logits.float(), -1)[0].cpu()

    results = {k: {"sentence": SENTENCES[k][0], "gold": SENTENCES[k][1],
                   "duration_s": round(len(w) / SR, 2)} for k, w in wavs.items()}
    cascade(next(iter(wavs.values())))                     # warm-up
    for k, w in wavs.items():
        (hyp, p), ms = timed(lambda: cascade(w), device)
        results[k]["cascade"] = {"hyp": hyp, "pred": labels[int(p.argmax())],
                                 "conf": round(float(p.max()), 4), "latency_ms": round(ms, 1)}
    del asr; torch.cuda.empty_cache()

    # ---- Direct heads ----
    weights = {}
    for spec in args.direct:
        tag, ck = spec.split("=", 1)
        cfg = json.load(open(Path(ck) / "config.json"))
        proc = WhisperProcessor.from_pretrained(cfg["encoder"])
        encoder = WhisperModel.from_pretrained(cfg["encoder"], torch_dtype=dtype).encoder.to(device).eval()
        head = AttentivePoolingHead(cfg["d_model"], cfg["n_classes"]).to(device).eval()
        head.load_state_dict(torch.load(Path(ck) / "head.pt", map_location=device))

        @torch.no_grad()
        def direct(w):
            h = encode(encoder, proc, w, device, dtype).float()
            logits, a = head(h[None], torch.ones(1, h.shape[0], dtype=torch.bool, device=device),
                             return_weights=True)
            return torch.softmax(logits, -1)[0].cpu(), a[0].cpu().numpy()

        direct(next(iter(wavs.values())))                  # warm-up
        for k, w in wavs.items():
            (p, a), ms = timed(lambda: direct(w), device)
            results[k][tag] = {"pred": labels[int(p.argmax())], "conf": round(float(p.max()), 4),
                               "latency_ms": round(ms, 1)}
            weights[(tag, k)] = a
        del encoder; torch.cuda.empty_cache()

    for k in results:
        for tag in ["cascade"] + [s.split("=")[0] for s in args.direct]:
            results[k][tag]["correct"] = results[k][tag]["pred"] == results[k]["gold"]
        results[k]["attention"] = {tag: [round(float(x), 5) for x in weights[(tag, k)]]
                                   for tag in [s.split("=")[0] for s in args.direct]}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "voice_demo.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))

    # ---- attention plots (English labels: Colab has no Korean font) ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tags = [s.split("=")[0] for s in args.direct]
    fig_all, axes = plt.subplots(len(results), 1, figsize=(10, 2.2 * len(results)))
    axes = np.atleast_1d(axes)
    for ax_all, (k, r) in zip(axes, sorted(results.items())):
        for target in (None, ax_all):
            if target is None:
                fig, ax = plt.subplots(figsize=(10, 2.6))
            else:
                ax = target
            w = wavs[k]; t = np.arange(len(w)) / SR
            ax.plot(t, w, color="0.75", lw=0.6)
            ax.set_ylim(-1, 1); ax.set_yticks([]); ax.set_xlim(0, t[-1])
            ax2 = ax.twinx()
            for tag, style in zip(tags, ["--", "-"]):
                a = weights[(tag, k)]
                ax2.step(np.arange(len(a)) / 50 + 0.01, a, where="post", ls=style, lw=1.4,
                         label=f"{tag}: {r[tag]['pred']} ({r[tag]['conf']:.2f})")
            ax2.set_ylim(bottom=0); ax2.set_ylabel("attention")
            ax2.legend(loc="upper right", fontsize=8, frameon=False)
            ax.set_title(f"#{k}  gold = {r['gold']}  |  cascade: {r['cascade']['pred']}", fontsize=10, loc="left")
            ax.set_xlabel("time (s)")
            if target is None:
                fig.tight_layout(); fig.savefig(out_dir / f"attn_{k}.png", dpi=150); plt.close(fig)
    fig_all.tight_layout(); fig_all.savefig(out_dir / "attention_all.png", dpi=130); plt.close(fig_all)

    for k, r in sorted(results.items()):
        line = " | ".join(f"{tag}: {r[tag]['pred']} {'O' if r[tag]['correct'] else 'X'} {r[tag]['latency_ms']}ms"
                          for tag in ["cascade"] + tags)
        print(f"#{k} [{r['gold']}] hyp='{r['cascade']['hyp']}' || {line}")


if __name__ == "__main__":
    main()
