"""Run a Direct model on the evaluation set.

  python baseline/direct_infer.py --ckpt checkpoints/direct_whisper-small
  python baseline/direct_infer.py --ckpt checkpoints/direct_aug_kd_s42 --name direct_aug_kd --noise_snr 10 --out_dir results/noise

Latency = end-to-end wall-clock per utterance (batch 1, fp16): feature extraction
+ Whisper encoder forward + head. No autoregressive decoding.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import WhisperModel, WhisperProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CKPT, EVAL_MANIFEST, RESULTS, add_white_noise, load_audio, load_labels,  # noqa
                    read_jsonl, stable_seed, write_jsonl)
from direct_model import AttentivePoolingHead, encode  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(CKPT / "direct_whisper-small"))
    ap.add_argument("--manifest", default=str(EVAL_MANIFEST))
    ap.add_argument("--noise_snr", type=float, default=None)
    ap.add_argument("--out_dir", default=str(RESULTS))
    ap.add_argument("--name", default=None)
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    labels, _ = load_labels()
    cfg = json.load(open(Path(args.ckpt) / "config.json"))
    proc = WhisperProcessor.from_pretrained(cfg["encoder"])
    encoder = WhisperModel.from_pretrained(cfg["encoder"], torch_dtype=dtype).encoder.to(device).eval()
    head = AttentivePoolingHead(cfg["d_model"], cfg["n_classes"]).to(device).eval()
    head.load_state_dict(torch.load(Path(args.ckpt) / "head.pt", map_location=device))
    name = args.name or "direct_" + cfg["encoder"].split("/")[-1]
    if args.noise_snr is not None:
        name += f"_snr{args.noise_snr:g}"
    rows = read_jsonl(args.manifest)

    @torch.no_grad()
    def run(r):
        wav = load_audio(r["audio"])
        if args.noise_snr is not None:
            wav = add_white_noise(wav, args.noise_snr, stable_seed(r["id"]))
        h = encode(encoder, proc, wav, device, dtype).float()
        mask = torch.ones(1, h.shape[0], dtype=torch.bool, device=device)
        return torch.softmax(head(h[None], mask), -1)[0].cpu()

    for r in rows[: args.warmup]:
        run(r)

    out = []
    for r in tqdm(rows, desc=name):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        probs = run(r)
        if device == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        out.append({
            "id": r["id"], "gold": r["intent"], "pred": labels[int(probs.argmax())],
            "conf": float(probs.max()), "probs": [round(float(p), 5) for p in probs],
            "latency_ms": round(ms, 2),
        })
    path = Path(args.out_dir) / f"preds_{name}.jsonl"
    write_jsonl(path, out)
    acc = sum(o["gold"] == o["pred"] for o in out) / len(out)
    print(f"[{name}] acc={acc:.4f} -> {path}")


if __name__ == "__main__":
    main()
