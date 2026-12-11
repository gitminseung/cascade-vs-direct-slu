"""Proposed method: Direct + data augmentation + text-to-audio knowledge distillation.

Variants (same head, same frozen Whisper-small encoder, same hyper-parameters):
  base    : 1,338 training utterances, cross-entropy                      (re-run of the baseline)
  aug     : + N_AUG augmented copies of every training utterance          (prof. feedback)
  kd      : + teacher = KLUE-RoBERTa text classifier, soft targets on the transcript
  aug_kd  : both

Every variant is trained with several seeds; the encoder states are computed once and cached.
Outputs
  checkpoints/direct_<variant>_s<seed>/{head.pt,config.json}
  results/ablation/preds_<variant>_s<seed>.jsonl     (all seeds)
  results/preds_direct_<variant>.jsonl               (first seed, used by the leaderboard)
  results/ablation.json                              (mean / std over seeds)

Latency: every variant has exactly the baseline's compute (same encoder + same head size), so the
per-utterance latency measured for the baseline Direct model (results/preds_direct_whisper-small.jsonl)
is attached to every variant. Run baseline/direct_infer.py first.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baseline"))
sys.path.insert(0, str(ROOT / "method"))
from common import (CKPT, EVAL_MANIFEST, RESULTS, TRAIN_AUDIO_MANIFEST, load_audio, load_labels,  # noqa
                    normalize_text, read_jsonl, write_jsonl)
from direct_model import AttentivePoolingHead, encode  # noqa
from augment import augment  # noqa

VARIANTS = ("base", "aug", "kd", "aug_kd")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def batches(n, bs, shuffle, rng=None):
    idx = np.arange(n)
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def collate(states, ids, device):
    hs = [states[i].float() for i in ids]
    h = pad_sequence(hs, batch_first=True).to(device)
    lens = torch.tensor([x.shape[0] for x in hs], device=device)
    mask = torch.arange(h.shape[1], device=device)[None, :] < lens[:, None]
    return h, mask


def build_cache(args, rows, eval_rows, train_idx, device):
    """Encoder states (fp16, CPU) for originals, augmented copies of train_idx, and the eval set."""
    path = Path(args.cache_dir) / f"cache_{args.encoder.split('/')[-1]}_aug{args.n_aug}.pt"
    if path.exists():
        print(f"[cache] loading {path}")
        return torch.load(path)
    from transformers import WhisperModel, WhisperProcessor
    dtype = torch.float16 if device == "cuda" else torch.float32
    proc = WhisperProcessor.from_pretrained(args.encoder)
    encoder = WhisperModel.from_pretrained(args.encoder, torch_dtype=dtype).encoder.to(device).eval()
    enc = lambda w: encode(encoder, proc, w, device, dtype).to(torch.float16).cpu()  # noqa: E731

    orig = [enc(load_audio(r["audio"])) for r in tqdm(rows, desc="encode train (orig)")]
    rng = np.random.default_rng(1234)
    aug_states, aug_src, aug_meta = [], [], []
    for i in tqdm(train_idx, desc=f"encode train (x{args.n_aug} aug)"):
        wav = load_audio(rows[i]["audio"])
        for _ in range(args.n_aug):
            w, meta = augment(wav, rng)
            aug_states.append(enc(w)); aug_src.append(int(i)); aug_meta.append(meta)
    ev = [enc(load_audio(r["audio"])) for r in tqdm(eval_rows, desc="encode eval")]
    cache = {"orig": orig, "aug": aug_states, "aug_src": aug_src, "aug_meta": aug_meta, "eval": ev}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)
    del encoder; torch.cuda.empty_cache()
    return cache


@torch.no_grad()
def teacher_logits(args, rows, device):
    """KLUE-RoBERTa (trained on MASSIVE ko-KR text) applied to each training transcript."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.teacher)
    model = AutoModelForSequenceClassification.from_pretrained(args.teacher).to(device).eval()
    out = []
    for i in range(0, len(rows), 128):
        batch = rows[i:i + 128]
        enc = tok([normalize_text(r["utt"]) for r in batch], padding=True, truncation=True,
                  max_length=64, return_tensors="pt").to(device)
        out.append(model(**enc).logits.float().cpu())
    return torch.cat(out)


def train_head(args, variant, seed, cache, labels_all, t_logits, train_idx, val_idx, d_model, n_cls, device):
    set_seed(seed)
    use_aug, use_kd = "aug" in variant, "kd" in variant
    states = [cache["orig"][i] for i in train_idx]
    y = [labels_all[i] for i in train_idx]
    src = list(train_idx)
    if use_aug:
        states += cache["aug"]; y += [labels_all[i] for i in cache["aug_src"]]; src += cache["aug_src"]
    y = torch.tensor(y); src = torch.tensor(src)
    val_states = [cache["orig"][i] for i in val_idx]
    val_y = torch.tensor([labels_all[i] for i in val_idx])

    head = AttentivePoolingHead(d_model, n_cls).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    rng = np.random.default_rng(seed)
    best, best_state, T = -1.0, None, args.T
    for ep in range(args.epochs):
        head.train()
        for b in batches(len(states), args.bs, True, rng):
            h, m = collate(states, b, device)
            logits = head(h, m)
            loss = F.cross_entropy(logits, y[b].to(device), label_smoothing=0.1)
            if use_kd:
                t = t_logits[src[b]].to(device)
                kd = F.kl_div(F.log_softmax(logits / T, -1), F.softmax(t / T, -1),
                              reduction="batchmean") * T * T
                loss = (1 - args.alpha) * loss + args.alpha * kd
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        head.eval(); correct = 0
        with torch.no_grad():
            for b in batches(len(val_states), 128, False):
                h, m = collate(val_states, b, device)
                correct += (head(h, m).argmax(-1).cpu() == val_y[b]).sum().item()
        acc = correct / len(val_states)
        if acc > best:
            best = acc
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, best


@torch.no_grad()
def predict(head, states, device):
    head.eval(); probs = []
    for b in batches(len(states), 128, False):
        h, m = collate(states, b, device)
        probs.append(torch.softmax(head(h, m).float(), -1).cpu())
    return torch.cat(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="openai/whisper-small")
    ap.add_argument("--teacher", default=str(CKPT / "text_clf"))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--n_aug", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--alpha", type=float, default=0.5, help="weight of the distillation loss")
    ap.add_argument("--T", type=float, default=2.0, help="distillation temperature")
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--cache_dir", default=str(ROOT / "cache"))
    ap.add_argument("--latency_from", default=str(RESULTS / "preds_direct_whisper-small.jsonl"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    lat_path = Path(args.latency_from)
    if not lat_path.exists():
        sys.exit(f"{lat_path} not found: run baseline/direct_infer.py first (latency is reused)")
    latency = {r["id"]: r["latency_ms"] for r in read_jsonl(lat_path)}

    labels, l2i = load_labels()
    rows = read_jsonl(TRAIN_AUDIO_MANIFEST)
    eval_rows = read_jsonl(EVAL_MANIFEST)
    labels_all = [l2i[r["intent"]] for r in rows]

    perm = np.random.default_rng(42).permutation(len(rows))      # fixed train/val split for all runs
    n_val = max(1, int(len(rows) * args.val_ratio))
    val_idx, train_idx = sorted(perm[:n_val].tolist()), sorted(perm[n_val:].tolist())
    print(f"train {len(train_idx)} | val {len(val_idx)} | eval {len(eval_rows)} | aug x{args.n_aug}")

    cache = build_cache(args, rows, eval_rows, train_idx, device)
    d_model = cache["orig"][0].shape[-1]

    t_logits = None
    if any("kd" in v for v in args.variants):
        t_logits = teacher_logits(args, rows, device)
        t_acc = (t_logits.argmax(-1) == torch.tensor(labels_all)).float().mean().item()
        print(f"[teacher] accuracy on training transcripts = {t_acc:.4f}")

    from sklearn.metrics import f1_score
    from common import expected_calibration_error
    gold = [r["intent"] for r in eval_rows]
    summary = {"config": {k: v for k, v in vars(args).items()}, "n_train": len(train_idx),
               "n_aug_utts": len(cache["aug"]), "variants": {}}
    for variant in args.variants:
        runs = []
        for seed in args.seeds:
            head, val_acc = train_head(args, variant, seed, cache, labels_all, t_logits,
                                       train_idx, val_idx, d_model, len(labels), device)
            ck = CKPT / f"direct_{variant}_s{seed}"
            ck.mkdir(parents=True, exist_ok=True)
            torch.save(head.state_dict(), ck / "head.pt")
            json.dump({"encoder": args.encoder, "d_model": d_model, "n_classes": len(labels),
                       "variant": variant, "seed": seed, "best_val_acc": val_acc},
                      open(ck / "config.json", "w"), indent=1)

            probs = predict(head, cache["eval"], device)
            preds = []
            for r, p in zip(eval_rows, probs):
                preds.append({"id": r["id"], "gold": r["intent"], "pred": labels[int(p.argmax())],
                              "conf": float(p.max()), "probs": [round(float(x), 5) for x in p],
                              "latency_ms": latency[r["id"]]})
            write_jsonl(RESULTS / "ablation" / f"preds_{variant}_s{seed}.jsonl", preds)
            if seed == args.seeds[0]:
                write_jsonl(RESULTS / f"preds_direct_{variant}.jsonl", preds)
            pred = [x["pred"] for x in preds]
            correct = np.array([g == q for g, q in zip(gold, pred)])
            run = {"seed": seed, "val_acc": round(val_acc, 4),
                   "accuracy": round(float(correct.mean()), 4),
                   "macro_f1": round(float(f1_score(gold, pred, labels=sorted(set(gold)),
                                                    average="macro", zero_division=0)), 4),
                   "ece": round(expected_calibration_error([x["conf"] for x in preds], correct), 4)}
            runs.append(run)
            print(f"[{variant} s{seed}] val {val_acc:.4f} | eval acc {run['accuracy']:.4f} "
                  f"f1 {run['macro_f1']:.4f} ece {run['ece']:.4f}")
        agg = {}
        for k in ("accuracy", "macro_f1", "ece"):
            v = np.array([r[k] for r in runs])
            agg[k] = {"mean": round(float(v.mean()), 4), "std": round(float(v.std(ddof=0)), 4)}
        summary["variants"][variant] = {"runs": runs, **agg}
        print(f"==> {variant}: acc {agg['accuracy']['mean']:.4f} ± {agg['accuracy']['std']:.4f}")

    (RESULTS / "ablation.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print("saved results/ablation.json")


if __name__ == "__main__":
    main()
