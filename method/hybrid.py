"""Confidence-gated hybrid: run the (fast) Direct model first; if its top-1 probability is
below a threshold tau, hand the utterance to the (accurate) Cascade.

  python method/hybrid.py --direct results/preds_direct_aug_kd.jsonl \
                          --cascade results/preds_cascade_whisper-large-v3-turbo.jsonl

No new model is trained: it re-uses the per-utterance predictions, confidences and latencies
saved by the two systems. Latency of a routed utterance = Direct latency + Cascade latency
(conservative: the Cascade re-runs from the waveform).

Outputs
  results/hybrid_curve.json     accuracy / mean latency / share answered by Direct, for tau = 0.00..1.00
  results/preds_hybrid.jsonl    predictions at the chosen operating point
Operating point: the lowest mean latency whose accuracy is within --max_drop %p of the Cascade.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS, read_jsonl, write_jsonl  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direct", default=str(RESULTS / "preds_direct_aug_kd.jsonl"))
    ap.add_argument("--cascade", default=str(RESULTS / "preds_cascade_whisper-large-v3-turbo.jsonl"))
    ap.add_argument("--max_drop", type=float, default=1.0, help="allowed accuracy drop vs cascade (%%p)")
    ap.add_argument("--name", default="hybrid")
    args = ap.parse_args()

    d = {r["id"]: r for r in read_jsonl(args.direct)}
    c = {r["id"]: r for r in read_jsonl(args.cascade)}
    ids = [i for i in c if i in d]
    gold = np.array([c[i]["gold"] for i in ids])
    d_pred = np.array([d[i]["pred"] for i in ids]); c_pred = np.array([c[i]["pred"] for i in ids])
    d_conf = np.array([d[i]["conf"] for i in ids])
    d_lat = np.array([d[i]["latency_ms"] for i in ids]); c_lat = np.array([c[i]["latency_ms"] for i in ids])

    c_acc = float((c_pred == gold).mean())
    curve = []
    for tau in np.round(np.arange(0, 1.0001, 0.01), 2):
        use_d = d_conf >= tau
        pred = np.where(use_d, d_pred, c_pred)
        lat = d_lat + np.where(use_d, 0.0, c_lat)
        curve.append({"tau": float(tau), "accuracy": round(float((pred == gold).mean()), 4),
                      "latency_ms_mean": round(float(lat.mean()), 1),
                      "direct_share": round(float(use_d.mean()), 4)})

    ok = [p for p in curve if p["accuracy"] >= c_acc - args.max_drop / 100]
    op = min(ok, key=lambda p: (p["latency_ms_mean"], -p["accuracy"])) if ok else curve[-1]
    tau = op["tau"]

    out = []
    for i in ids:
        src = d[i] if d[i]["conf"] >= tau else c[i]
        out.append({"id": i, "gold": c[i]["gold"], "pred": src["pred"], "conf": src["conf"],
                    "probs": src["probs"], "routed_to": "direct" if src is d[i] else "cascade",
                    "latency_ms": round(d[i]["latency_ms"] + (0 if src is d[i] else c[i]["latency_ms"]), 2)})
    write_jsonl(RESULTS / f"preds_{args.name}.jsonl", out)

    info = {"direct": Path(args.direct).name, "cascade": Path(args.cascade).name,
            "cascade_accuracy": round(c_acc, 4), "max_drop_pp": args.max_drop,
            "operating_point": op, "curve": curve}
    (RESULTS / "hybrid_curve.json").write_text(json.dumps(info, indent=1))
    print(f"cascade acc {c_acc:.4f} | chosen tau={tau:.2f}: acc {op['accuracy']:.4f}, "
          f"mean latency {op['latency_ms_mean']} ms, {op['direct_share']*100:.1f}% answered by Direct")


if __name__ == "__main__":
    main()
