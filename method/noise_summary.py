"""Collect accuracy under additive white noise (results/noise/preds_<system>_snr<k>.jsonl)
together with the clean scores into results/noise_robustness.json."""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS, read_jsonl  # noqa

SYSTEMS = ["cascade_whisper-large-v3-turbo", "cascade_whisper-small", "direct_whisper-small", "direct_aug_kd"]


def acc(path):
    rows = read_jsonl(path)
    return round(sum(r["gold"] == r["pred"] for r in rows) / len(rows), 4)


def main():
    out = defaultdict(dict)
    for s in SYSTEMS:
        clean = RESULTS / f"preds_{s}.jsonl"
        if clean.exists():
            out[s]["clean"] = acc(clean)
    for p in sorted((RESULTS / "noise").glob("preds_*_snr*.jsonl")):
        m = re.match(r"preds_(.+)_snr([\d.]+)\.jsonl", p.name)
        out[m.group(1)][f"snr{m.group(2)}"] = acc(p)
    (RESULTS / "noise_robustness.json").write_text(json.dumps(out, indent=1))
    for s, v in out.items():
        print(f"{s:34s} " + "  ".join(f"{k}={x:.4f}" for k, x in v.items()))


if __name__ == "__main__":
    main()
