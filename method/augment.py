"""Waveform-level data augmentation for the Direct model (training audio only).

Each augmented copy randomly combines
  * speed perturbation  x0.9 / x1.0 / x1.1   (Kaldi-style resampling: tempo + pitch)
  * additive white noise, SNR ~ U(10, 25) dB  (applied with prob. 0.8)
  * gain                ~ U(-6, +6) dB
"""
import numpy as np
import torch
import torchaudio

SR = 16000
SPEEDS = (0.9, 1.0, 1.1)


def speed_perturb(wav: np.ndarray, factor: float) -> np.ndarray:
    if factor == 1.0:
        return wav
    t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))[None]
    # playing SR/factor samples per second at SR => `factor` times faster
    out = torchaudio.functional.resample(t, orig_freq=int(round(factor * 10)), new_freq=10)
    return out[0].numpy()


def augment(wav: np.ndarray, rng: np.random.Generator):
    factor = float(rng.choice(SPEEDS))
    w = speed_perturb(wav, factor)
    snr = None
    if rng.random() < 0.8:
        snr = float(rng.uniform(10, 25))
        power = float(np.mean(w ** 2)) + 1e-10
        w = w + rng.standard_normal(len(w)).astype(np.float32) * np.sqrt(power / (10 ** (snr / 10)))
    gain_db = float(rng.uniform(-6, 6))
    w = np.clip(w * (10 ** (gain_db / 20)), -1.0, 1.0).astype(np.float32)
    return w, {"speed": factor, "snr_db": snr, "gain_db": gain_db}
