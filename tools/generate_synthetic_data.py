from __future__ import annotations

import argparse
import os

import numpy as np


def minmax(x: np.ndarray) -> np.ndarray:
    x = x - x.min()
    return x / (x.max() + 1e-8)


def signal_to_views(signal: np.ndarray, image_size: int) -> np.ndarray:
    """Convert a 1D synthetic signal into three simple image-like views."""
    # Time view: repeat waveform as a 2D stripe image.
    t = np.interp(np.linspace(0, len(signal) - 1, image_size), np.arange(len(signal)), signal)
    time_img = np.tile(t[None, :], (image_size, 1))

    # Time-frequency-style view: local window energy over multiple window lengths.
    tf_img = np.zeros((image_size, image_size), dtype=np.float32)
    for i, w in enumerate(np.linspace(4, 32, image_size).astype(int)):
        kernel = np.ones(w) / w
        smooth = np.convolve(signal ** 2, kernel, mode="same")
        tf_img[i] = np.interp(np.linspace(0, len(signal) - 1, image_size), np.arange(len(signal)), smooth)

    # Frequency view: FFT magnitude repeated as a spectrum image.
    spectrum = np.abs(np.fft.rfft(signal))
    spectrum = np.interp(np.linspace(0, len(spectrum) - 1, image_size), np.arange(len(spectrum)), spectrum)
    freq_img = np.tile(spectrum[None, :], (image_size, 1))

    views = np.stack([minmax(time_img), minmax(tf_img), minmax(freq_img)], axis=0)
    return views[:, None, :, :].astype(np.float32)


def generate(out: str, num_classes: int, samples_per_class: int, image_size: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    x_list, y_list = [], []

    length = 256
    grid = np.linspace(0, 1, length)
    for cls in range(num_classes):
        base_freq = 2.0 + cls * 1.3
        phase = cls * 0.4
        for _ in range(samples_per_class):
            amp = 1.0 + 0.15 * rng.normal()
            freq_jitter = base_freq + 0.2 * rng.normal()
            noise = 0.15 * rng.normal(size=length)
            transient = np.zeros(length)
            center = int((0.25 + 0.15 * cls + 0.05 * rng.normal()) * length) % length
            width = 8 + cls * 2
            start, end = max(0, center - width), min(length, center + width)
            transient[start:end] = 0.8 * (cls + 1) / num_classes
            signal = amp * np.sin(2 * np.pi * freq_jitter * grid + phase)
            signal += 0.35 * np.sin(2 * np.pi * (freq_jitter * 2.0) * grid)
            signal += transient + noise
            x_list.append(signal_to_views(signal, image_size))
            y_list.append(cls)

    X = np.stack(x_list).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    np.save(f"{out}/X.npy", X)
    np.save(f"{out}/y.npy", y)
    print(f"Saved synthetic data to {out}: X={X.shape}, y={y.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="data/synthetic")
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--samples-per-class", type=int, default=80)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.out, args.num_classes, args.samples_per_class, args.image_size, args.seed)
