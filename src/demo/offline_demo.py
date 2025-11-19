"""Offline HS-TasNet demo that saves spectrograms for separated stems."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import librosa
import numpy as np
import soundfile as sf

try:  # Optional dependency for environments without torch
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None

from rtss_osc.model import hs_tasnet_loader
from rtss_osc.model import inference
from demo import ui_utils


DEFAULT_OUTPUT = Path("outputs/offline_demo")


def parse_args():
    parser = argparse.ArgumentParser(description="Offline HS-TasNet demo")
    parser.add_argument("--input", required=True, type=str, help="Path to input audio file")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help="Directory for output spectrogram PNGs",
    )
    return parser.parse_args()


def load_audio(path: Path, target_sr: int) -> np.ndarray:
    audio, _ = librosa.load(path, sr=target_sr, mono=False)
    if audio.ndim == 1:
        audio = audio[None, :]
    return audio


def prepare_tensor(audio_np: np.ndarray):
    if torch is None:
        return audio_np
    audio_np = audio_np.astype(np.float32)
    return torch.as_tensor(audio_np, dtype=torch.float32)


def save_spectrograms(stems_np: np.ndarray, sr: int, output_dir: Path, stem_labels: List[str], stem_tag: str):
    num_stems = stems_np.shape[0]
    fig, axes = ui_utils.create_stem_figure(num_stems)

    for idx in range(num_stems):
        mono = np.mean(stems_np[idx], axis=0)
        S_db, freqs, times = ui_utils.compute_spectrogram(mono, sr)
        ui_utils.plot_spectrogram(
            S_db,
            freqs,
            times,
            axes[idx],
            title=stem_labels[idx] if idx < len(stem_labels) else f"stem_{idx}",
        )

    outfile = output_dir / f"{stem_tag}_stems.png"
    fig.tight_layout()
    fig.savefig(outfile)
    return outfile


def save_stem_wavs(
    stems_np: np.ndarray, sr: int, output_dir: Path, stem_labels: List[str], stem_tag: str
):
    """Write each separated stem to a WAV file."""
    wav_paths = []
    for idx, stem in enumerate(stems_np):
        label = stem_labels[idx] if idx < len(stem_labels) else f"stem_{idx}"
        # Ensure shape (samples, channels) for soundfile; stems are (channels, samples)
        stem_out = np.moveaxis(stem, 0, -1)
        stem_path = output_dir / f"{stem_tag}_{label}.wav"
        sf.write(stem_path, stem_out, sr, subtype="PCM_16")
        wav_paths.append(stem_path)
    return wav_paths


def main():
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model, device, use_model = hs_tasnet_loader.load_model()
    sample_rate = inference.MODEL_SAMPLE_RATE

    audio_np = load_audio(input_path, sample_rate)
    audio_tensor = prepare_tensor(audio_np)

    stems = inference.predict_stems(audio_tensor, model=model, device=device, use_model=use_model)
    if torch is not None and isinstance(stems, torch.Tensor):
        stems_np = stems.detach().cpu().numpy()
    else:
        stems_np = np.asarray(stems)

    # remove batch dimension if present
    if stems_np.ndim == 4 and stems_np.shape[0] == 1:
        stems_np = stems_np[0]

    stem_labels = ["vocals", "drums", "bass", "other"]
    tag = input_path.stem
    wav_paths = save_stem_wavs(stems_np, sample_rate, output_dir, stem_labels, tag)
    outfile = save_spectrograms(stems_np, sample_rate, output_dir, stem_labels, tag)

    print("Saved stems:")
    for path in wav_paths:
        print(" -", path)
    print("Saved spectrogram:", outfile)


if __name__ == "__main__":
    main()
