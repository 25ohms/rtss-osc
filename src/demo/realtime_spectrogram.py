"""Real-time visualization of HS-TasNet stems."""
from __future__ import annotations

import argparse
from collections import deque
from typing import List

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

try:  # Optional dependency for environments without torch
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None

from demo import ui_utils
from rtss_osc.audio import streaming
from rtss_osc.model import hs_tasnet_loader
from rtss_osc.processing.worker import ProcessingWorker


class _NoopOsc:
    def send_message(self, *args, **kwargs):
        return None


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time stem spectrogram visualizer")
    parser.add_argument("--block-size", type=int, default=2048)
    parser.add_argument("--sample-rate", type=int, default=44100)
    parser.add_argument("--device", type=str, default=None, help="Input device index or name")
    parser.add_argument("--buffer-seconds", type=float, default=5.0, help="Seconds of audio to display")
    parser.add_argument("--interval", type=int, default=200, help="Plot refresh interval (ms)")
    return parser.parse_args()


def main():
    args = parse_args()

    model, device, use_model = hs_tasnet_loader.load_model()
    stem_buffers: List[deque] = []
    max_len = int(args.sample_rate * args.buffer_seconds)

    def handle_stems(stems_np):
        nonlocal stem_buffers
        if torch is not None and isinstance(stems_np, torch.Tensor):
            stems_np = stems_np.detach().cpu().numpy()
        if stems_np.ndim == 4 and stems_np.shape[0] == 1:
            stems_np = stems_np[0]
        if not stem_buffers:
            stem_buffers = [deque(maxlen=max_len) for _ in range(stems_np.shape[0])]
        for i, stem in enumerate(stems_np):
            mono = np.mean(stem, axis=0)
            buf = stem_buffers[i]
            buf.extend(mono.tolist())

    worker = ProcessingWorker(
        osc=_NoopOsc(),
        stem_labels=["vocals", "drums", "bass", "other"],
        model=model,
        model_device=device,
        use_model=use_model,
        stream_rate=args.sample_rate,
        queue_len=4,
        verbose=False,
        result_callback=handle_stems,
    )
    worker.start()

    fig, axes = ui_utils.create_stem_figure(4)

    def update(_frame):
        for ax in axes:
            ax.cla()
        if not stem_buffers:
            return axes
        for idx, buf in enumerate(stem_buffers):
            if not buf:
                continue
            data = np.array(buf, dtype=np.float32)
            S_db, freqs, times = ui_utils.compute_spectrogram(data, args.sample_rate)
            ui_utils.plot_spectrogram(S_db, freqs, times, axes[idx], title=f"Stem {idx}")
        fig.tight_layout()
        return axes

    animation = FuncAnimation(fig, update, interval=args.interval)

    def audio_callback(indata, frames, time, status):
        if status:
            print("Stream status:", status)
        worker.enqueue(indata.copy())

    stream = streaming.create_input_stream(
        callback=audio_callback,
        samplerate=args.sample_rate,
        blocksize=args.block_size,
        device=args.device,
        channels=2,
    )

    try:
        with stream:
            print("Running real-time spectrogram. Press Ctrl+C to stop.")
            plt.show()
    except KeyboardInterrupt:
        print("Stopping visualization.")
    finally:
        worker.stop()


if __name__ == "__main__":
    main()
