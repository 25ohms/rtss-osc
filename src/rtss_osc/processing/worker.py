import queue
import threading

import numpy as np

from rtss_osc.io.osc_sender import SimpleOscClient

try:
    import torch
except ImportError:
    torch = None


def _resample_1d(x, orig_sr, target_sr):
    """Naive linear resample for small blocks to avoid heavy deps."""
    if orig_sr == target_sr or x.size == 0:
        return x
    import numpy as np

    ratio = target_sr / orig_sr
    new_len = int(round(x.shape[-1] * ratio))
    orig_idx = np.arange(x.shape[-1])
    target_idx = np.linspace(0, x.shape[-1] - 1, new_len)
    return np.interp(target_idx, orig_idx, x).astype(np.float32)


class ProcessingWorker:
    """Offload inference/feature extraction from the audio callback."""

    def __init__(
        self,
        osc: SimpleOscClient,
        stem_labels,
        model,
        model_device,
        use_model: bool,
        stream_rate: int,
        queue_len: int = 8,
        verbose: bool = False,
        model_rate: int = 44100,
        result_callback=None,
    ):
        self.osc = osc
        self.stem_labels = stem_labels
        self.model = model
        self.model_device = model_device
        self.use_model = use_model
        self.stream_rate = stream_rate
        self.model_rate = model_rate
        self.queue = queue.Queue(maxsize=queue_len)
        self.verbose = verbose
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.gains = np.array([1.0, 0.7, 0.4, 0.2], dtype=np.float32)
        self.result_callback = result_callback

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=1.0)

    def enqueue(self, block):
        try:
            self.queue.put_nowait(block.copy())
        except queue.Full:
            if self.verbose:
                print("Audio queue full; dropping block.")

    def _worker(self):
        while not self.stop_event.is_set():
            try:
                block = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue

            stems_np = self._compute_stems(block)
            if self.result_callback:
                try:
                    self.result_callback(stems_np)
                except Exception as exc:  # pragma: no cover - best effort
                    if self.verbose:
                        print(f"Result callback error: {exc}")
            self._emit(stems_np)
            self.queue.task_done()

    def _compute_stems(self, block):
        if self.use_model and torch is not None:
            # Resample to model rate if needed
            stereo = block.T  # (2, frames)
            if self.stream_rate != self.model_rate:
                stereo = np.stack(
                    [_resample_1d(ch, self.stream_rate, self.model_rate) for ch in stereo],
                    axis=0,
                )
            x = torch.as_tensor(stereo, dtype=torch.float32, device=self.model_device).unsqueeze(0)
            with torch.inference_mode():
                stems, _ = self.model(x)
            stems_np = stems.squeeze(0).to("cpu").numpy()
            # Resample stems back to stream rate if resampled
            if self.stream_rate != self.model_rate:
                stems_np = np.stack(
                    [
                        np.stack(
                            [
                                _resample_1d(ch, self.model_rate, self.stream_rate)
                                for ch in stem
                            ],
                            axis=0,
                        )
                        for stem in stems_np
                    ],
                    axis=0,
                )
            return stems_np

        stereo = block.T  # (2, samples)
        return (stereo[None, ...] * self.gains[:, None, None]).astype(np.float32)

    def _emit(self, stems_np):
        for i, s in enumerate(stems_np):
            label = self.stem_labels[i] if i < len(self.stem_labels) else str(i)
            mono = np.mean(s, axis=0)
            rms = float(np.sqrt(np.mean(mono**2)))
            peak = float(np.max(np.abs(mono)))

            self.osc.send_message(f"/stems/{label}/rms", rms)
            self.osc.send_message(f"/stems/{label}/peak", peak)
            if self.verbose:
                print(f"OSC /stems/{label} -> rms={rms:.6f}, peak={peak:.6f}")
