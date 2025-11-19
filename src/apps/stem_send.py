#!/usr/bin/env python
"""
Route stems to a 16-channel virtual device (e.g., BlackHole 16ch).

Channel mapping:
  ch1: base mono mix of the original input
  ch2: drums (mono)
  ch3: vocals (mono)
  ch4: bass (mono)
  ch5: other (mono)
  ch6-16: silence
"""

import argparse
import os
import sys
import queue
import threading

import numpy as np
import sounddevice as sd

from rtss_osc.audio.devices import find_device_by_name, list_devices
from rtss_osc.io.ffmpeg import ensure_ffmpeg
from rtss_osc.model.hs_tasnet_loader import load_model

# Stem order assumed: [vocals, drums, bass, other]
# Exported for tests
MAP = {
    "base": 0,
    "drums": 1,
    "vocals": 2,
    "bass": 3,
    "other": 4,
}


def split_stems_fallback(block: np.ndarray, rate: int) -> np.ndarray:
    """
    Frequency band split for distinct stems at low sample rates.
    Input: stereo block shape (frames, channels=2).
    Returns: stems_np shape (4, 2, frames).
    """
    stereo = block.T  # (2, frames)
    freqs = np.fft.rfftfreq(stereo.shape[1], d=1.0 / rate)
    spectrum = np.fft.rfft(stereo, axis=1)
    bands = [(0, 200), (200, 1000), (1000, 3000), (3000, None)]
    stems_list = []
    for low, high in bands:
        if high is None:
            mask = freqs >= low
        else:
            mask = (freqs >= low) & (freqs < high)
        masked = spectrum * mask
        band_audio = np.fft.irfft(masked, n=stereo.shape[1], axis=1)
        stems_list.append(band_audio.astype(np.float32))
    return np.stack(stems_list, axis=0)


def parse_args():
    ap = argparse.ArgumentParser(description="Send stems to BlackHole 16ch outputs.")
    ap.add_argument("--input", type=str, default=None, help="Substring of input device name (e.g., 'XDJ AZ AUDIO').")
    ap.add_argument(
        "--output",
        type=str,
        default="BlackHole 16ch",
        help="Substring of output device name (default: 'BlackHole 16ch').",
    )
    ap.add_argument("--block", type=int, default=4096, help="Audio block size (default: 4096).")
    ap.add_argument("--rate", type=int, default=8000, help="Sample rate (default: 8000).")
    ap.add_argument("--list", action="store_true", help="List devices and exit.")
    ap.add_argument(
        "--queue-len",
        type=int,
        default=2,
        help="Max queued blocks; reduce for lower latency, increase for fewer drops (default: 2).",
    )
    ap.add_argument(
        "--print-status",
        action="store_true",
        help="Print status/overflows to stdout (verbose).",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    verbose = args.print_status

    try:
        ffmpeg_path = ensure_ffmpeg(fatal=not args.list)
        if ffmpeg_path:
            os.environ["PATH"] = os.path.dirname(ffmpeg_path) + os.pathsep + os.environ.get("PATH", "")
    except RuntimeError as e:
        print("\nERROR:", e)
        sys.exit(1)

    if args.list:
        list_devices()

    try:
        if args.input:
            input_device = find_device_by_name(args.input, is_input=True)
        else:
            input_device = sd.default.device[0]

        if args.output:
            output_device = find_device_by_name(args.output, is_input=False)
        else:
            output_device = sd.default.device[1]
    except RuntimeError as e:
        print("\nERROR:", e)
        list_devices()

    print("------------------------------------------------")
    print(" Stem Sender (BlackHole 16ch)")
    print("------------------------------------------------")
    print(f"Input Device:  {input_device}  ({sd.query_devices()[input_device]['name']})")
    print(f"Output Device: {output_device}  ({sd.query_devices()[output_device]['name']})")
    print(f"Block Size:    {args.block}")
    print(f"Sample Rate:   {args.rate}")
    print(f"Queue Len:     {args.queue_len}")
    print("Channel map: ch1=base, ch2=drums, ch3=vocals, ch4=bass, ch5=other")
    print("------------------------------------------------\n")

    model, model_device, use_model = load_model()

    # Async buffer to decouple callback from model inference
    audio_queue = queue.Queue(maxsize=args.queue_len)
    stop_event = threading.Event()
    last_output = np.zeros((args.block, 16), dtype=np.float32)
    last_lock = threading.Lock()

    def processing_worker():
        while not stop_event.is_set():
            try:
                block = audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if use_model:
                x = np.transpose(block, (1, 0))  # (channels, frames)
                import torch

                xt = torch.as_tensor(x, dtype=torch.float32, device=model_device).unsqueeze(0)
                with torch.inference_mode():
                    stems, _ = model(xt)  # (1, 4, 2, frames)
                stems_np = stems.squeeze(0).to("cpu").numpy()  # (4, 2, frames)
            else:
                stems_np = split_stems_fallback(block, args.rate)

            vocals = np.mean(stems_np[0], axis=0)
            drums = np.mean(stems_np[1], axis=0)
            bass = np.mean(stems_np[2], axis=0)
            other = np.mean(stems_np[3], axis=0)
            base = np.mean(block, axis=1)

            block_out = np.zeros((block.shape[0], 16), dtype=np.float32)
            block_out[:, MAP["base"]] = base
            block_out[:, MAP["drums"]] = drums
            block_out[:, MAP["vocals"]] = vocals
            block_out[:, MAP["bass"]] = bass
            block_out[:, MAP["other"]] = other

            with last_lock:
                last_output[: block_out.shape[0], :] = block_out

            audio_queue.task_done()

    worker = threading.Thread(target=processing_worker, daemon=True)
    worker.start()

    def audio_callback(indata, outdata, frames, time, status):
        if status:
            print("Status warning:", status)
        try:
            audio_queue.put_nowait(indata.copy())
        except queue.Full:
            if verbose:
                print("Queue full; dropping block.")
        with last_lock:
            outdata[:] = last_output[: outdata.shape[0], :]

    try:
        with sd.Stream(
            device=(input_device, output_device),
            samplerate=args.rate,
            blocksize=args.block,
            dtype="float32",
            latency="high",
            channels=(2, 16),  # (input_channels, output_channels)
            callback=audio_callback,
        ):
            print("Stem sender running. Press Ctrl+C to stop.\n")
            while True:
                sd.sleep(2000)
    except KeyboardInterrupt:
        print("\nStopping.\n")
    except Exception as e:
        print("\nERROR:", e)
        sys.exit(1)
    finally:
        stop_event.set()
        worker.join(timeout=1.0)


if __name__ == "__main__":
    main()
