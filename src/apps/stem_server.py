#!/usr/bin/env python

import argparse
import os
import sys

import sounddevice as sd

from rtss_osc.audio.devices import find_device_by_name, list_devices
from rtss_osc.io.osc_sender import create_osc_client
from rtss_osc.io.ffmpeg import ensure_ffmpeg
from rtss_osc.model.hs_tasnet_loader import load_model
from rtss_osc.processing.telemetry import TelemetryMonitor
from rtss_osc.processing.worker import ProcessingWorker


def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-time stem separation server (HS-TasNet → OSC)."
    )

    parser.add_argument("--list", action="store_true", help="List all audio devices and exit.")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Substring of input device name, e.g. 'BlackHole' or 'Scarlett'.",
    )
    parser.add_argument("--output", type=str, default=None, help="Substring of output device name.")
    parser.add_argument("--ip", type=str, default="127.0.0.1", help="OSC target IP (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="OSC target port (default: 8000)")
    parser.add_argument(
        "--block",
        type=int,
        default=4096,
        help="Audio block size in samples (default: 4096)",
    )
    parser.add_argument("--rate", type=int, default=8000, help="Sample rate (default: 8000)")
    parser.add_argument("--print-osc", action="store_true", help="Print outgoing OSC messages in realtime.")
    parser.add_argument(
        "--queue-len",
        type=int,
        default=8,
        help="Max queued audio blocks for worker thread (default: 8). Small values reduce latency.",
    )
    parser.add_argument(
        "--telemetry-interval",
        type=float,
        default=0.0,
        help="If >0, print CPU/memory telemetry every N seconds.",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    verbose = args.print_osc
    stem_labels = ["vocals", "drums", "bass", "other"]

    # Ensure FFmpeg
    try:
        ffmpeg_path = ensure_ffmpeg(fatal=not args.list)
        if ffmpeg_path:
            os.environ["PATH"] = os.path.dirname(ffmpeg_path) + os.pathsep + os.environ.get("PATH", "")
    except RuntimeError as e:
        print("\nERROR:", e)
        sys.exit(1)

    # List mode exit early
    if args.list:
        list_devices()

    # Resolve devices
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
    print(" Real-time Stem Server (HS-TasNet)")
    print("------------------------------------------------")
    print(f"Input Device:  {input_device}  ({sd.query_devices()[input_device]['name']})")
    print(f"Output Device: {output_device}  ({sd.query_devices()[output_device]['name']})")
    print(f"OSC Target:    {args.ip}:{args.port}")
    print(f"Block Size:    {args.block}")
    print(f"Sample Rate:   {args.rate}")
    print("------------------------------------------------\n")

    osc = create_osc_client(args.ip, args.port)
    model, model_device, use_model = load_model()

    worker = ProcessingWorker(
        osc=osc,
        stem_labels=stem_labels,
        model=model,
        model_device=model_device,
        use_model=use_model,
        stream_rate=args.rate,
        queue_len=args.queue_len,
        verbose=verbose,
    )
    worker.start()
    telemetry = None
    if args.telemetry_interval and args.telemetry_interval > 0:
        telemetry = TelemetryMonitor(interval_sec=args.telemetry_interval, label="stem_server")
        telemetry.start()

    def audio_callback(indata, outdata, frames, time, status):
        if status:
            print("Status warning:", status)
        worker.enqueue(indata)
        outdata[:] = indata

    try:
        with sd.Stream(
            device=(input_device, output_device),
            samplerate=args.rate,
            channels=2,
            blocksize=args.block,
            dtype="float32",
            latency="high",
            callback=audio_callback,
        ):
            print("Stem server running. Press Ctrl+C to stop.\n")
            while True:
                sd.sleep(2000)
    except KeyboardInterrupt:
        print("\nStopping server. Goodbye.\n")
    except Exception as e:
        print("\nERROR:", e)
        sys.exit(1)
    finally:
        worker.stop()
        if telemetry:
            telemetry.stop()


if __name__ == "__main__":
    main()
