import sys

import sounddevice as sd


def list_devices():
    """Print and exit with available audio devices."""
    print("\nAvailable Audio Devices:\n")
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        print(f"{i:2d}: {d['name']}  |  In:{d['max_input_channels']}  Out:{d['max_output_channels']}")
    print()
    sys.exit(0)


def find_device_by_name(name_substring, is_input=True):
    devices = sd.query_devices()
    name_substring = name_substring.lower()

    for index, d in enumerate(devices):
        if name_substring in d["name"].lower():
            if is_input and d["max_input_channels"] > 0:
                return index
            if not is_input and d["max_output_channels"] > 0:
                return index

    raise RuntimeError(
        f"Could not find {'input' if is_input else 'output'} device matching: '{name_substring}'"
    )
