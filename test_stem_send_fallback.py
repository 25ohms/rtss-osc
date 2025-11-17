"""
Offline sanity check to verify stems are distinct in fallback path.
Runs a synthetic tone mixture through the band-split fallback and prints RMS per channel.
"""
import numpy as np
from stem_send import MAP, split_stems_fallback  # reuse mapping and splitter


def main():
    rate = 8000
    n = 4096
    t = np.linspace(0, n / rate, n, endpoint=False)
    # Mix of tones: low (80 Hz), mid (500 Hz), hi (3 kHz), very high (8 kHz)
    tones = [
        np.sin(2 * np.pi * 80 * t),
        np.sin(2 * np.pi * 500 * t),
        np.sin(2 * np.pi * 3000 * t),
        np.sin(2 * np.pi * 8000 * t),
    ]
    mix = sum(tones)
    stereo = np.stack([mix, mix], axis=0)

    stems_np = split_stems_fallback(stereo.T, rate)  # expects (frames, channels)
    base = np.mean(stereo, axis=0)
    vocals = np.mean(stems_np[0], axis=0)
    drums = np.mean(stems_np[1], axis=0)
    bass = np.mean(stems_np[2], axis=0)
    other = np.mean(stems_np[3], axis=0)

    chans = {
        "base": base,
        "drums": drums,
        "vocals": vocals,
        "bass": bass,
        "other": other,
    }
    print("RMS per channel (fallback band split):")
    for name in ["base", "drums", "vocals", "bass", "other"]:
        sig = chans[name]
        rms = np.sqrt(np.mean(sig**2))
        print(f"{name:6s}: {rms:.4f}")

    # Check pairwise differences (L2 distance) to ensure they are not identical
    names = list(chans.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            diff = np.linalg.norm(chans[names[i]] - chans[names[j]])
            print(f"diff({names[i]}, {names[j]}) = {diff:.4f}")


if __name__ == "__main__":
    main()
