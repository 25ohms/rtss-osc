import os
import shutil


def ensure_ffmpeg(fatal=True):
    """
    Ensure FFmpeg binary from Homebrew is available by preferring common brew paths.
    """
    ffmpeg_path = shutil.which("ffmpeg")

    if not ffmpeg_path:
        # Try common Homebrew prefixes (Apple Silicon and Intel)
        for root in ("/opt/homebrew/bin", "/usr/local/bin"):
            candidate = os.path.join(root, "ffmpeg")
            if os.path.exists(candidate):
                os.environ["PATH"] = root + os.pathsep + os.environ.get("PATH", "")
                ffmpeg_path = candidate
                break

    if not ffmpeg_path:
        msg = "FFmpeg not found. Install it with Homebrew: brew install ffmpeg"
        if fatal:
            raise RuntimeError(msg)
        else:
            print(f"Warning: {msg}")
            return None

    return ffmpeg_path

