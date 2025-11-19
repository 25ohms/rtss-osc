import sys
import types

torch = None
HSTasNet = None


def patch_torchcodec_stub():
    """Provide a minimal torchcodec stub so hs_tasnet can import even if native libs are missing."""
    tc = types.ModuleType("torchcodec")
    enc = types.ModuleType("torchcodec.encoders")

    class AudioEncoder:
        def __init__(self, *args, **kwargs):
            pass

        def to_file(self, *args, **kwargs):
            return None

    enc.AudioEncoder = AudioEncoder
    tc.encoders = enc

    dec = types.ModuleType("torchcodec.decoders")
    tc.decoders = dec

    sys.modules["torchcodec"] = tc
    sys.modules["torchcodec.encoders"] = enc
    sys.modules["torchcodec.decoders"] = dec
    return True


def maybe_load_model_deps():
    """Lazily import torch and HSTasNet to avoid breaking simple commands like --list."""
    global torch, HSTasNet
    if torch is None:
        try:
            import torch as _torch
        except ImportError:
            return False
        torch = _torch

    if HSTasNet is None:
        try:
            from hs_tasnet import HSTasNet as _HSTasNet
        except Exception:
            try:
                patch_torchcodec_stub()
                from hs_tasnet import HSTasNet as _HSTasNet
            except Exception:
                return False
        HSTasNet = _HSTasNet

    return True


def load_model():
    """Return (model, device, use_model)"""
    model = None
    device = "cpu"
    use_model = False

    if not maybe_load_model_deps():
        return model, device, use_model

    print("Loading HS-TasNet model...")
    model = HSTasNet().eval()
    if hasattr(torch, "set_num_threads"):
        torch.set_num_threads(1)
    torch.set_grad_enabled(False)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        model = model.to(device)
        print(f"Using MPS device: {device}")
    else:
        device = torch.device("cpu")
        print("Using CPU device (MPS unavailable).")

    use_model = True
    print("Model loaded.\n")
    return model, device, use_model

