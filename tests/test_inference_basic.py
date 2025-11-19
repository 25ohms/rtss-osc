import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None

from rtss_osc.model import inference


def test_predict_stems_shape():
    samples = 44100
    audio = np.random.randn(1, 2, samples).astype(np.float32)
    output = inference.predict_stems(audio, model=None, device=None, use_model=False)
    if torch is not None and isinstance(output, torch.Tensor):
        stems_np = output.detach().cpu().numpy()
    else:
        stems_np = np.asarray(output)

    assert stems_np.shape[0] == 1
    assert stems_np.shape[1] == 4
    assert stems_np.shape[2] == 2
    assert stems_np.shape[3] == samples
