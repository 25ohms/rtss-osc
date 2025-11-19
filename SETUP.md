# Setup (Python 3.10)

1. **Create and activate an environment** (venv or conda):
   ```bash
   python3.10 -m venv .venv
   source .venv/bin/activate
   # or
   conda create -n rtss-osc python=3.10
   conda activate rtss-osc
   ```

2. **Install PyTorch for Apple Silicon (CPU/MPS):**
   ```bash
   pip install torch==2.3.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cpu
   ```

3. **Install project requirements:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Quick verification:**
   ```bash
   python - <<'PY'
   import torch
   print('torch version:', torch.__version__)
   print('mps available:', torch.backends.mps.is_available())
   import rtss_osc
   from rtss_osc.model import inference
   import numpy as np

   audio = np.zeros((1, 2, 2048), dtype=np.float32)
   stems = inference.predict_stems(audio, model=None, device=None, use_model=False)
   print('stems shape:', getattr(stems, 'shape', None))
   PY
   ```
