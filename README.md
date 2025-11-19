# rtss-osc + HS-TasNet

Real-time and offline stem separation utilities that pair HS-TasNet inference with OSC telemetry and lightweight visual demos. The project targets Apple Silicon (MPS) on Python 3.10 but remains portable to CPU-only environments.

## Project Structure
```
rtss-osc/
├── README.md
├── SETUP.md
├── requirements.txt
├── PLAN.md
├── .gitignore
├── src/
│   ├── rtss_osc/
│   │   ├── audio/
│   │   ├── model/
│   │   ├── processing/
│   │   ├── io/
│   │   └── utils/
│   ├── demo/
│   └── apps/
├── tests/
├── examples/
│   └── audio/
└── outputs/
    ├── offline_demo/
    └── realtime_spectrogram/
```

## Installation (Python 3.10)
1. Create or activate a Python 3.10 environment (see `SETUP.md` for details).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Apple Silicon users can leverage MPS acceleration via PyTorch 2.3.0.

## Running the Offline Demo
Generate separated-stem spectrograms from a file:
```bash
python -m demo.offline_demo --input examples/audio/sample.wav
```
Spectrogram PNGs are saved under `outputs/offline_demo/`.

## Running the Real-time Spectrogram
Visualize stems from a live input device:
```bash
python -m demo.realtime_spectrogram --device 0
```
Use `--block-size` and `--sample-rate` to tune latency and quality.

## Real-time Stem Server and Sender
Start the OSC telemetry server:
```bash
python -m apps.stem_server
```
Send stems to a multichannel output (e.g., BlackHole 16ch):
```bash
python -m apps.stem_send
```
Both tools perform HS-TasNet separation when the model is available; otherwise they fall back to lightweight splitters.
