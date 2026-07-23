# Noise_Cancelation
# Audio Denoiser

Removes background noise from an audio file using [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet), a pretrained open-source speech-enhancement model.

## Setup

`deepfilternet`/`torch` don't ship wheels for Python 3.12+, so use a 3.11/3.12 virtualenv:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install deepfilternet soundfile torch torchaudio
```

First run auto-downloads the pretrained model (~9 MB) to `~/Library/Caches/DeepFilterNet/`.

## Usage

```bash
source .venv/bin/activate

python denoise.py test_noisy.wav                  # writes test_noisy_clean.wav
python denoise.py test_noisy.wav -o clean.wav      # custom output path
python denoise.py test_noisy.wav --atten-db 18     # gentler suppression
```

- No `--atten-db`: full noise suppression (cleanest, can sound "processed")
- `--atten-db 12-18`: caps how hard noise is suppressed, leaves a soft noise floor, sounds more natural

Output is always written at 48 kHz (the model's native rate), regardless of the input's original sample rate.

## Files

- `denoise.py` — the CLI script
- `test_noisy.wav` / `test_clean.wav` — sample input/reference pair
