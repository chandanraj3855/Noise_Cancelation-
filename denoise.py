"""

Usage:
    python denoise.py noisy.wav                  # writes noisy_clean.wav
    python denoise.py noisy.wav -o clean.wav     # custom output path
    python denoise.py --atten-db 18 noisy.wav    # gentler suppression

Install:
    pip install deepfilternet soundfile torch torchaudio


"""

import argparse
import os
import sys
import types

import numpy as np
import soundfile as sf
import torch


try:
    import torchaudio.backend.common 
except (ImportError, ModuleNotFoundError):
    try:
        from torchaudio import AudioMetaData  # torchaudio 2.1 - 2.x
    except ImportError:
        from dataclasses import dataclass

        @dataclass
        class AudioMetaData:  # minimal stand-in; df only type-hints with it
            sample_rate: int = 0
            num_frames: int = 0
            num_channels: int = 0
            bits_per_sample: int = 0
            encoding: str = ""

    backend_mod = types.ModuleType("torchaudio.backend")
    common_mod = types.ModuleType("torchaudio.backend.common")
    common_mod.AudioMetaData = AudioMetaData
    backend_mod.common = common_mod
    sys.modules["torchaudio.backend"] = backend_mod
    sys.modules["torchaudio.backend.common"] = common_mod


from df.enhance import enhance, init_df  


def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:

    if orig_sr == target_sr:
        return audio
    from math import gcd
    from scipy.signal import resample_poly

    g = gcd(orig_sr, target_sr)
    return resample_poly(audio, target_sr // g, orig_sr // g, axis=-1)


def denoise_file(input_path: str, output_path: str, atten_db: float | None = None):
    if not os.path.isfile(input_path):
        sys.exit(f"error: input file not found: {input_path}")

    print("Loading DeepFilterNet3 model...")
    model, df_state, _ = init_df()
    model_sr = df_state.sr()  # 48 kHz

    print(f"Reading {input_path} ...")
    audio, in_sr = sf.read(input_path, dtype="float32", always_2d=True)
    audio = audio.T  # -> (channels, time)

    audio = resample(audio, in_sr, model_sr).astype(np.float32)

  
    print("Denoising...")
    out_channels = []
    with torch.no_grad():
        for ch in audio:
            t = torch.from_numpy(np.ascontiguousarray(ch)).unsqueeze(0)
            enhanced = enhance(model, df_state, t, atten_lim_db=atten_db)
            out_channels.append(enhanced.squeeze(0).cpu().numpy())

    clean = np.stack(out_channels, axis=-1)  # (time, channels) for soundfile
    sf.write(output_path, clean, model_sr)
    print(f"Done -> {output_path}  ({clean.shape[0] / model_sr:.1f}s @ {model_sr} Hz)")


def main():
    p = argparse.ArgumentParser(description="Remove noise from an audio file using DeepFilterNet3")
    p.add_argument("input", help="path to noisy audio file (wav/flac/ogg/mp3...)")
    p.add_argument("-o", "--output", help="output path (default: <input>_clean.wav)")
    p.add_argument("--atten-db", type=float, default=None,
                   help="limit noise attenuation in dB (default: unlimited/full suppression)")
    args = p.parse_args()

    out = args.output or os.path.splitext(args.input)[0] + "_clean.wav"
    denoise_file(args.input, out, args.atten_db)


if __name__ == "__main__":
    main()
