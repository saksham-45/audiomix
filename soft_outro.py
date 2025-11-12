import librosa
import soundfile as sf
import numpy as np
import scipy.signal as sig
import os

def create_soft_outro(
    song_path: str,
    output_path: str = "song_soft_end.wav",
    fade_seconds: float = 8.0,
    drum_reduce_db: float = 9.0,
    min_cutoff_hz: float = 300.0,
    max_cutoff_hz: float = 9000.0,
):
    """
    Make a song's ending smoother and more emotional by:
      1. Reducing drum energy near the end.
      2. Applying a low-pass filter sweep (removes brightness).
      3. Exporting a new 'soft-end' version.
    """

    print(f"🎧 Loading {song_path} ...")
    y, sr = librosa.load(song_path, sr=None, mono=True)

    fade_samples = int(fade_seconds * sr)
    if fade_samples > len(y):
        raise ValueError("fade_seconds is longer than the audio track.")

    # ----- 1️⃣ Drum energy detection -----
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_env = np.interp(
        np.linspace(0, len(onset_env), len(y)), np.arange(len(onset_env)), onset_env
    )
    onset_env /= np.max(onset_env) + 1e-8

    drum_gain = np.ones_like(y)
    tail_idx = np.arange(len(y) - fade_samples, len(y))
    drum_env_tail = onset_env[tail_idx]
    attenuation = 10 ** (-drum_reduce_db / 20)
    drum_gain[tail_idx] = 1 - (1 - attenuation) * drum_env_tail
    y *= drum_gain

    # ----- 2️⃣ Low-pass sweep -----
    print("🎚 Applying low-pass sweep and fade...")
    sweep_zone = y[-fade_samples:].copy()
    for i, cutoff in enumerate(np.linspace(max_cutoff_hz, min_cutoff_hz, fade_samples)):
        if i % (sr // 10) == 0:  # update every ~0.1 s
            b, a = sig.butter(2, cutoff / (sr / 2), btype="low")
        sweep_zone[i] = sig.lfilter(b, a, [sweep_zone[i]])[0]

    y[-fade_samples:] = sweep_zone

    # ----- 3️⃣ Apply final gain fade -----
    fade_curve = np.linspace(1.0, 0.1, fade_samples)
    y[-fade_samples:] *= fade_curve

    # ----- 4️⃣ Write output -----
    sf.write(output_path, y, sr)
    print(f"✅ Saved soft outro to: {os.path.abspath(output_path)}")
    return output_path