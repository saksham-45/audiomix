"""
AI Audio Mixer Prototype (Improved)
-----------------------------------
Goal:
Take two YouTube song URLs, download them as audio,
analyze structure/density of each track, and create
a smooth, intelligent crossfade at the most natural
transition point (based on energy, complexity, and tempo).
"""

import os
import numpy as np
import librosa
import soundfile as sf
from pytube import YouTube
from soft_outro import create_soft_outro

# Optional fallback if pytube fails
try:
    import yt_dlp
    HAS_YTDLP = True
except ImportError:
    HAS_YTDLP = False


# ---------- URL Cleaning ----------
def clean_youtube_url(url: str) -> str:
    """Strip playlists and extra parameters from YouTube URLs."""
    if "&" in url:
        url = url.split("&")[0]
    return url.strip()


# ---------- Audio Download ----------
def download_audio_from_youtube(url: str, filename: str) -> bool:
    """Download audio stream from YouTube (pytube first, yt_dlp fallback)."""
    url = clean_youtube_url(url)

    try:
        print(f"🎧 Downloading (pytube): {url}")
        yt = YouTube(url)
        stream = yt.streams.filter(only_audio=True).first()
        stream.download(filename=filename)
        print(f"✅ Downloaded with pytube: {filename}")
        return True
    except Exception as err:
        print(f"⚠️ pytube failed: {err}")

        if not HAS_YTDLP:
            print("💡 yt_dlp not installed. Run `pip install yt_dlp` for fallback.")
            return False

        print("➡️ Trying yt_dlp fallback…")
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": filename,
            "quiet": False,
            "postprocessors": [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }],
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
            print(f"✅ Downloaded with yt_dlp: {filename}")
            return True
        except Exception as err2:
            print(f"❌ yt_dlp also failed: {err2}")
            return False


# ---------- Audio Analysis ----------
def analyze_track(audio_path: str) -> dict:
    """Extract features for transition analysis."""
    y, sr = librosa.load(audio_path, sr=None)
    rms = librosa.feature.rms(y=y)[0]
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    return {
        "y": y,
        "sr": sr,
        "rms": rms,
        "onset_env": onset_env,
        "tempo": tempo,
        "beats": beats,
    }


# ---------- Transition Logic ----------
def find_transition_point(features: dict) -> int:
    """Find natural transition section based on energy drop."""
    rms = features["rms"]
    smoothed = np.convolve(rms, np.ones(100) / 100, mode="same")
    start_idx = int(len(smoothed) * 0.75)
    return np.argmin(smoothed[start_idx:]) + start_idx


# ---------- Mixing ----------
def get_next_mix_filename(base_name="mixed_output", ext=".wav") -> str:
    """Generate next unused mix filename (e.g., mixed_output_1.wav)."""
    idx = 1
    while os.path.exists(f"{base_name}_{idx}{ext}"):
        idx += 1
    return f"{base_name}_{idx}{ext}"


def smart_crossfade(track1: dict, track2: dict, bars: int = 4):
    """
    Intelligent, tempo-adaptive, energy-shaped crossfade.
    Fade duration = N bars based on Song A's tempo.
    """
    sr = track1["sr"]

    # --- Adaptive fade based on tempo ---
    tempo_a = track1.get("tempo", 120.0)
    if np.isnan(tempo_a) or tempo_a <= 0:
        tempo_a = 120.0

    seconds_per_beat = 60.0 / tempo_a
    fade_duration = bars * 4 * seconds_per_beat
    fade_samples = int(fade_duration * sr)
    print(f"🎵 Adaptive fade: {bars} bars ≈ {fade_duration:.2f}s at {tempo_a:.1f} BPM")

    # --- Transition points ---
    t1_point = find_transition_point(track1)
    t2_point = find_transition_point(track2)
    y1, y2 = track1["y"], track2["y"]

    fade_out_start = max(0, t1_point - fade_samples // 2)
    fade_in_start = max(0, t2_point - fade_samples // 2)

    # --- Fade curves ---
    fade_out = np.exp(-3 * np.linspace(0, 1, fade_samples))
    fade_out /= fade_out[0]
    x = np.linspace(-6, 6, fade_samples)
    fade_in = 1 / (1 + np.exp(-x))
    fade_in = (fade_in - fade_in.min()) / (fade_in.max() - fade_in.min())

    # --- Extract overlapping sections ---
    y1_seg = y1[fade_out_start:fade_out_start + fade_samples]
    y2_seg = y2[fade_in_start:fade_in_start + fade_samples]

    min_len = min(len(y1_seg), len(y2_seg))
    y1_seg, y2_seg = y1_seg[:min_len], y2_seg[:min_len]
    fade_out, fade_in = fade_out[:min_len], fade_in[:min_len]

    # --- Energy shaping ---
    y1_seg = y1_seg * fade_out * 0.8
    y2_seg = y2_seg * fade_in * 1.2

    # --- Combine & normalize ---
    combined = np.concatenate([
        y1[:fade_out_start],
        y1_seg + y2_seg,
        y2[fade_in_start + min_len:]
    ])
    combined /= np.max(np.abs(combined) + 1e-9)

    # --- Save result ---
    output_file = get_next_mix_filename()
    sf.write(output_file, combined, sr)
    print(f"✅ Created adaptive smart crossfade: {output_file}")


# ---------- Main ----------
if __name__ == "__main__":
    url1 = input("Enter first YouTube song URL: ").strip()
    url2 = input("Enter second YouTube song URL: ").strip()

    # Clean URLs
    url1 = clean_youtube_url(url1)
    url2 = clean_youtube_url(url2)

    # Download both
    if not download_audio_from_youtube(url1, "song1.mp3"):
        exit("❌ Failed to download first song.")
    if not download_audio_from_youtube(url2, "song2.mp3"):
        exit("❌ Failed to download second song.")

    # Apply soft outro to Song 1
    create_soft_outro("song1.mp3", output_path="song1_soft.wav", fade_seconds=10)

    # Analyze and mix
    track1 = analyze_track("song1_soft.wav")
    track2 = analyze_track("song2.mp3")
    smart_crossfade(track1, track2, bars=4)