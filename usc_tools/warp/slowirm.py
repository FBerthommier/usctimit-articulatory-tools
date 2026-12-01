
import cv2
import numpy as np
import os
import librosa
import tempfile
import soundfile as sf
from moviepy.editor import AudioFileClip

def interpolate_frames_linear(frames, factor=4):
    """Slows down a frame sequence by interpolating between the original frames."""
    factor = max(int(round(factor)), 1)  # CLI --slowdown is a float
    interpolated = []
    for i in range(len(frames) - 1):
        frame1 = frames[i].astype(np.float32)
        frame2 = frames[i + 1].astype(np.float32)
        interpolated.append(frames[i])  # original frame

        for j in range(1, factor):
            alpha = j / factor
            interp_frame = cv2.addWeighted(frame1, 1 - alpha, frame2, alpha, 0)
            interpolated.append(interp_frame.astype(np.uint8))

    interpolated.append(frames[-1])  # last frame
    return interpolated

def read_all_frames(video_path):
    """Read all frames of a video with OpenCV."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames

def write_video(frames, output_path, fps):
    """Write a frame sequence to a video with OpenCV."""
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    for f in frames:
        out.write(f)
    out.release()

def extract_audio_as_array(video_path, sr_target=16000):
    """Extract the audio from a video and return the audio signal."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        temp_wav = tmp.name

    # Extract the audio with moviepy
    audio_clip = AudioFileClip(video_path)
    audio_clip.write_audiofile(temp_wav, fps=sr_target, logger=None)
    audio_clip.close()

    # Read with librosa
    y, sr = librosa.load(temp_wav, sr=sr_target, mono=True)
    os.unlink(temp_wav)  # Delete the temporary file
    return y, sr

# === Main parameters (CLI) ===
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.usc import usc_dir

_p = argparse.ArgumentParser(
    description="Slow down (interpolate) an MRI video and its audio (configurable factor).")
_p.add_argument("--usc-timit-root", default=None)
_p.add_argument("--speaker", default="F1")
_p.add_argument("--name", default="f1_226_230", help="File suffix (e.g. f1_226_230)")
_p.add_argument("--output-avi", default="interpolated_slowmotion.avi")
_p.add_argument("--slowdown", type=float, default=4)
_a, _ = _p.parse_known_args()

name = _a.name
# Path to the reference audio
ref_audio_path = usc_dir("ema_wav", speaker=_a.speaker, cli_root=_a.usc_timit_root) / f"usctimit_ema_{name}.wav"
input_avi = usc_dir("mri_avi_audio", speaker=_a.speaker, cli_root=_a.usc_timit_root) / f"usctimit_mri_{name}_withaudio.avi"
output_avi = _a.output_avi
original_fps = 23.18
slowdown_factor = _a.slowdown
new_fps = original_fps  # Keep the original FPS (longer video)

# 1. Read the original frames
frames = read_all_frames(input_avi)
print(f"✅ {len(frames)} frames read")

# 2. Interpolate to slow down the video
slow_frames = interpolate_frames_linear(frames, factor=slowdown_factor)
print(f"✅ {len(slow_frames)} frames after interpolation")

# 3. Save the video without audio
write_video(slow_frames, output_avi, fps=new_fps)
print(f"✅ Interpolated video saved: {output_avi}")

# 4. Audio processing (usage example)
try:
    # Extract the audio from the original video
    audio, sr = extract_audio_as_array(input_avi)
    print(f"✅ Audio extracted - Duration: {len(audio)/sr:.2f}s - Sample rate: {sr}Hz")

    # Example: slow down the audio with time stretching
    audio_slow = librosa.effects.time_stretch(audio, rate=1/slowdown_factor)

    # Save the slowed audio (optional)
    sf.write("audio_ralenti.wav", audio_slow, sr)
    print("✅ Slowed audio saved: audio_ralenti.wav")

except Exception as e:
    print(f"❌ Audio processing error: {str(e)}")

# After creating the interpolated video and the slowed audio

# Combine both (ffmpeg mux: moviepy write_videofile is broken under
# Python 3.14 / decorator 5.x, same fix as video_ema_irm)
if os.path.exists("audio_ralenti.wav"):
    import subprocess
    from common.usc import find_ffmpeg
    subprocess.run([find_ffmpeg(), "-y", "-v", "error",
                    "-i", output_avi, "-i", "audio_ralenti.wav",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
                    "-shortest", "final_with_audio.mp4"], check=True)
    print("✅ Final video with audio: final_with_audio.mp4")
else:
    print("⚠️ audio_ralenti.wav absent: audio dubbing skipped")

################### Reference audio processing
if not os.path.exists(ref_audio_path):
    print(f"❌ Reference audio file not found: {ref_audio_path}")
    exit(1)

# Load and slow down the audio
y, sr = librosa.load(ref_audio_path, sr=None, mono=True)
print(f"✅ Reference audio loaded - Duration: {len(y)/sr:.2f}s - Sample rate: {sr}Hz")

# Slow down with pitch preservation
y_slow = librosa.effects.time_stretch(y, rate=1/slowdown_factor)
slow_audio_path = "slow_audio.wav"
sf.write(slow_audio_path, y_slow, sr)
print(f"✅ Slowed audio saved: {slow_audio_path}")
