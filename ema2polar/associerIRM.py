import moviepy.editor as mp
import numpy as np
import librosa
import tempfile
import os
import soundfile as sf
import scipy.signal as signal
import matplotlib.pyplot as plt
import cv2
from moviepy.editor import VideoFileClip, concatenate_videoclips, ColorClip
from moviepy.video.fx.all import resize, mirror_x
from moviepy.audio.fx.all import audio_normalize
import moviepy.editor as mp
from scipy.signal import resample
import librosa
from moviepy.editor import AudioFileClip
from moviepy.editor import AudioClip, concatenate_audioclips

# from utils import (
    # extract_audio_as_array,
    # estimate_offset_mmcc,
    # align_signals,
    # read_all_frames,
    # interpolate_frames_linear,
    # write_video,
    # shift_video_to_avi
# )

def extract_audio_as_array(video_or_wav_path, sr_target=16000):
    if video_or_wav_path.lower().endswith(".wav"):
        y, sr = librosa.load(video_or_wav_path, sr=sr_target, mono=True)
        return y, sr
    else:
        # Create a temporary file without automatic deletion
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            temp_path = tmp.name  # Save the path

        # Write the audio to the temporary file
        audio = mp.VideoFileClip(video_or_wav_path).audio
        audio.write_audiofile(temp_path, fps=sr_target, verbose=False, logger=None)

        # Load the file then delete it
        y, sr = librosa.load(temp_path, sr=sr_target, mono=True)
        try:
            os.unlink(temp_path)
        except PermissionError:
            print(f"⚠️ Cannot delete {temp_path}, file locked.")
        return y, sr

def normalize_signal(y, win_size=1024):
    # Local centering (sliding window)
    y_mean = signal.convolve(y, np.ones(win_size)/win_size, mode='same')
    y_centered = y - y_mean
    y_std = np.sqrt(signal.convolve(y_centered**2, np.ones(win_size)/win_size, mode='same')) + 1e-8
    return y_centered / y_std

def bandpass_filter(y, sr, low=200, high=2000):
    # Typical bandpass filtering for speech
    sos = signal.butter(4, [low, high], btype='bandpass', fs=sr, output='sos')
    return signal.sosfilt(sos, y)

def estimate_offset_mmcc_not_limited(y1, y2, sr, win_size=1024):
    # Step 1: filtering (optional but recommended)
    y1 = bandpass_filter(y1, sr)
    y2 = bandpass_filter(y2, sr)

    # Step 2: local normalization
    y1 = normalize_signal(y1, win_size=win_size)
    y2 = normalize_signal(y2, win_size=win_size)

    # Step 3: cross-correlation
    corr = signal.correlate(y1, y2, mode='valid')
    lags = signal.correlation_lags(len(y1), len(y2), mode='valid')

    # Step 4: find the maximum lag
    lag = lags[np.argmax(corr)]
    offset = lag / sr
    return offset

def estimate_offset_mmcc(y1, y2, sr, win_size=1024, max_offset_sec=1.5):
    # Step 1: filtering
    y1 = bandpass_filter(y1, sr)
    y2 = bandpass_filter(y2, sr)

    # Step 2: local normalization
    y1 = normalize_signal(y1, win_size=win_size)
    y2 = normalize_signal(y2, win_size=win_size)

    # Step 3: cross-correlation
    corr = signal.correlate(y1, y2, mode='valid')
    lags = signal.correlation_lags(len(y1), len(y2), mode='valid')

    # Step 4: restrict lags around 0 (±max_offset_sec)
    max_lag = int(max_offset_sec * sr)
    mask = (lags >= -max_lag) & (lags <= max_lag)

    lags_limited = lags[mask]
    corr_limited = corr[mask]

    # Step 5: optimal lag
    lag = lags_limited[np.argmax(corr_limited)]
    offset = lag / sr
    return offset

def estimate_offset_mmcc_visual(y1, y2, sr, win_size=1024, max_lag_sec=5):
    # Speech-band filtering
    y1_filt = bandpass_filter(y1, sr)
    y2_filt = bandpass_filter(y2, sr)

    # Local normalization
    y1_norm = normalize_signal(y1_filt, win_size)
    y2_norm = normalize_signal(y2_filt, win_size)

    # Limited cross-correlation
    max_lag = int(max_lag_sec * sr)
    corr = signal.correlate(y1_norm, y2_norm, mode='valid')
    lags = signal.correlation_lags(len(y1_norm), len(y2_norm), mode='valid')

    # Restrict to lags ±max_lag
    valid_idx = np.abs(lags) <= max_lag
    corr = corr[valid_idx]
    lags = lags[valid_idx]

    # Compute the offset
    lag_samples = lags[np.argmax(corr)]
    offset_sec = lag_samples / sr

    # Display
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)

    times = np.arange(len(y1)) / sr
    axes[0].plot(times, y1_norm, label='Signal 1 (normalized)')
    axes[0].plot(times, y2_norm[:len(y1)], label='Signal 2 (normalized)', alpha=0.7)
    axes[0].set_title("Normalized signals")
    axes[0].legend()

    lag_times = lags / sr
    axes[1].plot(lag_times, corr)
    axes[1].axvline(offset_sec, color='red', linestyle='--', label=f'Estimated offset: {offset_sec:.3f} s')
    axes[1].set_title("Cross-correlation (MMCC)")
    axes[1].set_xlabel("Offset (s)")
    axes[1].legend()

    # Zoom on the region around the peak
    idx_peak = np.argmax(corr)
    zoom_range = 100
    axes[2].plot(lag_times[idx_peak-zoom_range:idx_peak+zoom_range],
                 corr[idx_peak-zoom_range:idx_peak+zoom_range])
    axes[2].axvline(offset_sec, color='red', linestyle='--')
    axes[2].set_title("Zoom around the correlation peak")
    axes[2].set_xlabel("Offset (s)")

    plt.tight_layout()
    plt.show()

    return offset_sec

# Offset from the envelope
def compute_envelope_energy(y, sr, frame_length=2048, hop_length=256):
    # Compute the energy envelope
    energy = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(energy)), sr=sr, hop_length=hop_length)
    return energy, times

def estimate_offset_from_envelopes(y1, y2, sr):
    env1, t1 = compute_envelope_energy(y1, sr)
    env2, t2 = compute_envelope_energy(y2, sr)

    # Center and scale for a robust correlation
    env1 = (env1 - np.mean(env1)) / (np.std(env1) + 1e-8)
    env2 = (env2 - np.mean(env2)) / (np.std(env2) + 1e-8)

    corr = signal.correlate(env1, env2, mode='full')
    lags = signal.correlation_lags(len(env1), len(env2), mode='full')
    lag = lags[np.argmax(corr)]

    offset_sec = lag * (t1[1] - t1[0])  # Duration of one time step
    return offset_sec

# 100-3000 filtering
def preprocess_audio_for_alignment(y, sr):
    # Typical vocal band: 100 Hz – 3000 Hz
    sos = signal.butter(4, [100, 3000], btype='band', fs=sr, output='sos')
    y_filtered = signal.sosfilt(sos, y)
    y_normalized = (y_filtered - np.mean(y_filtered)) / (np.std(y_filtered) + 1e-8)
    return y_normalized

def estimate_audio_offset(y1, y2, sr):
    y1_filt = preprocess_audio_for_alignment(y1, sr)
    y2_filt = preprocess_audio_for_alignment(y2, sr)

    corr = signal.correlate(y1_filt, y2_filt, mode='full')
    lags = signal.correlation_lags(len(y1_filt), len(y2_filt), mode='full')
    lag = lags[np.argmax(corr)]
    offset_sec = lag / sr
    return offset_sec

# Direct estimation
# def estimate_audio_offset(y1, y2, sr):
    # corr = np.correlate(y1, y2, mode='full')
    # lag = np.argmax(corr) - len(y2) + 1
    # return lag / sr  # in seconds

def align_signals(y1, y2, sr, offset_sec):
    """
    Align y2 onto y1 (reference), taking the estimated offset into account.
    - y1 is never modified on the left (it is the reference)
    - y2 is shifted by left padding (if late) or truncation (if early)
    - Right padding if needed to equalize durations
    """

    offset_samples = int(round(offset_sec * sr))

    if offset_samples > 0:
        # y2 is late → insert zeros at the beginning of y2
        y2_aligned = np.pad(y2, (offset_samples, 0))
    elif offset_samples < 0:
        # y2 is early → cut the beginning of y2
        y2_aligned = y2[-offset_samples:] if -offset_samples < len(y2) else np.array([])
    else:
        # No offset
        y2_aligned = y2

    # Right padding of y1 or y2 to equalize lengths
    len_diff = len(y1) - len(y2_aligned)
    if len_diff > 0:
        # y2 is too short
        y2_aligned = np.pad(y2_aligned, (0, len_diff))
    elif len_diff < 0:
        # y2 is too long
        y2_aligned = y2_aligned[:len(y1)]

    y1_aligned = y1  # Keep y1 as is

    return y1_aligned, y2_aligned

#########################################
# inspired by animelaudio3.py
#########################################

def slow_down_array_librosa(y, sr, factor=4.0):
    """Slow down a numpy audio signal with a phase vocoder"""
    D = librosa.stft(y)
    D_slow = librosa.phase_vocoder(D, rate=1/factor, hop_length=512)
    y_slow = librosa.istft(D_slow, hop_length=512)
    return y_slow

# === Stereo creation ===

def extract_audio_from_video(video_path, output_wav):
    audio = AudioFileClip(video_path)
    audio.write_audiofile(output_wav)
    print(f"✅ Audio extracted: {output_wav}")

def create_stereo_audio(y_ref_slow, y_irm_slow, sr, output_wav):

    # Align lengths (truncate or zero-pad IRM)
    min_len = min(len(y_ref_slow), len(y_irm_slow))
    y_ref_slow = y_ref_slow[:min_len]
    y_irm_slow = y_irm_slow[:min_len]

    stereo = np.stack([y_ref_slow, y_irm_slow], axis=1)
    sf.write(output_wav, stereo, sr)
    print(f"✅ EMA/IRM stereo audio saved: {output_wav}")

#########################################
# From slowirm2.py
#########################################

def interpolate_frames_linear(frames, factor=4):
    """
    Slow down a frame sequence by interpolating between the original frames.
    """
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
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'XVID')  # or 'MJPG' for broad compatibility
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    for f in frames:
        out.write(f)
    out.release()

###############################################################
# MP4 output
###############################################################

def shift_video(video_path, offset_seconds, output_path, slow_factor=4.0, fps=None):
    """
    Time-shift a video according to an audio offset multiplied by the slowdown factor.
    """
    # Load the video
    clip = VideoFileClip(video_path)
    video_duration = clip.duration

    # Shift to apply
    shift_time = slow_factor * offset_seconds  # e.g. 4 × 2 = 8 s

    if fps is None:
        fps = clip.fps

    if shift_time > 0:
        # Forward shift: remove the first seconds
        if shift_time >= video_duration:
            raise ValueError("Offset too large, the video would be entirely removed.")
        clip_shifted = clip.subclip(shift_time)
    elif shift_time < 0:
        # Backward shift: add black padding
        padding_duration = abs(shift_time)
        w, h = clip.size
        black = ColorClip(size=(w, h), color=(0, 0, 0), duration=padding_duration)
        black = black.set_fps(fps)
        clip_shifted = concatenate_videoclips([black, clip])
    else:
        # No shift
        clip_shifted = clip

    # Save the realigned video
    clip_shifted.write_videofile(output_path, codec="libx264", fps=fps)
    print(f"✅ Realigned video saved: {output_path}")

def shift_video_to_avi(video_path, offset_seconds, output_path_avi, slow_factor=4.0, fps=None):
    """
    Time-shift a video according to an audio offset multiplied by the slowdown factor.
    Output in .avi format.
    """
    clip = VideoFileClip(video_path)
    video_duration = clip.duration

    shift_time = slow_factor * offset_seconds

    if fps is None:
        fps = clip.fps

    if shift_time > 0:
        if shift_time >= video_duration:
            raise ValueError("Offset too large, the video would be entirely removed.")
        clip_shifted = clip.subclip(shift_time)
    elif shift_time < 0:
        padding_duration = abs(shift_time)
        w, h = clip.size
        black = ColorClip(size=(w, h), color=(0, 0, 0), duration=padding_duration).set_fps(fps)
        clip_shifted = concatenate_videoclips([black, clip])
    else:
        clip_shifted = clip

    # ✳️ Export to .avi with a compatible codec
    clip_shifted.write_videofile(
        output_path_avi,
        codec='png',         # or 'libx264rgb', but 'png' is safer for AVI
        fps=fps,
        audio=False,
        preset='ultrafast'
    )
    print(f"✅ Realigned video exported in AVI format: {output_path_avi}")

def mux_video_with_stereo_audio(video_path, stereo_wav, output_path):
    video = VideoFileClip(video_path)
    audio = AudioFileClip(stereo_wav).subclip(0, video.duration)
    video_with_audio = video.set_audio(audio)
    video_with_audio.write_videofile(
        output_path,
        codec="libx264",
        audio_codec="aac",
        fps=video.fps
    )
    print(f"✅ Final video exported: {output_path}")


temp_files = [
    "ema_slow.wav",
    "stereo_slow.wav",
    "irm_aligned.avi",
    "interpolated_slowmotion.avi",
    # Add here all the temporary files used
]
# === Configuration (CLI / environment variables; see common/usc.py) ===
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.usc import usc_dir

_p = argparse.ArgumentParser(
    description="MRI video / EMA audio association: slowdown, realignment, stereo and comparison edit.")
_p.add_argument("--usc-timit-root", default=None)
_p.add_argument("--speaker", default="M1")
_p.add_argument("--name", default="m1_226_230", help="File suffix (e.g. m1_226_230)")
_p.add_argument("--video-ref", default="audio_video11.mp4", help="Reference video (with audio)")
_p.add_argument("--input-avi", default="testvideowarp.avi", help="Input warped MRI video")
_a, _ = _p.parse_known_args()

# === Audio extraction ===
name = _a.name
y_ref, _ = extract_audio_as_array(usc_dir("ema_wav", speaker=_a.speaker, cli_root=_a.usc_timit_root) / f"usctimit_ema_{name}.wav")

# === Offset estimation ===
offset = 0 #  estimate_offset_mmcc(y_ref, y_irm, sr_ref)
print(f"Estimated offset: {offset:.3f} seconds")

# Slow down the MRI (see slowirm.py)
# === Main ===
input_avi = _a.input_avi

output_avi = "interpolated_slowmotion.avi"
original_fps = 23.18
slowdown_factor = 4
new_duration_fps = original_fps  # keep the same FPS, duration ×4
output_realigned = "irm_aligned.avi"

# 1. Read the original frames
frames = read_all_frames(input_avi)

# 2. Interpolate to slow down the video
slow_frames = interpolate_frames_linear(frames, factor=slowdown_factor)

# 3. Save the video without audio
write_video(slow_frames, output_avi, fps=new_duration_fps)

# Realignment of the MRI video and saving
shift_video_to_avi(output_avi, offset_seconds=-offset, output_path_avi=output_realigned, slow_factor=4.0)

#########################################
# From associerIRM2.py
#########################################

# === PARAMETERS ===
video_ref_path = _a.video_ref
video_irm_path = output_realigned  # "interpolated_slowmotion.avi"  # or .mp4
# output_path = "video_comparative_final3.mp4"

# === VIDEO LOADING ===
ref_clip = mp.VideoFileClip(video_ref_path)
irm_clip = mp.VideoFileClip(video_irm_path)

# === MRI VIDEO PROCESSING ===
# 1. Horizontal flip
irm_clip_flipped = mirror_x(irm_clip)

# 2. Scale the MRI to get the same height as the reference video
irm_resized = resize(irm_clip_flipped, height=ref_clip.h)

# === ALIGN VIDEO DURATIONS ===
min_duration = min(ref_clip.duration, irm_resized.duration)
ref_clip = ref_clip.subclip(0, min_duration)
irm_resized = irm_resized.subclip(0, min_duration)

# === HORIZONTAL COMBINATION ===
combined_clip = mp.clips_array([[ref_clip, irm_resized]])

# 2. Slow down y_irm_aligned, generate stereo
target_sr = 44100  # For mixing with y_ref_slow
irm_sr = 16000     # Original MRI sample rate

# === 1. Load y_ref_slow (extracted from the slowed .wav)
# 1. Extract the slowed EMA audio
extract_audio_from_video(video_ref_path, "ema_slow.wav")
y_ref_slow, _ = librosa.load("ema_slow.wav", sr=None)

# === 2. Slow down y_irm_aligned
# === Realignment ===
# y_irm_resampled = librosa.resample(y_irm, orig_sr=irm_sr, target_sr=target_sr)
# y_irm_slow = librosa.effects.time_stretch(y_irm_resampled, rate=1/slowdown_facto#r)
# y_ref_slow, y_irm_aligned = align_signals(y_ref_slow, y_irm_slow, target_sr, 4*offset)

# === 5. Create stereo and save
stereo = np.stack([y_ref_slow, y_ref_slow], axis=-1) # np.stack([y_ref_slow, y_irm_aligned], axis=-1)
sf.write("stereo_slow.wav", stereo, samplerate=target_sr)

# # === FINAL STEREO AUDIO ADDITION ===

# # Load the audio
stereo_audio = AudioFileClip("stereo_slow.wav")

# # Compute the required padding
# silence_duration = min_duration - stereo_audio.duration

# # Create a silent stereo clip of that duration
# silence = AudioClip(lambda t: np.array([0.0, 0.0]), duration=silence_duration, fps=stereo_audio.fps)

# # Merge with the audio
# stereo_audio_padded = concatenate_audioclips([stereo_audio, silence])

# # # Truncate or extend the audio to the video duration
# # if stereo_audio.duration < min_duration:
    # # # Pad with silence
    # # silence = mp.AudioClip(lambda t: np.zeros((len(t), 2)), duration=(min_duration - stereo_audio.duration), fps=stereo_audio.fps)
    # # stereo_audio = mp.concatenate_audioclips([stereo_audio, silence])
# # else:
    # # stereo_audio = stereo_audio.subclip(0, min_duration)

# Associate with the video
combined_clip = combined_clip.set_audio(stereo_audio)

# === FINAL FILE EXPORT ===
combined_clip.write_videofile(
    "video_comparative_final_stereo4.mp4",
    codec="libx264",
    audio_codec="aac",
    fps=ref_clip.fps
)

ref_clip.close()
irm_clip.close()
irm_clip_flipped.close()
irm_resized.close()
combined_clip.close()
stereo_audio.close()

for file in temp_files:
    if os.path.exists(file):
        os.remove(file)
        print(f"Temporary file deleted: {file}")
    else:
        print(f"File not found (already deleted?): {file}")
