import cv2
import numpy as np
import os
import librosa
from moviepy.editor import VideoFileClip
import tempfile

def combine_videos_side_by_side(video1_path, video2_path):
    """
    Combine two videos side by side into a new video.
    """
    # Open both videos
    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)

    # Check that the videos are open
    if not cap1.isOpened() or not cap2.isOpened():
        print("❌ Error: Cannot open one of the video files")
        return

    # Get video properties
    fps = cap1.get(cv2.CAP_PROP_FPS)
    width1 = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
    height1 = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width2 = int(cap2.get(cv2.CAP_PROP_FRAME_WIDTH))
    height2 = int(cap2.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Determine the common height (the largest of the two)
    common_height = max(height1, height2)

    # Compute new dimensions preserving aspect ratio
    new_width1 = int(width1 * common_height / height1)
    new_width2 = int(width2 * common_height / height2)

    # Create the video writer
    total_width = new_width1 + new_width2

    frames_combined = []
    frame_count = 0
    while True:
        # Read frames from both videos
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()

        # Check whether one of the videos has ended
        if not ret1 or not ret2:
            break

        # Resize frames to the common height preserving aspect ratio
        frame1_resized = cv2.resize(frame1, (new_width1, common_height))
        frame2_resized = cv2.resize(frame2, (new_width2, common_height))

        # Combine side by side
        combined = np.hstack((frame1_resized, frame2_resized))

        frames_combined.append(combined)

        frame_count += 1
        if frame_count % 50 == 0:
            print(f"Processing frame {frame_count}")
        frame_count += 1

    # Release resources
    cap1.release()
    cap2.release()

    print(f"→ Total number of frames: {frame_count}")
    print(f"→ Dimensions: {total_width}x{common_height}")
    print(f"→ FPS: {fps}")
    return frames_combined, fps

def extract_audio(video_path):
    """Extract the audio from a video and return the audio signal and sample rate"""
    # Create a temporary file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        temp_audio_path = tmp.name

    # Extract the audio with moviepy
    video_clip = VideoFileClip(video_path)
    audio_clip = video_clip.audio
    audio_clip.write_audiofile(temp_audio_path, logger=None)

    # Load the audio with librosa
    y, sr = librosa.load(temp_audio_path, sr=None, mono=True)

    # Clean up
    video_clip.close()
    audio_clip.close()
    os.unlink(temp_audio_path)

    print(f"✅ Audio extracted - Duration: {len(y)/sr:.2f}s")
    return y, sr

def create_video_with_audio(frames, fps, audio_signal, sample_rate, output_path):
    """Create a video from the frames and add the audio.

    Frames are written with OpenCV and the audio muxed with ffmpeg directly
    (moviepy write_videofile is broken under Python 3.14 / decorator 5.x,
    same fix as video_ema_irm)."""
    import tempfile
    import soundfile as sf

    # Compute durations
    audio_duration = len(audio_signal) / sample_rate
    video_duration = len(frames) / fps
    print(f"Audio duration: {audio_duration:.2f}s, Video duration: {video_duration:.2f}s")

    # Adjust the audio to the video duration
    if audio_duration > video_duration:
        print("Truncating audio to match the video")
        audio_signal = audio_signal[:int(video_duration * sample_rate)]
    elif audio_duration < video_duration:
        print("Adding silence to match the video")
        silence = np.zeros(int((video_duration - audio_duration) * sample_rate))
        audio_signal = np.concatenate([audio_signal, silence])

    with tempfile.TemporaryDirectory() as tmp:
        silent_avi = os.path.join(tmp, "silent.avi")
        audio_wav = os.path.join(tmp, "audio.wav")

        h, w = frames[0].shape[:2]
        writer = cv2.VideoWriter(silent_avi, cv2.VideoWriter_fourcc(*"XVID"),
                                 fps, (w, h))
        for f in frames:
            writer.write(f)
        writer.release()

        sf.write(audio_wav, audio_signal, sample_rate)

        print("Encoding the final video...")
        import subprocess
        from common.usc import find_ffmpeg
        subprocess.run([find_ffmpeg(), "-y", "-v", "error",
                        "-i", silent_avi, "-i", audio_wav,
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
                        "-shortest", output_path], check=True)

    print(f"✅ Final video with audio created: {output_path}")

# Video paths (configurable)
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

_p = argparse.ArgumentParser(
    description="Put the DTW-warped video and the interpolated MRI video side by side, with audio.")
_p.add_argument("--video-dtw", default="testvideowarp.avi", help="Video produced by the DTW")
_p.add_argument("--video-irm", default="interpolated_slowmotion.avi", help="Interpolated MRI video")
_p.add_argument("--output-video", default="comparaison_cote_a_cote.avi")
_a, _ = _p.parse_known_args()

video_dtw = _a.video_dtw  # Video produced by the DTW
video_irm = _a.video_irm  # Interpolated MRI video
output_video = _a.output_video

# =================================================================
# Main processing
# =================================================================
try:
    print("Starting processing...")

    # 1. Combine the videos side by side
    print("\nCombining videos side by side...")
    combined_frames, fps = combine_videos_side_by_side(video_dtw, video_irm)

    # 2. Extract the audio from the DTW video
    print("\nExtracting audio...")
    audio_signal, sample_rate = extract_audio(video_dtw)

    # 3. Create the final video with audio
    print("\nCreating the final video...")
    create_video_with_audio(combined_frames, fps, audio_signal, sample_rate, output_video)

    print("\n✅ Processing completed successfully!")

except Exception as e:
    print(f"\n❌ Error: {str(e)}")
    import traceback
    traceback.print_exc()

# Combine the videos
# combine_videos_side_by_side(video_dtw, video_irm, output_video)

# Before
# fourcc = cv2.VideoWriter_fourcc(*'XVID')
# output_video = "comparaison.mp4"
# After
# fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # or 'avc1' for H.264
# output_video = "comparaison.mp4"
