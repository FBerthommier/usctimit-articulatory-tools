# video_frame_analysis.py
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

def analyze_video_frames(video_path, video_name):
    """Detailed analysis of a video"""
    video_path = Path(video_path)

    if not video_path.exists():
        print(f"❌ The file {video_path} does not exist")
        return None

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"❌ Cannot open the video {video_path}")
        return None

    # Basic properties
    frame_count_property = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Count the frames manually
    frame_count_actual = 0
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count_actual += 1
        frames.append(frame)
    
    cap.release()
    
    duration = frame_count_actual / fps if fps > 0 else 0
    
    print(f"📊 {video_name} ({video_path.name}):")
    print(f"   - Frames (OpenCV property): {frame_count_property}")
    print(f"   - Frames (counted manually): {frame_count_actual}")
    print(f"   - FPS: {fps:.2f}")
    print(f"   - Resolution: {width}x{height}")
    print(f"   - Duration: {duration:.2f} seconds")
    print(f"   - File size: {video_path.stat().st_size / (1024*1024):.2f} MB")
    
    return {
        'frame_count': frame_count_actual,
        'fps': fps,
        'duration': duration,
        'width': width,
        'height': height,
        'frames': frames
    }

def analyze_dtw_path(dtw_path):
    """DTW path analysis"""
    dtw_data = np.load(dtw_path)
    print(f"📈 DTW path analysis ({dtw_path.name}):")
    print(f"   - Number of points: {len(dtw_data)}")
    print(f"   - Reference index min/max: {dtw_data[:,0].min():.0f} / {dtw_data[:,0].max():.0f}")
    print(f"   - Target index min/max: {dtw_data[:,1].min():.0f} / {dtw_data[:,1].max():.0f}")
    print(f"   - Reference duration (samples): {dtw_data[:,0].max() - dtw_data[:,0].min():.0f}")
    print(f"   - Target duration (samples): {dtw_data[:,1].max() - dtw_data[:,1].min():.0f}")
    
    return dtw_data

if __name__ == "__main__":
    # File paths (configurable)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from common.usc import outputs_dir

    import argparse

    _p = argparse.ArgumentParser(description="Check of the video durations / DTW path.")
    _p.add_argument("--outputs-dir", default=None)
    _p.add_argument("--stem", default="usctimit_mri_f5_001_005")
    _a, _ = _p.parse_known_args()

    base_path = outputs_dir(_a.outputs_dir) / "inversion"
    input_video = base_path / f"{_a.stem}.avi"
    output_video = base_path / f"{_a.stem}_aligned_arcresample.avi"

    dtw_path = base_path / f"{_a.stem}_dtw_path.npy"
    
    print("="*60)
    print("FULL ANALYSIS OF THE VIDEOS AND THE DTW PATH")
    print("="*60)

    # Analyze the input video
    input_info = analyze_video_frames(input_video, "Input video")

    print("-" * 40)

    # Analyze the output video
    output_info = analyze_video_frames(output_video, "Output video")

    print("-" * 40)

    # Analyze the DTW path
    dtw_data = analyze_dtw_path(dtw_path)

    print("="*60)
    print("COMPARATIVE ANALYSIS")
    print("="*60)

    if input_info and output_info:
        print(f"📋 Video comparison:")
        print(f"   - Input vs output frames: {input_info['frame_count']} → {output_info['frame_count']}")
        print(f"   - Frame difference: {abs(input_info['frame_count'] - output_info['frame_count'])}")
        print(f"   - Frame ratio: {output_info['frame_count']/input_info['frame_count']:.3f}")
        print(f"   - Input vs output duration: {input_info['duration']:.2f}s → {output_info['duration']:.2f}s")

        if input_info['frame_count'] == output_info['frame_count']:
            print("   - ⚠️  Same number of frames - This explains why the duration seems identical")
            print("   - 📝 Likely reason: Your code keeps the same number of frames as the input video")
            print("   - 💡 Solution: Modify the code to adjust the number of frames according to the DTW path")

    print("\n" + "="*60)
    print("RECOMMENDATIONS")
    print("="*60)
    print("1. Check that your DTW code correctly adjusts the number of frames")
    print("2. Make sure the DTW path is correctly interpreted")
    print("3. Check the sampling frequencies of the EMG signals")
    print("4. Adjust the code so that the number of output frames matches the reference signal duration")
    
    # Visualization of the DTW path
    plt.figure(figsize=(10, 6))
    plt.plot(dtw_data[:,0], dtw_data[:,1], 'b-', alpha=0.7)
    plt.xlabel('Reference index (EMG ref)')
    plt.ylabel('Target index (EMG mri)')
    plt.title('DTW path between the EMG signals')
    plt.grid(True)

    # Add the diagonal for reference
    max_val = max(dtw_data[:,0].max(), dtw_data[:,1].max())
    plt.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='Diagonal (equality)')
    plt.legend()
    
    plt.tight_layout()
    plt.show()