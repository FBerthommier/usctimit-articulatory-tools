import cv2
import numpy as np
import scipy.io
import moviepy.editor as mp
import json
from sklearn.decomposition import PCA
from scipy.signal import butter, filtfilt, lfilter
import csv


# --- Butterworth low-pass filter + filtfilt ---
# def lowpass_filter(data, cutoff=25.0, fs=100.0, order=2): # order=4
def lowpass_filter(data, cutoff=16.0, fs=100.0, order=2): # order=4
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data, axis=0) # the lfilter function also works well

def load_usctimit_channels(mat_path, cutoff=8.0):
    mat = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    ema_key = [k for k in mat.keys() if not k.startswith("__")][0]
    ema_struct = mat[ema_key]

    channel_dict = {}
    srate = None

    for i in range(len(ema_struct)):
        name = str(ema_struct[i].NAME)
        if name != 'AUDIO':
            srate = float(ema_struct[i].SRATE)  # normally 100 Hz
            signal = np.array(ema_struct[i].SIGNAL)[:, :2]  # x,y
            # filtering
            signal = lowpass_filter(signal, cutoff=cutoff, fs=srate)
            channel_dict[name] = signal

    return channel_dict

def load_npy_channels(npy_path, cutoff=8.0, fs=100.0):
    """
    Load a .npy file containing 'ema_blocks' and apply a low-pass filter.
    """
    ema_dict = np.load(npy_path, allow_pickle=True).item()['ema_blocks']
    channel_dict = {}
    for k, v in ema_dict.items():
        sig = np.asarray(v)
        if sig.ndim == 2 and sig.shape[1] >= 2:
            sig = sig[:, :2]
            sig = lowpass_filter(sig, cutoff=cutoff, fs=fs)
            channel_dict[k] = sig
        else:
            channel_dict[k] = v
    return channel_dict

def extract_phoneme_labels_per_frame(trans_path, n_frames, srate):
    labels = [''] * n_frames
    with open(trans_path, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 3:
                continue
            try:
                start_idx = int(float(row[0]) * srate)
                end_idx = min(int(float(row[1]) * srate), n_frames)
                label = row[2].strip()
                for i in range(start_idx, end_idx):
                    labels[i] = label
            except:
                continue
    return labels
    
def overlay_ema_on_irm(irm_path, ema_data, out_path, dtwbool, trans_path,
                       scale_tongue=(2.5, -2.75), offset_tongue=(1200, 100),
                       scale_jawlip=(2.0, -3.0), offset_jawlip=(1150, 120),
                       radius=4, normal_brightness=1.0, sil_brightness=0.3,
                       fps=None):
    """
    Overlays the EMA trajectories on the MRI video,
    with reduced brightness during silent segments ('sil', etc.).
    """

    cap = cv2.VideoCapture(irm_path)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    if fps is None:
        fps = fps_in

    # Load EMA
    if dtwbool:
        channel_dict = load_usctimit_channels(ema_data, cutoff=8.0)
    else:
        channel_dict = load_npy_channels(ema_data, cutoff=8.0, fs=100.0)

    names = ['TT', 'TD', 'TB', 'JAW', 'UL', 'LL']
    datas = [np.asarray(channel_dict[n]) if n in channel_dict else None for n in names]

    # Read phonetic labels
    labels = extract_phoneme_labels_per_frame(trans_path, n_frames, srate=100.0)

    # Prepare the output video
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    # List of labels considered as silence
    silence_labels = {'sil', 'sp'} # {'', 'sil', 'sp', 'pau', '<s>', '</s>', 'silb', 'sile', 'h#', '#h', 'bgsil'}

    f = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Phonetic label for this frame
        label = labels[f].strip().lower() if f < len(labels) else ''
        is_silence = any(s in label for s in silence_labels)
        brightness = sil_brightness if is_silence else normal_brightness
        color = (0, int(255 * brightness), 0)  # green modulated by brightness

        # Draw the EMA points
        for i, data in enumerate(datas):
            if data is None:
                continue
            idx = f % len(data)
            x_e, y_e = data[idx]

            if i <= 2:  # TT, TD, TB
                sx, sy = scale_tongue
                ox, oy = offset_tongue
            else:       # JAW, UL, LL
                sx, sy = scale_jawlip
                ox, oy = offset_jawlip

            x_px = int(x_e * sx + ox)
            y_px = int(y_e * sy + oy)
            cv2.circle(frame, (x_px, y_px), radius, color, -1)

        out.write(frame)
        f += 1

    cap.release()
    out.release()
    print(f"✅ Video generated with overlaid EMA: {out_path}")

def load_pca_objects(filename):
    with open(filename, 'r') as f:
        pca_dict = json.load(f)
    pca_objects = {}
    for param, data in pca_dict.items():
        pca = PCA(n_components=2)
        pca.mean_ = np.array(data['mean'])
        pca.components_ = np.array(data['components'])
        pca.explained_variance_ = np.array(data['explained_variance'])
        pca_objects[param] = pca
    return pca_objects


def transform_with_pca(pca_obj, point, k=2):
    point = np.asarray(point)
    centered = point - pca_obj.mean_
    proj = pca_obj.components_ @ centered
    phase = np.arctan2(proj[1], proj[0])
    u = np.array([np.cos(phase), np.sin(phase)])
    scaled_u = u * np.sqrt(pca_obj.explained_variance_) * k
    return pca_obj.components_.T @ scaled_u + pca_obj.mean_

def overlay_ema_with_moving_points(irm_path, ema_data, out_path, pca_objects,
                                   DTWIRM, scale=(3.0, -3.5), offset=(1200, 50),
                                   fps=None):
    """
    Overlays EMA points projected onto fixed PCA ellipses on an MRI video.

    The complete trajectories are not displayed.
    """
    # Load MRI video
    cap = cv2.VideoCapture(irm_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open the MRI video: {irm_path}")

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps is None:
        fps = fps_in

    # Load EMA
    # if DTWIRM:
        # channel_dict = load_usctimit_channels(ema_data)
    # else:
        # channel_dict = np.load(ema_data, allow_pickle=True).item()['ema_blocks']
        
    if dtwbool:
        channel_dict = load_usctimit_channels(ema_data, cutoff=8.0)
    else:
        channel_dict = load_npy_channels(ema_data, cutoff=8.0, fs=100.0)

    names = ['TT','TD','TB','JAW','UL','LL']
    datas = []
    proj_pts_all = []
    ellipses = []

    # Prepare fixed ellipses and projected points
    for i, n in enumerate(names):
        if n in channel_dict:
            data = np.asarray(channel_dict[n])
            if len(data) == 0:
                datas.append(None)
                proj_pts_all.append(None)
                ellipses.append(None)
                continue
            datas.append(data)

            if n in pca_objects:
                pca = pca_objects[n]
                # Ellipse dimensions
                width_e  = int(4 * np.sqrt(pca.explained_variance_[0]) * abs(scale[0]))
                height_e = int(4 * np.sqrt(pca.explained_variance_[1]) * abs(scale[1]))
                # Principal angle
                angle = np.degrees(np.arctan2(pca.components_[0,1], pca.components_[0,0]))
                # Flip if scale[1] < 0 (flip around the Y axis)
                if scale[1] < 0:
                    angle = -angle
                # Center after scale + offset
                cx = int(pca.mean_[0] * scale[0] + offset[0])
                cy = int(pca.mean_[1] * scale[1] + offset[1])
                ellipses.append((cx, cy, width_e//2, height_e//2, angle))
                # Projected points (they also undergo the scale and offset)
                proj_pts = np.array([transform_with_pca(pca, pt, 2) for pt in data])
                proj_pts_all.append(proj_pts)

            # if n in pca_objects:
                # pca = pca_objects[n]
                # # Fixed ellipse
                # width_e = int(4*np.sqrt(pca.explained_variance_[0])*scale[0])
                # height_e = int(4*np.sqrt(pca.explained_variance_[1])*abs(scale[1]))
                # angle = np.degrees(np.arctan2(pca.components_[0,1], pca.components_[0,0]))
                # cx = int(pca.mean_[0]*scale[0] + offset[0])
                # cy = int(pca.mean_[1]*scale[1] + offset[1])
                # ellipses.append((cx, cy, width_e//2, height_e//2, angle))
                # # Points projected around the ellipse
                # proj_pts = np.array([transform_with_pca(pca, pt, 2) for pt in data])
                # proj_pts_all.append(proj_pts)
            else:
                ellipses.append(None)
                proj_pts_all.append(data)
        else:
            datas.append(None)
            proj_pts_all.append(None)
            ellipses.append(None)

    # Initialize VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    if not out.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter for {out_path}")

    colors = [(0,0,255),(0,255,0),(255,0,0),
              (0,255,255),(255,0,255),(255,255,0)]

    frames_written = 0
    for f in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            break

        for i, proj_pts in enumerate(proj_pts_all):
            if proj_pts is None or len(proj_pts) == 0:
                continue

            # Draw the fixed ellipse
            e = ellipses[i]
            if e is not None:
                cx, cy, w, h, angle = e
                cv2.ellipse(frame, (cx, cy), (w, h), angle, 0, 360, (0,0,255), 1)

            # Draw the moving point around the ellipse
            idx = f % len(proj_pts)
            x, y = proj_pts[idx]
            x_px = int(x*scale[0] + offset[0])
            y_px = int(y*scale[1] + offset[1])
            cv2.circle(frame, (x_px, y_px), 5, colors[i], -1)

        out.write(frame)
        frames_written += 1

    cap.release()
    out.release()

    if frames_written == 0:
        raise RuntimeError(f"No frame written to {out_path}, check the inputs.")
    else:
        print(f"✅ Video generated with fixed ellipses and moving EMA points: {out_path}")
        print(f"{frames_written}/{n_frames} frames written.")

DTWIRM = 1
# Example call (paths configurable via CLI / environment variables)
import sys
import argparse
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from common.usc import outputs_dir, usc_dir

_p = argparse.ArgumentParser(description="EMA superposition on MRI video (ellipses + moving points).")
_p.add_argument("--usc-timit-root", default=None)
_p.add_argument("--speaker", default="F1")
_p.add_argument("--outputs-dir", default=None)
_p.add_argument("--stem", default="usctimit_ema_f1_186_190",
                help="Common prefix of the EMA (mat/trans) and video files")
_args, _ = _p.parse_known_args()

_vid = outputs_dir(_args.outputs_dir) / "video" / f"{_args.speaker}ctw"
if DTWIRM:
    irm_path = _vid / "EMA2IRMdtw" / f"{_args.stem}_slow_EMA2IRM.mp4"
    ema_data = usc_dir("mat", speaker=_args.speaker, cli_root=_args.usc_timit_root) / f"{_args.stem}.mat"
    out_path = "essai.mp4"
else:
    irm_path = _vid / "IRM2EMAdtw" / f"{_args.stem}_slow_EMA2IRM.mp4"
    ema_data = _vid / "EMA" / f"{_args.stem}.npy"
    out_path = "essai.mp4"

if 1:
    overlay_ema_on_irm(
        irm_path,
        ema_data,
        out_path,
        DTWIRM,
        trans_path=usc_dir("trans", speaker=_args.speaker, cli_root=_args.usc_timit_root) / f"{_args.stem}.trans",
        scale_tongue=(3.5, -2.70),
        offset_tongue=(1220, 103),
        scale_jawlip=(2.5, -2.5),
        offset_jawlip=(1200, 100),
        radius=4, normal_brightness=1.0, sil_brightness=0.0,
        fps=25
    )


    
else:
    pca_file = str(_P(__file__).resolve().parent / "pca_objects_f1.json")
    pca_objects = load_pca_objects(pca_file)
    overlay_ema_with_moving_points(irm_path, ema_data, out_path, pca_objects,
                                  DTWIRM, scale=(3.0, -4.0), offset=(1200, 20), # scale=(3.0, -3.5), offset=(1200, 50) scale=(2.5, -2.5), offset=(1200, 100), #  (1200, 50) 3.0, -3.5
                                  fps=25)
                              
# Mounting the audio that cv2 cannot handle

# Load your final clip (essai.mp4 built somewhere above)
final = mp.VideoFileClip(out_path)

# Get the audio from the MRI file
irm_clip = mp.VideoFileClip(irm_path)

# Bring the audio back into the final clip
final = final.set_audio(irm_clip.audio)

# Export
final.write_videofile(
    "essai_with_audio.mp4",
    codec="libx264",
    audio_codec="aac",
    fps=final.fps,
    preset="medium"
)

                  
print("✅ Video generated with dubbed audio")