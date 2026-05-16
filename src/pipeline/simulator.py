"""Main simulation orchestrator."""

from pathlib import Path
import time
import numpy as np
from scipy.signal import fftconvolve

from src.config.loader import load_scene
from src.signals.generator import generate_source
from src.motion.trajectory import generate_trajectory
from src.room.acoustic import compute_rir
from src.spatial.binaural import process_binaural
from src.motion.doppler import apply_doppler
from src.noise import add_noise
from src.localization import create_localizer, compute_truth_doa
from src.evaluation import evaluate
from src.evaluation.metrics import angular_error
from src.evaluation.visualization import (
    plot_doa_trajectory, plot_error_histogram, plot_confusion_matrix
)
from src.evaluation.reporting import save_csv, save_evaluation_json, generate_report


def _determine_segment_count(trajectory, fs, seg_duration=0.05):
    if len(trajectory) < 2:
        return 1
    dt = 1.0 / fs
    velocities = np.linalg.norm(np.diff(trajectory, axis=0), axis=1) / dt
    avg_speed = np.mean(velocities)
    wavelength_1khz = 0.343
    max_dist = wavelength_1khz / 4
    seg_time = max_dist / max(avg_speed, 0.01)
    seg_time = max(seg_duration, min(seg_time, 0.2))
    total_time = len(trajectory) / fs
    return max(4, int(total_time / seg_time))


def _overlap_add(source_signal, trajectory, left_ear, right_ear,
                 head_center, head_radius, room_cfg, fs,
                 n_segments, hrtf_mode="analytical", head_yaw=0.0,
                 head_yaw_speed=0.0, active_head=False,
                 head_yaw_traj=None, print_progress=False):
    total_len = len(source_signal)
    segment_len = total_len // n_segments
    hop_len = segment_len
    rir_len = min(4096, fs // 20)

    out_left = np.zeros(total_len + rir_len + segment_len)
    out_right = np.zeros(total_len + rir_len + segment_len)
    raw_left = np.zeros(total_len + rir_len + segment_len)
    raw_right = np.zeros(total_len + rir_len + segment_len)

    win = np.sqrt(np.hanning(segment_len + 1)[:segment_len])

    for i in range(n_segments):
        s0 = i * hop_len
        s1 = min(s0 + segment_len, total_len)
        actual_len = s1 - s0

        seg_signal = np.zeros(segment_len)
        seg_signal[:actual_len] = source_signal[s0:s1]
        if actual_len == segment_len:
            seg_win = seg_signal * win
        else:
            w = np.sqrt(np.hanning(actual_len + 1)[:actual_len])
            seg_win = np.pad(seg_signal * w, (0, segment_len - actual_len))

        avg_pos = np.mean(trajectory[s0:s1], axis=0)

        # Time-varying head yaw (precomputed trajectory or simple formula)
        if head_yaw_traj is not None:
            mid = s0 + segment_len // 2
            yaw = np.deg2rad(head_yaw_traj[min(mid, len(head_yaw_traj)-1)])
        else:
            seg_center_s = (s0 + segment_len / 2) / fs
            yaw = head_yaw + np.deg2rad(head_yaw_speed) * seg_center_s

        rir = compute_rir(avg_pos, head_center, room_cfg, fs, rir_len=rir_len)
        conv_l = fftconvolve(seg_win, rir)
        conv_r = fftconvolve(seg_win, rir)
        c_len = min(len(conv_l), len(conv_r))
        conv_l = conv_l[:c_len]
        conv_r = conv_r[:c_len]

        raw_end = min(s0 + len(conv_l), len(raw_left))
        raw_contrib = raw_end - s0
        raw_left[s0:raw_end] += conv_l[:raw_contrib]
        raw_right[s0:raw_end] += conv_r[:raw_contrib]

        seg_l, seg_r = process_binaural(
            conv_l, conv_r,
            avg_pos, left_ear, right_ear,
            head_center, head_radius, fs,
            mode=hrtf_mode,
            head_yaw=yaw,
        )

        offset = s0
        end = min(offset + len(seg_l), len(out_left))
        contrib_len = end - offset
        out_left[offset:end] += seg_l[:contrib_len]
        out_right[offset:end] += seg_r[:contrib_len]

        if print_progress and (i + 1) % 25 == 0:
            print(f"       Segment {i+1}/{n_segments} "
                  f"pos=[{avg_pos[0]:.1f}, {avg_pos[1]:.1f}, {avg_pos[2]:.1f}]")

    trim_len = total_len
    return (out_left[:trim_len], out_right[:trim_len],
            raw_left[:trim_len], raw_right[:trim_len])


class BinauralSimulator:
    def __init__(self, scene_path):
        self.cfg = load_scene(scene_path)
        self.fs = self.cfg.output.sample_rate
        self.project_root = Path(__file__).resolve().parent.parent.parent

    def run(self):
        cfg = self.cfg
        print(f"\n{'='*60}")
        print(f"  Binaural Acoustic Simulation v3.0")
        print(f"  Scene: {cfg.name}")
        print(f"  {cfg.description}")
        print(f"{'='*60}\n")

        print(f"[1/9] Generating source signal ({cfg.source.generator})...")
        t0 = time.time()
        source_signal = generate_source(cfg.source)
        if cfg.source.sample_rate != self.fs:
            from scipy.signal import resample
            new_len = int(len(source_signal) * self.fs / cfg.source.sample_rate)
            source_signal = resample(source_signal, new_len)
        duration = len(source_signal) / self.fs
        print(f"       Duration: {duration:.2f}s, Samples: {len(source_signal)}")

        print(f"[2/9] Generating trajectory ({cfg.motion.type})...")
        trajectory = generate_trajectory(cfg.motion, duration, self.fs)
        if len(trajectory) > len(source_signal):
            trajectory = trajectory[:len(source_signal)]
        elif len(trajectory) < len(source_signal):
            source_signal = source_signal[:len(trajectory)]
        n_total = len(source_signal)
        print(f"       Points: {n_total}")

        n_segments = _determine_segment_count(trajectory, self.fs)
        seg_ms = (n_total / n_segments) / self.fs * 1000
        print(f"[3/9] Segmenting: {n_segments} segments ({seg_ms:.0f}ms each)")

        print(f"[4/9] Running room simulation + binaural processing...")
        print(f"       HRTF mode: {cfg.microphone.hrtf_mode}")
        mic = cfg.microphone
        left_ear = np.array(mic.left_ear)
        right_ear = np.array(mic.right_ear)
        head_center = np.array(mic.head_center)

        # Precompute head yaw trajectory (per-sample for smooth motion)
        total_len2 = len(source_signal)
        head_yaw_traj = np.zeros(total_len2)
        if cfg.localization.active_head:
            t_ild = 0.1; t_rot = 0.575; speed_fb = 60.0; max_track = 120.0
            src_az_world = compute_truth_doa(trajectory, head_center)
            prev_yaw = 0.0
            for k in range(total_len2):
                t = k / self.fs
                if t < t_ild:
                    y = 0.0
                elif t < t_rot:
                    y = speed_fb * (t - t_ild)
                else:
                    target = src_az_world[min(k, len(src_az_world)-1)]
                    max_step = max_track / self.fs  # per-sample
                    if target > prev_yaw + max_step:
                        y = prev_yaw + max_step
                    elif target < prev_yaw - max_step:
                        y = prev_yaw - max_step
                    else:
                        y = target
                head_yaw_traj[k] = y
                prev_yaw = y
        else:
            head_yaw_traj[:] = cfg.microphone.head_yaw_deg + cfg.motion.head_yaw_speed * np.arange(total_len2) / self.fs
        cfg._head_yaw_traj = head_yaw_traj
        yaw_rad = np.deg2rad(head_yaw_traj)
        cos_y = np.cos(yaw_rad); sin_y = np.sin(yaw_rad)
        rel_t = trajectory - head_center
        traj_local = np.column_stack([
            cos_y * rel_t[:, 0] - sin_y * rel_t[:, 1],
            sin_y * rel_t[:, 0] + cos_y * rel_t[:, 1],
            rel_t[:, 2]
        ]) + head_center
        cfg._traj_local = traj_local

        left_out, right_out, raw_left, raw_right = _overlap_add(
            source_signal, trajectory,
            left_ear, right_ear, head_center, mic.head_radius,
            cfg.room, self.fs, n_segments,
            hrtf_mode=cfg.microphone.hrtf_mode,
            head_yaw=np.deg2rad(cfg.microphone.head_yaw_deg),
            head_yaw_speed=cfg.motion.head_yaw_speed,
            head_yaw_traj=head_yaw_traj,
            print_progress=True,
        )

        print(f"[5/9] Applying Doppler effect...")
        left_out = apply_doppler(left_out, trajectory, left_ear, self.fs)
        right_out = apply_doppler(right_out, trajectory, right_ear, self.fs)

        print(f"[6/9] Normalizing...")
        peak = max(np.max(np.abs(left_out)), np.max(np.abs(right_out)))
        if peak > 0:
            left_out = left_out / peak * 0.95
            right_out = right_out / peak * 0.95
        raw_peak = max(np.max(np.abs(raw_left)), np.max(np.abs(raw_right)))
        if raw_peak > 0:
            raw_left = raw_left / raw_peak * 0.95
            raw_right = raw_right / raw_peak * 0.95

        stereo = np.column_stack([left_out, right_out])
        stereo_raw = np.column_stack([raw_left, raw_right])

        print(f"[7/9] Adding noise (background={cfg.noise.background_snr_db}dB, "
              f"sensor={cfg.noise.sensor_snr_db}dB)...")
        noisy_stereo = add_noise(stereo, self.fs, cfg.noise)

        loc_result = None; eval_metrics = None
        if cfg.evaluation.enabled:
            print(f"[8/9] Running localization ({cfg.localization.method})...")
            loc = create_localizer(
                cfg.localization.method, self.fs,
                frame_duration_ms=cfg.localization.frame_duration_ms,
                frame_hop_ms=cfg.localization.frame_hop_ms,
                head_radius=cfg.microphone.head_radius,
                freq_range=cfg.localization.freq_range,
                head_yaw_speed=cfg.localization.head_yaw_speed,
                active_head=cfg.localization.active_head,
            )
            loc_result = loc.localize(noisy_stereo, stereo_raw=stereo_raw)
            print(f"       Estimated {loc_result.doa_estimated.shape[0]} frames")

            print(f"[9/9] Evaluating localization accuracy...")
            truth_doa = compute_truth_doa(traj_local, head_center)
            loc_times = loc_result.timestamps
            truth_indices = np.clip(
                (loc_times * self.fs).astype(int), 0, len(truth_doa) - 1
            )
            truth_per_frame = truth_doa[truth_indices]
            eval_metrics = evaluate(
                loc_result.doa_estimated, truth_per_frame,
                timestamps=loc_times, scene_name=cfg.name
            )
            print(f"       RMSE: {eval_metrics['rmse']:.2f} deg")
            print(f"       15 deg Accuracy: {eval_metrics['accuracy_15deg']*100:.1f}%")
            print(f"       Front-Back Conf: {eval_metrics['front_back_confusion']*100:.1f}%")
        else:
            print(f"[8/9] Localization skipped (evaluation disabled)")
            print(f"[9/9] Evaluation skipped")

        elapsed = time.time() - t0
        print(f"\n  Simulation complete in {elapsed:.1f}s")
        print(f"  Output: {stereo.shape} samples, "
              f"{stereo.shape[0]/self.fs:.2f}s stereo")

        return stereo, trajectory, loc_result, eval_metrics, stereo_raw
