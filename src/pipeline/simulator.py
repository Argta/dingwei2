"""Main simulation orchestrator.

Ties together signal generation, trajectory, room acoustics,
binaural spatialization, and Doppler effect into a single pipeline.

Uses overlap-add for time-varying convolution: the source signal is
split into overlapping windowed segments. Each segment is convolved
with the RIR at the segment's average source position, and the
results are summed in the output buffer with proper time alignment.
"""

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
    """Determine segment count for ~50ms segments.

    Adapts based on source speed: faster sources get shorter segments.
    """
    if len(trajectory) < 2:
        return 1

    dt = 1.0 / fs
    velocities = np.linalg.norm(np.diff(trajectory, axis=0), axis=1) / dt
    avg_speed = np.mean(velocities)

    wavelength_1khz = 0.343  # meters
    # Distance traveled in seg_duration should be < wavelength/4
    max_dist = wavelength_1khz / 4
    seg_time = max_dist / max(avg_speed, 0.01)
    seg_time = max(seg_duration, min(seg_time, 0.2))

    total_time = len(trajectory) / fs
    return max(4, int(total_time / seg_time))


def _overlap_add(source_signal, trajectory, left_ear, right_ear,
                 head_center, head_radius, room_cfg, fs,
                 n_segments, hrtf_mode="analytical", print_progress=False):
    """Time-varying binaural convolution using overlap-add.

    Each segment is windowed, convolved with the RIR at its position,
    and added to the output buffer at the correct time offset.
    """
    total_len = len(source_signal)
    segment_len = total_len // n_segments
    hop_len = segment_len  # regular spacing (50% overlap handled by window)

    # RIR length: enough for a small room (46ms at 44100 = 2048 samples)
    rir_len = min(4096, fs // 20)

    # Output buffers: source length + RIR tail
    out_left = np.zeros(total_len + rir_len + segment_len)
    out_right = np.zeros(total_len + rir_len + segment_len)
    raw_left = np.zeros(total_len + rir_len + segment_len)
    raw_right = np.zeros(total_len + rir_len + segment_len)

    # Hann window for overlap-add
    win = np.hanning(segment_len + 1)[:segment_len]
    # Use sqrt-Hann for proper amplitude in overlap-add
    win = np.sqrt(win)

    for i in range(n_segments):
        s0 = i * hop_len
        s1 = min(s0 + segment_len, total_len)

        seg_signal = np.zeros(segment_len)
        actual_len = s1 - s0
        seg_signal[:actual_len] = source_signal[s0:s1]

        # Window the segment
        if actual_len == segment_len:
            seg_win = seg_signal * win
        else:
            seg_win = seg_signal * np.sqrt(np.hanning(actual_len + 1)[:actual_len])
            seg_win = np.pad(seg_win, (0, segment_len - actual_len))

        # Average source position for this segment
        avg_pos = np.mean(trajectory[s0:s1], axis=0)

        # RIR per ear
        rir_l = compute_rir(avg_pos, left_ear, room_cfg, fs, rir_len=rir_len)
        rir_r = compute_rir(avg_pos, right_ear, room_cfg, fs, rir_len=rir_len)

        # Convolve (full output kept)
        conv_l = fftconvolve(seg_win, rir_l)
        conv_r = fftconvolve(seg_win, rir_r)

        # Ensure equal length
        c_len = min(len(conv_l), len(conv_r))
        conv_l = conv_l[:c_len]
        conv_r = conv_r[:c_len]

        # Accumulate raw (pre-HRTF) room signal
        raw_end = min(s0 + len(conv_l), len(raw_left))
        raw_contrib = raw_end - s0
        raw_left[s0:raw_end] += conv_l[:raw_contrib]
        raw_right[s0:raw_end] += conv_r[:raw_contrib]

        # Binaural HRTF (v3.0: mode-aware dispatcher)
        seg_l, seg_r = process_binaural(
            conv_l, conv_r,
            avg_pos, left_ear, right_ear,
            head_center, head_radius, fs,
            mode=hrtf_mode,
        )

        # Add to output at the correct time offset
        offset = s0
        end = min(offset + len(seg_l), len(out_left))
        contrib_len = end - offset
        out_left[offset:end] += seg_l[:contrib_len]
        out_right[offset:end] += seg_r[:contrib_len]

        if print_progress and (i + 1) % 25 == 0:
            print(f"       Segment {i+1}/{n_segments} "
                  f"pos=[{avg_pos[0]:.1f}, {avg_pos[1]:.1f}, {avg_pos[2]:.1f}]")

    # Trim to expected length (source + RIR tail)
    trim_len = total_len  # Keep same length as source for Doppler consistency
    return (out_left[:trim_len], out_right[:trim_len],
            raw_left[:trim_len], raw_right[:trim_len])


class BinauralSimulator:
    """Orchestrates a complete binaural simulation from a scene config."""

    def __init__(self, scene_path):
        self.cfg = load_scene(scene_path)
        self.fs = self.cfg.output.sample_rate
        self.project_root = Path(__file__).resolve().parent.parent.parent

    def run(self):
        """Run the full simulation pipeline.

        Returns:
            (stereo, trajectory, loc_result, eval_metrics) tuple.
            loc_result and eval_metrics are None if evaluation is disabled.
        """
        cfg = self.cfg
        print(f"\n{'='*60}")
        print(f"  Binaural Acoustic Simulation v3.0")
        print(f"  Scene: {cfg.name}")
        print(f"  {cfg.description}")
        print(f"{'='*60}\n")

        # 1. Generate source signal
        print(f"[1/9] Generating source signal ({cfg.source.generator})...")
        t0 = time.time()
        source_signal = generate_source(cfg.source)
        if cfg.source.sample_rate != self.fs:
            from scipy.signal import resample
            new_len = int(len(source_signal) * self.fs / cfg.source.sample_rate)
            source_signal = resample(source_signal, new_len)
        duration = len(source_signal) / self.fs
        print(f"       Duration: {duration:.2f}s, Samples: {len(source_signal)}")

        # 2. Generate trajectory
        print(f"[2/9] Generating trajectory ({cfg.motion.type})...")
        trajectory = generate_trajectory(cfg.motion, duration, self.fs)
        if len(trajectory) > len(source_signal):
            trajectory = trajectory[:len(source_signal)]
        elif len(trajectory) < len(source_signal):
            source_signal = source_signal[:len(trajectory)]
        n_total = len(source_signal)
        print(f"       Points: {n_total}")

        # 3. Determine segment count
        n_segments = _determine_segment_count(trajectory, self.fs)
        seg_ms = (n_total / n_segments) / self.fs * 1000
        print(f"[3/9] Segmenting: {n_segments} segments ({seg_ms:.0f}ms each)")

        # 4. Overlap-add time-varying convolution
        print(f"[4/9] Running room simulation + binaural processing...")
        print(f"       HRTF mode: {cfg.microphone.hrtf_mode}")
        mic = cfg.microphone
        left_ear = np.array(mic.left_ear)
        right_ear = np.array(mic.right_ear)
        head_center = np.array(mic.head_center)

        left_out, right_out, raw_left, raw_right = _overlap_add(
            source_signal, trajectory,
            left_ear, right_ear, head_center, mic.head_radius,
            cfg.room, self.fs, n_segments,
            hrtf_mode=cfg.microphone.hrtf_mode,
            print_progress=True,
        )
        stereo_raw = np.column_stack([raw_left, raw_right])

        # 5. Doppler effect
        print(f"[5/9] Applying Doppler effect...")
        left_out = apply_doppler(left_out, trajectory, left_ear, self.fs)
        right_out = apply_doppler(right_out, trajectory, right_ear, self.fs)

        # 6. Normalize
        print(f"[6/9] Normalizing...")
        peak = max(np.max(np.abs(left_out)), np.max(np.abs(right_out)))
        if peak > 0:
            left_out = left_out / peak * 0.95
            right_out = right_out / peak * 0.95
        # Normalize raw signals too for fair waveform comparison
        raw_peak = max(np.max(np.abs(raw_left)), np.max(np.abs(raw_right)))
        if raw_peak > 0:
            raw_left = raw_left / raw_peak * 0.95
            raw_right = raw_right / raw_peak * 0.95

        stereo = np.column_stack([left_out, right_out])

        # 7. Noise injection (v3.0)
        print(f"[7/9] Adding noise (background={cfg.noise.background_snr_db}dB, "
              f"sensor={cfg.noise.sensor_snr_db}dB)...")
        noisy_stereo = add_noise(stereo, self.fs, cfg.noise)

        # 8. Localization (v3.0)
        loc_result = None
        eval_metrics = None
        if cfg.evaluation.enabled:
            print(f"[8/9] Running localization ({cfg.localization.method})...")
            loc = create_localizer(
                cfg.localization.method, self.fs,
                frame_duration_ms=cfg.localization.frame_duration_ms,
                frame_hop_ms=cfg.localization.frame_hop_ms,
                head_radius=cfg.microphone.head_radius,
                freq_range=cfg.localization.freq_range,
            )
            loc_result = loc.localize(noisy_stereo, stereo_raw=stereo_raw)
            print(f"       Estimated {loc_result.doa_estimated.shape[0]} frames")

            # 9. Evaluation (v3.0)
            print(f"[9/9] Evaluating localization accuracy...")
            truth_doa = compute_truth_doa(trajectory, head_center)

            # Interpolate truth DOA to match localization frame timestamps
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
