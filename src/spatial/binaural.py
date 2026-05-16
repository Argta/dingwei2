"""Binaural processor dispatcher."""

import numpy as np
from . import hrtf as _analytical

SPEED_OF_SOUND = 343.0


def _rir_path_itd(source_pos, left_ear_pos, right_ear_pos):
    """Straight-line path ITD from RIR already embedded in per-ear signals."""
    d_left = np.linalg.norm(np.array(source_pos) - np.array(left_ear_pos))
    d_right = np.linalg.norm(np.array(source_pos) - np.array(right_ear_pos))
    return abs(d_left - d_right) / SPEED_OF_SOUND


def process_binaural(signal_left, signal_right,
                     source_pos, left_ear_pos, right_ear_pos,
                     head_center, head_radius, fs,
                     mode="analytical",
                     hrtf_dataset="", hrtf_subject=0,
                     head_yaw=0.0):
    """Apply binaural spatialization with optional head rotation."""
    # Rotate source into head-local coordinates
    src = np.array(source_pos, dtype=np.float64)
    hc = np.array(head_center, dtype=np.float64)
    if abs(head_yaw) > 1e-6:
        rel = src - hc
        cos_y = np.cos(head_yaw); sin_y = np.sin(head_yaw)
        rel_local = np.array([cos_y*rel[0] - sin_y*rel[1],
                               sin_y*rel[0] + cos_y*rel[1], rel[2]])
        src = hc + rel_local

    if mode == "measured":
        from . import hrtf_measured as engine
        return engine.process_binaural(
            signal_left, signal_right,
            source_pos, left_ear_pos, right_ear_pos,
            head_center, head_radius, fs,
            hrtf_dataset=hrtf_dataset, hrtf_subject=hrtf_subject,
        )
    elif mode == "parametric":
        from . import hrtf_parametric as engine
        return engine.process_binaural(
            signal_left, signal_right,
            src, left_ear_pos, right_ear_pos,
            head_center, head_radius, fs,
        )
    else:
        azimuth = _analytical.compute_azimuth(src, head_center)
        azim_abs = abs(azimuth)
        right_is_ipsi = (azimuth >= 0)

        # Smooth ITD blend avoids hard ear-switching at 0° and 180°
        # blend: 1 at azimuth=+90° (right, left ear gets full ITD)
        #        0 at azimuth=-90° (left, right ear gets full ITD)
        #        0.5 at 0° and 180° (ITD=0 anyway)
        blend = (np.cos(azimuth - np.pi/2) + 1.0) / 2.0
        left = _analytical.apply_itd(
            signal_left, azim_abs, fs, head_radius, blend=blend)
        right = _analytical.apply_itd(
            signal_right, azim_abs, fs, head_radius, blend=1.0-blend)

        left = _analytical.apply_ild(
            left, azim_abs, fs, head_radius, not right_is_ipsi)
        right = _analytical.apply_ild(
            right, azim_abs, fs, head_radius, right_is_ipsi)

        return left, right
