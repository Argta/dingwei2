"""Binaural processor dispatcher.

Routes to the appropriate HRTF engine based on MicrophoneConfig.hrtf_mode:
- "analytical"  → hrtf.py (Woodworth ITD + Rayleigh ILD)
- "parametric"  → hrtf_parametric.py (+ pinna notches, ear canal, shoulder)
- "measured"    → hrtf_measured.py (SOFA HRIR lookup, placeholder)
"""

import numpy as np

from . import hrtf as _analytical


def process_binaural(signal_left, signal_right,
                     source_pos, left_ear_pos, right_ear_pos,
                     head_center, head_radius, fs,
                     mode="analytical",
                     hrtf_dataset="", hrtf_subject=0):
    """Apply binaural spatialization using the configured HRTF engine.

    Args:
        signal_left: signal at left ear (from room simulation)
        signal_right: signal at right ear (from room simulation)
        source_pos: [x, y, z] source position
        left_ear_pos: [x, y, z] left ear position
        right_ear_pos: [x, y, z] right ear position
        head_center: [x, y, z] head center
        head_radius: head radius in meters
        fs: sample rate
        mode: "analytical" | "parametric" | "measured"
        hrtf_dataset: SOFA file path (mode "measured")
        hrtf_subject: subject index (mode "measured")

    Returns:
        (left_out, right_out) processed signals
    """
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
            source_pos, left_ear_pos, right_ear_pos,
            head_center, head_radius, fs,
        )
    else:
        # Default: analytical (existing model)
        azim_left = _analytical.compute_azimuth(source_pos, left_ear_pos, head_center)
        azim_right = _analytical.compute_azimuth(source_pos, right_ear_pos, head_center)
        left_is_ipsi = abs(azim_left) <= abs(azim_right)

        left = _analytical.apply_itd(signal_left, azim_left, fs, head_radius, left_is_ipsi)
        right = _analytical.apply_itd(signal_right, azim_right, fs, head_radius, not left_is_ipsi)

        left = _analytical.apply_ild(left, azim_left, fs, head_radius, left_is_ipsi)
        right = _analytical.apply_ild(right, azim_right, fs, head_radius, not left_is_ipsi)

        return left, right
