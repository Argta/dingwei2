"""Binaural processor dispatcher.

Routes to the appropriate HRTF engine based on MicrophoneConfig.hrtf_mode:
- "analytical"  -> hrtf.py (Woodworth ITD + Rayleigh ILD)
- "parametric"  -> hrtf_parametric.py (+ pinna notches, ear canal, shoulder)
- "measured"    -> hrtf_measured.py (SOFA HRIR lookup, placeholder)
"""

import numpy as np

from . import hrtf as _analytical


def process_binaural(signal_left, signal_right,
                     source_pos, left_ear_pos, right_ear_pos,
                     head_center, head_radius, fs,
                     mode="analytical",
                     hrtf_dataset="", hrtf_subject=0):
    """Apply binaural spatialization using the configured HRTF engine."""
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
        # Default: analytical
        # Azimuth from head center: 0=ahead, +=right
        azimuth = _analytical.compute_azimuth(source_pos, head_center)
        azim_abs = abs(azimuth)

        # Source on right -> right ear is ipsilateral (near side)
        right_is_ipsi = (azimuth >= 0)

        left = _analytical.apply_itd(
            signal_left, azim_abs, fs, head_radius, not right_is_ipsi)
        right = _analytical.apply_itd(
            signal_right, azim_abs, fs, head_radius, right_is_ipsi)

        left = _analytical.apply_ild(
            left, azim_abs, fs, head_radius, not right_is_ipsi)
        right = _analytical.apply_ild(
            right, azim_abs, fs, head_radius, right_is_ipsi)

        return left, right
