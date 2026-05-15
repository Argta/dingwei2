"""Spherical head model for binaural spatialization.

Provides:
- ITD (Interaural Time Difference) via Woodworth formula
- ILD (Interaural Level Difference) via Rayleigh head shadow model

Reference:
  Woodworth & Schlosberg (1954) - Experimental Psychology
  Rayleigh (1907) - On the diffraction of sound by a rigid sphere
"""

import numpy as np
from scipy.signal import butter, lfilter, filtfilt

SPEED_OF_SOUND = 343.0


# --- Azimuth computation ---

def compute_azimuth(source_pos, ear_pos, head_center):
    """Compute azimuth angle (radians) from ear's perspective.

    Positive azimuth = source is to the right of the ear.
    0 = source is straight ahead (aligned with interaural axis).
    """
    src = np.array(source_pos)
    ear = np.array(ear_pos)
    head = np.array(head_center)

    # Vector from ear to source
    to_source = src - ear
    # Interaural axis (left-to-right)
    interaural = np.array([1.0, 0.0, 0.0])

    # Horizontal projection
    to_source_h = np.array([to_source[0], to_source[1], 0.0])
    dist_h = np.linalg.norm(to_source_h)

    if dist_h < 1e-6:
        return 0.0

    # Angle between interaural axis and horizontal source direction
    cos_theta = np.dot(to_source_h, interaural) / dist_h
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    azimuth = np.arccos(cos_theta)

    # Determine sign: positive if source is forward/right
    # In standard coordinates: x = interaural (right = positive x)
    # The azimuth from an ear is the angle of the source relative to that ear
    return azimuth


# --- ITD: Woodworth spherical head model ---

def compute_itd(azimuth_rad: float, head_radius: float = 0.09,
                c: float = SPEED_OF_SOUND) -> float:
    """Compute Interaural Time Difference in seconds.

    Uses the Woodworth formula: ITD = (a/c) * (theta + sin(theta))
    where a = head radius, theta = |azimuth|.

    Args:
        azimuth_rad: Source azimuth in radians (0 = ahead, pi/2 = far right)
        head_radius: Head radius in meters (default 0.09 = adult human)
        c: Speed of sound in m/s

    Returns:
        ITD in seconds (positive value)
    """
    theta = abs(azimuth_rad)
    theta = min(theta, np.pi / 2)
    return (head_radius / c) * (theta + np.sin(theta))


def apply_itd(signal: np.ndarray, azimuth_rad: float, fs: int,
              head_radius: float = 0.09, is_ipsilateral: bool = True) -> np.ndarray:
    """Apply ITD delay to a signal.

    Args:
        signal: 1-D input signal
        azimuth_rad: Source azimuth from this ear's perspective
        fs: Sample rate
        head_radius: Head radius in meters
        is_ipsilateral: True = this is the near ear (minimal delay),
                        False = this is the far ear (full ITD delay)

    Returns:
        Delayed signal (same length)
    """
    itd_seconds = compute_itd(azimuth_rad, head_radius)

    if is_ipsilateral:
        # Near ear: no delay
        return signal

    # Far ear: fractional delay via windowed sinc interpolation
    delay_samples = itd_seconds * fs

    if delay_samples < 0.5:
        return signal  # negligible delay

    # Use linear interpolation for sub-sample delay
    integer_delay = int(np.floor(delay_samples))
    frac = delay_samples - integer_delay

    delayed = np.zeros_like(signal)
    if integer_delay == 0:
        delayed[:] = signal[:]
    elif integer_delay < len(signal):
        delayed[integer_delay:] = signal[:-integer_delay]

    if frac > 1e-6:
        # Fractional sample via linear interpolation
        delayed_frac = np.zeros_like(signal)
        delayed_frac[:-1] = delayed[1:]
        delayed = delayed * (1 - frac) + delayed_frac * frac

    return delayed


# --- ILD: Rayleigh spherical head shadow ---

def design_ild_filter(azimuth_rad: float, fs: int,
                      head_radius: float = 0.09,
                      c: float = SPEED_OF_SOUND):
    """Design a lowpass filter modeling head shadow for the contralateral ear.

    Based on Rayleigh's rigid sphere diffraction model:
    - Low frequencies diffract around the head (little attenuation)
    - High frequencies are shadowed (significant attenuation)
    - Cutoff frequency fc = c / (2 * pi * a * sin(theta))

    Args:
        azimuth_rad: Source azimuth (magnitude)
        fs: Sample rate
        head_radius: Head radius in meters
        c: Speed of sound

    Returns:
        (b, a) filter coefficients for a 1st-order lowpass filter
    """
    theta = abs(azimuth_rad)
    if theta < 0.05:
        return (np.array([1.0]), np.array([1.0]))  # No attenuation

    sin_theta = np.sin(theta)
    if sin_theta < 1e-6:
        return (np.array([1.0]), np.array([1.0]))

    fc = c / (2 * np.pi * head_radius * sin_theta)
    fc = np.clip(fc, 300, 6000)  # Bounds for realistic ILD

    b, a = butter(1, fc / (fs / 2), btype="lowpass")
    return b, a


def apply_ild(signal: np.ndarray, azimuth_rad: float, fs: int,
              head_radius: float = 0.09,
              is_ipsilateral: bool = True) -> np.ndarray:
    """Apply frequency-dependent ILD to a signal.

    The ipsilateral ear receives the signal unchanged.
    The contralateral ear receives a lowpass-filtered version
    (high frequencies attenuated by head shadow).

    Args:
        signal: 1-D input signal
        azimuth_rad: Source azimuth from this ear's perspective
        fs: Sample rate
        head_radius: Head radius in meters
        is_ipsilateral: True if this is the ear on the source side

    Returns:
        Filtered signal (same length)
    """
    if is_ipsilateral:
        return signal

    b, a = design_ild_filter(azimuth_rad, fs, head_radius)
    if len(a) == 1:  # No filter applied
        return signal

    return filtfilt(b, a, signal).astype(np.float64)
