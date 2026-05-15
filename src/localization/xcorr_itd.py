"""Baseline localization: time-domain cross-correlation ITD → DOA."""

import numpy as np
from scipy.signal import butter, sosfilt

from .base import LocalizationAlgorithm, LocalizationResult


SPEED_OF_SOUND = 343.0


def itd_to_azimuth(itd_seconds, head_radius=0.09, head_circumference_factor=2.1):
    """Convert ITD to azimuth using inverse Woodworth formula.

    ITD = (a/c)*(theta + sin(theta))  for theta in [0, pi/2]
    Approximate inverse via lookup table.

    Args:
        itd_seconds: ITD in seconds (left - right, positive = right)
        head_radius: head radius in meters
        head_circumference_factor: effective path factor (3*pi/2 for sphere ~4.71)

    Returns:
        azimuth in degrees (0 = ahead, +90 = right)
    """
    max_itd = head_radius / SPEED_OF_SOUND * (np.pi / 2 + 1) * 2  # ~0.65ms for 9cm

    # Clamp
    ratio = np.clip(itd_seconds / max_itd, -1, 1)

    # Linear approximation: ITD ≈ head_circumference_factor * a/c * sin(theta)
    sin_theta = np.clip(itd_seconds * SPEED_OF_SOUND /
                        (head_radius * head_circumference_factor), -1, 1)
    azimuth_rad = np.arcsin(sin_theta)

    return np.rad2deg(azimuth_rad)


class XCorrITD(LocalizationAlgorithm):
    """ITD-based DOA estimation via time-domain cross-correlation.

    Baseline method: compute cross-correlation between left and right
    channels per frame, find peak lag → ITD → azimuth.
    """

    def __init__(self, fs: int, frame_duration_ms: float = 50.0,
                 frame_hop_ms: float = 25.0,
                 max_itd_ms: float = 1.0,
                 head_radius: float = 0.09,
                 freq_range: tuple = None):
        super().__init__(fs, frame_duration_ms, frame_hop_ms)
        self.max_lag = int(max_itd_ms / 1000.0 * fs)
        self.head_radius = head_radius
        self.freq_range = freq_range or (300, 3000)

    @property
    def name(self) -> str:
        return "xcorr_itd"

    def localize(self, stereo: np.ndarray) -> LocalizationResult:
        n_frames = self.n_frames(len(stereo))
        if n_frames == 0:
            return LocalizationResult(
                doa_estimated=np.array([]),
                timestamps=np.array([]),
                method=self.name,
            )

        doa = np.zeros(n_frames)
        times = np.zeros(n_frames)

        for idx, (frame, center) in enumerate(self._make_frames(stereo)):
            # Bandpass filter
            left = _bandpass(frame[:, 0], self.fs, self.freq_range)
            right = _bandpass(frame[:, 1], self.fs, self.freq_range)

            # Cross-correlation
            xcorr = np.correlate(left, right, mode="full")
            mid = len(xcorr) // 2
            search_region = xcorr[mid - self.max_lag:mid + self.max_lag + 1]
            peak_offset = np.argmax(search_region) - self.max_lag
            itd_s = -peak_offset / self.fs  # negative: left leads → source on left

            doa[idx] = itd_to_azimuth(itd_s, self.head_radius)
            times[idx] = center / self.fs

        return LocalizationResult(
            doa_estimated=doa,
            timestamps=times,
            method=self.name,
        )


def _bandpass(signal, fs, freq_range):
    """Apply bandpass filter to extract localization-relevant frequencies."""
    low, high = freq_range
    nyq = fs / 2
    if low >= nyq or high <= 0:
        return signal
    low_norm = max(low / nyq, 0.01)
    high_norm = min(high / nyq, 0.99)
    if high_norm <= low_norm:
        return signal

    sos = butter(4, [low_norm, high_norm], btype="bandpass", output="sos")
    return sosfilt(sos, signal)
