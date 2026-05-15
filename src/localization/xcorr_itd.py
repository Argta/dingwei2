"""Baseline localization: time-domain cross-correlation ITD → DOA."""

import numpy as np
from scipy.signal import butter, sosfilt

from .base import LocalizationAlgorithm, LocalizationResult


SPEED_OF_SOUND = 343.0


def _subsample_peak(x, peak_idx):
    """Parabolic interpolation for sub-sample peak refinement.

    Fits a parabola to x[peak_idx-1], x[peak_idx], x[peak_idx+1]
    and returns the sub-sample offset from peak_idx.

    Returns:
        offset in samples (fractional, added to peak_idx for true peak)
    """
    if peak_idx <= 0 or peak_idx >= len(x) - 1:
        return float(peak_idx)
    y0, y1, y2 = x[peak_idx - 1], x[peak_idx], x[peak_idx + 1]
    denom = 2 * (2 * y1 - y0 - y2)
    if abs(denom) < 1e-12:
        return float(peak_idx)
    offset = (y0 - y2) / denom
    return float(peak_idx) + offset


def inverse_woodworth(itd_s, head_radius=0.09, c=SPEED_OF_SOUND):
    """Inverse Woodworth formula via bisection: ITD → lateral angle.

    Woodworth: ITD = (a/c) * (θ + sin(θ))  for θ in [0, π/2]
    Maximum ITD at θ=π/2: (a/c) * (π/2 + 1) ≈ 0.67ms for a=0.09m.

    Args:
        itd_s: absolute ITD in seconds (scalar or array)
        head_radius: head radius in meters
        c: speed of sound in m/s

    Returns:
        Lateral angle in radians [0, π/2]
    """
    scalar = np.isscalar(itd_s)
    itd = np.atleast_1d(np.array(itd_s, dtype=np.float64))
    max_itd = (head_radius / c) * (np.pi / 2.0 + 1.0)
    # Clamp to valid range
    itd = np.clip(np.abs(itd), 0, max_itd * 0.999)

    # Bisection: f(θ) = (a/c)*(θ + sinθ) - ITD = 0
    lo = np.zeros_like(itd)
    hi = np.full_like(itd, np.pi / 2.0)
    for _ in range(20):
        mid = (lo + hi) / 2.0
        f_mid = (head_radius / c) * (mid + np.sin(mid)) - itd
        lo = np.where(f_mid < 0, mid, lo)
        hi = np.where(f_mid >= 0, mid, hi)

    result = (lo + hi) / 2.0
    return float(result[0]) if scalar else result


def itd_to_azimuth(itd_seconds, head_radius=0.09, stereo_frame=None,
                   fs=None, freq_range=None):
    """Convert ITD to full azimuth [-180°, 180°].

    Step 1: ITD → lateral angle [0, 90°] via inverse Woodworth (bisection).
    Step 2: Sign from ITD (negative=left, positive=right).
    Step 3: Front/back disambiguation using spectral energy ratio when available.

    Args:
        itd_seconds: ITD in seconds (left - right, negative = left side)
        head_radius: head radius in meters
        stereo_frame: optional (N, 2) stereo frame for front/back check
        fs: sample rate (required if stereo_frame provided)
        freq_range: (low, high) bandpass range

    Returns:
        Azimuth in degrees: 0=ahead, +90=right, ±180=behind
    """
    lateral = inverse_woodworth(abs(itd_seconds), head_radius)
    lateral_deg = np.rad2deg(lateral)

    # Sign: negative ITD = left side
    sign = -1 if itd_seconds < 0 else 1
    azimuth = sign * lateral_deg

    # Front/back disambiguation
    if stereo_frame is not None and fs is not None:
        if _is_behind(stereo_frame, fs, freq_range):
            # Behind: reflect around ±90°
            if azimuth >= 0:
                azimuth = 180.0 - azimuth
            else:
                azimuth = -180.0 - azimuth

    return azimuth


def _is_behind(stereo_frame, fs, freq_range=None):
    """Heuristic: guess if source is behind using ILD asymmetry.

    Front-facing ears pick up more front energy. Back sources have
    slightly different ILD pattern due to pinna orientation.
    Without pinna cues (Mode A), this is a weak guess.
    """
    if freq_range is None:
        freq_range = (300, 3000)

    left = stereo_frame[:, 0]
    right = stereo_frame[:, 1]

    # Energy in mid vs high band
    nyq = fs / 2
    lo_cut = min(freq_range[1] / nyq, 0.95)
    hi_cut = min(4000.0 / nyq, 0.95)

    if hi_cut > lo_cut:
        from scipy.signal import butter, sosfilt
        sos_lo = butter(2, lo_cut, btype="lowpass", output="sos")
        sos_hi = butter(2, [lo_cut, hi_cut], btype="bandpass", output="sos")

        left_lo = sosfilt(sos_lo, left)
        right_lo = sosfilt(sos_lo, right)
        left_hi = sosfilt(sos_hi, left)
        right_hi = sosfilt(sos_hi, right)

        # ILD in high band vs low band: asymmetry hints at front/back
        ild_lo = 10 * np.log10((np.sum(left_lo**2) + 1e-10) /
                                (np.sum(right_lo**2) + 1e-10))
        ild_hi = 10 * np.log10((np.sum(left_hi**2) + 1e-10) /
                                (np.sum(right_hi**2) + 1e-10))

        # Back sources have weaker HF ILD asymmetry
        ild_diff = abs(ild_hi) - abs(ild_lo)
        return ild_diff < -2.0  # heuristic threshold

    return False


class XCorrITD(LocalizationAlgorithm):
    """ITD-based DOA estimation via time-domain cross-correlation."""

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
            left = _bandpass(frame[:, 0], self.fs, self.freq_range)
            right = _bandpass(frame[:, 1], self.fs, self.freq_range)

            xcorr = np.correlate(left, right, mode="full")
            mid = len(xcorr) // 2
            s0 = mid - self.max_lag
            s1 = mid + self.max_lag + 1
            search_region = xcorr[s0:s1]
            peak_int = np.argmax(search_region)
            peak_sub = _subsample_peak(search_region, peak_int)
            peak_offset = peak_sub - self.max_lag
            itd_s = peak_offset / self.fs

            # Pass filtered frame for front/back check
            fb_frame = np.column_stack([left, right])
            doa[idx] = itd_to_azimuth(
                itd_s, self.head_radius,
                stereo_frame=fb_frame, fs=self.fs,
                freq_range=self.freq_range,
            )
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
