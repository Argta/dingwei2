"""Baseline localization: time-domain cross-correlation ITD -> DOA."""

import numpy as np
from scipy.signal import butter, sosfilt

from .base import LocalizationAlgorithm, LocalizationResult


SPEED_OF_SOUND = 343.0

# Per-run front/back state (reset via _reset_fb_tracker)
_fb_peak = None
_fb_state = False


def _reset_fb_tracker():
    global _fb_peak, _fb_state
    _fb_peak = None
    _fb_state = False


def _subsample_peak(x, peak_idx):
    if peak_idx <= 0 or peak_idx >= len(x) - 1:
        return float(peak_idx)
    y0, y1, y2 = x[peak_idx - 1], x[peak_idx], x[peak_idx + 1]
    denom = 2 * (2 * y1 - y0 - y2)
    if abs(denom) < 1e-12:
        return float(peak_idx)
    return float(peak_idx) + (y0 - y2) / denom


def inverse_woodworth(itd_s, head_radius=0.09, c=SPEED_OF_SOUND):
    scalar = np.isscalar(itd_s)
    itd = np.atleast_1d(np.array(itd_s, dtype=np.float64))
    max_itd = (head_radius / c) * (np.pi / 2.0 + 1.0)
    itd = np.clip(np.abs(itd), 0, max_itd * 0.999)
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
                   fs=None, freq_range=None, lateral_override=None,
                   fb_fullband=None, prev_doa=None,
                   fb_active=False, fb_is_back=False):
    if lateral_override is not None:
        raw_az = float(lateral_override)
    else:
        lateral = inverse_woodworth(abs(itd_seconds), head_radius)
        lateral_deg = np.rad2deg(lateral)
        sign = -1 if itd_seconds < 0 else 1
        raw_az = sign * lateral_deg

    # Active head FB: flip to back hemisphere only when source is clearly lateral.
    # Near the median plane (|raw_az| < 15°), FB disambiguation is unreliable —
    # flipping a near-zero DOA to ~180° breaks tracking.
    if fb_is_back and abs(raw_az) > 15.0:
        if raw_az >= 0:
            return 180.0 - raw_az
        else:
            return -180.0 - raw_az

    # Frame-to-frame continuity fallback
    if raw_az >= 0:
        flipped = 180.0 - raw_az
    else:
        flipped = -180.0 - raw_az

    if prev_doa is not None:
        d_raw = abs(((raw_az - prev_doa + 540) % 360) - 180)
        d_flip = abs(((flipped - prev_doa + 540) % 360) - 180)
        return flipped if d_flip < d_raw else raw_az
    else:
        return raw_az


def _is_behind(stereo_frame, fs, freq_range=None):
    if freq_range is None:
        freq_range = (300, 3000)
    left = stereo_frame[:, 0]; right = stereo_frame[:, 1]
    nyq = fs / 2
    lo_cut = min(freq_range[1] / nyq, 0.95)
    hi_cut = min(4000.0 / nyq, 0.95)
    if hi_cut <= lo_cut:
        return False
    from scipy.signal import butter, sosfilt
    sos_lo = butter(2, lo_cut, btype='lowpass', output='sos')
    sos_hi = butter(2, [lo_cut, hi_cut], btype='bandpass', output='sos')
    left_lo = sosfilt(sos_lo, left); right_lo = sosfilt(sos_lo, right)
    left_hi = sosfilt(sos_hi, left); right_hi = sosfilt(sos_hi, right)
    ild_lo = 10 * np.log10((np.sum(left_lo**2) + 1e-10) / (np.sum(right_lo**2) + 1e-10))
    ild_hi = 10 * np.log10((np.sum(left_hi**2) + 1e-10) / (np.sum(right_hi**2) + 1e-10))
    return abs(ild_hi) - abs(ild_lo) < -2.0


class XCorrITD(LocalizationAlgorithm):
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

            fb_frame = np.column_stack([left, right])
            fb_fullband = np.column_stack([frame[:, 0], frame[:, 1]])
            doa[idx] = itd_to_azimuth(
                itd_s, self.head_radius,
                stereo_frame=fb_frame, fs=self.fs,
                freq_range=self.freq_range,
                fb_fullband=fb_fullband,
            )
            times[idx] = center / self.fs

        return LocalizationResult(
            doa_estimated=doa,
            timestamps=times,
            method=self.name,
        )


def _bandpass(signal, fs, freq_range):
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
