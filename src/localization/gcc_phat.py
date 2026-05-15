"""GCC-PHAT localization: frequency-domain cross-correlation with phase transform.

GCC-PHAT (Generalized Cross-Correlation with Phase Transform) normalizes
the cross-spectrum magnitude, retaining only phase information. This makes it
more robust to reverberation than raw time-domain cross-correlation.
"""

import numpy as np

from .base import LocalizationAlgorithm, LocalizationResult
from .xcorr_itd import itd_to_azimuth


class GCCPHAT(LocalizationAlgorithm):
    """DOA estimation using GCC-PHAT for robust ITD extraction."""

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
        return "gcc_phat"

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

        # FFT length: next power of 2 for efficient computation
        nfft = 1
        while nfft < 2 * self.frame_len:
            nfft *= 2

        for idx, (frame, center) in enumerate(self._make_frames(stereo)):
            # Window
            win = np.hanning(self.frame_len)
            left_w = frame[:, 0] * win
            right_w = frame[:, 1] * win

            # FFT
            L = np.fft.rfft(left_w, n=nfft)
            R = np.fft.rfft(right_w, n=nfft)

            # Cross-power spectrum
            X = L * np.conj(R)

            # PHAT weighting: normalize by magnitude
            mag = np.abs(X)
            with np.errstate(divide="ignore", invalid="ignore"):
                X_phat = np.divide(X, mag, where=mag > 1e-10)
                X_phat[mag <= 1e-10] = 0

            # Frequency range constraint
            freqs = np.fft.rfftfreq(nfft, d=1.0 / self.fs)
            mask = (freqs >= self.freq_range[0]) & (freqs <= self.freq_range[1])
            X_phat[~mask] = 0

            # IFFT → GCC-PHAT
            gcc = np.fft.irfft(X_phat, n=nfft)

            # Find peak in valid ITD range
            search_start = nfft // 2 - self.max_lag
            search_end = nfft // 2 + self.max_lag + 1
            search_region = gcc[search_start:search_end]
            peak_offset = np.argmax(search_region) - self.max_lag
            itd_s = -peak_offset / self.fs

            doa[idx] = itd_to_azimuth(itd_s, self.head_radius)
            times[idx] = center / self.fs

        return LocalizationResult(
            doa_estimated=doa,
            timestamps=times,
            method=self.name,
        )
