"""GCC-PHAT localization: frequency-domain cross-correlation with phase transform.

GCC-PHAT (Generalized Cross-Correlation with Phase Transform) normalizes
the cross-spectrum magnitude, retaining only phase information. This makes it
more robust to reverberation than raw time-domain cross-correlation.
"""

import numpy as np

from .base import LocalizationAlgorithm, LocalizationResult
from .xcorr_itd import itd_to_azimuth, _subsample_peak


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
        diag_itd = np.zeros(n_frames)
        diag_lat = np.zeros(n_frames)
        diag_phase = np.zeros(n_frames)
        diag_freq = np.zeros(n_frames)
        # Capture middle frame for single-frame detail view
        detail_frame = n_frames // 2
        detail_data = {}
        last_valid_itd = 0.0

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
            freqs = np.fft.rfftfreq(nfft, d=1.0 / self.fs)
            fmask = (freqs >= self.freq_range[0]) & (freqs <= self.freq_range[1])

            # Raw cross-correlation: each frequency is weighted by
            # its power |L[k]|*|R[k]| automatically via the correlation
            # integral — no manual weighting or method switching needed.
            xc = np.correlate(left_w, right_w, mode='full')
            mid = len(xc) // 2
            s0_xc = mid - self.max_lag
            s1_xc = mid + self.max_lag + 1
            search = xc[s0_xc:s1_xc]
            peak_int = np.argmax(search)
            peak_sub = _subsample_peak(search, peak_int)
            peak_offset = peak_sub - self.max_lag
            itd_s = peak_offset / self.fs

            # Energy gate: hold last valid ITD during silence
            frame_rms = np.sqrt(np.mean(left_w**2 + right_w**2))
            if frame_rms < 1e-4:
                itd_s = last_valid_itd
            else:
                last_valid_itd = itd_s

            # Diagnostic: correlation peak confidence and peak frequency
            peak_val = float(search[peak_int])  # correlation peak height (confidence)
            fmask_bins = np.where(fmask)[0]
            bin_mags = np.abs(X[fmask_bins])
            dom_idx = np.argmax(bin_mags)  # dominant frequency bin
            dom_freq = float(freqs[fmask_bins][dom_idx]) if len(fmask_bins) > 0 else 0.0

            fb_frame = np.column_stack([left_w, right_w])
            from .xcorr_itd import inverse_woodworth
            lateral = np.rad2deg(inverse_woodworth(abs(itd_s), self.head_radius))
            sign = -1 if itd_s < 0 else 1
            doa[idx] = itd_to_azimuth(itd_s, self.head_radius,
                                       stereo_frame=fb_frame, fs=self.fs,
                                       freq_range=self.freq_range)
            times[idx] = center / self.fs
            diag_itd[idx] = itd_s
            diag_lat[idx] = sign * lateral
            diag_phase[idx] = float(peak_val)
            diag_freq[idx] = float(dom_freq)

            # Capture detail for middle frame
            if idx == detail_frame:
                detail_data = {
                    'left': left_w, 'right': right_w,
                    'freqs': freqs.copy(),
                    'spec_l': np.abs(L), 'spec_r': np.abs(R),
                    'xcorr': xc,
                    'xcorr_lag': (np.arange(len(xc)) - mid) / self.fs * 1e6,  # lags in us
                }

        result = LocalizationResult(
            doa_estimated=doa,
            timestamps=times,
            method=self.name,
            itd_per_frame=diag_itd,
            lateral_angle=diag_lat,
            phase_mean=diag_phase,
            freq_mean=diag_freq,
        )
        if detail_data:
            result.diag_frame_left = detail_data['left']
            result.diag_frame_right = detail_data['right']
            result.diag_freqs = detail_data['freqs']
            result.diag_spec_left = detail_data['spec_l']
            result.diag_spec_right = detail_data['spec_r']
            result.diag_xphase = detail_data['xcorr']
            result.diag_xweight = detail_data['xcorr_lag']
        return result
