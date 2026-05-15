"""Base classes and result container for localization algorithms."""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class LocalizationResult:
    """Container for localization algorithm output."""
    doa_estimated: np.ndarray        # (M,) estimated azimuth in degrees
    timestamps: np.ndarray           # (M,) center time of each frame in seconds
    frame_indices: Optional[np.ndarray] = None  # (M,) sample index of each frame
    confidence: Optional[np.ndarray] = None     # (M,) per-frame confidence score
    method: str = ""


class LocalizationAlgorithm:
    """Abstract base class for binaural localization algorithms."""

    def __init__(self, fs: int, frame_duration_ms: float = 50.0,
                 frame_hop_ms: float = 25.0):
        self.fs = fs
        self.frame_len = int(frame_duration_ms / 1000.0 * fs)
        self.frame_hop = int(frame_hop_ms / 1000.0 * fs)

    @property
    def name(self) -> str:
        raise NotImplementedError

    def localize(self, stereo: np.ndarray) -> LocalizationResult:
        """Estimate DOA from stereo binaural signal.

        Args:
            stereo: (N, 2) stereo signal

        Returns:
            LocalizationResult with estimated DOA per frame
        """
        raise NotImplementedError

    def _make_frames(self, stereo: np.ndarray):
        """Yield (frame, center_sample_index) tuples from stereo signal."""
        n = len(stereo)
        for start in range(0, n - self.frame_len + 1, self.frame_hop):
            end = start + self.frame_len
            center = start + self.frame_len // 2
            yield stereo[start:end], center

    def n_frames(self, signal_len: int) -> int:
        """Number of frames for a signal of given length."""
        if signal_len < self.frame_len:
            return 0
        return (signal_len - self.frame_len) // self.frame_hop + 1
