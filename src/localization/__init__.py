"""Localization algorithms for binaural DOA estimation."""

from .ground_truth import compute_truth_doa, compute_truth_elevation
from .base import LocalizationResult, LocalizationAlgorithm
from .xcorr_itd import XCorrITD
from .gcc_phat import GCCPHAT
from .srp_phat import SRPPHAT
from .active_locator import ActiveLocator


def create_localizer(method: str, fs: int, frame_duration_ms: float = 50.0,
                     frame_hop_ms: float = 25.0,
                     head_radius: float = 0.09,
                     freq_range: tuple = None,
                     head_yaw_speed: float = 0.0,
                     active_head: bool = False,
                     verbose: bool = True) -> LocalizationAlgorithm:
    """Factory function to create a localization algorithm.

    Args:
        method: "xcorr_itd" | "gcc_phat" | "srp_phat"
        fs: sample rate
        frame_duration_ms: analysis frame length in ms
        frame_hop_ms: frame hop in ms
        head_radius: head radius in meters
        freq_range: (low, high) bandpass range
        verbose: if False, suppress diagnostic prints

    Returns:
        LocalizationAlgorithm instance
    """
    methods = {
        "xcorr_itd": XCorrITD,
        "gcc_phat": GCCPHAT,
        "srp_phat": SRPPHAT,
    }
    if active_head:
        return ActiveLocator(fs=fs, frame_duration_ms=frame_duration_ms,
                             frame_hop_ms=frame_hop_ms, head_radius=head_radius,
                             freq_range=freq_range, verbose=verbose)

    cls = methods.get(method)
    if cls is None:
        raise ValueError(f"Unknown localization method: {method}. "
                         f"Choose from {list(methods.keys())}")

    kwargs = dict(fs=fs, frame_duration_ms=frame_duration_ms,
                  frame_hop_ms=frame_hop_ms, head_radius=head_radius,
                  head_yaw_speed=head_yaw_speed, active_head=active_head)
    if freq_range is not None:
        kwargs["freq_range"] = freq_range
    if method == "srp_phat":
        kwargs.pop("freq_range", None)  # handled differently
        return SRPPHAT(fs=fs, frame_duration_ms=frame_duration_ms,
                       frame_hop_ms=frame_hop_ms, head_radius=head_radius,
                       freq_range=freq_range)
    return cls(**kwargs)


def localize(stereo, fs, method="gcc_phat", **kwargs):
    """Convenience function: localize stereo signal with given method.

    Args:
        stereo: (N, 2) stereo array
        fs: sample rate
        method: algorithm name
        **kwargs: passed to create_localizer

    Returns:
        LocalizationResult
    """
    loc = create_localizer(method, fs, **kwargs)
    return loc.localize(stereo)


__all__ = [
    "compute_truth_doa", "compute_truth_elevation",
    "LocalizationResult", "LocalizationAlgorithm",
    "XCorrITD", "GCCPHAT", "SRPPHAT",
    "create_localizer", "localize",
]
