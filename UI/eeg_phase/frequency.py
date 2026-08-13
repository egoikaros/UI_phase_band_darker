import numpy as np
from scipy import signal
from scipy.signal import hilbert

from .configs import FrequencyConfig


def estimate_alpha_frequency(
    x_band,
    fs,
    freq_config: FrequencyConfig,
):
    """
    根据当前窄带窗口估计 alpha 频率。
    """
    x_band = np.asarray(x_band, dtype=float)

    method = freq_config.method.lower()
    f_min = freq_config.f_min
    f_max = freq_config.f_max

    if method == "fixed":
        return float(freq_config.fixed_freq)

    if method == "psd_peak":
        nperseg = min(len(x_band), int(2 * fs))

        if nperseg < 8:
            return float(freq_config.fixed_freq)

        freqs, psd = signal.welch(
            x_band,
            fs=fs,
            nperseg=nperseg,
            noverlap=nperseg // 2,
        )

        mask = (freqs >= f_min) & (freqs <= f_max)

        if not np.any(mask):
            return float(freq_config.fixed_freq)

        f_peak = freqs[mask][np.argmax(psd[mask])]
        return float(f_peak)

    if method == "hilbert_median":
        analytic = hilbert(x_band)
        phase = np.unwrap(np.angle(analytic))

        inst_freq = np.diff(phase) * fs / (2 * np.pi)
        inst_freq = inst_freq[np.isfinite(inst_freq)]

        mask = (inst_freq >= f_min) & (inst_freq <= f_max)

        if np.sum(mask) < 5:
            return float(freq_config.fixed_freq)

        return float(np.median(inst_freq[mask]))

    raise ValueError(
        "frequency method must be 'fixed', 'psd_peak', or 'hilbert_median'."
    )


class AlphaFrequencyTracker:
    """
    基于连续相位增量的实时 alpha 频率跟踪器。
    
    适合流式实时系统。
    """

    def __init__(
        self,
        fs,
        f_init=10.0,
        f_min=8.0,
        f_max=12.0,
        smooth_tau=0.5,
    ):
        self.fs = fs
        self.f_current = f_init
        self.f_min = f_min
        self.f_max = f_max
        self.smooth_tau = smooth_tau

        self.prev_phase = None
        self.prev_time = None

    def update(self, phase, t):
        from .utils import circular_diff

        if self.prev_phase is None:
            self.prev_phase = phase
            self.prev_time = t
            return self.f_current

        dt = t - self.prev_time

        if dt <= 0:
            return self.f_current

        dphi = circular_diff(phase, self.prev_phase)
        f_inst = dphi / (2 * np.pi * dt)

        if np.isfinite(f_inst):
            f_inst = np.clip(f_inst, self.f_min, self.f_max)
        else:
            f_inst = self.f_current

        alpha = np.exp(-dt / self.smooth_tau)
        self.f_current = alpha * self.f_current + (1 - alpha) * f_inst

        self.prev_phase = phase
        self.prev_time = t

        return float(self.f_current)

    def reset(self, f_init=None):
        if f_init is not None:
            self.f_current = f_init

        self.prev_phase = None
        self.prev_time = None