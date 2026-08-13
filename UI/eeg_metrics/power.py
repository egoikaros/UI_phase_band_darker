import numpy as np
from scipy import signal

from .configs import BandPowerConfig
from .utils import as_2d_channels_first


def preprocess_window(x, cfg: BandPowerConfig):
    """Detrend and optionally z-score each channel in a window."""
    x = np.asarray(x, dtype=float)

    if cfg.detrend:
        x = signal.detrend(x, axis=-1)

    if cfg.zscore:
        mean = np.mean(x, axis=-1, keepdims=True)
        std = np.std(x, axis=-1, keepdims=True) + cfg.eps
        x = (x - mean) / std

    return x

# | 方法          | 主要逻辑              | 适用特点                 |
# | ----------- | ----------------- | -------------------- |
# | Welch       | 将信号分段、重叠、平均得到 PSD | 默认方法，稳定性较好，适合实时窗口估计  |
# | Periodogram | 直接对整个窗口估计功率谱      | 简单，但方差较大             |
# | Multitaper  | 多窗谱估计，需要 `mne`    | 频谱估计更稳健，但依赖更重、计算成本更高 |

def compute_psd(data, cfg: BandPowerConfig):
    """
    Compute PSD for EEG data.

    Parameters
    ----------
    data:
        [n_samples] or [n_channels, n_samples]

    Returns
    -------
    freqs:
        [n_freqs]
    psd:
        [n_channels, n_freqs]
    """
    x = as_2d_channels_first(data)
    x = preprocess_window(x, cfg)

    method = cfg.psd_method.lower()
    fs = cfg.fs

    if method == "welch":
        nperseg = int(round(cfg.welch_nperseg_sec * fs))
        nperseg = min(max(nperseg, 8), x.shape[-1])
        noverlap = int(round(nperseg * cfg.welch_noverlap_ratio))

        freqs, psd = signal.welch(
            x,
            fs=fs,
            nperseg=nperseg,
            noverlap=noverlap,
            axis=-1,
        )
        return freqs, psd

    if method == "periodogram":
        freqs, psd = signal.periodogram(x, fs=fs, axis=-1)
        return freqs, psd

    if method == "multitaper":
        try:
            from mne.time_frequency import psd_array_multitaper
        except ImportError as exc:
            raise ImportError("multitaper requires mne: pip install mne") from exc

        psd, freqs = psd_array_multitaper(
            x,
            sfreq=fs,
            adaptive=True,
            normalization="full",
            verbose=False,
        )
        return freqs, psd

    raise ValueError("psd_method must be 'welch', 'periodogram', or 'multitaper'.")


def bandpower_from_psd(freqs, psd, band, eps=1e-12):
    """Integrate PSD over a frequency band for each channel."""
    fmin, fmax = band
    mask = (freqs >= fmin) & (freqs <= fmax)

    if not np.any(mask):
        return np.full(psd.shape[0], np.nan)

    p = np.trapz(psd[:, mask], freqs[mask], axis=-1)
    return np.maximum(p, eps)


def compute_band_powers(data, cfg: BandPowerConfig):
    """
    Compute absolute, relative, and log band powers.

    Returns a dictionary. Each band has shape [n_channels].
    """
    freqs, psd = compute_psd(data, cfg)

    total_power = bandpower_from_psd(freqs, psd, cfg.total_band, cfg.eps)

    absolute = {}
    relative = {}
    log_power = {}

    for name, band in cfg.bands.items():
        p = bandpower_from_psd(freqs, psd, band, cfg.eps)
        absolute[name] = p
        relative[name] = p / (total_power + cfg.eps)
        log_power[name] = np.log(p + cfg.eps)

    return {
        "freqs": freqs,
        "psd": psd,
        "absolute": absolute,
        "relative": relative,
        "log": log_power,
    }


def select_power_dict(power_result, power_type):
    power_type = power_type.lower()

    if power_type == "absolute":
        return power_result["absolute"]
    if power_type == "relative":
        return power_result["relative"]
    if power_type == "log":
        return power_result["log"]

    raise ValueError("power_type must be 'absolute', 'relative', or 'log'.")
