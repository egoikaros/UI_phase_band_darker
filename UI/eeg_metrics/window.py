from collections import deque
import numpy as np
import pandas as pd

from .configs import BandPowerConfig, MetricConfig
from .power import compute_band_powers
from .indices import compute_indices
from .utils import as_2d_channels_first, maybe_transpose_to_channels_first


class WindowMetricComputer:
    """Compute EEG metrics for one window or over sliding windows."""

    def __init__(self, band_cfg: BandPowerConfig, metric_cfg: MetricConfig = None):
        self.band_cfg = band_cfg
        self.metric_cfg = metric_cfg or MetricConfig()

    def compute_window(self, data_window, channel_names=None, include_channel_powers=True):
        """
        Compute all configured metrics for one EEG window.

        data_window:
            [n_samples] or [n_channels, n_samples]
        """
        power_result = compute_band_powers(data_window, self.band_cfg)
        metrics = compute_indices(power_result, channel_names, self.metric_cfg)

        if include_channel_powers:
            for power_type in ("absolute", "relative", "log"):
                for band_name, values in power_result[power_type].items():
                    for ch_idx, v in enumerate(values):
                        key = f"{power_type}_{band_name}_ch{ch_idx}"
                        metrics[key] = float(v)
                    metrics[f"{power_type}_{band_name}_mean"] = float(np.nanmean(values))

        return metrics

    def compute_over_windows(self, data, window_sec=4.0, step_sec=1.0, channel_names=None):
        x = as_2d_channels_first(data)
        fs = self.band_cfg.fs
        n_samples = x.shape[-1]

        win_len = int(round(window_sec * fs))
        step_len = int(round(step_sec * fs))

        rows = []
        for start in range(0, n_samples - win_len + 1, step_len):
            end = start + win_len
            x_win = x[:, start:end]

            row = {
                "start_idx": start,
                "end_idx": end,
                "time_start": start / fs,
                "time_end": (end - 1) / fs,
                "time_center": (start + end - 1) / (2 * fs),
            }
            row.update(self.compute_window(x_win, channel_names=channel_names))
            rows.append(row)

        return pd.DataFrame(rows)


class OnlineWindowMetricEngine:
    """
    Online window-level metric engine.

    Bluetooth packets can have arbitrary length. This engine maintains a rolling
    buffer and outputs metrics every `step_sec` once `window_sec` is available.
    """

    def __init__(self, fs, window_sec=4.0, step_sec=1.0, n_channels=1,
                 channel_names=None, band_cfg=None, metric_cfg=None):
        self.fs = fs
        self.window_sec = window_sec
        self.step_sec = step_sec
        self.n_channels = n_channels
        self.channel_names = channel_names

        self.window_samples = int(round(window_sec * fs))
        self.step_samples = int(round(step_sec * fs))

        self.band_cfg = band_cfg or BandPowerConfig(fs=fs)
        self.metric_cfg = metric_cfg or MetricConfig()
        self.computer = WindowMetricComputer(self.band_cfg, self.metric_cfg)

        self.buffers = [deque(maxlen=self.window_samples) for _ in range(n_channels)]
        self.sample_counter = 0
        self.samples_since_output = 0

    def update(self, samples):
        """
        Add new samples and return a list of metric rows.

        samples:
            single-channel: [n_samples]
            multi-channel: [n_channels, n_samples] or [n_samples, n_channels]
        """
        x = maybe_transpose_to_channels_first(samples, n_channels=self.n_channels)

        outputs = []
        for i in range(x.shape[-1]):
            for ch in range(self.n_channels):
                self.buffers[ch].append(float(x[ch, i]))

            self.sample_counter += 1
            self.samples_since_output += 1

            if len(self.buffers[0]) < self.window_samples:
                continue
            if self.samples_since_output < self.step_samples:
                continue

            self.samples_since_output = 0

            window = np.asarray([list(buf) for buf in self.buffers], dtype=float)
            row = {
                "start_idx": self.sample_counter - self.window_samples,
                "end_idx": self.sample_counter,
                "time_start": (self.sample_counter - self.window_samples) / self.fs,
                "time_end": (self.sample_counter - 1) / self.fs,
                "time_center": (self.sample_counter - self.window_samples / 2) / self.fs,
            }
            row.update(self.computer.compute_window(window, channel_names=self.channel_names))
            outputs.append(row)

        return outputs
