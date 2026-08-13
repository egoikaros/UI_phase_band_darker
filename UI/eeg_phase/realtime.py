from collections import deque
import numpy as np

from .configs import (
    PhaseConfig,
    FrequencyConfig,
    CompensationConfig,
)
from .filtering import NarrowBandFilter, StatefulNarrowBandFilter
from .phase_methods import estimate_phase_from_band_signal
from .frequency import estimate_alpha_frequency, AlphaFrequencyTracker
from .compensation import compensate_phase


class RealtimePhaseEstimator:
    """
    实时相位估计器。
    
    特点：
    1. 保留滤波器状态；
    2. 维护原始信号 buffer 和窄带信号 buffer；
    3. 每次输入 chunk 后，可以返回当前相位；
    4. 支持频率跟踪。
    """

    def __init__(
        self,
        filter_config,
        phase_config: PhaseConfig = None,
        freq_config: FrequencyConfig = None,
        comp_config: CompensationConfig = None,
        window_sec=4.0,
        use_frequency_tracker=True,
    ):
        self.filter_config = filter_config
        self.phase_config = phase_config or PhaseConfig()
        self.freq_config = freq_config or FrequencyConfig()
        self.comp_config = comp_config or CompensationConfig()

        self.fs = filter_config.fs
        self.window_sec = window_sec
        self.window_samples = int(round(window_sec * self.fs))

        self.nb_filter = NarrowBandFilter(filter_config)
        self.stream_filter = StatefulNarrowBandFilter(self.nb_filter)

        self.raw_buffer = deque(maxlen=self.window_samples)
        self.band_buffer = deque(maxlen=self.window_samples)

        self.sample_index = 0

        self.use_frequency_tracker = use_frequency_tracker

        self.freq_tracker = AlphaFrequencyTracker(
            fs=self.fs,
            f_init=self.freq_config.fixed_freq,
            f_min=self.freq_config.f_min,
            f_max=self.freq_config.f_max,
            smooth_tau=0.5,
        )

    def update(self, raw_chunk, return_details=True):
        """
        输入一段新 EEG 数据，返回当前相位估计。
        
        raw_chunk:
            一维数组，最新 EEG 数据。
        """
        raw_chunk = np.asarray(raw_chunk, dtype=float)

        band_chunk = self.stream_filter.process_chunk(raw_chunk)

        for x in raw_chunk:
            self.raw_buffer.append(x)

        for y in band_chunk:
            self.band_buffer.append(y)

        self.sample_index += len(raw_chunk)
        # Index of the endpoint sample represented by this phase estimate.
        # self.sample_index is one-past-the-end after the increment above,
        # so the current endpoint sample is self.sample_index - 1.
        current_sample_index = int(self.sample_index - 1)

        if len(self.band_buffer) < self.window_samples:
            return None

        x_band = np.asarray(self.band_buffer, dtype=float)

        phase_filt, amp_filt = estimate_phase_from_band_signal(
            x_band=x_band,
            fs=self.fs,
            phase_config=self.phase_config,
        )

        current_time = current_sample_index / self.fs

        if self.use_frequency_tracker:
            f_alpha = self.freq_tracker.update(phase_filt, current_time)
        else:
            f_alpha = estimate_alpha_frequency(
                x_band=x_band,
                fs=self.fs,
                freq_config=self.freq_config,
            )

        phase_current = compensate_phase(
            phase_filt=phase_filt,
            f_alpha=f_alpha,
            nb_filter=self.nb_filter,
            comp_config=self.comp_config,
        )

        if not return_details:
            return phase_current

        details = {
            "phase_current": phase_current,
            "phase_filt": phase_filt,
            "amp_filt": amp_filt,
            "f_alpha": f_alpha,
            "current_time": current_time,
            "current_sample_index": current_sample_index,
            "raw_chunk": raw_chunk,
            "band_chunk": band_chunk,
            "filter_type": self.filter_config.filter_type,
            "phase_method": self.phase_config.method,
            "compensation_method": self.comp_config.method,
        }

        if self.comp_config.method == "group_delay":
            details["filter_delay_sec"] = self.nb_filter.get_group_delay_sec(f_alpha)

        if self.comp_config.method == "phase_response":
            details["filter_phase_response_rad"] = self.nb_filter.get_phase_response(f_alpha)

        return details

    def reset(self):
        self.raw_buffer.clear()
        self.band_buffer.clear()
        self.stream_filter.reset()
        self.freq_tracker.reset()
        self.sample_index = 0