import numpy as np

from .configs import (
    FilterConfig,
    PhaseConfig,
    FrequencyConfig,
    CompensationConfig,
)
from .filtering import NarrowBandFilter
from .phase_methods import estimate_phase_from_band_signal
from .frequency import estimate_alpha_frequency
from .compensation import compensate_phase


class WindowPhaseEstimator:
    """
    单窗口相位估计器。
    
    输入：
        原始 EEG 窗口 x_win
    
    流程：
        x_win
        → FIR/IIR 窄带滤波
        → 当前端点相位估计
        → alpha 频率估计
        → 相位补偿
        → phase_current
    """

    def __init__(
        self,
        filter_config: FilterConfig,
        phase_config: PhaseConfig = None,
        freq_config: FrequencyConfig = None,
        comp_config: CompensationConfig = None,
    ):
        self.filter_config = filter_config
        self.phase_config = phase_config or PhaseConfig()
        self.freq_config = freq_config or FrequencyConfig()
        self.comp_config = comp_config or CompensationConfig()

        self.nb_filter = NarrowBandFilter(filter_config)

    def estimate(self, x_win, return_details=True):
        x_win = np.asarray(x_win, dtype=float)

        x_band = self.nb_filter.filter_window(x_win)

        phase_filt, amp_filt = estimate_phase_from_band_signal(
            x_band=x_band,
            fs=self.filter_config.fs,
            phase_config=self.phase_config,
        )

        f_alpha = estimate_alpha_frequency(
            x_band=x_band,
            fs=self.filter_config.fs,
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
            "x_band": x_band,
            "filter_type": self.filter_config.filter_type,
            "phase_method": self.phase_config.method,
            "frequency_method": self.freq_config.method,
            "compensation_method": self.comp_config.method,
            "extra_delay_sec": self.comp_config.extra_delay_sec,
        }

        if self.comp_config.method == "group_delay":
            details["filter_delay_sec"] = self.nb_filter.get_group_delay_sec(f_alpha)

        if self.comp_config.method == "phase_response":
            details["filter_phase_response_rad"] = self.nb_filter.get_phase_response(f_alpha)

        return details