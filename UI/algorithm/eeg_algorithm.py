# algorithm/eeg_algorithm.py
# -*- coding: utf-8 -*-

from dataclasses import dataclass
from typing import Optional, Dict, Any

import numpy as np

from eeg_metrics.realtime_adapter import compute_realtime_metrics
from eeg_phase import RealtimeMultiChannelPhaseManager
from eeg_metrics.signal_quality import compute_signal_quality
from app_config import RAW_CHANNEL_NAMES, DERIVED_CHANNEL_NAMES

@dataclass
class AlgorithmConfig:
    fs: int = 500
    window_sec: float = 4.0

    channel_names: tuple = RAW_CHANNEL_NAMES
    
    # 实际用于指标计算的双极导联
    metric_channel_names: tuple = DERIVED_CHANNEL_NAMES

    attention_method: str = "注意力算法 2：β/α"
    meditation_method: str = "冥想算法 1"
    emotion_method: str = "情绪算法 1"
    phase_method: str = "相位算法 1"

    faa_mode: str = "temporal_proxy"

    # phase config
    phase_band: tuple = (8.0, 12.0)
    phase_filter_type: str = "fir"
    phase_comp_method: str = "phase_response"
    phase_window_sec: float = 4.0
    phase_ar_pad_sec: float = 0.5
    phase_ar_order: int = 20
    phase_extra_delay_sec: float = 0.0
    
    # 新增：相位触发
    phase_trigger_enabled: bool = True
    phase_trigger_target_deg: float = 0.0
    phase_trigger_tolerance_deg: float = 20.0
    phase_trigger_refractory_sec: float = 2.0
    
    # 相位锁定音量调制
    phase_volume_enabled: bool = True
    phase_volume_min: float = 0.08
    phase_volume_max: float = 0.65
    phase_volume_gamma: float = 1.0
    phase_volume_smooth_alpha: float = 0.25

class EEGAlgorithmManager:
    def __init__(self, config: Optional[AlgorithmConfig] = None):
        self.config = config if config is not None else AlgorithmConfig()
        
        self.phase_manager = RealtimeMultiChannelPhaseManager(
            fs=self.config.fs,
            channel_names=self.config.channel_names,
            band=self.config.phase_band,
            filter_type=self.config.phase_filter_type,
            comp_method=self.config.phase_comp_method,
            window_sec=self.config.phase_window_sec,
            ar_pad_sec=self.config.phase_ar_pad_sec,
            ar_order=self.config.phase_ar_order,
            extra_delay_sec=self.config.phase_extra_delay_sec,
            use_frequency_tracker=True,
            
            trigger_enabled=self.config.phase_trigger_enabled,
            trigger_target_phase_deg=self.config.phase_trigger_target_deg,
            trigger_tolerance_deg=self.config.phase_trigger_tolerance_deg,
            trigger_refractory_sec=self.config.phase_trigger_refractory_sec,
        )

        self.latest_phase_result = {
            "phase": None,
            "phase_rad": None,
            "f_alpha": None,
            "amp": None,
            "details": None,
        }
    
        self.current_phase_locked_volume = self.config.phase_volume_min
        self.current_phase_error_deg = None
        self.current_phase_weight = None

    def update_methods(
        self,
        attention_method=None,
        meditation_method=None,
        emotion_method=None,
        phase_method=None,
    ):
        if attention_method is not None:
            self.config.attention_method = attention_method

        if meditation_method is not None:
            self.config.meditation_method = meditation_method

        if emotion_method is not None:
            self.config.emotion_method = emotion_method

        if phase_method is not None:
            self.config.phase_method = phase_method

        self.latest_phase_result = self.phase_manager.get_phase_result(
            self.config.phase_method
        )

    def compute_all(self, eeg_buffer: np.ndarray) -> Dict[str, Any]:
        eeg_window = self._get_latest_window(eeg_buffer)

        phase_result = self.phase_manager.get_phase_result(
            self.config.phase_method
        )

        if eeg_window is None:
            return {
            "attention": None,
            "attention_level": "Unknown",

            "meditation": None,
            "meditation_level": "Unknown",

            "emotion": None,
            "emotion_level": "Unknown",

            "arousal_va": None,
            "arousal_va_level": "Unknown",

            "valence_faa": None,
            "valence_faa_level": "Unknown",

            "phase": phase_result.get("phase"),
            "phase_f_alpha": phase_result.get("f_alpha"),
            "phase_amp": phase_result.get("amp"),

            "raw_metrics": None,
            "phase_details": phase_result.get("details"),
        }

        metric_results = compute_realtime_metrics(
            eeg_window=eeg_window,
            fs=self.config.fs,
            channel_names=list(self.config.channel_names),  # ["A1", "C3", "C4", "A2"]
            attention_method=self.config.attention_method,
            meditation_method=self.config.meditation_method,
            emotion_method=self.config.emotion_method,
            faa_mode=self.config.faa_mode,
        )
        
        quality_result = compute_signal_quality(
            eeg_window=eeg_window,
            fs=self.config.fs,
            channel_names=list(self.config.channel_names),
        )
        
        raw_metrics = metric_results.get("raw")
        if raw_metrics is not None:
            # TODO 此处用于调试
            # print("Metric keys:", raw_metrics.keys())
            pass

        return {
            "attention": metric_results.get("attention"),
            "attention_level": metric_results.get("attention_level"),
            
            "meditation": metric_results.get("meditation"),
            "meditation_level": metric_results.get("meditation_level"),
            
            "emotion": metric_results.get("emotion"),
            "emotion_level": metric_results.get("emotion_level"),
            
            "arousal_va": metric_results.get("arousal_va"),
            "arousal_va_level": metric_results.get("arousal_va_level"),
            
            "valence_faa": metric_results.get("valence_faa"),
            "valence_faa_level": metric_results.get("valence_faa_level"),
            
            "phase": phase_result.get("phase"),
            "phase_f_alpha": phase_result.get("f_alpha"),
            "phase_amp": phase_result.get("amp"),
            
            "raw_metrics": metric_results.get("raw"),
            "phase_details": phase_result.get("details"),
            
            "signal_quality_score": quality_result.get("score"),
            "signal_quality_level": quality_result.get("level"),
            "signal_quality_detail": quality_result,
        }

    def _get_latest_window(self, eeg_buffer: np.ndarray):
        if eeg_buffer is None:
            return None

        eeg_buffer = np.asarray(eeg_buffer, dtype=float)

        if eeg_buffer.ndim != 2 or eeg_buffer.shape[1] != 4:
            return None

        need_samples = int(self.config.fs * self.config.window_sec)

        if len(eeg_buffer) < need_samples:
            return None

        return eeg_buffer[-need_samples:]
    
    def update_stream(self, batch):
        """
        实时数据流入口。
        处理新来的 batch，同时返回相位触发事件。
        """

        if batch is None:
            return []

        self.phase_manager.set_phase_method(self.config.phase_method)

        result = self.phase_manager.update_batch(batch)

        self.latest_phase_result = self.phase_manager.get_phase_result(
            self.config.phase_method
        )

        if result is None:
            return []

        return result.get("trigger_events", [])

    def compute_phase(self, eeg_window, fs, method_name):
        """
        相位算法接口。
        如果 eeg_phase 包已经实现，可以在这里调用。
        """
        return None
    
    def reset_stream_states(self):
        """
        开始新采集、断开设备、切换滤波器参数时调用。
        """
        self.phase_manager.reset()

        self.latest_phase_result = {
            "phase": None,
            "phase_rad": None,
            "f_alpha": None,
            "amp": None,
            "details": None,
        }

        self.current_phase_locked_volume = self.config.phase_volume_min
        self.current_phase_error_deg = None
        self.current_phase_weight = None
    
    def set_phase_trigger_enabled(self, enabled: bool):
        self.config.phase_trigger_enabled = bool(enabled)
        self.phase_manager.set_trigger_enabled(enabled)


    def set_phase_trigger_target_deg(self, phase_deg: float):
        self.config.phase_trigger_target_deg = float(phase_deg)

        if hasattr(self, "phase_manager"):
            self.phase_manager.set_trigger_target_phase_deg(phase_deg)
    
    def compute_phase_locked_volume(self):
        """
        根据 cos(当前相位 - 目标相位) 计算背景音乐音量。

        返回：
            {
                "volume": float,
                "phase_weight": float,
                "phase_error_deg": float,
                "current_phase_deg": float,
                "target_phase_deg": float,
            }
        """

        if not self.config.phase_volume_enabled:
            return None

        if self.latest_phase_result is None:
            return None

        current_phase_rad = self.latest_phase_result.get("phase_rad", None)

        if current_phase_rad is None:
            return None

        # 目标相位，单位：degree -> rad
        target_phase_deg = float(self.config.phase_trigger_target_deg)
        target_phase_rad = np.deg2rad(target_phase_deg)

        current_phase_rad = float(current_phase_rad)

        # circular phase difference
        phase_error_rad = np.angle(
            np.exp(1j * (current_phase_rad - target_phase_rad))
        )

        phase_error_deg = float(np.rad2deg(phase_error_rad))
        current_phase_deg = float(np.rad2deg(current_phase_rad))

        # 核心公式：[-1, 1] -> [0, 1]
        phase_weight = (1.0 + np.cos(phase_error_rad)) / 2.0
        phase_weight = float(np.clip(phase_weight, 0.0, 1.0))

        # 可选非线性增强
        gamma = max(0.1, float(self.config.phase_volume_gamma))
        phase_weight_nonlinear = phase_weight ** gamma

        v_min = float(self.config.phase_volume_min)
        v_max = float(self.config.phase_volume_max)

        raw_volume = v_min + (v_max - v_min) * phase_weight_nonlinear
        raw_volume = float(np.clip(raw_volume, 0.0, 1.0))

        # 平滑，避免音量快速抖动
        alpha = float(self.config.phase_volume_smooth_alpha)
        alpha = np.clip(alpha, 0.0, 1.0)

        if self.current_phase_locked_volume is None:
            smooth_volume = raw_volume
        else:
            smooth_volume = (
                alpha * raw_volume
                + (1.0 - alpha) * self.current_phase_locked_volume
            )

        self.current_phase_locked_volume = float(smooth_volume)
        self.current_phase_error_deg = phase_error_deg
        self.current_phase_weight = phase_weight

        return {
            "volume": self.current_phase_locked_volume,
            "phase_weight": phase_weight,
            "phase_error_deg": phase_error_deg,
            "current_phase_deg": current_phase_deg,
            "target_phase_deg": target_phase_deg,
        }