# eeg_phase/phase_manager.py
# -*- coding: utf-8 -*-

import numpy as np

from .configs import FilterConfig, PhaseConfig, FrequencyConfig, CompensationConfig
from .realtime import RealtimePhaseEstimator
from .phase_trigger import PhaseTriggerDetector

from app_config import RAW_CHANNEL_NAMES, DERIVED_CHANNEL_NAMES, derive_central_bipolar


def wrap_phase_rad(x):
    """
    wrap to [-pi, pi]
    """
    return np.angle(np.exp(1j * x))


class RealtimeMultiChannelPhaseManager:
    """
    多通道实时相位管理器。

    作用：
        1. 为 O1/O2/T3/T4 分别维护一个 RealtimePhaseEstimator
        2. 每次输入新的 EEG batch，只处理新增数据
        3. 保存每个通道的最新相位结果
        4. 根据 UI 选择的相位算法返回对应相位值
    """

    def __init__(
        self,
        fs=500,
        channel_names=("O1", "O2", "T3", "T4"),
        band=(8.0, 12.0),
        filter_type="fir",
        fir_duration_sec=0.75,
        fir_window="hamming",
        iir_order=4,
        phase_method="ar_hilbert",
        ar_pad_sec=0.5,
        ar_order=20,
        ar_ridge=1e-3,
        comp_method="phase_response",
        extra_delay_sec=0.0,
        window_sec=4.0,
        use_frequency_tracker=True,
        
        trigger_enabled=True,
        trigger_target_phase_deg=0.0,
        trigger_tolerance_deg=40.0,
        trigger_refractory_sec=0.08,
        phase_update_chunk_size=None,
    ):
        self.fs = fs
        self.channel_names = list(channel_names)
        self.phase_source_names = list(DERIVED_CHANNEL_NAMES)
        self.band = band
        self.window_sec = window_sec

        self.filter_config = FilterConfig(
            fs=fs,
            band=band,
            filter_type=filter_type,
            fir_duration_sec=fir_duration_sec,
            fir_window=fir_window,
            iir_order=iir_order,
        )

        self.phase_config = PhaseConfig(
            method=phase_method,
            pad_sec=ar_pad_sec,
            ar_order=ar_order,
            ar_ridge=ar_ridge,
        )

        self.freq_config = FrequencyConfig(
            method="fixed",
            fixed_freq=float(np.mean(band)),
            f_min=band[0],
            f_max=band[1],
        )

        self.comp_config = CompensationConfig(
            method=comp_method,
            extra_delay_sec=extra_delay_sec,
        )

        self.use_frequency_tracker = use_frequency_tracker

        self.estimators = {}
        self.latest_details = {}

        self._build_estimators()
        
        # TODO 相位触发部分
        self.phase_update_chunk_size = phase_update_chunk_size

        if self.phase_update_chunk_size is None:
            f_max = band[1]
            max_phase_step_deg = 90.0
            self.phase_update_chunk_size = int(
                np.floor(max_phase_step_deg * fs / (360.0 * f_max))
            )
            self.phase_update_chunk_size = max(1, self.phase_update_chunk_size)

        self.trigger_detector = PhaseTriggerDetector(
            target_phase_rad=np.deg2rad(trigger_target_phase_deg),
            tolerance_rad=np.deg2rad(trigger_tolerance_deg),
            refractory_sec=trigger_refractory_sec,
            amp_threshold=None,
            enabled=trigger_enabled,
        )

        self.latest_trigger_event = None
        self.pending_trigger_events = []

    def _build_estimators(self):
        self.estimators.clear()
        self.latest_details.clear()

        for ch in self.phase_source_names:
            self.estimators[ch] = RealtimePhaseEstimator(
                filter_config=self.filter_config,
                phase_config=self.phase_config,
                freq_config=self.freq_config,
                comp_config=self.comp_config,
                window_sec=self.window_sec,
                use_frequency_tracker=self.use_frequency_tracker,
            )
            self.latest_details[ch] = None

    def update_batch(self, batch):
        """
        输入实时 EEG 新数据。

        batch:
            shape = [n_samples, n_channels]

        返回：
            {
                "latest_details": ...,
                "trigger_events": [...]
            }
        """

        if batch is None:
            return None

        batch = np.asarray(batch, dtype=float)

        if batch.ndim != 2:
            return None

        if batch.shape[1] != len(self.channel_names):
            return None

        trigger_events = []

        n = batch.shape[0]
        step = self.phase_update_chunk_size
        
        for start in range(0, n, step):
            end = min(start + step, n)
            sub_batch = batch[start:end]
            
            derived_batch = derive_central_bipolar(sub_batch)

            for ch_idx, ch_name in enumerate(self.phase_source_names):
                raw_chunk = derived_batch[:, ch_idx]
                result = self.estimators[ch_name].update(
                    raw_chunk,
                    return_details=True,
                )

                if result is not None:
                    self.latest_details[ch_name] = result

            # 每个 sub_chunk 之后，都根据当前 phase_method 取一次相位结果
            phase_result = self.get_phase_result(
                getattr(self, "current_phase_method", "相位算法 1")
            )

            phase_rad = phase_result.get("phase_rad")
            f_alpha = phase_result.get("f_alpha")
            amp = phase_result.get("amp")

            details = phase_result.get("details")
            current_time = self._extract_current_time(details)
            current_sample_index = self._extract_current_sample_index(details)
            phase_source = self._extract_phase_source(details)

            event = self.trigger_detector.update(
                phase_rad=phase_rad,
                current_time=current_time,
                f_alpha=f_alpha,
                amp=amp,
                extra_info={
                    "phase_method": getattr(
                        self,
                        "current_phase_method",
                        "相位算法 1",
                    ),
                    "sample_index": current_sample_index,
                    "phase_source": phase_source,
                },
            )

            if event is not None:
                self.latest_trigger_event = event
                self.pending_trigger_events.append(event)
                trigger_events.append(event)

        return {
            "latest_details": self.latest_details,
            "trigger_events": trigger_events,
        }

    def get_phase_result(self, method_name="相位算法 1"):
        """
        根据 UI 中的相位算法选择，返回一个统一 phase 结果。

        返回：
            {
                "phase": float or None,         # degree
                "phase_rad": float or None,     # rad
                "f_alpha": float or None,
                "amp": float or None,
                "details": dict
            }
        """
        self.current_phase_method = method_name
        
        if method_name is None:
            method_name = "相位算法 1"

        if method_name.startswith("相位算法 1"):
            return self._single_channel_phase("C3-A1")

        elif method_name.startswith("相位算法 2"):
            return self._single_channel_phase("C4-A2")

        elif method_name.startswith("相位算法 3"):
            return self._phase_difference("C3-A1", "C4-A2")

        elif method_name.startswith("相位算法 4"):
            return self._mean_phase(["C3-A1", "C4-A2"])

        else:
            return self._single_channel_phase("C3-A1")

    def _single_channel_phase(self, ch_name):
        detail = self.latest_details.get(ch_name)

        if detail is None:
            return self._empty_result()

        phase_rad = detail.get("phase_current", None)

        if phase_rad is None:
            return self._empty_result()

        phase_rad = float(wrap_phase_rad(phase_rad))
        phase_deg = float(np.rad2deg(phase_rad))

        return {
            "phase": phase_deg,
            "phase_rad": phase_rad,
            "f_alpha": detail.get("f_alpha", None),
            "amp": detail.get("amp_filt", None),
            "details": {
                ch_name: detail,
            },
        }

    def _phase_difference(self, ch_left, ch_right):
        d1 = self.latest_details.get(ch_left)
        d2 = self.latest_details.get(ch_right)

        if d1 is None or d2 is None:
            return self._empty_result()

        p1 = d1.get("phase_current", None)
        p2 = d2.get("phase_current", None)

        if p1 is None or p2 is None:
            return self._empty_result()

        phase_rad = float(wrap_phase_rad(p1 - p2))
        phase_deg = float(np.rad2deg(phase_rad))

        f_values = []
        for d in [d1, d2]:
            f = d.get("f_alpha", None)
            if f is not None and np.isfinite(f):
                f_values.append(float(f))

        f_alpha = float(np.mean(f_values)) if f_values else None

        return {
            "phase": phase_deg,
            "phase_rad": phase_rad,
            "f_alpha": f_alpha,
            "amp": None,
            "details": {
                ch_left: d1,
                ch_right: d2,
            },
        }

    def _mean_phase(self, ch_list):
        vectors = []
        f_values = []
        amp_values = []
        details = {}

        for ch in ch_list:
            detail = self.latest_details.get(ch)
            if detail is None:
                continue

            phase = detail.get("phase_current", None)
            if phase is None:
                continue

            vectors.append(np.exp(1j * phase))
            details[ch] = detail

            f = detail.get("f_alpha", None)
            if f is not None and np.isfinite(f):
                f_values.append(float(f))

            amp = detail.get("amp_filt", None)
            if amp is not None and np.isfinite(amp):
                amp_values.append(float(amp))

        if len(vectors) == 0:
            return self._empty_result()

        phase_rad = float(np.angle(np.mean(vectors)))
        phase_deg = float(np.rad2deg(phase_rad))

        f_alpha = float(np.mean(f_values)) if f_values else None
        amp = float(np.mean(amp_values)) if amp_values else None

        return {
            "phase": phase_deg,
            "phase_rad": phase_rad,
            "f_alpha": f_alpha,
            "amp": amp,
            "details": details,
        }

    def reset(self):
        for estimator in self.estimators.values():
            estimator.reset()

        for ch in self.channel_names:
            self.latest_details[ch] = None

        self.trigger_detector.reset()
        self.latest_trigger_event = None
        self.pending_trigger_events.clear()

    def _empty_result(self):
        return {
            "phase": None,
            "phase_rad": None,
            "f_alpha": None,
            "amp": None,
            "details": None,
        }
    
    def set_phase_method(self, method_name):
        self.current_phase_method = method_name


    def set_trigger_enabled(self, enabled: bool):
        self.trigger_detector.enabled = bool(enabled)


    def set_trigger_target_phase_deg(self, phase_deg):
        self.trigger_detector.set_target_phase_deg(phase_deg)


    def get_pending_trigger_events(self):
        events = list(self.pending_trigger_events)
        self.pending_trigger_events.clear()
        return events


    def _extract_current_time(self, details):
        """
        从 details 中提取 current_time。
        单通道时 details={ch: detail}
        平均相位或相位差时 details={ch1: detail1, ch2: detail2}
        """

        if not details:
            return None

        times = []

        for _, d in details.items():
            if d is None:
                continue
            t = d.get("current_time", None)
            if t is not None and np.isfinite(t):
                times.append(float(t))

        if len(times) == 0:
            return None

        return float(np.mean(times))

    def _extract_current_sample_index(self, details):
        """
        Extract the endpoint sample index represented by the current phase estimate.
        For mean/difference phase modes, all source channels should have the same index;
        if not, use their rounded mean.
        """
        if not details:
            return None

        indices = []
        for _, d in details.items():
            if d is None:
                continue
            idx = d.get("current_sample_index", None)
            if idx is not None and np.isfinite(idx):
                indices.append(float(idx))

        if len(indices) == 0:
            return None

        return int(round(float(np.mean(indices))))

    def _extract_phase_source(self, details):
        """Return source channel names such as C3-A1 or C3-A1+C4-A2."""
        if not details:
            return None

        names = [str(k) for k, v in details.items() if v is not None]
        if len(names) == 0:
            return None

        return "+".join(names)