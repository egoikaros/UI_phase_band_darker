# eeg_metrics/realtime_adapter.py
# -*- coding: utf-8 -*-

from typing import Dict, Any, Optional, Sequence
import numpy as np

from eeg_metrics.configs import BandPowerConfig, MetricConfig
from eeg_metrics.window import WindowMetricComputer

from app_config import (
    RAW_CHANNEL_NAMES,
    DERIVED_CHANNEL_NAMES,
    derive_central_bipolar,
)

from eeg_metrics.state_level import (
    attention_score_to_level,
    meditation_score_to_level,
    arousal_score_to_level,
    valence_proxy_score_to_level,
    emotion_score_to_level,
)


DEFAULT_BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def _to_channel_first(data, channel_names=None):
    """
    将 EEG 数据统一整理成 [n_channels, n_samples]。

    当前界面缓存通常是：
        [n_samples, 4]

    eeg_metrics.window 计算推荐：
        [n_channels, n_samples]
    """

    x = np.asarray(data, dtype=float)

    if x.ndim == 1:
        return x

    if x.ndim != 2:
        raise ValueError("EEG data must be 1D or 2D array.")

    if channel_names is None:
        return x

    n_ch = len(channel_names)

    # 当前 UI 输入通常为 [n_samples, n_channels]
    if x.shape[1] == n_ch and x.shape[0] != n_ch:
        return x.T

    return x


def _safe_get(metrics: Dict[str, Any], candidates: Sequence[str]):
    """
    从 metrics 里按候选名取第一个存在的指标。
    """

    for name in candidates:
        if name in metrics:
            value = metrics[name]
            if value is None:
                continue
            try:
                if hasattr(value, 'iloc'):
                    value = float(value.iloc[0])
                else:
                    value = float(value)
                if np.isfinite(value):
                    return value
            except Exception:
                continue

    return None


def _linear_score(value, low, high, inverse=False):
    """
    将原始比值映射到 0-100。
    用于 UI 显示，不改变原始指标的科学含义。

    inverse=True 表示原始值越低得分越高，例如 TBR。
    """

    if value is None:
        return None

    value = float(value)

    if inverse:
        value = high + low - value

    if high <= low:
        return None

    score = (value - low) / (high - low) * 100.0
    return float(np.clip(score, 0.0, 100.0))


def compute_realtime_metrics(
    eeg_window,
    fs: int,
    channel_names=None,
    attention_method="注意力算法 1：Engagement β/(α+θ)",
    meditation_method="冥想算法 1：relax_alpha_beta",
    emotion_method="情绪算法 1：VA 唤醒度",
    psd_method="welch",
    power_type="relative",
    channel_agg="mean",
    total_band=(1.0, 45.0),
    bands=None,
    faa_mode="temporal_proxy",
) -> Dict[str, Any]:
    """
    UI 实时指标统一入口。

    输入：
        eeg_window:
            [n_samples, n_channels] 或 [n_channels, n_samples]

    输出：
        {
            "attention": 0-100 or None,
            "meditation": 0-100 or None,
            "arousal_va": 0-100 or None,
            "valence_faa": 0-100 or None,
            "emotion": 0-100 or None,
            "raw": dict
        }
    """

    if bands is None:
        bands = DEFAULT_BANDS

    if channel_names is None:
        channel_names = ["O1", "O2", "T3", "T4"]

    raw = np.asarray(eeg_window, dtype=float)

    if list(channel_names) == list(RAW_CHANNEL_NAMES):
        # 原始输入为 [A1, C3, C4, A2]
        # 指标计算使用 [C3-A1, C4-A2]
        metric_data = derive_central_bipolar(raw)
        metric_channel_names = list(DERIVED_CHANNEL_NAMES)
    else:
        # 如果已经传入的是派生导联，则直接使用
        metric_data = raw
        metric_channel_names = channel_names

    x = _to_channel_first(metric_data, channel_names=metric_channel_names)

    # -------------------------------------------------
    # FAA 通道设置
    # -------------------------------------------------
    # strict:
    #     只使用真正的额叶通道 Fp1/F3/F7 与 Fp2/F4/F8。
    #
    # temporal_proxy:
    #     当前设备无额叶通道，用 T3/T4 做侧化代理。
    #
    # occipital_proxy:
    #     使用 O1/O2 做侧化代理。
    # -------------------------------------------------

    if faa_mode == "strict":
        # 当前设备没有 F3/F4/Fp1/Fp2，因此 strict 通常不会计算成功
        left_frontal_channels = ("Fp1", "F3", "F7")
        right_frontal_channels = ("Fp2", "F4", "F8")

    elif faa_mode == "central_proxy":
        # 当前设备推荐使用中央区 Alpha 侧化代理
        left_frontal_channels = ("C3-A1",)
        right_frontal_channels = ("C4-A2",)

    else:
        # 默认使用 central proxy
        left_frontal_channels = ("C3-A1",)
        right_frontal_channels = ("C4-A2",)

    band_cfg = BandPowerConfig(
        fs=fs,
        bands=bands,
        total_band=total_band,
        psd_method=psd_method,
        welch_nperseg_sec=2.0,
        welch_noverlap_ratio=0.5,
        detrend=True,
        zscore=False,
        # use_log_power=False,
    )

    metric_cfg = MetricConfig(
        power_type=power_type,
        channel_agg=channel_agg,
        compute_attention=True,
        compute_relaxation=True,
        compute_arousal=True,
        compute_emotion=True,
        left_frontal_channels=left_frontal_channels,
        right_frontal_channels=right_frontal_channels,
    )
    
    computer = WindowMetricComputer(
        band_cfg=band_cfg,
        metric_cfg=metric_cfg,
    )

    WINDOW_SEC = 4.0
    STEP_SEC = 1.0
    
    
    raw = computer.compute_over_windows(
        data=x,
        window_sec=WINDOW_SEC,
        step_sec=STEP_SEC,
        # channel_names=ch_names,
    )

    # -------------------------------------------------
    # 1. 注意力算法选择
    # -------------------------------------------------
    if attention_method.startswith("注意力算法 1"):
        att_raw = _safe_get(raw, ["engagement_beta_alpha_theta"])
        attention = _linear_score(att_raw, low=0.2, high=3.0)

    elif attention_method.startswith("注意力算法 2"):
        att_raw = _safe_get(raw, ["engagement_beta_alpha"])
        attention = _linear_score(att_raw, low=0.2, high=3.0)

    elif attention_method.startswith("注意力算法 3"):
        att_raw = _safe_get(raw, ["TBR_theta_beta"])
        attention = _linear_score(att_raw, low=0.5, high=5.0, inverse=True)

    else:
        attention = None

    # -------------------------------------------------
    # 2. 冥想 / 放松算法选择
    # -------------------------------------------------
    if meditation_method.startswith("冥想算法 1"):
        med_raw = _safe_get(raw, ["relax_alpha_beta"])
        meditation = _linear_score(med_raw, low=0.2, high=5.0)
        
    elif meditation_method.startswith("冥想算法 2"):
        med_raw = _safe_get(raw, ["relax_alpha_theta"])
        meditation = _linear_score(med_raw, low=0.2, high=5.0)
        
    elif meditation_method.startswith("冥想算法 3"):
        med_ab = _safe_get(raw, ["relax_alpha_beta"])
        med_at = _safe_get(raw, ["relax_alpha_theta"])

        s1 = _linear_score(med_ab, low=0.2, high=5.0)
        s2 = _linear_score(med_at, low=0.2, high=5.0)

        vals = [v for v in [s1, s2] if v is not None]
        meditation = float(np.mean(vals)) if vals else None

    else:
        meditation = None

    # -------------------------------------------------
    # 3. VA 唤醒度
    # -------------------------------------------------
    # 你原来 window 中可能只有 arousal。
    # 这里将 arousal_beta_alpha 映射成 VA 的 Arousal 维度。
    # -------------------------------------------------
    arousal_raw = _safe_get(raw, [
        "arousal_beta_alpha",
        "arousal_beta_alpha_theta",
        "VA_arousal",
        "arousal",
    ])
    arousal_va = _linear_score(arousal_raw, low=0.2, high=3.0)

    # -------------------------------------------------
    # 4. FAA 效价
    # -------------------------------------------------
    # 不同版本 window.py 里 FAA 的字段名可能不同，
    # 所以这里用候选字段名做兼容。
    # -------------------------------------------------
    faa_raw = _safe_get(raw, [
        "FAA",
        "faa",
        "frontal_alpha_asymmetry",
        "valence_faa",
        "emotion_faa",
        "alpha_asymmetry",
    ])

    if faa_raw is not None:
        # FAA 原始值通常可能正负分布，这里映射到 0-100。
        valence_faa = 50.0 + 25.0 * np.tanh(float(faa_raw))
        valence_faa = float(np.clip(valence_faa, 0.0, 100.0))
    else:
        valence_faa = None

    # -------------------------------------------------
    # 5. 情绪算法选择
    # -------------------------------------------------
    # 为了兼容你原来的单个“情绪值”卡片：
    #   情绪算法 1：只看 VA 唤醒度
    #   情绪算法 2：只看 FAA 效价
    #   情绪算法 3：VA + FAA 融合
    # -------------------------------------------------
    if emotion_method.startswith("情绪算法 1"):
        emotion = arousal_va

    elif emotion_method.startswith("情绪算法 2"):
        emotion = valence_faa
    
    elif emotion_method.startswith("情绪算法 3"):
        vals = [v for v in [arousal_va, valence_faa] if v is not None]
        emotion = float(np.mean(vals)) if vals else None

    else:
        emotion = None

    return {
        "attention": attention,
        "attention_level": attention_score_to_level(attention),

        "meditation": meditation,
        "meditation_level": meditation_score_to_level(meditation),

        "emotion": emotion,
        "emotion_level": emotion_score_to_level(
            emotion,
            emotion_method=emotion_method,
        ),

        "arousal_va": arousal_va,
        "arousal_va_level": arousal_score_to_level(arousal_va),

        "valence_faa": valence_faa,
        "valence_faa_level": valence_proxy_score_to_level(valence_faa),

        "raw": raw,
    }