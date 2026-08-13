# eeg_metrics/intervention_effects.py
# -*- coding: utf-8 -*-

import os
import json
from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import signal


DEFAULT_BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


BAND_CN = {
    "delta": "Delta",
    "theta": "Theta",
    "alpha": "Alpha",
    "beta": "Beta",
    "gamma": "Gamma",
}


BAND_MEANING = {
    "delta": "慢波成分，清醒训练中明显升高时需要注意困倦、低频漂移或运动伪迹。",
    "theta": "常与困倦、疲劳、内源性注意波动相关；适度变化可观察，明显升高需结合任务解释。",
    "alpha": "常与放松、闭眼、内稳态增强相关；在放松/神经反馈中适度升高通常具有积极意义。",
    "beta": "常与警觉、任务参与和认知激活相关；升高可能代表激活增强，也可能受肌电影响。",
    "gamma": "高频活动，容易受到肌电和环境噪声影响；升高时应优先结合信号质量判断。",
}


@dataclass
class BandEffectResult:
    session_dir: str
    fs: float
    compare_window_sec: float
    threshold_pp: float

    pre_band_ratio: Dict[str, float]
    post_band_ratio: Dict[str, float]
    delta_pp: Dict[str, float]
    relative_change: Dict[str, float]
    direction: Dict[str, str]
    interpretation: Dict[str, str]

    metric_summary: Dict[str, Any]
    duration_sec: float


def _read_session_meta(session_dir: str) -> Dict[str, Any]:
    meta_path = os.path.join(session_dir, "session_meta.json")
    if not os.path.exists(meta_path):
        return {}

    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _infer_fs(raw_df: pd.DataFrame, meta: Dict[str, Any], fs: Optional[float] = None) -> float:
    if fs is not None:
        return float(fs)

    if "fs" in meta:
        return float(meta["fs"])

    if "sample_index" in raw_df.columns and "timestamp_sec" in raw_df.columns:
        sample_index = raw_df["sample_index"].to_numpy(dtype=float)
        timestamp = raw_df["timestamp_sec"].to_numpy(dtype=float)

        duration = np.nanmax(timestamp) - np.nanmin(timestamp)
        sample_span = np.nanmax(sample_index) - np.nanmin(sample_index)

        if duration > 0 and sample_span > 0:
            return float(sample_span / duration)

    raise ValueError("无法推断采样率，请在调用时显式传入 fs。")


def _load_raw_df(session_dir: str) -> pd.DataFrame:
    raw_path = os.path.join(session_dir, "raw_eeg.csv")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"找不到 raw_eeg.csv: {raw_path}")

    raw_df = pd.read_csv(raw_path)

    if "sample_index" in raw_df.columns:
        raw_df = raw_df.sort_values("sample_index").reset_index(drop=True)

    return raw_df


def _get_time_axis(raw_df: pd.DataFrame, fs: float) -> np.ndarray:
    if "sample_index" in raw_df.columns:
        return raw_df["sample_index"].to_numpy(dtype=float) / float(fs)

    if "timestamp_sec" in raw_df.columns:
        t = raw_df["timestamp_sec"].to_numpy(dtype=float)
        return t - t[0]

    return np.arange(len(raw_df), dtype=float) / float(fs)


def _get_derived_channels(raw_df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """
    当前硬件通道为：
        A1, C3, C4, A2

    算法分析建议使用派生双极导联：
        C3-A1
        C4-A2
    """

    required = ["A1_uV", "C3_uV", "C4_uV", "A2_uV"]

    if all(c in raw_df.columns for c in required):
        a1 = raw_df["A1_uV"].to_numpy(dtype=float)
        c3 = raw_df["C3_uV"].to_numpy(dtype=float)
        c4 = raw_df["C4_uV"].to_numpy(dtype=float)
        a2 = raw_df["A2_uV"].to_numpy(dtype=float)

        return {
            "C3-A1": c3 - a1,
            "C4-A2": c4 - a2,
        }

    # 兼容旧版 O1/O2/T3/T4 或 Ch1-Ch4
    fallback_cols = []
    for col in ["O1_uV", "O2_uV", "T3_uV", "T4_uV", "Ch1", "Ch2", "Ch3", "Ch4"]:
        if col in raw_df.columns:
            fallback_cols.append(col)

    if len(fallback_cols) >= 2:
        return {
            fallback_cols[0]: raw_df[fallback_cols[0]].to_numpy(dtype=float),
            fallback_cols[1]: raw_df[fallback_cols[1]].to_numpy(dtype=float),
        }

    raise ValueError("raw_eeg.csv 中缺少 A1/C3/C4/A2 或可用 EEG 通道列。")


def choose_compare_window_sec(duration_sec: float, preferred_sec: float = 20.0) -> float:
    """
    自适应选择训练前后对比窗口。

    逻辑：
        1. 时长足够：默认前 20 s vs 后 20 s；
        2. 中等时长：使用 10–15 s；
        3. 较短时长：使用总时长的 20%–25%，但不少于 5 s。
    """

    duration_sec = float(duration_sec)

    if duration_sec >= 2 * preferred_sec + 20:
        return preferred_sec

    if duration_sec >= 60:
        return 15.0

    if duration_sec >= 35:
        return 10.0

    if duration_sec >= 20:
        return max(5.0, duration_sec * 0.25)

    if duration_sec >= 12:
        return max(4.0, duration_sec * 0.25)

    raise ValueError("训练时长过短，不建议进行前后能量变化评估。")


def compute_relative_bandpower(
    x: np.ndarray,
    fs: float,
    bands: Dict[str, Tuple[float, float]] = None,
    total_band: Tuple[float, float] = (1.0, 45.0),
) -> Dict[str, float]:
    if bands is None:
        bands = DEFAULT_BANDS

    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) < int(fs * 2):
        raise ValueError("窗口数据太短，无法稳定计算频段功率。")

    x = signal.detrend(x)
    x = x - np.mean(x)

    nperseg = min(len(x), int(fs * 2))
    noverlap = int(nperseg * 0.5)

    f, pxx = signal.welch(
        x,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
    )

    total_mask = (f >= total_band[0]) & (f <= total_band[1])
    total_power = np.trapz(pxx[total_mask], f[total_mask]) + 1e-12

    result = {}

    for name, (low, high) in bands.items():
        mask = (f >= low) & (f <= high)
        power = np.trapz(pxx[mask], f[mask])
        result[name] = float(power / total_power)

    return result


def compute_group_relative_bandpower(
    signals: Dict[str, np.ndarray],
    mask: np.ndarray,
    fs: float,
    bands: Dict[str, Tuple[float, float]] = None,
) -> Dict[str, float]:
    values = []

    for _, sig in signals.items():
        bp = compute_relative_bandpower(
            sig[mask],
            fs=fs,
            bands=bands,
        )
        values.append(bp)

    result = {}

    for band in (bands or DEFAULT_BANDS).keys():
        result[band] = float(np.mean([v[band] for v in values]))

    return result


def judge_band_change(delta_pp: float, threshold_pp: float) -> str:
    if delta_pp >= threshold_pp:
        return "Increase"
    if delta_pp <= -threshold_pp:
        return "Suppression"
    return "Stable"


def interpret_band_change(band: str, direction: str, delta_pp: float) -> str:
    meaning = BAND_MEANING.get(band, "")

    if direction == "Increase":
        trend = f"{BAND_CN.get(band, band)} 相对能量较训练前升高约 {delta_pp:.1f} 个百分点。"
    elif direction == "Suppression":
        trend = f"{BAND_CN.get(band, band)} 相对能量较训练前降低约 {abs(delta_pp):.1f} 个百分点。"
    else:
        trend = f"{BAND_CN.get(band, band)} 相对能量整体变化较小，处于基本稳定范围。"

    return f"{trend}{meaning}"


def summarize_metrics(metrics_df: pd.DataFrame) -> Dict[str, Any]:
    """
    整理训练过程中的指标变化趋势。
    """

    if metrics_df is None or len(metrics_df) == 0:
        return {}

    time_col = "time_sec" if "time_sec" in metrics_df.columns else None

    summary = {}

    if time_col is not None:
        summary["duration_sec"] = float(metrics_df[time_col].max() - metrics_df[time_col].min())

    candidate_cols = [
        "attention",
        "meditation",
        "emotion",
        "arousal_va",
        "valence_faa",
        "phase_deg",
        "alpha_freq_hz",
        "signal_quality_score",
    ]

    for col in candidate_cols:
        if col not in metrics_df.columns:
            continue

        arr = pd.to_numeric(metrics_df[col], errors="coerce").to_numpy(dtype=float)
        valid = arr[np.isfinite(arr)]

        if len(valid) == 0:
            continue

        n = len(valid)
        k = max(3, int(n * 0.2))

        start_mean = float(np.nanmean(valid[:k]))
        end_mean = float(np.nanmean(valid[-k:]))
        overall_mean = float(np.nanmean(valid))
        overall_std = float(np.nanstd(valid))
        delta = end_mean - start_mean

        summary[col] = {
            "start_mean": start_mean,
            "end_mean": end_mean,
            "delta": delta,
            "mean": overall_mean,
            "std": overall_std,
            "min": float(np.nanmin(valid)),
            "max": float(np.nanmax(valid)),
        }

    return summary


def evaluate_intervention_effects(
    session_dir: str,
    fs: Optional[float] = None,
    compare_window_sec: Optional[float] = None,
    preferred_compare_window_sec: float = 20.0,
    threshold_pp: float = 3.0,
    bands: Dict[str, Tuple[float, float]] = None,
) -> BandEffectResult:
    """
    训练效果综合评估：
        1. 读取 raw_eeg.csv；
        2. 构造 C3-A1 / C4-A2；
        3. 计算训练前后相对频段功率；
        4. 判断提升/抑制/稳定；
        5. 汇总 metrics.csv 趋势。
    """

    if bands is None:
        bands = DEFAULT_BANDS

    raw_df = _load_raw_df(session_dir)
    meta = _read_session_meta(session_dir)
    fs = _infer_fs(raw_df, meta, fs=fs)

    t = _get_time_axis(raw_df, fs=fs)
    signals = _get_derived_channels(raw_df)

    duration_sec = float(t[-1] - t[0])

    if compare_window_sec is None or compare_window_sec <= 0:
        compare_window_sec = choose_compare_window_sec(
            duration_sec=duration_sec,
            preferred_sec=preferred_compare_window_sec,
        )

    pre_mask = t <= (t[0] + compare_window_sec)
    post_mask = t >= (t[-1] - compare_window_sec)

    pre_band_ratio = compute_group_relative_bandpower(
        signals=signals,
        mask=pre_mask,
        fs=fs,
        bands=bands,
    )

    post_band_ratio = compute_group_relative_bandpower(
        signals=signals,
        mask=post_mask,
        fs=fs,
        bands=bands,
    )

    delta_pp = {}
    relative_change = {}
    direction = {}
    interpretation = {}

    for band in bands.keys():
        pre = pre_band_ratio[band]
        post = post_band_ratio[band]

        d_pp = (post - pre) * 100.0
        rel = (post - pre) / (pre + 1e-12)

        delta_pp[band] = float(d_pp)
        relative_change[band] = float(rel)
        direction[band] = judge_band_change(d_pp, threshold_pp)
        interpretation[band] = interpret_band_change(
            band=band,
            direction=direction[band],
            delta_pp=d_pp,
        )

    metrics_path = os.path.join(session_dir, "metrics.csv")
    if os.path.exists(metrics_path):
        metrics_df = pd.read_csv(metrics_path)
        metric_summary = summarize_metrics(metrics_df)
    else:
        metric_summary = {}

    return BandEffectResult(
        session_dir=session_dir,
        fs=fs,
        compare_window_sec=float(compare_window_sec),
        threshold_pp=float(threshold_pp),
        pre_band_ratio=pre_band_ratio,
        post_band_ratio=post_band_ratio,
        delta_pp=delta_pp,
        relative_change=relative_change,
        direction=direction,
        interpretation=interpretation,
        metric_summary=metric_summary,
        duration_sec=duration_sec,
    )


def result_to_report_payload(result: BandEffectResult) -> Dict[str, Any]:
    return {
        "session_dir": result.session_dir,
        "duration_sec": result.duration_sec,
        "fs": result.fs,
        "compare_window_sec": result.compare_window_sec,
        "threshold_pp": result.threshold_pp,
        "band_effects": {
            band: {
                "pre_ratio_percent": result.pre_band_ratio[band] * 100,
                "post_ratio_percent": result.post_band_ratio[band] * 100,
                "delta_percentage_point": result.delta_pp[band],
                "relative_change_percent": result.relative_change[band] * 100,
                "direction": result.direction[band],
                "meaning": result.interpretation[band],
            }
            for band in result.pre_band_ratio.keys()
        },
        "metric_summary": result.metric_summary,
    }


def plot_band_effects(result: BandEffectResult, fig):
    import matplotlib.pyplot as plt

    fig.clear()

    bands = list(result.pre_band_ratio.keys())
    labels = [BAND_CN.get(b, b) for b in bands]

    pre = np.array([result.pre_band_ratio[b] * 100 for b in bands])
    post = np.array([result.post_band_ratio[b] * 100 for b in bands])
    delta = np.array([result.delta_pp[b] for b in bands])

    ax1 = fig.add_subplot(121)
    x = np.arange(len(bands))
    width = 0.36

    ax1.bar(x - width / 2, pre, width, label="Pre")
    ax1.bar(x + width / 2, post, width, label="Post")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25)
    ax1.set_ylabel("Relative power (%)")
    ax1.set_title(f"Band Power Ratio\nPre/Post window = {result.compare_window_sec:.0f}s")
    ax1.legend(frameon=False)
    ax1.grid(axis="y", alpha=0.25)

    ax2 = fig.add_subplot(122)
    ax2.axhline(0, linewidth=1.0)
    ax2.axhline(result.threshold_pp, linestyle="--", linewidth=1.0)
    ax2.axhline(-result.threshold_pp, linestyle="--", linewidth=1.0)

    ax2.bar(labels, delta)
    ax2.set_ylabel("Change (percentage points)")
    ax2.set_title(f"Relative Change\nThreshold = ±{result.threshold_pp:.1f} pp")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return fig


def plot_metric_trends(session_dir: str, fig):
    fig.clear()

    metrics_path = os.path.join(session_dir, "metrics.csv")

    ax = fig.add_subplot(111)

    if not os.path.exists(metrics_path):
        ax.text(0.5, 0.5, "metrics.csv not found", ha="center", va="center")
        fig.tight_layout()
        return fig

    df = pd.read_csv(metrics_path)

    if "time_sec" not in df.columns:
        ax.text(0.5, 0.5, "time_sec column not found", ha="center", va="center")
        fig.tight_layout()
        return fig

    t = df["time_sec"].to_numpy(dtype=float)

    cols = [
        ("attention", "Attention"),
        ("meditation", "Meditation"),
        ("emotion", "Emotion"),
        ("signal_quality_score", "Signal quality"),
    ]

    plotted = False

    for col, label in cols:
        if col in df.columns:
            y = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            ax.plot(t, y, linewidth=1.8, label=label)
            plotted = True

    if not plotted:
        ax.text(0.5, 0.5, "No metric columns available", ha="center", va="center")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 100)
    ax.set_title("Training Metric Trends")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    fig.tight_layout()
    return fig