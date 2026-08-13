# eeg_phase/intervention_evaluation.py
# -*- coding: utf-8 -*-

import os
import json
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple

import numpy as np
import pandas as pd
from scipy import signal
from scipy.signal import hilbert


def wrap_phase_rad(x):
    return np.angle(np.exp(1j * x))


def wrap_phase_deg(x):
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def circular_diff_deg(a_deg, b_deg):
    """
    返回 a - b 的圆周差，范围 [-180, 180]。
    """
    return wrap_phase_deg(np.asarray(a_deg) - np.asarray(b_deg))


@dataclass
class PhaseEvaluationResult:
    session_dir: str
    fs: float
    channel: str
    band: Tuple[float, float]
    allowed_error_deg: float

    trigger_times: np.ndarray
    target_phase_deg: np.ndarray
    actual_phase_deg: np.ndarray
    phase_error_deg: np.ndarray
    hit_mask: np.ndarray

    hit_rate: float
    mean_abs_error_deg: float
    rmse_error_deg: float
    median_abs_error_deg: float
    n_triggers: int
    n_hits: int

    raw_time: np.ndarray
    raw_signal: np.ndarray
    alpha_signal: np.ndarray
    offline_phase_deg: np.ndarray


def _read_session_meta(session_dir):
    meta_path = os.path.join(session_dir, "session_meta.json")
    if not os.path.exists(meta_path):
        return {}

    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _infer_fs(raw_df, meta):
    if "fs" in meta:
        return float(meta["fs"])

    if "sample_index" in raw_df.columns and "timestamp_sec" in raw_df.columns:
        sample_index = raw_df["sample_index"].to_numpy(dtype=float)
        timestamp = raw_df["timestamp_sec"].to_numpy(dtype=float)

        if len(sample_index) > 2 and np.nanmax(timestamp) > np.nanmin(timestamp):
            duration = np.nanmax(timestamp) - np.nanmin(timestamp)
            n_samples = np.nanmax(sample_index) - np.nanmin(sample_index)
            if duration > 0:
                return float(n_samples / duration)

    raise ValueError("无法从 session_meta.json 或 raw_eeg.csv 推断采样率，请手动传入 fs。")


def _find_channel_column(raw_df, channel):
    candidates = [
        f"{channel}_uV",
        channel,
        channel.upper(),
        channel.lower(),
    ]

    # 兼容 Ch1/Ch2/Ch3/Ch4 形式
    channel_map = {
        "A1": ["A1_uV", "A1", "Ch1", "CH1", "ch1"],
        "C3": ["C3_uV", "C3", "Ch2", "CH2", "ch2"],
        "C4": ["C4_uV", "C4", "Ch3", "CH3", "ch3"],
        "A2": ["A2_uV", "A2", "Ch4", "CH4", "ch4"],
    }

    candidates.extend(channel_map.get(channel, []))

    for c in candidates:
        if c in raw_df.columns:
            return c

    raise ValueError(f"raw_eeg.csv 中找不到通道 {channel} 对应的数据列。")


def _load_raw_eeg(session_dir, channel="O1", fs: Optional[float] = None):
    raw_path = os.path.join(session_dir, "raw_eeg.csv")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"找不到 raw_eeg.csv: {raw_path}")

    raw_df = pd.read_csv(raw_path)
    meta = _read_session_meta(session_dir)

    if fs is None:
        fs = _infer_fs(raw_df, meta)

    # ch_col = _find_channel_column(raw_df, channel)

    if "sample_index" in raw_df.columns:
        raw_df = raw_df.sort_values("sample_index").reset_index(drop=True)
        sample_index = raw_df["sample_index"].to_numpy(dtype=float)
        time_sec = sample_index / float(fs)
    elif "timestamp_sec" in raw_df.columns:
        time_sec = raw_df["timestamp_sec"].to_numpy(dtype=float)
        time_sec = time_sec - time_sec[0]
    else:
        time_sec = np.arange(len(raw_df), dtype=float) / float(fs)

    # x = raw_df[ch_col].to_numpy(dtype=float)
    x = _get_signal_from_raw_df(raw_df, channel)

    valid = np.isfinite(time_sec) & np.isfinite(x)
    time_sec = time_sec[valid]
    x = x[valid]

    return time_sec, x, float(fs)

def _get_signal_from_raw_df(raw_df, channel):
    if channel == "C3-A1":
        return (
            raw_df["C3_uV"].to_numpy(dtype=float)
            - raw_df["A1_uV"].to_numpy(dtype=float)
        )

    if channel == "C4-A2":
        return (
            raw_df["C4_uV"].to_numpy(dtype=float)
            - raw_df["A2_uV"].to_numpy(dtype=float)
        )

    col = _find_channel_column(raw_df, channel)
    return raw_df[col].to_numpy(dtype=float)

def _load_triggers(session_dir, default_target_phase_deg=0.0, fs: Optional[float] = None):
    trigger_path = os.path.join(session_dir, "triggers.csv")
    if not os.path.exists(trigger_path):
        raise FileNotFoundError(f"找不到 triggers.csv: {trigger_path}")

    trig_df = pd.read_csv(trigger_path)

    if len(trig_df) == 0:
        raise ValueError("triggers.csv 为空，没有可评估的触发点。")

    # Preferred alignment: trigger sample index.
    # This avoids tens-of-ms mismatch caused by wall-clock/UI callback timing.
    if "sample_index" in trig_df.columns and fs is not None and fs > 0:
        trigger_sample_index = trig_df["sample_index"].to_numpy(dtype=float)
        trigger_times = trigger_sample_index / float(fs)
    elif "time_sec" in trig_df.columns:
        trigger_times = trig_df["time_sec"].to_numpy(dtype=float)
    elif "time" in trig_df.columns:
        trigger_times = trig_df["time"].to_numpy(dtype=float)
    else:
        raise ValueError("triggers.csv 中缺少 sample_index、time_sec 或 time 字段。")

    if "target_phase_deg" in trig_df.columns:
        target_phase_deg = trig_df["target_phase_deg"].to_numpy(dtype=float)
    else:
        target_phase_deg = np.full_like(
            trigger_times,
            float(default_target_phase_deg),
            dtype=float,
        )

    valid = np.isfinite(trigger_times) & np.isfinite(target_phase_deg)

    return trigger_times[valid], target_phase_deg[valid], trig_df


def compute_offline_alpha_phase(
    x,
    fs,
    band=(8.0, 12.0),
    filter_method="iir",
    iir_order=4,
    fir_duration_sec=1.0,
):
    """
    离线零相位 Alpha 相位计算。

    默认：
        IIR Butterworth bandpass + sosfiltfilt + Hilbert

    返回：
        alpha_signal
        phase_rad
        amp
    """

    x = np.asarray(x, dtype=float)

    if len(x) < int(fs * 4):
        raise ValueError("EEG 数据太短，无法稳定计算离线 Alpha 相位。")

    x = signal.detrend(x)
    x = x - np.mean(x)

    nyq = fs / 2.0
    low = band[0] / nyq
    high = band[1] / nyq

    if filter_method == "fir":
        numtaps = int(round(fir_duration_sec * fs))
        if numtaps % 2 == 0:
            numtaps += 1

        taps = signal.firwin(
            numtaps,
            [low, high],
            pass_zero=False,
            window="hamming",
        )

        # 离线零相位 FIR
        padlen = min(3 * (len(taps) - 1), len(x) - 1)
        alpha = signal.filtfilt(taps, [1.0], x, padlen=padlen)

    else:
        sos = signal.butter(
            iir_order,
            [low, high],
            btype="bandpass",
            output="sos",
        )
        alpha = signal.sosfiltfilt(sos, x)

    analytic = hilbert(alpha)
    phase_rad = np.angle(analytic)
    amp = np.abs(analytic)

    return alpha, phase_rad, amp


def sample_phase_at_trigger_times(
    raw_time,
    phase_rad,
    trigger_times,
):
    """
    在 trigger 时刻插值得到离线相位。
    使用 unwrap 后插值，再 wrap 回 [-pi, pi]。
    """

    raw_time = np.asarray(raw_time, dtype=float)
    phase_rad = np.asarray(phase_rad, dtype=float)
    trigger_times = np.asarray(trigger_times, dtype=float)

    phase_unwrap = np.unwrap(phase_rad)
    phase_at_trigger_unwrap = np.interp(
        trigger_times,
        raw_time,
        phase_unwrap,
    )

    phase_at_trigger_rad = wrap_phase_rad(phase_at_trigger_unwrap)
    phase_at_trigger_deg = np.rad2deg(phase_at_trigger_rad)

    return phase_at_trigger_deg


def evaluate_session_phase(
    session_dir,
    fs: Optional[float] = None,
    channel="O1",
    band=(8.0, 12.0),
    target_phase_deg: Optional[float] = None,
    allowed_error_deg=20.0,
    filter_method="iir",
    iir_order=4,
    fir_duration_sec=1.0,
    edge_sec=2.0,
):
    """
    干预结束后评估触发相位准确性。

    参数：
        session_dir:
            当前 session 文件夹。

        channel:
            用哪个通道做离线参考相位，例如 O1。

        target_phase_deg:
            如果为 None，则优先使用 triggers.csv 中的 target_phase_deg。
            如果传入数值，则所有 trigger 使用该目标相位。

        allowed_error_deg:
            允许误差，例如 20°、30°、45°。
            abs(phase_error) <= allowed_error_deg 视为命中。

    返回：
        PhaseEvaluationResult
    """

    raw_time, raw_signal, fs = _load_raw_eeg(
        session_dir=session_dir,
        channel=channel,
        fs=fs,
    )

    default_target = 0.0 if target_phase_deg is None else float(target_phase_deg)

    trigger_times, trigger_target_deg, _ = _load_triggers(
        session_dir=session_dir,
        default_target_phase_deg=default_target,
        fs=fs,
    )

    if target_phase_deg is not None:
        trigger_target_deg = np.full_like(
            trigger_times,
            float(target_phase_deg),
            dtype=float,
        )

    alpha_signal, phase_rad, amp = compute_offline_alpha_phase(
        x=raw_signal,
        fs=fs,
        band=band,
        filter_method=filter_method,
        iir_order=iir_order,
        fir_duration_sec=fir_duration_sec,
    )

    # 去除滤波边缘段 trigger
    valid_trigger = (
        (trigger_times >= raw_time[0] + edge_sec)
        & (trigger_times <= raw_time[-1] - edge_sec)
    )

    trigger_times = trigger_times[valid_trigger]
    trigger_target_deg = trigger_target_deg[valid_trigger]

    if len(trigger_times) == 0:
        raise ValueError("滤波边缘剔除后没有可评估的 trigger 点。")

    actual_phase_deg = sample_phase_at_trigger_times(
        raw_time=raw_time,
        phase_rad=phase_rad,
        trigger_times=trigger_times,
    )

    phase_error_deg = circular_diff_deg(
        actual_phase_deg,
        trigger_target_deg,
    )

    hit_mask = np.abs(phase_error_deg) <= float(allowed_error_deg)

    n_triggers = int(len(trigger_times))
    n_hits = int(np.sum(hit_mask))
    hit_rate = float(n_hits / n_triggers) if n_triggers > 0 else np.nan

    mean_abs_error_deg = float(np.mean(np.abs(phase_error_deg)))
    median_abs_error_deg = float(np.median(np.abs(phase_error_deg)))
    rmse_error_deg = float(np.sqrt(np.mean(phase_error_deg ** 2)))

    return PhaseEvaluationResult(
        session_dir=session_dir,
        fs=fs,
        channel=channel,
        band=band,
        allowed_error_deg=float(allowed_error_deg),

        trigger_times=trigger_times,
        target_phase_deg=trigger_target_deg,
        actual_phase_deg=actual_phase_deg,
        phase_error_deg=phase_error_deg,
        hit_mask=hit_mask,

        hit_rate=hit_rate,
        mean_abs_error_deg=mean_abs_error_deg,
        rmse_error_deg=rmse_error_deg,
        median_abs_error_deg=median_abs_error_deg,
        n_triggers=n_triggers,
        n_hits=n_hits,

        raw_time=raw_time,
        raw_signal=raw_signal,
        alpha_signal=alpha_signal,
        offline_phase_deg=np.rad2deg(phase_rad),
    )



@dataclass
class OnlineTriggerPhaseResult:
    """
    基于 triggers.csv 中实时记录的 trigger 相位做统计。

    这个结果对应 GUI 上红点出现时，程序当时记录的相位/误差，
    不重新对 raw_eeg.csv 做离线滤波和 Hilbert 相位重建。
    因此它更适合回答：红点本身有多少落在目标相位 ±允许误差内。
    """
    session_dir: str
    allowed_error_deg: float
    target_phase_deg: np.ndarray
    trigger_times: np.ndarray
    recorded_phase_deg: np.ndarray
    recorded_phase_error_deg: np.ndarray
    hit_mask: np.ndarray
    hit_rate: float
    n_triggers: int
    n_hits: int
    n_misses: int


def evaluate_online_trigger_phase_from_csv(
    session_dir,
    target_phase_deg: Optional[float] = None,
    allowed_error_deg=20.0,
):
    """
    统计 GUI 红点/trigger 记录本身的相位命中情况。

    与 evaluate_session_phase() 的区别：
        - evaluate_session_phase(): 读取 raw_eeg.csv，离线零相位滤波 + Hilbert 重算相位；
        - evaluate_online_trigger_phase_from_csv(): 直接读取 triggers.csv 中记录的 phase_deg / phase_error_deg。

    因此本函数得到的是“在线红点统计”，不是“离线真实相位验证”。
    """
    trigger_path = os.path.join(session_dir, "triggers.csv")
    if not os.path.exists(trigger_path):
        raise FileNotFoundError(f"找不到 triggers.csv: {trigger_path}")

    trig_df = pd.read_csv(trigger_path)
    if len(trig_df) == 0:
        raise ValueError("triggers.csv 为空，没有可统计的 trigger 点。")

    # Online summary does not depend on time for the phase statistics,
    # but keep the strict sample clock when available.
    meta = _read_session_meta(session_dir)
    fs = meta.get("fs", None)
    try:
        fs = float(fs) if fs is not None else None
    except Exception:
        fs = None

    if "sample_index" in trig_df.columns and fs is not None and fs > 0:
        trigger_times = trig_df["sample_index"].to_numpy(dtype=float) / float(fs)
    elif "time_sec" in trig_df.columns:
        trigger_times = trig_df["time_sec"].to_numpy(dtype=float)
    elif "time" in trig_df.columns:
        trigger_times = trig_df["time"].to_numpy(dtype=float)
    else:
        raise ValueError("triggers.csv 中缺少 sample_index、time_sec 或 time 字段。")

    if target_phase_deg is None:
        if "target_phase_deg" in trig_df.columns:
            target_arr = trig_df["target_phase_deg"].to_numpy(dtype=float)
        else:
            target_arr = np.full(len(trig_df), 0.0, dtype=float)
    else:
        target_arr = np.full(len(trig_df), float(target_phase_deg), dtype=float)

    if "phase_deg" in trig_df.columns:
        recorded_phase_deg = trig_df["phase_deg"].to_numpy(dtype=float)
        recorded_error_deg = circular_diff_deg(recorded_phase_deg, target_arr)
    elif "phase_error_deg" in trig_df.columns:
        recorded_error_deg = trig_df["phase_error_deg"].to_numpy(dtype=float)
        recorded_phase_deg = wrap_phase_deg(target_arr + recorded_error_deg)
    else:
        raise ValueError(
            "triggers.csv 中缺少 phase_deg 或 phase_error_deg，无法统计红点相位分布。"
        )

    valid = (
        np.isfinite(trigger_times)
        & np.isfinite(target_arr)
        & np.isfinite(recorded_phase_deg)
        & np.isfinite(recorded_error_deg)
    )

    trigger_times = trigger_times[valid]
    target_arr = target_arr[valid]
    recorded_phase_deg = recorded_phase_deg[valid]
    recorded_error_deg = recorded_error_deg[valid]

    if len(trigger_times) == 0:
        raise ValueError("有效 trigger 点数量为 0，无法统计。")

    hit_mask = np.abs(recorded_error_deg) <= float(allowed_error_deg)
    n_triggers = int(len(trigger_times))
    n_hits = int(np.sum(hit_mask))
    n_misses = int(n_triggers - n_hits)
    hit_rate = float(n_hits / n_triggers) if n_triggers > 0 else np.nan

    return OnlineTriggerPhaseResult(
        session_dir=session_dir,
        allowed_error_deg=float(allowed_error_deg),
        target_phase_deg=target_arr,
        trigger_times=trigger_times,
        recorded_phase_deg=recorded_phase_deg,
        recorded_phase_error_deg=recorded_error_deg,
        hit_mask=hit_mask,
        hit_rate=hit_rate,
        n_triggers=n_triggers,
        n_hits=n_hits,
        n_misses=n_misses,
    )



def _draw_polar_tolerance_band(
    ax,
    target_phase_deg,
    allowed_error_deg,
    r_max=1.05,
    color="#7ECF97",
    alpha=0.22,
    label=None,
):
    """
    在极坐标图上绘制目标相位 ±allowed_error_deg 的命中扇形区。

    折中画法：稍微加重的同色填充（alpha 0.22）+ 扇区两条角度边界 + 外弧都用
    同色实线勾边，深色 / 浅色背景下都能清楚看出“合理命中范围”的边界。
    自动处理范围跨越 0°/360° 的情况。
    """

    target = float(target_phase_deg) % 360.0
    tol = abs(float(allowed_error_deg))
    tol = min(tol, 180.0)

    start = (target - tol) % 360.0
    end = (target + tol) % 360.0

    def _fill_sector(start_deg, end_deg, sector_label=None):
        theta = np.deg2rad(np.linspace(start_deg, end_deg, 240))
        ax.fill_between(
            theta,
            0.0,
            r_max,
            color=color,
            alpha=alpha,
            linewidth=0,
            zorder=0,
            label=sector_label,
        )
        # 外弧勾边
        ax.plot(theta, np.full_like(theta, r_max),
                color=color, linewidth=1.2, alpha=0.85, zorder=1)

    def _edge(angle_deg):
        # 扇区某一条角度边界：从圆心到外缘的实线
        a = np.deg2rad(angle_deg)
        ax.plot([a, a], [0.0, r_max],
                color=color, linewidth=1.2, alpha=0.85, zorder=1)

    if start <= end:
        _fill_sector(start, end, label)
    else:
        _fill_sector(start, 360.0, label)
        _fill_sector(0.0, end, None)

    _edge(start)
    _edge(end)

def plot_online_trigger_phase_summary(result: OnlineTriggerPhaseResult, fig=None):
    """
    新增展示图：基于 triggers.csv 的在线红点相位统计。

    左图：红点记录相位与目标相位的极坐标分布；
    右图：红点相位误差分布，并标出 ±allowed_error_deg 命中区域。
    """
    import matplotlib.pyplot as plt

    if fig is None:
        fig = plt.figure(figsize=(10.5, 4.6), dpi=120)

    fig.clear()

    # -----------------------------
    # 左：在线记录相位落点
    # -----------------------------
    ax_phase = fig.add_subplot(121, projection="polar")

    target_rad = np.deg2rad(result.target_phase_deg)
    phase_rad = np.deg2rad(result.recorded_phase_deg)
    hit = result.hit_mask
    miss = ~hit

    ax_phase.set_theta_zero_location("E")
    ax_phase.set_theta_direction(-1)
    ax_phase.set_rlim(0, 1.05)
    ax_phase.set_rticks([0.25, 0.50, 0.75, 1.00])
    ax_phase.set_rlabel_position(75)
    ax_phase.grid(True, alpha=0.35)

    unique_targets = np.unique(np.round(result.target_phase_deg, 6))
    # 命中范围色带：目标相位 ±允许误差。放在底层，红点/蓝点在上层。
    for i, target_deg in enumerate(unique_targets):
        _draw_polar_tolerance_band(
            ax_phase,
            target_phase_deg=target_deg,
            allowed_error_deg=result.allowed_error_deg,
            r_max=1.05,
            color="#7ECF97",
            alpha=0.18 if len(unique_targets) == 1 else 0.10,
            label=(f"Hit zone ±{result.allowed_error_deg:.0f}°" if i == 0 else None),
        )
    if len(unique_targets) == 1:
        theta = np.deg2rad(unique_targets[0])
        ax_phase.plot(
            [theta, theta],
            [0, 1.0],
            linewidth=3.0,
            color="#ff9f1c",
            label=f"Target {unique_targets[0]:.0f}°",
        )
    else:
        for theta in target_rad:
            ax_phase.plot(
                [theta, theta],
                [0, 1.0],
                linewidth=1.2,
                color="#ff9f1c",
                alpha=0.30,
            )

    for theta in phase_rad[hit]:
        ax_phase.plot([theta, theta], [0, 0.88], color="#1f77b4", linewidth=1.0, alpha=0.45)
    for theta in phase_rad[miss]:
        ax_phase.plot([theta, theta], [0, 0.88], color="#d62728", linewidth=1.0, alpha=0.30)

    ax_phase.scatter(
        phase_rad[hit],
        np.full(np.sum(hit), 0.92),
        s=34,
        color="#1f77b4",
        edgecolor="white",
        linewidth=0.7,
        label="Online hit",
        zorder=4,
    )
    ax_phase.scatter(
        phase_rad[miss],
        np.full(np.sum(miss), 0.92),
        s=34,
        color="#d62728",
        edgecolor="white",
        linewidth=0.7,
        label="Online miss",
        zorder=4,
    )

    ax_phase.set_title(
        "Online Trigger Phase from triggers.csv\n"
        f"Hit Rate: {result.hit_rate * 100:.1f}% "
        f"({result.n_hits}/{result.n_triggers}), "
        f"Tolerance: ±{result.allowed_error_deg:.0f}°",
        pad=18,
        fontsize=11,
        fontweight="bold",
    )
    ax_phase.legend(loc="upper right", bbox_to_anchor=(1.24, 1.12), frameon=False)

    # -----------------------------
    # 右：在线误差分布
    # -----------------------------
    ax_error = fig.add_subplot(122, projection="polar")

    error_deg = result.recorded_phase_error_deg
    bins_deg = np.linspace(-180, 180, 37)
    counts, edges = np.histogram(error_deg, bins=bins_deg)
    centers_deg = 0.5 * (edges[:-1] + edges[1:])
    centers_rad = np.deg2rad(centers_deg)
    width_rad = np.deg2rad(edges[1] - edges[0])

    if np.max(counts) > 0:
        heights = counts / np.max(counts)
    else:
        heights = counts

    ax_error.set_theta_zero_location("E")
    ax_error.set_theta_direction(-1)

    _draw_polar_tolerance_band(
        ax_error,
        target_phase_deg=0.0,
        allowed_error_deg=result.allowed_error_deg,
        r_max=1.05,
        color="#7ECF97",
        alpha=0.18,
        label=f"Hit zone ±{result.allowed_error_deg:.0f}°",
    )
    ax_error.bar(
        centers_rad,
        heights,
        width=width_rad * 0.92,
        bottom=0,
        color="#8a8a8a",
        alpha=0.75,
        edgecolor="white",
        linewidth=0.5,
        label="Online phase error",
    )
    ax_error.plot([0, 0], [0, 1.05], color="#111111", linewidth=2.0, label="0° error")

    ax_error.set_rlim(0, 1.05)
    ax_error.set_rticks([0.25, 0.50, 0.75, 1.00])
    ax_error.set_rlabel_position(60)
    ax_error.grid(True, alpha=0.35)

    online_mae = float(np.mean(np.abs(error_deg)))
    online_median = float(np.median(np.abs(error_deg)))
    ax_error.set_title(
        "Online Phase Error Distribution\n"
        f"In ±{result.allowed_error_deg:.0f}°: {result.n_hits}, "
        f"Outside: {result.n_misses}, "
        f"Hit Rate: {result.hit_rate * 100:.1f}%\n"
        f"MAE: {online_mae:.1f}°, Median: {online_median:.1f}°",
        pad=18,
        fontsize=11,
        fontweight="bold",
    )
    ax_error.legend(loc="upper right", bbox_to_anchor=(1.26, 1.12), frameon=False)

    fig.tight_layout()
    return fig

def plot_target_vs_actual_polar(result: PhaseEvaluationResult, fig=None):
    """
    图1：目标相位和实际触发相位对比。
    """

    import matplotlib.pyplot as plt

    if fig is None:
        fig = plt.figure(figsize=(6.2, 5.4), dpi=120)

    fig.clear()

    ax = fig.add_subplot(111, projection="polar")

    target_rad = np.deg2rad(result.target_phase_deg)
    actual_rad = np.deg2rad(result.actual_phase_deg)

    ax.set_theta_zero_location("E")
    ax.set_theta_direction(-1)

    ax.set_rlim(0, 1.05)
    ax.set_rticks([0.25, 0.50, 0.75, 1.00])
    ax.set_rlabel_position(75)
    ax.grid(True, alpha=0.35)

    # 目标相位线：如果所有 target 一样，画一条粗线；否则每个目标都画浅线
    unique_targets = np.unique(np.round(result.target_phase_deg, 6))

    if len(unique_targets) == 1:
        theta = np.deg2rad(unique_targets[0])
        ax.plot(
            [theta, theta],
            [0, 1.0],
            linewidth=3.0,
            color="#ff9f1c",
            label=f"Target {unique_targets[0]:.0f}°",
        )
        ax.scatter(
            [theta],
            [1.0],
            s=80,
            color="#ff9f1c",
            edgecolor="white",
            linewidth=1.2,
            zorder=5,
        )
    else:
        for theta in target_rad:
            ax.plot(
                [theta, theta],
                [0, 1.0],
                linewidth=1.5,
                color="#ff9f1c",
                alpha=0.35,
            )

    # 实际触发相位：命中/未命中分开显示
    hit = result.hit_mask
    miss = ~hit

    for theta in actual_rad[hit]:
        ax.plot(
            [theta, theta],
            [0, 0.88],
            color="#1f77b4",
            linewidth=1.0,
            alpha=0.45,
        )

    for theta in actual_rad[miss]:
        ax.plot(
            [theta, theta],
            [0, 0.88],
            color="#d62728",
            linewidth=1.0,
            alpha=0.35,
        )

    ax.scatter(
        actual_rad[hit],
        np.full(np.sum(hit), 0.92),
        s=34,
        color="#1f77b4",
        edgecolor="white",
        linewidth=0.7,
        label="Actual hit",
        zorder=4,
    )

    ax.scatter(
        actual_rad[miss],
        np.full(np.sum(miss), 0.92),
        s=38,
        color="#d62728",
        edgecolor="white",
        linewidth=0.7,
        label="Actual miss",
        zorder=4,
    )

    title = (
        f"Target Phase vs Offline Actual Phase\n"
        f"Channel: {result.channel}, "
        f"Hit Rate: {result.hit_rate * 100:.1f}% "
        f"({result.n_hits}/{result.n_triggers}), "
        f"Tolerance: ±{result.allowed_error_deg:.0f}°"
    )

    ax.set_title(title, pad=18, fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", bbox_to_anchor=(1.22, 1.12), frameon=False)

    fig.tight_layout()
    return fig


def plot_phase_error_distribution(result: PhaseEvaluationResult, fig=None):
    """
    图2：相位误差分布。
    """

    import matplotlib.pyplot as plt

    if fig is None:
        fig = plt.figure(figsize=(6.2, 5.4), dpi=120)

    fig.clear()

    ax = fig.add_subplot(111, projection="polar")

    error_deg = result.phase_error_deg
    error_rad = np.deg2rad(error_deg)

    ax.set_theta_zero_location("E")
    ax.set_theta_direction(-1)

    bins_deg = np.linspace(-180, 180, 37)
    counts, edges = np.histogram(error_deg, bins=bins_deg)

    centers_deg = 0.5 * (edges[:-1] + edges[1:])
    centers_rad = np.deg2rad(centers_deg)
    width_rad = np.deg2rad(edges[1] - edges[0])

    if np.max(counts) > 0:
        heights = counts / np.max(counts)
    else:
        heights = counts

    # 允许误差区域
    tol_rad = np.deg2rad(result.allowed_error_deg)
    ax.bar(
        0,
        1.0,
        width=2 * tol_rad,
        bottom=0,
        color="#2ca02c",
        alpha=0.18,
        edgecolor=None,
        label=f"Hit zone ±{result.allowed_error_deg:.0f}°",
    )

    # 误差直方图
    ax.bar(
        centers_rad,
        heights,
        width=width_rad * 0.92,
        bottom=0,
        color="#8a8a8a",
        alpha=0.75,
        edgecolor="white",
        linewidth=0.5,
        label="Phase error",
    )

    # 0°误差线
    ax.plot(
        [0, 0],
        [0, 1.05],
        color="#111111",
        linewidth=2.0,
        label="0° error",
    )

    ax.set_rlim(0, 1.05)
    ax.set_rticks([0.25, 0.50, 0.75, 1.00])
    ax.set_rlabel_position(60)
    ax.grid(True, alpha=0.35)

    title = (
        f"Phase Error Distribution\n"
        f"MAE: {result.mean_abs_error_deg:.1f}°, "
        f"RMSE: {result.rmse_error_deg:.1f}°, "
        f"Median: {result.median_abs_error_deg:.1f}°, "
        f"Hit Rate: {result.hit_rate * 100:.1f}%"
    )

    ax.set_title(title, pad=18, fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", bbox_to_anchor=(1.30, 1.12), frameon=False)

    fig.tight_layout()
    return fig