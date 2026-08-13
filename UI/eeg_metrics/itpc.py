# eeg_metrics/itpc.py
# -*- coding: utf-8 -*-

"""
ITPC ── Inter-Trial Phase Coherence（跨试次相位一致性，时间分辨版）

与 alpha_metrics.compute_plv 的区别：
    - compute_plv():  对 N 个触发的「相位误差」做一次圆周平均 → 一个标量，
                      回答『算法把刺激打得准不准/稳不稳』（闭环有效性）。
    - compute_itpc(): 围绕每次触发取一段 EEG，重建逐时刻瞬时相位，
                      在每个相对时间 t 上对 N 个 epoch 做圆周平均 → 一条曲线，
                      回答『刺激发生后，大脑振荡相位是否被对齐/重置』（因果作用）。

两者的数学内核相同，都是单位复矢量的平均合矢量长度：
    R = | (1/N) · Σ_n exp(i·θ_n) |      (0..1)
区别只在 θ 是什么、对哪个维度平均。

公式（逐时间点）：
    ITPC(t) = | (1/N) · Σ_{n=1}^{N} exp(i·φ_n(t)) |
其中 φ_n(t) 是第 n 段 epoch 在相对触发时刻 t 处的瞬时相位
（窄带滤波 + Hilbert 得到的解析相位）。

重要解读提醒：
    本范式是相位锁定刺激，触发本身就挑在 alpha 的固定目标相位上发，
    所以在【目标频段 + t≈0】附近 ITPC 必然很高——这只是“按相位选点”的
    选择效应，等价于现有 PLV 的另一种说法，不能当成神经响应证据。
    真正有意义的是：
        (a) 触发【之后】(t>0) ITPC 是否仍维持/再次升高（相位重置/夹带）；
        (b) 与触发【之前】基线段比较，是否显著高于偶然水平。
    因此本模块同时给出触发前基线 ITPC 与 Rayleigh 显著性阈值。
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple

import numpy as np
from scipy import signal
from scipy.signal import hilbert

# 直接复用 ERP 模块里已经写好的加载/分段助手，避免重复造轮子
from .erp_analysis import (
    _load_raw_df,
    _get_signal_for_erp,
    _load_triggers,
    _epoch_signal,
)


# =========================================================
# 数据结构
# =========================================================

@dataclass
class ITPCResult:
    fs: float
    channel: str
    band: Tuple[float, float]

    # 时间轴（s），0 = 触发时刻
    time_axis: np.ndarray = field(default_factory=lambda: np.array([]))

    # ITPC(t) 原始值与去偏值（0..1）
    itpc: np.ndarray = field(default_factory=lambda: np.array([]))
    itpc_debiased: np.ndarray = field(default_factory=lambda: np.array([]))

    # 参与计算的 epoch 数
    n_trials: int = 0

    # 触发时刻 (t=0) 的 ITPC —— 主要由选择效应主导，仅作参照
    itpc_at_trigger: float = float("nan")

    # 触发【之后】窗口内的峰值（真正反映因果作用的指标）
    post_window_sec: Tuple[float, float] = (0.05, 0.40)
    post_peak_itpc: float = float("nan")
    post_peak_latency_sec: float = float("nan")
    rayleigh_p_at_post_peak: float = float("nan")

    # 触发【之前】基线段（参照，用于判断 post 是否真升高）
    baseline_window_sec: Tuple[float, float] = (-0.40, -0.10)
    baseline_itpc_mean: float = float("nan")

    # 显著性阈值：给定 N 时，对应 p=0.05 的 ITPC 临界值
    sig_threshold_itpc: float = float("nan")

    # 切片参数
    epoch_pre_sec: float = 0.5
    epoch_post_sec: float = 1.0

    @property
    def post_significant(self) -> bool:
        return (np.isfinite(self.post_peak_itpc)
                and np.isfinite(self.sig_threshold_itpc)
                and self.post_peak_itpc >= self.sig_threshold_itpc)

    @property
    def post_vs_baseline_ratio(self) -> float:
        if (np.isfinite(self.post_peak_itpc)
                and np.isfinite(self.baseline_itpc_mean)
                and self.baseline_itpc_mean > 1e-9):
            return float(self.post_peak_itpc / self.baseline_itpc_mean)
        return float("nan")

    @property
    def conclusion_zh(self) -> str:
        if self.n_trials < 10:
            return ("有效 epoch < 10，ITPC 在小样本下偏高，结果仅供参考，"
                    "建议延长干预或增加触发次数。")
        if not np.isfinite(self.post_peak_itpc):
            return "触发后窗口内未能可靠估计 ITPC。"

        sig = self.post_significant
        ratio = self.post_vs_baseline_ratio
        lat_ms = (self.post_peak_latency_sec * 1000.0
                  if np.isfinite(self.post_peak_latency_sec) else float("nan"))

        head = (f"触发后 {self.band[0]:.0f}–{self.band[1]:.0f} Hz ITPC 峰值 = "
                f"{self.post_peak_itpc:.3f}"
                + (f"（潜伏期约 {lat_ms:.0f} ms）" if np.isfinite(lat_ms) else "")
                + "。")

        if sig:
            tail = (f"超过 N={self.n_trials} 对应的偶然水平阈值 "
                    f"{self.sig_threshold_itpc:.3f}（p<0.05）"
                    + (f"，且约为触发前基线的 {ratio:.1f} 倍" if np.isfinite(ratio) else "")
                    + "，说明刺激在大脑层面引起了相位对齐/重置，是因果作用的证据。")
        else:
            tail = (f"未超过偶然水平阈值 {self.sig_threshold_itpc:.3f}，"
                    "尚不足以认定显著的相位锁定响应。"
                    "注意 t≈0 附近的高 ITPC 主要来自相位选点本身，不计入因果判断。")
        return head + tail


# =========================================================
# 核心计算
# =========================================================

def _instantaneous_analytic(x: np.ndarray, fs: float,
                            band: Tuple[float, float],
                            iir_order: int = 4) -> np.ndarray:
    """
    窄带零相位滤波 + Hilbert，返回整段连续信号的复解析信号 z(t)=A(t)e^{iφ(t)}。
    存复数而非角度，分段时无需 unwrap/wrap。
    """
    x = np.asarray(x, dtype=float)
    x = signal.detrend(x)
    x = x - np.mean(x)

    sos = signal.butter(iir_order, list(band), btype="bandpass",
                        output="sos", fs=fs)
    filtered = signal.sosfiltfilt(sos, x)
    return hilbert(filtered)


def compute_itpc_from_session(
    session_dir: str,
    fs: float,
    band: Tuple[float, float] = (8.0, 12.0),
    epoch_pre_sec: float = 0.5,
    epoch_post_sec: float = 1.0,
    post_window_sec: Tuple[float, float] = (0.05, 0.40),
    baseline_window_sec: Tuple[float, float] = (-0.40, -0.10),
    iir_order: int = 4,
) -> ITPCResult:
    """
    主入口：从 session_dir 计算时间分辨 ITPC(t)。

    步骤：
        1. 读取代表性派生通道（复用 ERP 的 _get_signal_for_erp，默认 C3-A1）
        2. 窄带滤波 + Hilbert，得到整段复解析信号
        3. 按 triggers.csv 的 sample_index 切 epoch（复用 _epoch_signal）
        4. 每段归一化为单位相位向量，逐时间点求合矢量长度 → ITPC(t)
        5. 计算去偏 ITPC、触发后峰值、基线、Rayleigh 显著性阈值
    """
    raw_df = _load_raw_df(session_dir)
    trig_df = _load_triggers(session_dir)

    ch_name, sig_raw = _get_signal_for_erp(raw_df)

    # ---- 触发对齐（sample_index 优先，回退到 time_sec）----
    if "sample_index" in trig_df.columns:
        trig_samples = trig_df["sample_index"].to_numpy(dtype=float)
    elif "time_sec" in trig_df.columns:
        trig_samples = trig_df["time_sec"].to_numpy(dtype=float) * fs
    else:
        raise ValueError("triggers.csv 中找不到 sample_index 或 time_sec。")

    trig_samples = trig_samples[np.isfinite(trig_samples)].astype(int)
    if len(trig_samples) == 0:
        raise ValueError("没有可用触发点。")

    # ---- 连续信号 → 复解析信号 ----
    if len(sig_raw) < int(fs * 4):
        raise ValueError("EEG 数据太短，无法稳定计算 ITPC。")

    z = _instantaneous_analytic(sig_raw, fs=fs, band=band, iir_order=iir_order)

    # ---- 对复解析信号切 epoch（_epoch_signal 对复数 dtype 同样适用）----
    epochs_z, time_axis, kept_mask = _epoch_signal(
        z, trig_samples, fs=fs,
        pre_sec=epoch_pre_sec, post_sec=epoch_post_sec,
    )

    n_trials = int(epochs_z.shape[0])
    if n_trials == 0:
        raise ValueError("没有任何 epoch 通过边界检查，试试缩短 epoch 窗口。")

    # ---- 归一化为单位相位向量，逐时间点求合矢量 ----
    amp = np.abs(epochs_z)
    amp[amp < 1e-12] = 1e-12          # 防 0 除
    unit = epochs_z / amp             # e^{iφ_n(t)}
    itpc = np.abs(np.mean(unit, axis=0))   # ITPC(t) ∈ [0,1]

    # ---- 去偏 ITPC：R²_debiased = (N·R² − 1)/(N−1)，clip≥0 后开方 ----
    if n_trials > 1:
        itpc2_db = (n_trials * itpc ** 2 - 1.0) / (n_trials - 1)
        itpc2_db = np.clip(itpc2_db, 0.0, None)
        itpc_debiased = np.sqrt(itpc2_db)
    else:
        itpc_debiased = itpc.copy()

    # ---- Rayleigh 显著性阈值：p ≈ exp(−N·R²) → R_thresh = sqrt(−ln p / N) ----
    sig_threshold = float(np.sqrt(-np.log(0.05) / n_trials))

    # ---- t=0 处的 ITPC（主要是选择效应，仅作参照）----
    i0 = int(np.argmin(np.abs(time_axis)))
    itpc_at_trigger = float(itpc[i0])

    # ---- 触发后窗口峰值 ----
    post_mask = (time_axis >= post_window_sec[0]) & (time_axis <= post_window_sec[1])
    if np.any(post_mask):
        post_vals = itpc[post_mask]
        post_times = time_axis[post_mask]
        k = int(np.argmax(post_vals))
        post_peak_itpc = float(post_vals[k])
        post_peak_latency = float(post_times[k])
        rayleigh_p = float(np.exp(-n_trials * post_peak_itpc ** 2))
    else:
        post_peak_itpc = float("nan")
        post_peak_latency = float("nan")
        rayleigh_p = float("nan")

    # ---- 触发前基线 ITPC 均值 ----
    base_mask = (time_axis >= baseline_window_sec[0]) & (time_axis <= baseline_window_sec[1])
    baseline_mean = float(np.mean(itpc[base_mask])) if np.any(base_mask) else float("nan")

    return ITPCResult(
        fs=float(fs),
        channel=ch_name,
        band=(float(band[0]), float(band[1])),
        time_axis=time_axis,
        itpc=itpc,
        itpc_debiased=itpc_debiased,
        n_trials=n_trials,
        itpc_at_trigger=itpc_at_trigger,
        post_window_sec=tuple(post_window_sec),
        post_peak_itpc=post_peak_itpc,
        post_peak_latency_sec=post_peak_latency,
        rayleigh_p_at_post_peak=rayleigh_p,
        baseline_window_sec=tuple(baseline_window_sec),
        baseline_itpc_mean=baseline_mean,
        sig_threshold_itpc=sig_threshold,
        epoch_pre_sec=float(epoch_pre_sec),
        epoch_post_sec=float(epoch_post_sec),
    )


# =========================================================
# 绘图
# =========================================================

def plot_itpc(result: ITPCResult, fig):
    """
    一张 Figure 画 ITPC(t) 曲线：
        - 原始 ITPC 与去偏 ITPC
        - 触发前基线段阴影
        - 触发后统计窗口阴影 + 峰值标注
        - Rayleigh p=0.05 显著性阈值水平线
        - t=0 竖线
    """
    fig.clear()

    if result.time_axis.size == 0 or result.itpc.size == 0:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "无可绘制的 ITPC 数据", ha="center", va="center")
        ax.axis("off")
        return fig

    t = result.time_axis * 1000.0  # ms
    ax = fig.add_subplot(111)

    # 触发前基线段阴影
    ax.axvspan(result.baseline_window_sec[0] * 1000.0,
               result.baseline_window_sec[1] * 1000.0,
               alpha=0.08, color="#69707d", label="Baseline window")
    # 触发后统计窗口阴影
    ax.axvspan(result.post_window_sec[0] * 1000.0,
               result.post_window_sec[1] * 1000.0,
               alpha=0.10, color="#3aa776", label="Post-stim window")

    ax.plot(t, result.itpc, linewidth=1.9, color="#1f77b4", label="ITPC")
    if result.itpc_debiased.size == result.itpc.size:
        ax.plot(t, result.itpc_debiased, linewidth=1.2, color="#1f77b4",
                alpha=0.45, linestyle="--", label="Debiased ITPC")

    # 显著性阈值
    if np.isfinite(result.sig_threshold_itpc):
        ax.axhline(result.sig_threshold_itpc, color="#d99b3a",
                   linewidth=1.0, linestyle=":",
                   label=f"p=0.05 thresh ({result.sig_threshold_itpc:.2f})")

    # t=0
    ax.axvline(0, color="#888888", linewidth=0.9, alpha=0.7)

    # 标注触发后峰值
    if (np.isfinite(result.post_peak_itpc)
            and np.isfinite(result.post_peak_latency_sec)):
        px = result.post_peak_latency_sec * 1000.0
        py = result.post_peak_itpc
        ax.scatter([px], [py], s=46, color="#d62728", zorder=5,
                   edgecolor="white", linewidth=0.8)
        ax.annotate(f"peak {py:.3f}\nt = {px:.0f} ms",
                    xy=(px, py), xytext=(px + 30, min(py + 0.12, 1.0)),
                    fontsize=9, color="#d62728")

    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Time relative to trigger (ms)")
    ax.set_ylabel("ITPC (0–1)")
    ax.set_title(
        f"Inter-Trial Phase Coherence on {result.channel} "
        f"[{result.band[0]:.0f}–{result.band[1]:.0f} Hz], N={result.n_trials}"
    )
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    return fig


# =========================================================
# 报告 payload
# =========================================================

def itpc_result_to_payload(r: ITPCResult) -> Dict[str, Any]:
    return {
        "channel": r.channel,
        "band_hz": list(r.band),
        "n_trials": r.n_trials,
        "itpc_at_trigger": r.itpc_at_trigger,
        "post_window_sec": list(r.post_window_sec),
        "post_peak_itpc": r.post_peak_itpc,
        "post_peak_latency_ms": (r.post_peak_latency_sec * 1000.0
                                 if np.isfinite(r.post_peak_latency_sec)
                                 else float("nan")),
        "rayleigh_p_at_post_peak": r.rayleigh_p_at_post_peak,
        "sig_threshold_itpc": r.sig_threshold_itpc,
        "baseline_itpc_mean": r.baseline_itpc_mean,
        "post_vs_baseline_ratio": r.post_vs_baseline_ratio,
        "post_significant": bool(r.post_significant),
        "conclusion": r.conclusion_zh,
    }
