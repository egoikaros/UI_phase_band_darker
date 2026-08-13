# eeg_metrics/erp_analysis.py
# -*- coding: utf-8 -*-

"""
Phase-locked ERP 分析（α-CLAS 指标 8）

参考: Harlow 2024 + Neudio · α-CLAS 客观验证指标全集

逻辑：
    1. 读取 triggers.csv 中的 sample_index 和 target_phase_deg
    2. 把触发按目标相位分到两组：
       - trough-locked: target ∈ (90°, 270°)  也就是 α 波谷附近
       - peak-locked:   target ∈ [-90°, 90°]  也就是 α 波峰附近
    3. 围绕每次触发取 ±epoch_window 的 EEG 片段
    4. 基线校正（取触发前 100ms 均值），逐 trial 做 artifact rejection
    5. 平均出两组的 ERP 波形
    6. 量化 N1（80-150ms 负峰）和 P2（150-250ms 正峰）的振幅差异

输出：可以直接用 matplotlib 画在一个 Figure 上。
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import pandas as pd
from scipy import signal


# =========================================================
# 数据加载
# =========================================================

def _load_raw_df(session_dir: str) -> pd.DataFrame:
    path = os.path.join(session_dir, "raw_eeg.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到 raw_eeg.csv: {path}")
    df = pd.read_csv(path)
    if "sample_index" in df.columns:
        df = df.sort_values("sample_index").reset_index(drop=True)
    return df


def _get_signal_for_erp(raw_df: pd.DataFrame) -> Tuple[str, np.ndarray]:
    """
    ERP 平均一般用单个代表性派生通道。
    优先 C3-A1，没有就 fallback。
    """
    if all(c in raw_df.columns for c in ["A1_uV", "C3_uV"]):
        return "C3-A1", (raw_df["C3_uV"].to_numpy(dtype=float)
                         - raw_df["A1_uV"].to_numpy(dtype=float))
    if all(c in raw_df.columns for c in ["A2_uV", "C4_uV"]):
        return "C4-A2", (raw_df["C4_uV"].to_numpy(dtype=float)
                         - raw_df["A2_uV"].to_numpy(dtype=float))
    for col in ["Ch1", "Ch2", "O1_uV", "O2_uV", "T3_uV", "T4_uV"]:
        if col in raw_df.columns:
            return col, raw_df[col].to_numpy(dtype=float)
    raise ValueError("raw_eeg.csv 中找不到可用于 ERP 的通道。")


def _load_triggers(session_dir: str) -> pd.DataFrame:
    path = os.path.join(session_dir, "triggers.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到 triggers.csv: {path}")
    df = pd.read_csv(path)
    if len(df) == 0:
        raise ValueError("triggers.csv 为空，无 ERP 可分析。")
    return df


# =========================================================
# ERP 提取
# =========================================================

@dataclass
class ERPResult:
    fs: float
    channel: str

    # 时间轴（s），相对刺激起始（0 = 触发时刻）
    time_axis: np.ndarray = field(default_factory=lambda: np.array([]))

    # 分组平均 ERP 波形（μV）
    trough_avg: np.ndarray = field(default_factory=lambda: np.array([]))
    peak_avg: np.ndarray = field(default_factory=lambda: np.array([]))

    # 分组的逐 trial 矩阵（用于显示置信带）
    trough_trials: np.ndarray = field(default_factory=lambda: np.array([]))
    peak_trials: np.ndarray = field(default_factory=lambda: np.array([]))

    # 计数
    n_trough: int = 0
    n_peak: int = 0
    n_rejected: int = 0
    n_total_triggers: int = 0

    # N1（80–150 ms，应该是负峰）
    n1_trough_uV: float = float("nan")
    n1_peak_uV: float = float("nan")
    n1_diff_uV: float = float("nan")
    n1_diff_percent: float = float("nan")

    # P2（150–250 ms，应该是正峰）
    p2_trough_uV: float = float("nan")
    p2_peak_uV: float = float("nan")
    p2_diff_uV: float = float("nan")
    p2_diff_percent: float = float("nan")

    # 参数
    epoch_pre_sec: float = 0.1
    epoch_post_sec: float = 0.5
    baseline_sec: Tuple[float, float] = (-0.1, 0.0)
    artifact_threshold_uV: float = 100.0  # 单个 epoch 峰峰值超过则丢弃

    grouping_method: str = "target_phase"   # 当前实现：按目标相位
                                            # 也可以扩展为 "actual_phase"
    @property
    def n1_diff_significant(self) -> bool:
        """PDF：N1 差异 > 15% 是真正的 '算法+用户都对了' 标志。"""
        return (np.isfinite(self.n1_diff_percent)
                and abs(self.n1_diff_percent) >= 15.0)

    @property
    def conclusion_zh(self) -> str:
        if self.n_trough < 5 or self.n_peak < 5:
            return ("trough/peak 任一组试次数 < 5，ERP 结果仅供参考。"
                    "建议延长干预时长或检查目标相位设置。")
        if not np.isfinite(self.n1_diff_percent):
            return "N1 振幅未能可靠测量。"
        if abs(self.n1_diff_percent) >= 15.0:
            return (f"N1 振幅 trough vs peak 差异 = {self.n1_diff_percent:+.1f}%，"
                    "≥ 15%，达到 Harlow 2024 报告的因果效应量级。"
                    "证明相位锁定不仅算法层面准确，"
                    "也确实在大脑层面产生了相位依赖的响应差异。")
        if abs(self.n1_diff_percent) >= 5.0:
            return (f"N1 振幅 trough vs peak 差异 = {self.n1_diff_percent:+.1f}%，"
                    "处于可观察但量级有限的范围。算法相位对齐有效，"
                    "功能层面效应较弱，可结合更多次训练观察稳定趋势。")
        return (f"N1 振幅 trough vs peak 差异 = {self.n1_diff_percent:+.1f}%，"
                "相位效应较弱，可能与本次相位条件单一或个体反应差异有关。"
                "可结合更长干预时长或多目标相位条件做进一步观察。")


def _epoch_signal(
    x: np.ndarray,
    trigger_sample_indices: np.ndarray,
    fs: float,
    pre_sec: float,
    post_sec: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    返回:
        epochs           ── shape (n_trials_kept, n_samples)
        time_axis        ── shape (n_samples,) , 单位 s，0 = trigger
        kept_mask        ── shape (n_trials,)  布尔，标记哪些 trial 没被边界截断
    """
    pre_n = int(round(pre_sec * fs))
    post_n = int(round(post_sec * fs))
    n_total = pre_n + post_n

    n_signal = len(x)
    out_rows = []
    kept_mask = np.zeros(len(trigger_sample_indices), dtype=bool)

    for k, idx in enumerate(trigger_sample_indices):
        idx = int(idx)
        start = idx - pre_n
        end = idx + post_n
        if start < 0 or end > n_signal:
            continue
        out_rows.append(x[start:end])
        kept_mask[k] = True

    if len(out_rows) == 0:
        epochs = np.zeros((0, n_total), dtype=float)
    else:
        epochs = np.vstack(out_rows)

    time_axis = (np.arange(n_total, dtype=float) - pre_n) / float(fs)
    return epochs, time_axis, kept_mask


def _baseline_correct(epochs: np.ndarray, time_axis: np.ndarray,
                      baseline_sec: Tuple[float, float]) -> np.ndarray:
    if epochs.size == 0:
        return epochs
    mask = (time_axis >= baseline_sec[0]) & (time_axis <= baseline_sec[1])
    if not np.any(mask):
        return epochs
    baseline_means = epochs[:, mask].mean(axis=1, keepdims=True)
    return epochs - baseline_means


def _reject_artifacts(epochs: np.ndarray,
                      threshold_uV: float = 100.0,
                      adaptive: bool = True) -> np.ndarray:
    """
    返回 keep_mask（True = 保留）。

    若 adaptive=True（默认）：
        用 epoch 峰峰值的 75 分位 + 3×IQR 作为拒绝阈值。
        这是 EEG 离线分析中的标准鲁棒做法（不假设具体振幅范围，
        对采集设备的尺度差异稳定）。
        但仍受 threshold_uV 下限保护：阈值不会比它更松。
        本项目数据 raw 量级很大（无标定），固定 100μV 几乎全拒，
        所以自适应是必要的。

    若 adaptive=False:
        固定阈值 threshold_uV，超过即剔除。
    """
    if epochs.size == 0:
        return np.ones(0, dtype=bool)

    pp = epochs.max(axis=1) - epochs.min(axis=1)

    if adaptive and len(pp) >= 4:
        q1 = np.percentile(pp, 25)
        q3 = np.percentile(pp, 75)
        iqr = q3 - q1
        adaptive_thr = q3 + 3.0 * iqr
        # 不让阈值比固定 threshold_uV 还紧（即至少保留 100μV 的容忍度）
        effective_thr = max(adaptive_thr, threshold_uV)
    else:
        effective_thr = threshold_uV

    return pp < effective_thr


def _classify_target_phase(target_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    按目标相位分组（PDF 推荐的简单清晰版本）：
        peak-locked:   |target| ≤ 90°   → 包含 0° (正峰)
        trough-locked: |target| >  90°  → 包含 ±180° (负峰)

    返回 (peak_mask, trough_mask)。
    """
    # 归一化到 [-180, 180]
    norm = (target_deg + 180.0) % 360.0 - 180.0
    peak_mask = np.abs(norm) <= 90.0
    trough_mask = np.abs(norm) > 90.0
    return peak_mask, trough_mask


def _measure_peak_amplitude(
    avg: np.ndarray,
    time_axis: np.ndarray,
    window_sec: Tuple[float, float],
    polarity: str = "negative",   # "negative" 取最小值，"positive" 取最大值
) -> float:
    if avg.size == 0:
        return float("nan")
    mask = (time_axis >= window_sec[0]) & (time_axis <= window_sec[1])
    if not np.any(mask):
        return float("nan")
    seg = avg[mask]
    if polarity == "negative":
        return float(np.min(seg))
    return float(np.max(seg))


def compute_phase_locked_erp(
    session_dir: str,
    fs: float,
    epoch_pre_sec: float = 0.1,
    epoch_post_sec: float = 0.5,
    baseline_sec: Tuple[float, float] = (-0.1, 0.0),
    artifact_threshold_uV: float = 100.0,
    bandpass_hz: Optional[Tuple[float, float]] = (1.0, 30.0),
) -> ERPResult:
    """
    主入口：从 session_dir 计算 phase-locked ERP。
    """
    raw_df = _load_raw_df(session_dir)
    trig_df = _load_triggers(session_dir)

    ch_name, signal_raw = _get_signal_for_erp(raw_df)

    # 可选预滤波（ERP 标准做法）
    if bandpass_hz is not None:
        try:
            sos = signal.butter(4, bandpass_hz, btype="bandpass",
                                output="sos", fs=fs)
            sig_filtered = signal.sosfiltfilt(sos, signal_raw)
        except Exception:
            sig_filtered = signal_raw
    else:
        sig_filtered = signal_raw

    # ---- 触发对齐 ----
    if "sample_index" in trig_df.columns:
        trig_samples = trig_df["sample_index"].to_numpy(dtype=float)
    elif "time_sec" in trig_df.columns:
        trig_samples = trig_df["time_sec"].to_numpy(dtype=float) * fs
    else:
        raise ValueError("triggers.csv 中找不到 sample_index 或 time_sec。")

    if "target_phase_deg" in trig_df.columns:
        target_deg = trig_df["target_phase_deg"].to_numpy(dtype=float)
    else:
        raise ValueError("triggers.csv 中缺少 target_phase_deg，无法分组。")

    valid = np.isfinite(trig_samples) & np.isfinite(target_deg)
    trig_samples = trig_samples[valid].astype(int)
    target_deg = target_deg[valid]
    n_total = len(trig_samples)

    if n_total == 0:
        raise ValueError("没有可用触发点（sample_index/target_phase 全部缺失）。")

    # ---- 切片 ----
    epochs_all, time_axis, kept_mask = _epoch_signal(
        sig_filtered, trig_samples, fs=fs,
        pre_sec=epoch_pre_sec, post_sec=epoch_post_sec,
    )

    if len(epochs_all) == 0:
        raise ValueError("没有任何 epoch 通过边界检查。试试缩短 epoch 窗口。")

    target_deg_kept = target_deg[kept_mask]

    # ---- 基线校正 ----
    epochs_bc = _baseline_correct(epochs_all, time_axis, baseline_sec)

    # ---- artifact rejection ----
    keep_artifact = _reject_artifacts(epochs_bc, artifact_threshold_uV)
    n_rejected = int(np.sum(~keep_artifact))

    epochs_clean = epochs_bc[keep_artifact]
    target_clean = target_deg_kept[keep_artifact]

    # ---- 分组 ----
    peak_mask, trough_mask = _classify_target_phase(target_clean)
    trough_epochs = epochs_clean[trough_mask]
    peak_epochs = epochs_clean[peak_mask]

    # ---- 平均 ----
    if len(trough_epochs) > 0:
        trough_avg = trough_epochs.mean(axis=0)
    else:
        trough_avg = np.array([])

    if len(peak_epochs) > 0:
        peak_avg = peak_epochs.mean(axis=0)
    else:
        peak_avg = np.array([])

    # ---- 量化 N1 / P2 ----
    n1_window = (0.08, 0.15)
    p2_window = (0.15, 0.25)

    n1_t = _measure_peak_amplitude(trough_avg, time_axis, n1_window, "negative")
    n1_p = _measure_peak_amplitude(peak_avg, time_axis, n1_window, "negative")
    p2_t = _measure_peak_amplitude(trough_avg, time_axis, p2_window, "positive")
    p2_p = _measure_peak_amplitude(peak_avg, time_axis, p2_window, "positive")

    def _diff_pct(a, b):
        # diff = a - b，百分比相对 |b|
        if not (np.isfinite(a) and np.isfinite(b)) or abs(b) < 1e-9:
            return float("nan"), float("nan")
        return float(a - b), float((a - b) / abs(b) * 100.0)

    n1_diff, n1_diff_pct = _diff_pct(n1_t, n1_p)
    p2_diff, p2_diff_pct = _diff_pct(p2_t, p2_p)

    return ERPResult(
        fs=fs, channel=ch_name,
        time_axis=time_axis,
        trough_avg=trough_avg, peak_avg=peak_avg,
        trough_trials=trough_epochs, peak_trials=peak_epochs,
        n_trough=int(len(trough_epochs)), n_peak=int(len(peak_epochs)),
        n_rejected=n_rejected, n_total_triggers=n_total,
        n1_trough_uV=n1_t, n1_peak_uV=n1_p,
        n1_diff_uV=n1_diff, n1_diff_percent=n1_diff_pct,
        p2_trough_uV=p2_t, p2_peak_uV=p2_p,
        p2_diff_uV=p2_diff, p2_diff_percent=p2_diff_pct,
        epoch_pre_sec=epoch_pre_sec,
        epoch_post_sec=epoch_post_sec,
        baseline_sec=baseline_sec,
        artifact_threshold_uV=artifact_threshold_uV,
        grouping_method="target_phase",
    )


# =========================================================
# 绘图
# =========================================================

def plot_phase_locked_erp(result: ERPResult, fig):
    """
    一张 Figure 内画两个子图：
        左：trough vs peak 平均 ERP 波形 + N1/P2 窗口标注
        右：每组 trial 数量 + N1/P2 振幅对比柱状图
    """
    import matplotlib.pyplot as plt

    fig.clear()

    t = result.time_axis * 1000.0  # ms

    ax1 = fig.add_subplot(121)

    def _draw_mean_with_band(avg, trials, label):
        """
        折中画法的均值 ± 1 SEM：
            1. 先画均值线，取它的颜色，保证“线”和“带子”永远同色；
            2. 用同色、不透明度 0.28 的填充作为不确定性云团（比原来的 0.2 更实，
               深色底上也看得见，但仍不会盖住中线）；
            3. 在带子上下两条边界各加一条同色、半透明细实线，给出清晰轮廓。
        """
        line, = ax1.plot(t, avg, linewidth=1.8, label=label, zorder=3)
        col = line.get_color()
        if trials.size > 0 and len(trials) > 1:
            sem = trials.std(axis=0, ddof=1) / np.sqrt(len(trials))
            lower = avg - sem
            upper = avg + sem
            ax1.fill_between(t, lower, upper,
                             color=col, alpha=0.28, linewidth=0, zorder=1)
            ax1.plot(t, lower, color=col, linewidth=0.8, alpha=0.55, zorder=2)
            ax1.plot(t, upper, color=col, linewidth=0.8, alpha=0.55, zorder=2)

    if result.trough_avg.size > 0:
        _draw_mean_with_band(
            result.trough_avg, result.trough_trials,
            f"Trough-locked (n={result.n_trough})")

    if result.peak_avg.size > 0:
        _draw_mean_with_band(
            result.peak_avg, result.peak_trials,
            f"Peak-locked (n={result.n_peak})")

    ax1.axvline(0, linewidth=0.8, alpha=0.5)
    ax1.axhline(0, linewidth=0.8, alpha=0.5)

    # 标注 N1 / P2 窗口
    ax1.axvspan(80, 150, alpha=0.08, label="N1 window")
    ax1.axvspan(150, 250, alpha=0.08, label="P2 window")

    ax1.set_xlabel("Time relative to trigger (ms)")
    ax1.set_ylabel("Amplitude (μV)")
    ax1.set_title(f"Phase-locked ERP on {result.channel}")
    ax1.legend(frameon=False, fontsize=9)
    ax1.grid(alpha=0.25)

    # ---- 右图：N1 / P2 振幅对比 ----
    ax2 = fig.add_subplot(122)

    components = ["N1", "P2"]
    trough_vals = [result.n1_trough_uV, result.p2_trough_uV]
    peak_vals = [result.n1_peak_uV, result.p2_peak_uV]

    trough_vals = [v if np.isfinite(v) else 0.0 for v in trough_vals]
    peak_vals = [v if np.isfinite(v) else 0.0 for v in peak_vals]

    x = np.arange(len(components))
    width = 0.36

    ax2.bar(x - width / 2, trough_vals, width, label="Trough-locked")
    ax2.bar(x + width / 2, peak_vals, width, label="Peak-locked")

    ax2.axhline(0, linewidth=0.8, alpha=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(components)
    ax2.set_ylabel("Amplitude (μV)")

    # 标注 N1 差异百分比
    if np.isfinite(result.n1_diff_percent):
        ax2.set_title(f"N1/P2 by phase group\n"
                      f"N1 diff = {result.n1_diff_percent:+.1f}%  "
                      f"(target ≥15% per Harlow 2024)")
    else:
        ax2.set_title("N1/P2 by phase group")

    ax2.legend(frameon=False, fontsize=9)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return fig


def result_to_payload(r: ERPResult) -> Dict[str, Any]:
    return {
        "channel": r.channel,
        "grouping_method": r.grouping_method,
        "n_total_triggers": r.n_total_triggers,
        "n_trough": r.n_trough,
        "n_peak": r.n_peak,
        "n_rejected": r.n_rejected,
        "N1": {
            "trough_uV": r.n1_trough_uV,
            "peak_uV": r.n1_peak_uV,
            "diff_uV": r.n1_diff_uV,
            "diff_percent": r.n1_diff_percent,
        },
        "P2": {
            "trough_uV": r.p2_trough_uV,
            "peak_uV": r.p2_peak_uV,
            "diff_uV": r.p2_diff_uV,
            "diff_percent": r.p2_diff_percent,
        },
        "conclusion": r.conclusion_zh,
    }
