# eeg_metrics/alpha_metrics.py
# -*- coding: utf-8 -*-

"""
α-CLAS 客观验证指标集

参考: Neudio · α-CLAS 客观验证指标全集 v1.0

实现以下指标（基于现有 session 数据可直接计算）：

闭环回路有效性（一级仪表盘）
    - PLV (Phase Locking Value)              指标1
    - Mean / Median Phase Error              指标3 (现有指标的补充展示)

α 振荡内源性变化（二级仪表盘）
    - α 绝对功率（μV²）及 dB 变化            指标4
    - IAF（个体 α 频率）漂移与稳定性          指标5
    - FAA（前额 α 不对称性）                  指标6
    - 1/f 斜率（aperiodic exponent）          指标7

数据来源：
    raw_eeg.csv   ── 4 通道 EEG（A1, C3, C4, A2），派生 C3-A1 / C4-A2
    triggers.csv  ── phase_deg / target_phase_deg / phase_error_deg / sample_index
    metrics.csv   ── alpha_freq_hz 等实时计算的指标
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import pandas as pd
from scipy import signal


# numpy 2.x 移除了 np.trapz，统一用 _trapz 桥接
if hasattr(np, "trapezoid"):
    _trapz = np.trapezoid          # numpy ≥ 2.0
else:
    _trapz = np.trapz              # numpy < 2.0


# =========================================================
# 数据加载工具（与 intervention_effects.py 保持一致风格）
# =========================================================

def _load_raw_df(session_dir: str) -> pd.DataFrame:
    raw_path = os.path.join(session_dir, "raw_eeg.csv")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"找不到 raw_eeg.csv: {raw_path}")

    df = pd.read_csv(raw_path)
    if "sample_index" in df.columns:
        df = df.sort_values("sample_index").reset_index(drop=True)
    return df


def _get_derived_channels(raw_df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """C3-A1 / C4-A2 派生导联。"""
    required = ["A1_uV", "C3_uV", "C4_uV", "A2_uV"]
    if all(c in raw_df.columns for c in required):
        a1 = raw_df["A1_uV"].to_numpy(dtype=float)
        c3 = raw_df["C3_uV"].to_numpy(dtype=float)
        c4 = raw_df["C4_uV"].to_numpy(dtype=float)
        a2 = raw_df["A2_uV"].to_numpy(dtype=float)
        return {"C3-A1": c3 - a1, "C4-A2": c4 - a2}

    # fallback
    out = {}
    for col in ["O1_uV", "O2_uV", "T3_uV", "T4_uV", "Ch1", "Ch2", "Ch3", "Ch4"]:
        if col in raw_df.columns:
            out[col] = raw_df[col].to_numpy(dtype=float)
        if len(out) >= 2:
            break
    if len(out) >= 1:
        return out

    raise ValueError("raw_eeg.csv 中缺少可用 EEG 通道列。")


def _get_time_axis(raw_df: pd.DataFrame, fs: float) -> np.ndarray:
    if "sample_index" in raw_df.columns:
        return raw_df["sample_index"].to_numpy(dtype=float) / float(fs)
    if "timestamp_sec" in raw_df.columns:
        t = raw_df["timestamp_sec"].to_numpy(dtype=float)
        return t - t[0]
    return np.arange(len(raw_df), dtype=float) / float(fs)


# =========================================================
# 1) PLV ── Phase Locking Value
# =========================================================

@dataclass
class PLVResult:
    plv: float                       # 0..1
    mean_abs_error_deg: float
    median_abs_error_deg: float
    rmse_error_deg: float
    n_triggers: int
    pass_threshold: float = 0.70     # 良好
    warn_threshold: float = 0.50     # 可用

    @property
    def level(self) -> str:
        if self.plv >= self.pass_threshold:
            return "Excellent"
        if self.plv >= self.warn_threshold:
            return "Acceptable"
        return "Poor"

    @property
    def level_zh(self) -> str:
        return {
            "Excellent": "良好",
            "Acceptable": "可用",
            "Poor": "有提升空间（建议延长干预或重新校准）",
        }[self.level]


def compute_plv(target_phases_rad: np.ndarray,
                actual_phases_rad: np.ndarray) -> float:
    """
    PLV = | (1/N) · Σ exp(i · (φ_target - φ_actual)) |

    参数为弧度。返回 0..1 之间的标量。
    """
    target_phases_rad = np.asarray(target_phases_rad, dtype=float)
    actual_phases_rad = np.asarray(actual_phases_rad, dtype=float)

    valid = np.isfinite(target_phases_rad) & np.isfinite(actual_phases_rad)
    if not np.any(valid):
        return float("nan")

    diff = target_phases_rad[valid] - actual_phases_rad[valid]
    plv = np.abs(np.mean(np.exp(1j * diff)))
    return float(plv)


def compute_plv_from_triggers(session_dir: str) -> PLVResult:
    """
    从 triggers.csv 读取在线记录的目标/实际相位，计算 PLV。

    要求 triggers.csv 至少包含 phase_deg + target_phase_deg
    （或者 phase_error_deg —— 退而求其次用误差也能算 PLV）。
    """
    trig_path = os.path.join(session_dir, "triggers.csv")
    if not os.path.exists(trig_path):
        raise FileNotFoundError(f"找不到 triggers.csv: {trig_path}")

    df = pd.read_csv(trig_path)
    if len(df) == 0:
        raise ValueError("triggers.csv 为空。")

    if "phase_deg" in df.columns and "target_phase_deg" in df.columns:
        actual_deg = df["phase_deg"].to_numpy(dtype=float)
        target_deg = df["target_phase_deg"].to_numpy(dtype=float)
    elif "phase_error_deg" in df.columns:
        # 退化用法：PLV = | mean(exp(-i·error)) |
        err_deg = df["phase_error_deg"].to_numpy(dtype=float)
        target_deg = np.zeros_like(err_deg)
        actual_deg = -err_deg  # 让 target - actual == err
    else:
        raise ValueError("triggers.csv 中缺少 phase_deg/target_phase_deg。")

    valid = np.isfinite(actual_deg) & np.isfinite(target_deg)
    actual_deg = actual_deg[valid]
    target_deg = target_deg[valid]

    plv = compute_plv(np.deg2rad(target_deg), np.deg2rad(actual_deg))

    # 误差统计（圆周差，限制到 ±180）
    diff_deg = (target_deg - actual_deg + 180.0) % 360.0 - 180.0
    abs_err = np.abs(diff_deg)

    return PLVResult(
        plv=plv,
        mean_abs_error_deg=float(np.mean(abs_err)),
        median_abs_error_deg=float(np.median(abs_err)),
        rmse_error_deg=float(np.sqrt(np.mean(diff_deg ** 2))),
        n_triggers=int(len(actual_deg)),
    )


# =========================================================
# 2) α 绝对功率（μV²）+ dB 变化
# =========================================================

@dataclass
class AlphaPowerResult:
    fs: float
    band: Tuple[float, float]
    compare_window_sec: float

    # μV²
    pre_power_per_channel: Dict[str, float] = field(default_factory=dict)
    post_power_per_channel: Dict[str, float] = field(default_factory=dict)
    pre_power_mean: float = float("nan")
    post_power_mean: float = float("nan")

    change_percent: float = float("nan")     # (post-pre)/pre * 100
    change_db: float = float("nan")          # 10 * log10(post/pre)

    # --- 新增：相对 α 功率（α / 全频段），更稳健、抗整段幅度缩放 ---
    pre_rel_percent: float = float("nan")     # α 占全频段比例 %
    post_rel_percent: float = float("nan")
    rel_change_pp: float = float("nan")       # 相对占比变化（百分点）

    # --- 新增：稳健估计的元信息 ---
    settle_sec: float = 0.0                   # 开头跳过的 settling 秒数
    epoch_sec: float = 0.0                    # 分段长度
    n_pre_epochs: int = 0                     # pre 窗口存活 epoch 总数（跨通道累加）
    n_post_epochs: int = 0
    n_rejected_epochs: int = 0                # 因伪迹被剔除的 epoch 总数

    # --- 新增：伪迹门控 ---
    suspected_artifact: bool = False          # |dB| 过大 → 判可疑，绝对值不可信
    quality_note: str = ""                    # 给报告/UI 的简短说明

    @property
    def direction(self) -> str:
        # 入睡/抑制场景: -10..-25% 是 PDF 中给出的典型效应
        # 绝对功率被判为可疑伪迹时，方向不下结论（避免误报“α 增强”）
        if self.suspected_artifact:
            return "Unknown"
        if not np.isfinite(self.change_percent):
            return "Unknown"
        if self.change_percent <= -8.0:
            return "Suppression"
        if self.change_percent >= 8.0:
            return "Enhancement"
        return "Stable"

    @property
    def rel_direction(self) -> str:
        """基于相对 α 占比的方向，比绝对值稳健，建议 UI 优先展示。"""
        if not np.isfinite(self.rel_change_pp):
            return "Unknown"
        if self.rel_change_pp <= -2.0:
            return "Suppression"
        if self.rel_change_pp >= 2.0:
            return "Enhancement"
        return "Stable"

    @property
    def direction_zh(self) -> str:
        return {
            "Suppression": "α 抑制",
            "Enhancement": "α 增强",
            "Stable":      "α 变化不显著",
            "Unknown":     "未知",
        }[self.direction]


def _welch_band_power(x: np.ndarray, fs: float,
                      band: Tuple[float, float]) -> float:
    """单段 welch 计算给定频带积分功率（μV² 单位）。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < int(fs * 2):
        return float("nan")

    x = signal.detrend(x)
    nperseg = min(len(x), int(fs * 2))
    noverlap = int(nperseg * 0.5)

    f, pxx = signal.welch(x, fs=fs, nperseg=nperseg, noverlap=noverlap,
                          detrend="constant")
    mask = (f >= band[0]) & (f <= band[1])
    if not np.any(mask):
        return float("nan")
    return float(_trapz(pxx[mask], f[mask]))


def _epoch_masks(t: np.ndarray, lo: float, hi: float,
                 epoch_sec: float, hop_sec: float, fs: float) -> List[np.ndarray]:
    """把 [lo, hi) 切成滑动 epoch，返回每段的布尔 mask。"""
    masks: List[np.ndarray] = []
    min_samples = int(fs * epoch_sec * 0.8)
    s = lo
    while s + epoch_sec <= hi + 1e-6:
        m = (t >= s) & (t < s + epoch_sec)
        if int(np.count_nonzero(m)) >= min_samples:
            masks.append(m)
        s += hop_sec
    return masks


def compute_alpha_power_change(
    session_dir: str,
    fs: float,
    band: Tuple[float, float] = (8.0, 12.0),
    compare_window_sec: float = 20.0,
    settle_sec: float = 3.0,
    epoch_sec: float = 2.0,
    epoch_hop_sec: float = 1.0,
    artifact_k: float = 5.0,
    total_band: Tuple[float, float] = (1.0, 40.0),
    db_artifact_threshold: float = 6.0,
) -> AlphaPowerResult:
    """稳健版 α 绝对功率变化。

    改进点（对应 29000% 问题）：
    1) settling 跳过：丢掉开头 settle_sec 秒的开机/接触瞬态；
    2) epoch 中位数：pre/post 各切多个短 epoch，取 band power 的中位数，
       而非对整窗做一次 welch，避免单个伪迹主导；
    3) 伪迹剔除：按峰峰值的稳健阈值（中位数 + k·MAD）剔掉异常 epoch；
    4) 相对功率：同时给出 α 占全频段比例（抗整段幅度缩放，建议 UI 优先显示）；
    5) 门控：|change_db| 超过阈值则标记 suspected_artifact，绝对值不再当真实效应。
    """
    raw_df = _load_raw_df(session_dir)
    t = _get_time_axis(raw_df, fs=fs)
    signals_dict = _get_derived_channels(raw_df)

    t0 = float(t[0])
    tend = float(t[-1])
    duration = tend - t0
    win = float(compare_window_sec)
    settle = float(settle_sec)

    # 极短数据：自适应收缩 settle 与窗口，保证 pre/post 不重叠
    if duration < 2 * win + settle + 5:
        settle = min(settle, max(0.0, duration * 0.10))
        win = max(4.0, (duration - settle) * 0.40)

    pre_lo, pre_hi = t0 + settle, t0 + settle + win
    post_lo, post_hi = tend - win, tend
    if post_lo < pre_hi:                      # 仍重叠则各让到中点
        mid = (pre_lo + post_hi) / 2.0
        pre_hi = min(pre_hi, mid)
        post_lo = max(post_lo, mid)

    pre_per_ch: Dict[str, float] = {}
    post_per_ch: Dict[str, float] = {}
    pre_rel_list: List[float] = []
    post_rel_list: List[float] = []
    n_pre_ep = n_post_ep = n_rej = 0

    for ch_name, sig in signals_dict.items():
        pre_masks = _epoch_masks(t, pre_lo, pre_hi, epoch_sec, epoch_hop_sec, fs)
        post_masks = _epoch_masks(t, post_lo, post_hi, epoch_sec, epoch_hop_sec, fs)
        all_masks = pre_masks + post_masks
        if not all_masks:
            pre_per_ch[ch_name] = float("nan")
            post_per_ch[ch_name] = float("nan")
            continue

        # 稳健峰峰值阈值（中位数 + k·MAD）
        p2p = np.array([float(np.ptp(sig[m])) for m in all_masks], dtype=float)
        med = float(np.median(p2p))
        mad = float(np.median(np.abs(p2p - med)))
        thr = med + artifact_k * 1.4826 * mad if mad > 0 else med * 3.0 + 1e-9

        def _powers(masks):
            """返回存活 epoch 的 (alpha_bp, rel_percent) 列表与剔除计数。"""
            alpha_bp, rel = [], []
            rejected = 0
            for m in masks:
                seg = sig[m]
                if float(np.ptp(seg)) > thr:
                    rejected += 1
                    continue
                a = _welch_band_power(seg, fs, band)
                tot = _welch_band_power(seg, fs, total_band)
                if np.isfinite(a):
                    alpha_bp.append(a)
                    if np.isfinite(tot) and tot > 0:
                        rel.append(a / tot * 100.0)
            return alpha_bp, rel, rejected

        pre_a, pre_r, rej_pre = _powers(pre_masks)
        post_a, post_r, rej_post = _powers(post_masks)
        n_rej += rej_pre + rej_post

        # 若某窗被全部剔光，回退为不剔除（避免空值），但仍用 epoch 中位数
        if not pre_a:
            pre_a = [b for b in (_welch_band_power(sig[m], fs, band) for m in pre_masks)
                     if np.isfinite(b)]
        if not post_a:
            post_a = [b for b in (_welch_band_power(sig[m], fs, band) for m in post_masks)
                      if np.isfinite(b)]

        n_pre_ep += len(pre_a)
        n_post_ep += len(post_a)
        pre_per_ch[ch_name] = float(np.median(pre_a)) if pre_a else float("nan")
        post_per_ch[ch_name] = float(np.median(post_a)) if post_a else float("nan")
        if pre_r:
            pre_rel_list.append(float(np.median(pre_r)))
        if post_r:
            post_rel_list.append(float(np.median(post_r)))

    # 跨通道聚合（绝对值在 log 域更稳，但保持与原实现一致用均值）
    pre_vals = [v for v in pre_per_ch.values() if np.isfinite(v)]
    post_vals = [v for v in post_per_ch.values() if np.isfinite(v)]
    pre_mean = float(np.mean(pre_vals)) if pre_vals else float("nan")
    post_mean = float(np.mean(post_vals)) if post_vals else float("nan")

    if np.isfinite(pre_mean) and pre_mean > 0 and np.isfinite(post_mean):
        change_pct = (post_mean - pre_mean) / pre_mean * 100.0
        change_db = 10.0 * np.log10(post_mean / pre_mean)
    else:
        change_pct = float("nan")
        change_db = float("nan")

    # 相对 α 占比
    pre_rel = float(np.mean(pre_rel_list)) if pre_rel_list else float("nan")
    post_rel = float(np.mean(post_rel_list)) if post_rel_list else float("nan")
    rel_change_pp = (post_rel - pre_rel) if (np.isfinite(pre_rel) and np.isfinite(post_rel)) \
        else float("nan")

    # 门控：|dB| 过大 → 判可疑伪迹/漂移
    suspected = bool(np.isfinite(change_db) and abs(change_db) > db_artifact_threshold)
    if suspected:
        note = (f"α 绝对功率变化 {change_db:+.1f} dB 超出 ±{db_artifact_threshold:.0f} dB，"
                "疑似伪迹或整段幅度漂移；建议以相对 α 占比为准。")
    elif n_rej > 0:
        note = f"已剔除 {n_rej} 个疑似伪迹 epoch 后估计。"
    else:
        note = ""

    return AlphaPowerResult(
        fs=fs, band=band, compare_window_sec=win,
        pre_power_per_channel=pre_per_ch,
        post_power_per_channel=post_per_ch,
        pre_power_mean=pre_mean,
        post_power_mean=post_mean,
        change_percent=float(change_pct),
        change_db=float(change_db),
        pre_rel_percent=pre_rel,
        post_rel_percent=post_rel,
        rel_change_pp=rel_change_pp,
        settle_sec=settle,
        epoch_sec=float(epoch_sec),
        n_pre_epochs=n_pre_ep,
        n_post_epochs=n_post_ep,
        n_rejected_epochs=n_rej,
        suspected_artifact=suspected,
        quality_note=note,
    )


# =========================================================
# 3) IAF（Individual Alpha Frequency）
# =========================================================

@dataclass
class IAFResult:
    fs: float
    band: Tuple[float, float]

    iaf_pre_hz: float = float("nan")
    iaf_post_hz: float = float("nan")
    iaf_drift_hz: float = float("nan")    # post - pre

    # 来自 metrics.csv 的实时 alpha_freq_hz 序列
    iaf_realtime_mean_hz: float = float("nan")
    iaf_realtime_std_hz: float = float("nan")
    iaf_realtime_n_samples: int = 0

    stability_threshold_hz: float = 0.5   # PDF：标准差 < 0.5 Hz 为稳定

    @property
    def stability(self) -> str:
        if not np.isfinite(self.iaf_realtime_std_hz):
            return "Unknown"
        if self.iaf_realtime_std_hz < 0.3:
            return "Very Stable"
        if self.iaf_realtime_std_hz < self.stability_threshold_hz:
            return "Stable"
        return "Unstable"

    @property
    def stability_zh(self) -> str:
        return {
            "Very Stable": "非常稳定（σ < 0.3 Hz）",
            "Stable":      "稳定（σ < 0.5 Hz）",
            "Unstable":    "不稳定（σ ≥ 0.5 Hz，建议重新校准）",
            "Unknown":     "数据不足",
        }[self.stability]


def _find_alpha_peak_hz(x: np.ndarray, fs: float,
                       band: Tuple[float, float] = (7.0, 13.0)) -> float:
    """在 7..13Hz 范围内找 PSD 峰值频率。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < int(fs * 2):
        return float("nan")

    x = signal.detrend(x)
    nperseg = min(len(x), int(fs * 4))  # 频率分辨率优先：用更长的段
    noverlap = int(nperseg * 0.5)

    f, pxx = signal.welch(x, fs=fs, nperseg=nperseg, noverlap=noverlap,
                          detrend="constant")
    mask = (f >= band[0]) & (f <= band[1])
    if not np.any(mask):
        return float("nan")

    f_band = f[mask]
    p_band = pxx[mask]
    if len(p_band) == 0:
        return float("nan")

    return float(f_band[int(np.argmax(p_band))])


def compute_iaf_drift(
    session_dir: str,
    fs: float,
    band: Tuple[float, float] = (7.0, 13.0),
    compare_window_sec: float = 20.0,
) -> IAFResult:
    raw_df = _load_raw_df(session_dir)
    t = _get_time_axis(raw_df, fs=fs)
    signals_dict = _get_derived_channels(raw_df)

    duration = float(t[-1] - t[0])
    win = float(compare_window_sec)
    if duration < 2 * win + 5:
        win = max(5.0, duration * 0.25)

    pre_mask = t <= (t[0] + win)
    post_mask = t >= (t[-1] - win)

    pre_peaks, post_peaks = [], []
    for _, sig in signals_dict.items():
        p1 = _find_alpha_peak_hz(sig[pre_mask], fs, band)
        p2 = _find_alpha_peak_hz(sig[post_mask], fs, band)
        if np.isfinite(p1):
            pre_peaks.append(p1)
        if np.isfinite(p2):
            post_peaks.append(p2)

    iaf_pre = float(np.mean(pre_peaks)) if pre_peaks else float("nan")
    iaf_post = float(np.mean(post_peaks)) if post_peaks else float("nan")
    drift = iaf_post - iaf_pre if (np.isfinite(iaf_pre)
                                    and np.isfinite(iaf_post)) else float("nan")

    # 也用 metrics.csv 里的 alpha_freq_hz 序列估计稳定性
    rt_mean, rt_std, rt_n = float("nan"), float("nan"), 0
    metrics_path = os.path.join(session_dir, "metrics.csv")
    if os.path.exists(metrics_path):
        m_df = pd.read_csv(metrics_path)
        if "alpha_freq_hz" in m_df.columns:
            arr = pd.to_numeric(m_df["alpha_freq_hz"],
                                errors="coerce").to_numpy(dtype=float)
            arr = arr[np.isfinite(arr)]
            arr = arr[(arr >= band[0]) & (arr <= band[1])]
            if len(arr) >= 5:
                rt_mean = float(np.mean(arr))
                rt_std = float(np.std(arr))
                rt_n = int(len(arr))

    return IAFResult(
        fs=fs, band=band,
        iaf_pre_hz=iaf_pre, iaf_post_hz=iaf_post, iaf_drift_hz=drift,
        iaf_realtime_mean_hz=rt_mean,
        iaf_realtime_std_hz=rt_std,
        iaf_realtime_n_samples=rt_n,
    )


# =========================================================
# 4) FAA（Frontal Alpha Asymmetry，前额 α 不对称性）
# =========================================================

@dataclass
class FAAResult:
    fs: float
    band: Tuple[float, float]
    left_ch: str
    right_ch: str

    pre_left_power: float = float("nan")
    pre_right_power: float = float("nan")
    post_left_power: float = float("nan")
    post_right_power: float = float("nan")

    # FAA = ln(P_right) - ln(P_left)
    # 正值（右 > 左）：与抑郁、情绪低落相关
    # 负值（左 > 右）：与积极情绪、接近动机相关
    pre_faa: float = float("nan")
    post_faa: float = float("nan")
    delta_faa: float = float("nan")          # post - pre
                                              # 向负 = 向积极方向偏移

    @property
    def direction(self) -> str:
        if not np.isfinite(self.delta_faa):
            return "Unknown"
        if self.delta_faa <= -0.05:
            return "Toward Positive"
        if self.delta_faa >= 0.05:
            return "Toward Negative"
        return "Stable"

    @property
    def direction_zh(self) -> str:
        return {
            "Toward Positive": "向积极方向偏移（左 > 右）",
            "Toward Negative": "向消极方向偏移（右 > 左）",
            "Stable":          "无显著偏移",
            "Unknown":         "数据不足",
        }[self.direction]


def compute_faa(
    session_dir: str,
    fs: float,
    band: Tuple[float, float] = (8.0, 12.0),
    compare_window_sec: float = 20.0,
    left_channel: str = "C3-A1",
    right_channel: str = "C4-A2",
) -> FAAResult:
    """
    严格说 FAA 用 F3/F4，但本硬件只有 C3/C4，所以本指标只能视作
    'central alpha asymmetry'，方向解释保持一致即可（仅供参考）。
    """
    raw_df = _load_raw_df(session_dir)
    t = _get_time_axis(raw_df, fs=fs)
    signals_dict = _get_derived_channels(raw_df)

    if left_channel not in signals_dict or right_channel not in signals_dict:
        # 找不到对应通道，返回空结果
        return FAAResult(fs=fs, band=band,
                         left_ch=left_channel, right_ch=right_channel)

    duration = float(t[-1] - t[0])
    win = float(compare_window_sec)
    if duration < 2 * win + 5:
        win = max(5.0, duration * 0.25)

    pre_mask = t <= (t[0] + win)
    post_mask = t >= (t[-1] - win)

    pre_L = _welch_band_power(signals_dict[left_channel][pre_mask], fs, band)
    pre_R = _welch_band_power(signals_dict[right_channel][pre_mask], fs, band)
    post_L = _welch_band_power(signals_dict[left_channel][post_mask], fs, band)
    post_R = _welch_band_power(signals_dict[right_channel][post_mask], fs, band)

    eps = 1e-12

    def _faa(L, R):
        if not (np.isfinite(L) and np.isfinite(R) and L > 0 and R > 0):
            return float("nan")
        return float(np.log(R + eps) - np.log(L + eps))

    pre_faa = _faa(pre_L, pre_R)
    post_faa = _faa(post_L, post_R)
    delta = post_faa - pre_faa if (np.isfinite(pre_faa)
                                    and np.isfinite(post_faa)) else float("nan")

    return FAAResult(
        fs=fs, band=band, left_ch=left_channel, right_ch=right_channel,
        pre_left_power=pre_L, pre_right_power=pre_R,
        post_left_power=post_L, post_right_power=post_R,
        pre_faa=pre_faa, post_faa=post_faa, delta_faa=delta,
    )


# =========================================================
# 5) 1/f 斜率（aperiodic exponent，不依赖 FOOOF）
# =========================================================

@dataclass
class OneOverFResult:
    fs: float
    fit_range_hz: Tuple[float, float]
    excluded_alpha: Tuple[float, float]

    pre_slope: float = float("nan")           # log10(PSD) ~ slope * log10(f) + offset
    post_slope: float = float("nan")
    pre_exponent: float = float("nan")        # = -slope（与 FOOOF 同号约定）
    post_exponent: float = float("nan")
    delta_exponent: float = float("nan")

    @property
    def direction(self) -> str:
        """
        exponent 增大（斜率更陡）：抑制增强、大脑更安静
        exponent 减小（斜率更浅）：兴奋增强、大脑更活跃
        """
        if not np.isfinite(self.delta_exponent):
            return "Unknown"
        if self.delta_exponent >= 0.1:
            return "More Inhibition"
        if self.delta_exponent <= -0.1:
            return "More Excitation"
        return "Stable"

    @property
    def direction_zh(self) -> str:
        return {
            "More Inhibition": "兴奋/抑制平衡向抑制方向偏移（大脑趋于安静）",
            "More Excitation": "兴奋/抑制平衡向兴奋方向偏移（大脑趋于活跃）",
            "Stable":          "兴奋/抑制平衡无显著变化",
            "Unknown":         "数据不足",
        }[self.direction]


def _fit_1f_slope(x: np.ndarray, fs: float,
                  fit_range: Tuple[float, float] = (2.0, 40.0),
                  exclude_band: Tuple[float, float] = (7.0, 14.0)) -> float:
    """
    log-log 拟合 1/f 斜率（不依赖 FOOOF）。

    步骤：
        1. welch PSD
        2. 取 [fit_range] 内的频率
        3. 排除 α 频段附近（默认 7–14Hz），避免 α 峰污染斜率
        4. log10(f) 对 log10(PSD) 做最小二乘拟合，返回 slope（负值）
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < int(fs * 2):
        return float("nan")

    x = signal.detrend(x)
    nperseg = min(len(x), int(fs * 2))
    noverlap = int(nperseg * 0.5)

    f, pxx = signal.welch(x, fs=fs, nperseg=nperseg, noverlap=noverlap,
                          detrend="constant")
    mask = (f >= fit_range[0]) & (f <= fit_range[1])
    mask &= ~((f >= exclude_band[0]) & (f <= exclude_band[1]))
    mask &= (pxx > 0)

    if np.sum(mask) < 5:
        return float("nan")

    log_f = np.log10(f[mask])
    log_p = np.log10(pxx[mask])
    slope, _ = np.polyfit(log_f, log_p, 1)
    return float(slope)


def compute_one_over_f_change(
    session_dir: str,
    fs: float,
    compare_window_sec: float = 20.0,
    fit_range: Tuple[float, float] = (2.0, 40.0),
    exclude_alpha: Tuple[float, float] = (7.0, 14.0),
) -> OneOverFResult:
    raw_df = _load_raw_df(session_dir)
    t = _get_time_axis(raw_df, fs=fs)
    signals_dict = _get_derived_channels(raw_df)

    duration = float(t[-1] - t[0])
    win = float(compare_window_sec)
    if duration < 2 * win + 5:
        win = max(5.0, duration * 0.25)

    pre_mask = t <= (t[0] + win)
    post_mask = t >= (t[-1] - win)

    pre_slopes, post_slopes = [], []
    for _, sig in signals_dict.items():
        s1 = _fit_1f_slope(sig[pre_mask], fs, fit_range, exclude_alpha)
        s2 = _fit_1f_slope(sig[post_mask], fs, fit_range, exclude_alpha)
        if np.isfinite(s1):
            pre_slopes.append(s1)
        if np.isfinite(s2):
            post_slopes.append(s2)

    pre_slope = float(np.mean(pre_slopes)) if pre_slopes else float("nan")
    post_slope = float(np.mean(post_slopes)) if post_slopes else float("nan")
    pre_exp = -pre_slope if np.isfinite(pre_slope) else float("nan")
    post_exp = -post_slope if np.isfinite(post_slope) else float("nan")
    delta_exp = post_exp - pre_exp if (np.isfinite(pre_exp)
                                        and np.isfinite(post_exp)) else float("nan")

    return OneOverFResult(
        fs=fs,
        fit_range_hz=fit_range,
        excluded_alpha=exclude_alpha,
        pre_slope=pre_slope, post_slope=post_slope,
        pre_exponent=pre_exp, post_exponent=post_exp,
        delta_exponent=delta_exp,
    )


# =========================================================
# 一次性汇总：给 UI / 报告用
# =========================================================

@dataclass
class AlphaMetricsBundle:
    plv: Optional[PLVResult]
    alpha_power: Optional[AlphaPowerResult]
    iaf: Optional[IAFResult]
    faa: Optional[FAAResult]
    one_over_f: Optional[OneOverFResult]
    errors: Dict[str, str] = field(default_factory=dict)


def compute_all_alpha_metrics(
    session_dir: str,
    fs: float,
    compare_window_sec: float = 20.0,
    alpha_band: Tuple[float, float] = (8.0, 12.0),
) -> AlphaMetricsBundle:
    """
    把 5 个 α-CLAS 指标一次性算完。
    每个指标都用独立 try，单个失败不影响其他指标。
    """
    errors = {}

    try:
        plv = compute_plv_from_triggers(session_dir)
    except Exception as e:
        plv = None
        errors["PLV"] = str(e)

    try:
        ap = compute_alpha_power_change(session_dir, fs,
                                        band=alpha_band,
                                        compare_window_sec=compare_window_sec)
    except Exception as e:
        ap = None
        errors["AlphaPower"] = str(e)

    try:
        iaf = compute_iaf_drift(session_dir, fs,
                                compare_window_sec=compare_window_sec)
    except Exception as e:
        iaf = None
        errors["IAF"] = str(e)

    try:
        faa = compute_faa(session_dir, fs, band=alpha_band,
                          compare_window_sec=compare_window_sec)
    except Exception as e:
        faa = None
        errors["FAA"] = str(e)

    try:
        oof = compute_one_over_f_change(session_dir, fs,
                                        compare_window_sec=compare_window_sec)
    except Exception as e:
        oof = None
        errors["1/f"] = str(e)

    return AlphaMetricsBundle(
        plv=plv, alpha_power=ap, iaf=iaf, faa=faa, one_over_f=oof,
        errors=errors,
    )


def bundle_to_payload(bundle: AlphaMetricsBundle) -> Dict[str, Any]:
    """把 bundle 序列化成可加入 DeepSeek 报告 payload 的 dict。"""
    out: Dict[str, Any] = {"alpha_clas_metrics": {}}
    section = out["alpha_clas_metrics"]

    if bundle.plv is not None:
        section["PLV"] = {
            "value": bundle.plv.plv,
            "level": bundle.plv.level_zh,
            "n_triggers": bundle.plv.n_triggers,
            "mean_abs_error_deg": bundle.plv.mean_abs_error_deg,
            "median_abs_error_deg": bundle.plv.median_abs_error_deg,
            "rmse_error_deg": bundle.plv.rmse_error_deg,
            "pass_threshold": bundle.plv.pass_threshold,
        }

    if bundle.alpha_power is not None:
        ap = bundle.alpha_power
        section["AlphaPower"] = {
            "band_hz": list(ap.band),
            "pre_uV2": ap.pre_power_mean,
            "post_uV2": ap.post_power_mean,
            "change_percent": ap.change_percent,
            "change_db": ap.change_db,
            "direction": ap.direction_zh,
            # 新增：相对 α 占比（更稳健，建议优先展示）
            "pre_rel_percent": ap.pre_rel_percent,
            "post_rel_percent": ap.post_rel_percent,
            "rel_change_pp": ap.rel_change_pp,
            "rel_direction": ap.rel_direction,
            # 新增：伪迹门控与稳健估计信息
            "suspected_artifact": ap.suspected_artifact,
            "n_rejected_epochs": ap.n_rejected_epochs,
            "quality_note": ap.quality_note,
        }

    if bundle.iaf is not None:
        iaf = bundle.iaf
        section["IAF"] = {
            "iaf_pre_hz": iaf.iaf_pre_hz,
            "iaf_post_hz": iaf.iaf_post_hz,
            "iaf_drift_hz": iaf.iaf_drift_hz,
            "iaf_realtime_mean_hz": iaf.iaf_realtime_mean_hz,
            "iaf_realtime_std_hz": iaf.iaf_realtime_std_hz,
            "stability": iaf.stability_zh,
        }

    if bundle.faa is not None:
        faa = bundle.faa
        section["FAA"] = {
            "left_ch": faa.left_ch,
            "right_ch": faa.right_ch,
            "pre_FAA": faa.pre_faa,
            "post_FAA": faa.post_faa,
            "delta_FAA": faa.delta_faa,
            "direction": faa.direction_zh,
        }

    if bundle.one_over_f is not None:
        oof = bundle.one_over_f
        section["OneOverF"] = {
            "fit_range_hz": list(oof.fit_range_hz),
            "pre_exponent": oof.pre_exponent,
            "post_exponent": oof.post_exponent,
            "delta_exponent": oof.delta_exponent,
            "direction": oof.direction_zh,
        }

    if bundle.errors:
        out["alpha_clas_metrics_errors"] = bundle.errors

    return out
