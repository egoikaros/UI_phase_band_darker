# eeg_metrics/signal_quality.py
import numpy as np

from app_config import RAW_CHANNEL_NAMES, derive_central_bipolar, DERIVED_CHANNEL_NAMES

def compute_signal_quality(eeg_window, fs, channel_names=None):
    x = np.asarray(eeg_window, dtype=float)

    if x.ndim != 2:
        return {
            "score": None,
            "level": "未知",
            "per_channel": {}
        }

    if x.shape[1] == 4:
        data = x
    else:
        data = x.T

    if channel_names is None:
        channel_names = ["A1", "C3", "C4", "A2"]
    
    if data.shape[1] == 4:
        derived = derive_central_bipolar(data)
        # 可以把 derived 的质量作为算法质量的主要依据

    per_channel = {}
    scores = []

    for i, ch in enumerate(channel_names):
        sig = data[:, i]

        std = np.std(sig)
        p2p = np.max(sig) - np.min(sig)
        outlier_ratio = np.mean(np.abs(sig) > 120.0)

        score = 100.0

        # 平线惩罚
        if std < 2:
            score -= 50
        elif std < 5:
            score -= 20

        # 噪声过大惩罚
        if std > 60:
            score -= 30
        elif std > 40:
            score -= 15

        if p2p > 300:
            score -= 25
        elif p2p > 200:
            score -= 10

        score -= outlier_ratio * 100 * 0.8
        score = float(np.clip(score, 0, 100))

        per_channel[ch] = {
            "std": float(std),
            "p2p": float(p2p),
            "outlier_ratio": float(outlier_ratio),
            "score": score
        }
        scores.append(score)

    overall_score = float(np.mean(scores)) if scores else None

    if overall_score is None:
        level = "Unknown"
    elif overall_score < 40:
        level = "Poor"
    elif overall_score < 60:
        level = "Fair"
    elif overall_score < 80:
        level = "Good"
    else:
        level = "Excellent"

    return {
        "score": overall_score,
        "level": level,
        "per_channel": per_channel,
        # "derived_channel_quality": derived_per_channel,
    }