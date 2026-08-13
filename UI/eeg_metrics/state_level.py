# eeg_metrics/state_level.py
# -*- coding: utf-8 -*-

import numpy as np


def _is_invalid_score(score):
    if score is None:
        return True

    try:
        score = float(score)
    except Exception:
        return True

    return not np.isfinite(score)


def _clip_score(score):
    return float(np.clip(float(score), 0.0, 100.0))


def attention_score_to_level(score):
    """
    注意力等级。
    分数越高，通常代表注意激活越强。
    """

    if _is_invalid_score(score):
        return "Unknown"

    score = _clip_score(score)

    if score < 40:
        return "Low"
    elif score < 60:
        return "Fair"
    elif score < 80:
        return "Good"
    else:
        return "Excellent"


def meditation_score_to_level(score):
    """
    冥想/放松等级。
    分数越高，通常代表更放松、更稳定。
    """

    if _is_invalid_score(score):
        return "Unknown"

    score = _clip_score(score)

    if score < 40:
        return "Low"
    elif score < 60:
        return "Fair"
    elif score < 80:
        return "Good"
    else:
        return "Excellent"


def arousal_score_to_level(score):
    """
    VA 唤醒度等级。
    注意：不是越高越好，而是表示激活程度。
    """

    if _is_invalid_score(score):
        return "Unknown"

    score = _clip_score(score)

    if score < 40:
        return "Low arousal"
    elif score < 60:
        return "Moderate"
    elif score < 80:
        return "Activated"
    else:
        return "Highly activated"


def valence_proxy_score_to_level(score):
    """
    效价侧化代理等级。
    注意：当前 A1/C3/C4/A2 布局下不是标准 FAA，
    更准确地说是 C3-A1 / C4-A2 的中央区 Alpha 侧化代理。
    """

    if _is_invalid_score(score):
        return "Unknown"

    score = _clip_score(score)

    if score < 40:
        return "Low tendency"
    elif score < 60:
        return "Balanced"
    elif score < 80:
        return "High tendency"
    else:
        return "Strong tendency"


def emotion_score_to_level(score, emotion_method=None):
    """
    情绪综合等级。

    情绪算法 1：VA 唤醒度
    情绪算法 2：效价侧化代理
    情绪算法 3：VA + 侧化融合
    """

    if _is_invalid_score(score):
        return "Unknown"

    if emotion_method is None:
        emotion_method = ""

    if str(emotion_method).startswith("情绪算法 1"):
        return arousal_score_to_level(score)

    if str(emotion_method).startswith("情绪算法 2"):
        return valence_proxy_score_to_level(score)

    score = _clip_score(score)

    if score < 40:
        return "Low activation"
    elif score < 60:
        return "Neutral"
    elif score < 80:
        return "Activated"
    else:
        return "Highly activated"


def signal_quality_score_to_level(score):
    """
    如果你希望信号质量也统一放到这里，可以使用这个函数。
    """

    if _is_invalid_score(score):
        return "Unknown"

    score = _clip_score(score)

    if score < 40:
        return "Poor"
    elif score < 60:
        return "Fair"
    elif score < 80:
        return "Good"
    else:
        return "Excellent"