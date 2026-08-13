# app_config.py
# -*- coding: utf-8 -*-

import numpy as np

RAW_CHANNEL_NAMES = ("A1", "C3", "C4", "A2")
DERIVED_CHANNEL_NAMES = ("C3-A1", "C4-A2")

RAW_CH_INDEX = {
    "A1": 0,
    "C3": 1,
    "C4": 2,
    "A2": 3,
}


def derive_central_bipolar(batch):
    """
    从原始四通道 [A1, C3, C4, A2] 构造双极中央区导联。

    输入：
        batch: [n_samples, 4]

    输出：
        derived: [n_samples, 2]
        derived[:, 0] = C3 - A1
        derived[:, 1] = C4 - A2
    """

    x = np.asarray(batch, dtype=float)

    if x.ndim != 2 or x.shape[1] != 4:
        raise ValueError("batch must have shape [n_samples, 4].")

    a1 = x[:, RAW_CH_INDEX["A1"]]
    c3 = x[:, RAW_CH_INDEX["C3"]]
    c4 = x[:, RAW_CH_INDEX["C4"]]
    a2 = x[:, RAW_CH_INDEX["A2"]]

    return np.column_stack([
        c3 - a1,
        c4 - a2,
    ])