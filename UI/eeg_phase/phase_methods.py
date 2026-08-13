import numpy as np
from scipy.signal import hilbert

from .configs import PhaseConfig


def mirror_padding(x, n_pad, mode="odd"):
    """
    端点镜像延拓。
    """
    x = np.asarray(x, dtype=float)

    n_pad = min(n_pad, len(x) - 2)

    if n_pad <= 0:
        return np.array([])

    reflected = x[-2: -2 - n_pad: -1]

    if mode == "even":
        future = reflected
    elif mode == "odd":
        future = 2 * x[-1] - reflected
    else:
        raise ValueError("mirror_mode must be 'even' or 'odd'.")

    return future


def ar_predict_future(
    x,
    n_future,
    order=30,
    ridge=1e-3,
):
    """
    基于 AR 模型预测未来片段。
    """
    x = np.asarray(x, dtype=float)

    n = len(x)
    order = min(order, n // 3)

    if order < 2:
        return np.repeat(x[-1], n_future)

    mu = np.mean(x)
    x0 = x - mu

    X = []
    y = []

    for i in range(order, n):
        X.append(x0[i - order:i][::-1])
        y.append(x0[i])

    X = np.asarray(X)
    y = np.asarray(y)

    A = X.T @ X + ridge * np.eye(order)
    b = X.T @ y

    try:
        coef = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(A, b, rcond=None)[0]

    history = list(x0)
    future = []

    scale = np.std(x0) + 1e-8

    for _ in range(n_future):
        pred = np.dot(coef, history[-order:][::-1])
        pred = np.clip(pred, -5 * scale, 5 * scale)

        future.append(pred)
        history.append(pred)

    return np.asarray(future) + mu


def estimate_phase_from_band_signal(
    x_band,
    fs,
    phase_config: PhaseConfig,
):
    """
    从窄带信号中估计当前窗口末端相位。
    
    返回：
        phase_filt : 滤波后窗口末端相位
        amp_filt   : 滤波后窗口末端 Hilbert 幅值
    """
    x_band = np.asarray(x_band, dtype=float)

    method = phase_config.method.lower()
    n_pad = int(round(phase_config.pad_sec * fs))
    idx_current = len(x_band) - 1

    if method == "hilbert":
        x_ext = x_band

    elif method == "mirror_hilbert":
        future = mirror_padding(
            x_band,
            n_pad=n_pad,
            mode=phase_config.mirror_mode,
        )
        x_ext = np.concatenate([x_band, future])

    elif method == "ar_hilbert":
        future = ar_predict_future(
            x_band,
            n_future=n_pad,
            order=phase_config.ar_order,
            ridge=phase_config.ar_ridge,
        )
        x_ext = np.concatenate([x_band, future])

    else:
        raise ValueError(
            "phase method must be 'hilbert', 'mirror_hilbert', or 'ar_hilbert'."
        )

    analytic = hilbert(x_ext)

    phase_filt = np.angle(analytic[idx_current])
    amp_filt = np.abs(analytic[idx_current])

    return phase_filt, amp_filt