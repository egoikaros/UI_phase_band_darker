import numpy as np

from .configs import MetricConfig
from .power import select_power_dict
from .utils import aggregate, pick_channel_indices


def _get_band_scalar(power_dict, band_name, cfg: MetricConfig):
    values = power_dict.get(band_name, np.nan)
    return aggregate(values, cfg.channel_agg)


def compute_attention_relax_arousal(power_result, cfg: MetricConfig):
    """
    Compute channel-averaged attention, relaxation, and arousal indices.

    Multi-channel behavior:
        First compute each band power per channel,
        then average across channels before ratios.
    """
    p = select_power_dict(power_result, cfg.power_type)
    eps = cfg.eps

    delta = _get_band_scalar(p, "delta", cfg)
    theta = _get_band_scalar(p, "theta", cfg)
    alpha = _get_band_scalar(p, "alpha", cfg)
    beta = _get_band_scalar(p, "beta", cfg)
    gamma = _get_band_scalar(p, "gamma", cfg)

    metrics = {
        "P_delta": delta,
        "P_theta": theta,
        "P_alpha": alpha,
        "P_beta": beta,
        "P_gamma": gamma,
    }

    # 1.θ 相对较高、β 相对较低时，通常表示低警觉、低任务投入或注意控制不足；因此 TBR 越低，注意力倾向越高。 一般翻转此指标，使之映射后越高证明注意力得分越高。
    # 2.其核心思想是：β 频段通常与警觉、认知加工、任务投入相关，而 α 和 θ 更偏向放松、低警觉或内源性节律。因此，当 β 相对于 α+θ 升高时，认为任务参与度或注意投入增强。
    # 3.它比 β/(α+θ) 更简单，主要刻画 β 活动相对于 α 活动的增强程度。其解释是：α 越低、β 越高，越可能代表更高的警觉或外部任务参与。
    # 4.后的逻辑是 alpha 抑制，即执行任务、视觉注意或认知投入增强时，α 功率常下降，因此 1/α 可以作为注意投入增强的代理指标。

    if cfg.compute_attention:
        metrics.update({
            "TBR_theta_beta": theta / (beta + eps),
            "engagement_beta_alpha_theta": beta / (alpha + theta + eps),
            "engagement_beta_alpha": beta / (alpha + eps),
            "engagement_inverse_alpha": 1.0 / (alpha + eps),
        })

        baseline = cfg.baseline_power or {}
        if "alpha" in baseline:
            metrics["alpha_suppression"] = (alpha - baseline["alpha"]) / (baseline["alpha"] + eps)
        else:
            metrics["alpha_suppression"] = np.nan

    if cfg.compute_relaxation:
        metrics.update({
            "relax_alpha": alpha,
            "relax_alpha_beta": alpha / (beta + eps),
            "relax_alpha_theta": alpha / (theta + eps),
        })

    if cfg.compute_arousal:
        metrics.update({
            "arousal_beta_alpha": beta / (alpha + eps),
            "arousal_beta_alpha_theta": beta / (alpha + theta + eps),
            "arousal_high_low": (beta + gamma) / (alpha + theta + eps),
        })

    return metrics


def compute_faa_metrics(power_result, channel_names, cfg: MetricConfig):
    """
    Compute FAA / valence proxy metrics from frontal alpha power.

    FAA_log_R_minus_L = ln(P_alpha_R) - ln(P_alpha_L)
    """
    eps = cfg.eps
    alpha_ch = power_result["absolute"].get("alpha", None)

    metrics = {
        "FAA_log_R_minus_L": np.nan,
        "FAA_diff_R_minus_L": np.nan,
        "FAA_norm_R_minus_L": np.nan,
        "valence_proxy_FAA": np.nan,
    }

    if alpha_ch is None or channel_names is None:
        return metrics

    left_idx = pick_channel_indices(channel_names, cfg.left_frontal_channels)
    right_idx = pick_channel_indices(channel_names, cfg.right_frontal_channels)

    if len(left_idx) == 0 or len(right_idx) == 0:
        return metrics

    p_left = float(np.nanmean(alpha_ch[left_idx]))
    p_right = float(np.nanmean(alpha_ch[right_idx]))

    faa_log = np.log(p_right + eps) - np.log(p_left + eps)
    faa_diff = p_right - p_left
    faa_norm = (p_right - p_left) / (p_right + p_left + eps)

    metrics["FAA_log_R_minus_L"] = faa_log
    metrics["FAA_diff_R_minus_L"] = faa_diff
    metrics["FAA_norm_R_minus_L"] = faa_norm
    metrics["valence_proxy_FAA"] = faa_log

    return metrics


def compute_indices(power_result, channel_names=None, cfg: MetricConfig = None):
    cfg = cfg or MetricConfig()

    metrics = compute_attention_relax_arousal(power_result, cfg)

    if cfg.compute_emotion:
        metrics.update(compute_faa_metrics(power_result, channel_names, cfg))

    return metrics
