import numpy as np
import pandas as pd

from .utils import circular_diff, wrap_phase


def compute_phase_metrics(phase_est, phase_ref, valid_mask):
    """
    计算相位误差指标。
    """
    err = circular_diff(
        phase_est[valid_mask],
        phase_ref[valid_mask],
    )

    err_deg = np.rad2deg(err)

    mae_deg = np.mean(np.abs(err_deg))
    rmse_deg = np.sqrt(np.mean(err_deg ** 2))
    p95_deg = np.percentile(np.abs(err_deg), 95)
    plv = np.abs(np.mean(np.exp(1j * err)))
    bias_deg = np.rad2deg(np.angle(np.mean(np.exp(1j * err))))

    return {
        "MAE_deg": mae_deg,
        "RMSE_deg": rmse_deg,
        "P95_abs_error_deg": p95_deg,
        "PLV": plv,
        "Bias_deg": bias_deg,
    }


def compute_phase_metrics_with_bias_correction(
    phase_est,
    phase_ref,
    valid_mask,
):
    """
    同时计算原始误差和固定偏置校正后的误差。
    """
    raw_metrics = compute_phase_metrics(
        phase_est,
        phase_ref,
        valid_mask,
    )

    err = circular_diff(
        phase_est[valid_mask],
        phase_ref[valid_mask],
    )

    bias = np.angle(np.mean(np.exp(1j * err)))

    phase_est_corr = wrap_phase(phase_est - bias)

    corr_metrics = compute_phase_metrics(
        phase_est_corr,
        phase_ref,
        valid_mask,
    )

    return {
        "raw_MAE_deg": raw_metrics["MAE_deg"],
        "raw_RMSE_deg": raw_metrics["RMSE_deg"],
        "raw_P95_abs_error_deg": raw_metrics["P95_abs_error_deg"],
        "raw_PLV": raw_metrics["PLV"],
        "raw_Bias_deg": raw_metrics["Bias_deg"],
        "bias_deg": np.rad2deg(bias),
        "bias_corrected_MAE_deg": corr_metrics["MAE_deg"],
        "bias_corrected_RMSE_deg": corr_metrics["RMSE_deg"],
        "bias_corrected_P95_abs_error_deg": corr_metrics["P95_abs_error_deg"],
        "bias_corrected_PLV": corr_metrics["PLV"],
        "bias_corrected_Bias_deg": corr_metrics["Bias_deg"],
    }


def evaluate_result_dict(
    result_dict,
    phase_ref,
    amp_ref=None,
    valid_mask=None,
    amp_percentile=30,
):
    """
    批量评价多个方法的相位结果。
    
    result_dict:
        {
            "method_name": phase_array,
            ...
        }
    """
    n = len(phase_ref)

    if valid_mask is None:
        valid_mask = np.ones(n, dtype=bool)

    if amp_ref is not None:
        amp_threshold = np.nanpercentile(amp_ref, amp_percentile)
        valid_mask = valid_mask & (amp_ref > amp_threshold)

    rows = []

    for name, phase_est in result_dict.items():
        phase_est = np.asarray(phase_est)

        valid = (
            valid_mask
            & np.isfinite(phase_est)
            & np.isfinite(phase_ref)
        )

        if np.sum(valid) < 10:
            continue

        metrics = compute_phase_metrics_with_bias_correction(
            phase_est,
            phase_ref,
            valid,
        )

        rows.append({
            "method": name,
            "valid_points": int(np.sum(valid)),
            **metrics,
        })

    return pd.DataFrame(rows)