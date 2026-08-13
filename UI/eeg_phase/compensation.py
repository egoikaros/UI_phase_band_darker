import numpy as np

from .configs import CompensationConfig
from .utils import wrap_phase


def compensate_phase(
    phase_filt,
    f_alpha,
    nb_filter,
    comp_config: CompensationConfig,
):
    """
    对滤波后端点相位进行补偿。
    
    method:
        none:
            不补偿滤波器，只做额外延迟预测。
        
        group_delay:
            基于滤波器群时延补偿。
        
        phase_response:
            基于滤波器相位响应补偿。
    """
    method = comp_config.method.lower()
    extra_delay_sec = comp_config.extra_delay_sec

    if method == "none":
        phase_comp = phase_filt

    elif method == "group_delay":
        delay_sec = nb_filter.get_group_delay_sec(f_alpha)
        phase_comp = phase_filt + 2 * np.pi * f_alpha * delay_sec

    elif method == "phase_response":
        h_phase = nb_filter.get_phase_response(f_alpha)
        phase_comp = phase_filt - h_phase

    else:
        raise ValueError(
            "compensation method must be 'none', 'group_delay', or 'phase_response'."
        )

    if extra_delay_sec is not None and extra_delay_sec != 0:
        phase_comp = phase_comp + 2 * np.pi * f_alpha * extra_delay_sec

    return wrap_phase(phase_comp)


def predict_future_phase(
    phase_current,
    f_alpha,
    delay_sec,
):
    """
    从当前相位预测 delay_sec 后的相位。
    """
    return wrap_phase(
        phase_current + 2 * np.pi * f_alpha * delay_sec
    )