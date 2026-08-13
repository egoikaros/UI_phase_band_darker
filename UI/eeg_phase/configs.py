from dataclasses import dataclass


@dataclass
class FilterConfig:
    """
    窄带滤波器配置。
    
    filter_type:
        'fir' or 'iir'
    
    band:
        目标频段，例如 alpha: (8, 12)
    
    fir_duration_sec:
        FIR 滤波器长度，用秒表示。
        numtaps = fir_duration_sec * fs
    
    iir_order:
        IIR Butterworth 阶数。
    """
    fs: float
    band: tuple = (8.0, 12.0)
    filter_type: str = "fir"          # "fir" or "iir"

    # FIR 参数
    fir_duration_sec: float = 0.75
    fir_window: str = "hamming"

    # IIR 参数
    iir_order: int = 4


@dataclass
class PhaseConfig:
    """
    当前相位估计配置。
    
    method:
        'hilbert'        : 直接 Hilbert
        'mirror_hilbert' : 镜像端点校正 Hilbert
        'ar_hilbert'     : AR 预测端点校正 Hilbert
    
    pad_sec:
        端点延拓长度，单位 s。
    
    ar_order:
        AR 模型阶数。
    """

    method: str = "ar_hilbert"        # "hilbert", "mirror_hilbert", "ar_hilbert"
    pad_sec: float = 0.5

    mirror_mode: str = "odd"          # "odd" or "even"

    ar_order: int = 60
    ar_ridge: float = 1e-3


@dataclass
class FrequencyConfig:
    """
    实时频率估计配置。
    
    method:
        'fixed'         : 固定频率，例如 10 Hz
        'psd_peak'      : Welch PSD 找目标频段峰值
        'hilbert_median': 用 Hilbert 相位差分估计中位瞬时频率
    """
    method: str = "psd_peak"          # "fixed", "psd_peak", "hilbert_median"
    fixed_freq: float = 10.0
    f_min: float = 8.0
    f_max: float = 12.0


@dataclass
class CompensationConfig:
    """
    相位补偿配置。
    
    method:
        'none'           : 不补偿
        'group_delay'    : 基于群时延补偿
        'phase_response' : 基于滤波器相位响应补偿
    
    extra_delay_sec:
        额外预测延迟，例如：
        计算耗时 + 音频播放延迟。
        如果只想返回当前点相位，设置为 0。
        如果想返回声音真正播放时刻相位，可以设置：
        extra_delay_sec = compute_delay_sec + audio_delay_sec
    """
    method: str = "phase_response"       # "none", "group_delay", "phase_response"

    # 额外预测延迟：
    # 例如 compute_delay_sec + audio_delay_sec
    extra_delay_sec: float = 0.0