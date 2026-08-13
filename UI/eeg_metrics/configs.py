from dataclasses import dataclass, field
from typing import Dict, Tuple, Sequence, Optional

# | 频带    | 范围       |
# | ----- | -------- |
# | delta | 1–4 Hz   |
# | theta | 4–8 Hz   |
# | alpha | 8–12 Hz  |
# | beta  | 13–30 Hz |
# | gamma | 30–45 Hz |
# | total | 1–45 Hz  |


@dataclass
class BandPowerConfig:
    """Configuration for PSD and band-power computation."""

    fs: float

    bands: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "delta": (1.0, 4.0),
        "theta": (4.0, 8.0),
        "alpha": (8.0, 12.0),
        "beta": (13.0, 30.0),
        "gamma": (30.0, 45.0),
    })

    total_band: Tuple[float, float] = (1.0, 45.0)

    # PSD algorithm: "welch", "periodogram", "multitaper"
    psd_method: str = "welch"

    # Welch settings
    welch_nperseg_sec: float = 2.0
    welch_noverlap_ratio: float = 0.5

    # Preprocessing per window
    detrend: bool = True
    zscore: bool = False

    eps: float = 1e-12


@dataclass
class MetricConfig:
    """Configuration for EEG window-level metric computation."""

    # Which power representation is used by ratios/indices:
    # "absolute", "relative", or "log"
    power_type: str = "relative"

    # How to aggregate multi-channel power values for non-lateral indices.
    # For your use case, keep "mean" so multi-channel results are averaged.
    channel_agg: str = "mean"

    compute_attention: bool = True
    compute_relaxation: bool = True
    compute_arousal: bool = True
    compute_emotion: bool = False

    # Used only when compute_emotion=True and matching channels exist.
    left_frontal_channels: Sequence[str] = ("Fp1", "F3", "F7")
    right_frontal_channels: Sequence[str] = ("Fp2", "F4", "F8")

    # Optional baseline powers, e.g. {"alpha": 0.25}
    baseline_power: Optional[Dict[str, float]] = None

    eps: float = 1e-12
