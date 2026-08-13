import numpy as np
from scipy import signal

from .configs import FilterConfig
from .utils import make_odd


class NarrowBandFilter:
    """
    窄带滤波器封装。
    
    支持：
    1. FIR 带通滤波器；
    2. IIR Butterworth 带通滤波器；
    3. 群时延查询；
    4. 滤波器相位响应查询。
    """

    def __init__(self, config: FilterConfig):
        self.config = config
        self.fs = config.fs
        self.band = config.band
        self.filter_type = config.filter_type.lower()

        if self.filter_type == "fir":
            self._design_fir()
        elif self.filter_type == "iir":
            self._design_iir()
        else:
            raise ValueError("filter_type must be 'fir' or 'iir'.")

        self._build_frequency_response()

    def _design_fir(self):
        numtaps = make_odd(self.config.fir_duration_sec * self.fs)

        self.b = signal.firwin(
            numtaps=numtaps,
            cutoff=self.band,
            pass_zero=False,
            fs=self.fs,
            window=self.config.fir_window,
        )

        self.a = np.array([1.0])
        self.sos = None
        self.numtaps = len(self.b)

        self.fixed_group_delay_samples = (self.numtaps - 1) / 2
        self.fixed_group_delay_sec = self.fixed_group_delay_samples / self.fs

    def _design_iir(self):
        self.sos = signal.butter(
            self.config.iir_order,
            self.band,
            btype="bandpass",
            fs=self.fs,
            output="sos",
        )

        self.b, self.a = signal.sos2tf(self.sos)
        self.numtaps = None

        self.fixed_group_delay_samples = None
        self.fixed_group_delay_sec = None

    def _build_frequency_response(self, worN=8192):
        if self.filter_type == "fir":
            self.w, self.h = signal.freqz(
                self.b,
                self.a,
                worN=worN,
                fs=self.fs,
            )
        else:
            self.w, self.h = signal.sosfreqz(
                self.sos,
                worN=worN,
                fs=self.fs,
            )

        self.phase_response = np.unwrap(np.angle(self.h))

    def filter_window(self, x_win):
        """
        对一段窗口信号进行因果滤波。
        
        注意：
        对单个窗口独立滤波会存在窗口起点瞬态。
        真实实时系统建议使用 StatefulNarrowBandFilter。
        """
        x_win = np.asarray(x_win, dtype=float)

        if self.filter_type == "fir":
            y = signal.lfilter(self.b, self.a, x_win)
        else:
            y = signal.sosfilt(self.sos, x_win)

        return y

    def get_phase_response(self, freq_hz):
        """
        查询滤波器在 freq_hz 处的相位响应 ∠H(f)。
        """
        freq_hz = float(np.clip(freq_hz, self.w[0], self.w[-1]))

        return float(
            np.interp(
                freq_hz,
                self.w,
                self.phase_response,
            )
        )

    def get_group_delay_sec(self, freq_hz=None):
        """
        获取滤波器群时延，单位 s。
        
        FIR:
            返回固定群时延。
        
        IIR:
            返回 freq_hz 处的频率相关群时延。
        """
        if self.filter_type == "fir":
            return float(self.fixed_group_delay_sec)

        if freq_hz is None:
            freq_hz = float(np.mean(self.band))

        try:
            _, gd = signal.group_delay(
                (self.b, self.a),
                w=[freq_hz],
                fs=self.fs,
            )
            gd_samples = float(gd[0])
            gd_sec = gd_samples / self.fs
        except Exception:
            gd_sec = self._numeric_group_delay_sec(freq_hz)

        return float(gd_sec)

    def _numeric_group_delay_sec(self, freq_hz, delta_hz=0.05):
        """
        用相位响应的数值导数估计群时延。
        """
        f1 = max(freq_hz - delta_hz, self.w[0])
        f2 = min(freq_hz + delta_hz, self.w[-1])

        p1 = np.interp(f1, self.w, self.phase_response)
        p2 = np.interp(f2, self.w, self.phase_response)

        dphi = p2 - p1
        domega = 2 * np.pi * (f2 - f1)

        gd_sec = -dphi / domega
        return float(gd_sec)


class StatefulNarrowBandFilter:
    """
    流式实时窄带滤波器。
    
    适合 PyQt / 串口 / 蓝牙实时 EEG 输入。
    """

    def __init__(self, nb_filter: NarrowBandFilter):
        self.nb_filter = nb_filter
        self.filter_type = nb_filter.filter_type

        self.reset()

    def process_chunk(self, x_chunk):
        x_chunk = np.asarray(x_chunk, dtype=float)

        if self.filter_type == "fir":
            y, self.zi = signal.lfilter(
                self.nb_filter.b,
                self.nb_filter.a,
                x_chunk,
                zi=self.zi,
            )
        else:
            y, self.zi = signal.sosfilt(
                self.nb_filter.sos,
                x_chunk,
                zi=self.zi,
            )

        return y

    def reset(self):
        if self.filter_type == "fir":
            zi = signal.lfilter_zi(
                self.nb_filter.b,
                self.nb_filter.a,
            )
            self.zi = zi * 0.0
        else:
            zi = signal.sosfilt_zi(self.nb_filter.sos)
            self.zi = zi * 0.0