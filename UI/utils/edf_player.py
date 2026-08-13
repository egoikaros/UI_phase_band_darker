# utils/edf_player.py
# -*- coding: utf-8 -*-
"""
离线 EEG 文件回放模块。

设计目标：
    1. 从 EDF / EDF+ 文件加载脑电数据
    2. 自动找出 C3 / C4 通道（兼容 PhysioNet 命名 "C3..", "C4.." 等）
    3. 把数据重采样到程序使用的 fs（默认 500 Hz）
    4. 提供按"目标 fs"逐 batch 取出数据的接口，配合 QTimer 实现实时/加速回放
    5. 不依赖 GUI；GUI 层只持有一个 EDFPlayer 实例并定时调用 read_batch()

通道映射策略：
    - 文件中找到的 C3 -> 输出 batch[:, 1]
    - 文件中找到的 C4 -> 输出 batch[:, 2]
    - A1 槽位（batch[:, 0]）填 0
    - A2 槽位（batch[:, 3]）填 0
    这是因为 PhysioNet 数据已是参考化过的单极信号，
    A1/A2 填 0 等价于让 derive_central_bipolar 退化为 C3-0 = C3，
    刚好把已经干净的 C3 信号直送算法管线。

使用：
    player = EDFPlayer(path, target_fs=500)
    player.open()                  # 读取 + 重采样
    batch = player.read_batch(n)   # 取下一个 n 个样本
    player.reset()                 # 回到文件开头
    player.close()
"""

import os

import numpy as np


class EDFLoadError(Exception):
    """EDF 文件加载相关错误。"""
    pass


def _find_channel_index(ch_names, target):
    """
    在通道名列表中查找目标电极对应的索引。

    PhysioNet EEGMMIDB 的通道名格式是 4 字符填充，比如
    'C3..' / 'C4..' / 'Fc5.' / 'Iz..'。
    其它来源的 EDF 文件可能是 'C3' / 'EEG C3' / 'EEG C3-LE' / 'C3-A1' 等。
    本函数做大小写无关、忽略末尾 '.' 和常见前缀的模糊匹配。

    参数：
        ch_names: list[str]，文件中的全部通道名
        target:   str，比如 "C3" 或 "C4"

    返回：
        匹配到的通道索引 int；
        匹配不到则返回 None
    """
    target_clean = target.strip().upper()

    # 先做严格清洗：去掉末尾的点和空格
    def normalize(name):
        n = name.strip().upper()
        # 去末尾连续的 .
        n = n.rstrip(".")
        # 去 "EEG " 前缀
        if n.startswith("EEG "):
            n = n[4:]
        # 去 "-A1" "-A2" "-LE" "-RE" "-M1" "-M2" 等参考后缀
        for suffix in ("-A1", "-A2", "-LE", "-RE", "-M1", "-M2", "-REF", "-AVG"):
            if n.endswith(suffix):
                n = n[: -len(suffix)]
                break
        return n.strip()

    # 严格匹配
    for i, name in enumerate(ch_names):
        if normalize(name) == target_clean:
            return i

    # 宽松匹配：包含子串
    for i, name in enumerate(ch_names):
        if target_clean in normalize(name):
            return i

    return None


def _resample_signal(x, fs_in, fs_out):
    """
    把一段 1D 信号从 fs_in 重采样到 fs_out。
    使用 scipy.signal.resample_poly（基于多相滤波 + Kaiser 窗），零相位、抗混叠。

    参数：
        x: shape = [n_samples] 的 1D numpy array
        fs_in:  原采样率
        fs_out: 目标采样率

    返回：
        shape = [n_samples_out] 的 numpy array
    """
    if abs(fs_in - fs_out) < 1e-6:
        return np.asarray(x, dtype=np.float64).copy()

    from fractions import Fraction
    from scipy.signal import resample_poly

    # 用 Fraction 把 fs_out / fs_in 化为最简比值，避免巨大的 up/down
    ratio = Fraction(fs_out).limit_denominator(10000) / Fraction(fs_in).limit_denominator(10000)
    up = ratio.numerator
    down = ratio.denominator

    y = resample_poly(np.asarray(x, dtype=np.float64), up, down)
    return y


class EDFPlayer:
    """
    EDF 文件回放器。
    把任意 EDF/EDF+ 文件转换成 [n_samples, 4] 的 (A1, C3, C4, A2) batch 流。

    主要属性：
        target_fs:   目标采样率（=程序 fs，默认 500 Hz）
        n_samples:   重采样后总样本数
        cursor:      当前读取位置（已读样本数）
        loop:        到末尾后是否循环
        file_fs:     原始文件采样率
        ch_names:    原始文件全部通道名
        c3_index/c4_index: C3/C4 在原始文件中的索引（仅展示用）
    """

    def __init__(self, path, target_fs=500, loop=False):
        if not os.path.exists(path):
            raise EDFLoadError(f"文件不存在：{path}")

        self.path = path
        self.target_fs = int(target_fs)
        self.loop = bool(loop)

        # 加载后填充
        self.file_fs = None
        self.ch_names = []
        self.c3_index = None
        self.c4_index = None
        self.n_samples = 0
        self.cursor = 0

        # 重采样后、单位为 μV 的 C3 / C4 信号
        self._c3 = None
        self._c4 = None

    # ---------------------------------------------------------
    # 文件 IO
    # ---------------------------------------------------------

    def open(self):
        """
        读取并解析 EDF 文件。
        失败抛 EDFLoadError，调用者负责弹消息。
        """
        try:
            import mne
        except ImportError as e:
            raise EDFLoadError(
                "未安装 mne。请运行：pip install mne"
            ) from e

        # 读取文件
        try:
            # verbose='ERROR' 关掉 mne 的大量信息日志
            raw = mne.io.read_raw_edf(
                self.path,
                preload=True,
                verbose="ERROR",
            )
        except Exception as e:
            raise EDFLoadError(f"读取 EDF 文件失败：{e}") from e

        self.file_fs = float(raw.info["sfreq"])
        self.ch_names = list(raw.ch_names)

        # 找 C3 / C4
        c3_idx = _find_channel_index(self.ch_names, "C3")
        c4_idx = _find_channel_index(self.ch_names, "C4")

        if c3_idx is None and c4_idx is None:
            raise EDFLoadError(
                f"在该文件的 {len(self.ch_names)} 个通道中找不到 C3 或 C4。"
                f"前 10 个通道名示例：{self.ch_names[:10]}"
            )

        self.c3_index = c3_idx
        self.c4_index = c4_idx

        # 读全部数据
        # mne 返回的单位是 Volt，乘 1e6 转 μV，和你设备一致
        data_v = raw.get_data()  # shape = [n_channels, n_samples_file]
        data_uv = data_v * 1e6

        # 取 C3 / C4；缺失的填 0
        n_file = data_uv.shape[1]

        if c3_idx is not None:
            c3_raw = data_uv[c3_idx, :].astype(np.float64)
        else:
            c3_raw = np.zeros(n_file, dtype=np.float64)

        if c4_idx is not None:
            c4_raw = data_uv[c4_idx, :].astype(np.float64)
        else:
            c4_raw = np.zeros(n_file, dtype=np.float64)

        # 重采样到目标 fs
        if abs(self.file_fs - self.target_fs) < 1e-6:
            self._c3 = c3_raw
            self._c4 = c4_raw
        else:
            self._c3 = _resample_signal(c3_raw, self.file_fs, self.target_fs)
            self._c4 = _resample_signal(c4_raw, self.file_fs, self.target_fs)

        # 两个通道理论上长度一致，按短的对齐
        n = min(len(self._c3), len(self._c4))
        self._c3 = self._c3[:n]
        self._c4 = self._c4[:n]

        self.n_samples = int(n)
        self.cursor = 0

    def close(self):
        """释放内存。"""
        self._c3 = None
        self._c4 = None
        self.n_samples = 0
        self.cursor = 0

    def reset(self):
        """回到文件开头。"""
        self.cursor = 0

    # ---------------------------------------------------------
    # 信息查询
    # ---------------------------------------------------------

    @property
    def is_ready(self):
        return self._c3 is not None and self._c4 is not None and self.n_samples > 0

    @property
    def is_finished(self):
        """是否已读完整个文件（且未开启循环）。"""
        return (not self.loop) and self.cursor >= self.n_samples

    @property
    def duration_sec(self):
        """文件回放总时长（按 target_fs 计算）。"""
        if not self.is_ready:
            return 0.0
        return self.n_samples / float(self.target_fs)

    @property
    def position_sec(self):
        """当前已回放时长。"""
        if not self.is_ready:
            return 0.0
        return self.cursor / float(self.target_fs)

    def describe_mapping(self):
        """
        返回一段说明文字，方便在 InfoBar 里告诉用户找到了什么。
        """
        parts = []
        if self.c3_index is not None:
            parts.append(f"C3 ← {self.ch_names[self.c3_index]}")
        else:
            parts.append("C3 ← 未找到，填 0")
        if self.c4_index is not None:
            parts.append(f"C4 ← {self.ch_names[self.c4_index]}")
        else:
            parts.append("C4 ← 未找到，填 0")
        parts.append(f"A1/A2 ← 填 0")
        return "；".join(parts)

    # ---------------------------------------------------------
    # 读取
    # ---------------------------------------------------------

    def read_batch(self, n):
        """
        读取下一个 batch。

        参数：
            n: 期望的样本数

        返回：
            batch: shape = [n_actual, 4] 的 numpy array，
                   通道顺序 = (A1, C3, C4, A2)，单位 μV。
                   如果到达末尾且非循环模式，可能返回 n_actual < n（甚至 0）。

        副作用：
            self.cursor 推进 n_actual 个样本。
        """
        if not self.is_ready:
            return np.zeros((0, 4), dtype=np.float64)

        n = int(n)
        if n <= 0:
            return np.zeros((0, 4), dtype=np.float64)

        if not self.loop:
            remaining = self.n_samples - self.cursor
            if remaining <= 0:
                return np.zeros((0, 4), dtype=np.float64)
            n_actual = min(n, remaining)
            start = self.cursor
            end = start + n_actual

            c3_seg = self._c3[start:end]
            c4_seg = self._c4[start:end]

            self.cursor = end

        else:
            # 循环模式：用模运算跨越边界
            c3_seg = np.empty(n, dtype=np.float64)
            c4_seg = np.empty(n, dtype=np.float64)
            written = 0
            while written < n:
                remaining_in_file = self.n_samples - self.cursor
                take = min(n - written, remaining_in_file)
                c3_seg[written:written + take] = self._c3[self.cursor:self.cursor + take]
                c4_seg[written:written + take] = self._c4[self.cursor:self.cursor + take]
                self.cursor += take
                written += take
                if self.cursor >= self.n_samples:
                    self.cursor = 0
            n_actual = n

        batch = np.zeros((n_actual, 4), dtype=np.float64)
        batch[:, 0] = 0.0          # A1 槽位
        batch[:, 1] = c3_seg       # C3 槽位
        batch[:, 2] = c4_seg       # C4 槽位
        batch[:, 3] = 0.0          # A2 槽位
        return batch
