import numpy as np


def wrap_phase(phi):
    """
    将相位限制到 [-pi, pi]。
    """
    return np.angle(np.exp(1j * phi))


def circular_diff(phi1, phi2):
    """
    圆周相位差，范围 [-pi, pi]。
    """
    return np.angle(np.exp(1j * (phi1 - phi2)))


def make_odd(n):
    """
    保证 FIR numtaps 为奇数。
    """
    n = int(round(n))
    return n if n % 2 == 1 else n + 1