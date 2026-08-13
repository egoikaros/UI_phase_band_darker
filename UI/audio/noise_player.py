# audio/noise_player.py
# -*- coding: utf-8 -*-

import numpy as np
import pygame


class NoisePlayer:
    """
    噪声播放器。

    功能：
        1. 连续背景噪声：无 / white / pink
        2. 相位触发短声：pink burst
    """

    def __init__(
        self,
        sample_rate=44100,
        trigger_duration_sec=0.12,
        background_duration_sec=5.0,
        volume_background=0.18,
        volume_trigger=0.65,
    ):
        self.sample_rate = sample_rate
        self.trigger_duration_sec = trigger_duration_sec
        self.background_duration_sec = background_duration_sec

        self.volume_background = volume_background
        self.volume_trigger = volume_trigger

        self.initialized = False

        self.background_channel = None
        self.trigger_channel = None

        self.background_sound = None
        self.trigger_sound = None

        self.background_type = "none"

    def init(self):
        if self.initialized:
            return

        pygame.mixer.init(
            frequency=self.sample_rate,
            size=-16,
            channels=2,
            buffer=512,
        )

        self.background_channel = pygame.mixer.Channel(0)
        self.trigger_channel = pygame.mixer.Channel(1)

        self.trigger_sound = self._make_noise_sound(
            kind="pink",
            duration_sec=self.trigger_duration_sec,
            volume=self.volume_trigger,
            apply_envelope=True,
        )

        self.initialized = True

    def set_background(self, kind="none"):
        self.init()

        kind = kind.lower()
        self.background_type = kind

        if self.background_channel is not None:
            self.background_channel.stop()

        if kind == "none":
            self.background_sound = None
            return

        self.background_sound = self._make_noise_sound(
            kind=kind,
            duration_sec=self.background_duration_sec,
            volume=self.volume_background,
            apply_envelope=False,
        )

        self.background_channel.play(
            self.background_sound,
            loops=-1,
        )

    def trigger_pink(self):
        self.init()

        if self.trigger_sound is None:
            self.trigger_sound = self._make_noise_sound(
                kind="pink",
                duration_sec=self.trigger_duration_sec,
                volume=self.volume_trigger,
                apply_envelope=True,
            )

        self.trigger_channel.play(self.trigger_sound)

    def stop_all(self):
        if not self.initialized:
            return

        pygame.mixer.stop()

    def close(self):
        if not self.initialized:
            return

        pygame.mixer.stop()
        pygame.mixer.quit()
        self.initialized = False

    def _make_noise_sound(
        self,
        kind,
        duration_sec,
        volume,
        apply_envelope=True,
    ):
        n = int(self.sample_rate * duration_sec)

        if kind == "white":
            x = self._white_noise(n)
        elif kind == "pink":
            x = self._pink_noise(n)
        elif kind == "brown":
            x = self._brown_noise(n)
        else:
            x = np.zeros(n, dtype=np.float32)

        x = x / (np.max(np.abs(x)) + 1e-8)

        if apply_envelope:
            x = self._apply_short_envelope(x)

        x = x * float(volume)

        stereo = np.column_stack([x, x])
        audio_int16 = np.asarray(stereo * 32767, dtype=np.int16)

        return pygame.sndarray.make_sound(audio_int16.copy())

    def _white_noise(self, n):
        return np.random.randn(n).astype(np.float32)

    def _pink_noise(self, n):
        """
        简化版频域 1/f 粉红噪声。
        """
        white = np.random.randn(n)
        spec = np.fft.rfft(white)

        freqs = np.fft.rfftfreq(n, d=1.0 / self.sample_rate)
        scale = np.ones_like(freqs)
        scale[1:] = 1.0 / np.sqrt(freqs[1:])

        pink = np.fft.irfft(spec * scale, n=n)
        return pink.astype(np.float32)

    def _brown_noise(self, n):
        x = np.cumsum(np.random.randn(n))
        x = x - np.mean(x)
        return x.astype(np.float32)

    def _apply_short_envelope(self, x):
        n = len(x)
        attack = int(0.01 * self.sample_rate)
        release = int(0.03 * self.sample_rate)

        attack = min(attack, n // 3)
        release = min(release, n // 3)

        env = np.ones(n, dtype=np.float32)

        if attack > 1:
            env[:attack] = np.linspace(0, 1, attack)

        if release > 1:
            env[-release:] = np.linspace(1, 0, release)

        return x * env

    def set_background_volume(self, volume):
        """
        设置背景噪声 / 背景音乐音量。

        volume:
            0.0 ~ 1.0
        """

        if not self.initialized:
            return

        volume = float(volume)
        volume = max(0.0, min(1.0, volume))

        self.volume_background = volume

        # 如果你用的是 pygame Channel 播放背景噪声
        if self.background_channel is not None:
            self.background_channel.set_volume(volume)

        # 如果你有用 pygame.mixer.music 播放外部音乐文件，也可以同步设置
        try:
            pygame.mixer.music.set_volume(volume)
        except Exception:
            pass
    
    def set_background_volume(self, volume):
        """
        设置背景噪声音量。
        volume: 0.0 ~ 1.0
        """

        if not self.initialized:
            return

        volume = float(volume)
        volume = max(0.0, min(1.0, volume))

        self.volume_background = volume

        if self.background_channel is not None:
            self.background_channel.set_volume(volume)