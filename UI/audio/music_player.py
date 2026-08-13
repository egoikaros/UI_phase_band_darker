# audio/music_player.py
# -*- coding: utf-8 -*-

import os
import time
import pygame


class MusicPlayer:
    """
    基于 pygame.mixer.music 的背景音乐播放器。
    """

    def __init__(self, sample_rate=44100, volume=0.45):
        self.sample_rate = sample_rate
        self.volume = float(volume)

        self.path = None
        self.duration_sec = 0.0

        self.loaded = False
        self.playing = False
        self.paused = False

        self.start_wall_time = None
        self.played_before_pause = 0.0

    def init(self):
        if pygame.mixer.get_init() is None:
            pygame.mixer.init(
                frequency=self.sample_rate,
                size=-16,
                channels=2,
                buffer=512,
            )

    def load(self, path):
        self.init()

        if not os.path.exists(path):
            raise FileNotFoundError(f"音乐文件不存在：{path}")

        ext = os.path.splitext(path)[1].lower()

        if ext not in [".mp3", ".wav"]:
            raise ValueError(f"暂不支持的音频格式：{ext}。当前支持 MP3 和 WAV。")

        self.stop()

        pygame.mixer.music.load(path)
        pygame.mixer.music.set_volume(self.volume)

        self.path = path
        self.loaded = True
        self.playing = False
        self.paused = False
        self.start_wall_time = None
        self.played_before_pause = 0.0

        self.duration_sec = self._try_get_duration(path)

    def play(self, path=None, loop=True):
        self.init()

        if path is not None:
            self.load(path)

        if not self.loaded:
            return

        loops = -1 if loop else 0
        pygame.mixer.music.set_volume(self.volume)
        pygame.mixer.music.play(loops=loops)

        self.playing = True
        self.paused = False
        self.start_wall_time = time.time()
        self.played_before_pause = 0.0

    def pause(self):
        if not self.playing or self.paused:
            return

        pygame.mixer.music.pause()

        if self.start_wall_time is not None:
            self.played_before_pause += time.time() - self.start_wall_time

        self.start_wall_time = None
        self.paused = True

    def resume(self):
        if not self.loaded or not self.paused:
            return

        pygame.mixer.music.unpause()
        self.start_wall_time = time.time()
        self.paused = False
        self.playing = True

    def stop(self):
        try:
            pygame.mixer.music.stop()
        except Exception:
            pass

        self.playing = False
        self.paused = False
        self.start_wall_time = None
        self.played_before_pause = 0.0

    def set_volume(self, volume):
        volume = float(max(0.0, min(1.0, volume)))
        self.volume = volume

        try:
            pygame.mixer.music.set_volume(volume)
        except Exception:
            pass

    def get_position_sec(self):
        if not self.playing:
            return 0.0

        if self.paused:
            pos = self.played_before_pause
        else:
            if self.start_wall_time is None:
                pos = self.played_before_pause
            else:
                pos = self.played_before_pause + (time.time() - self.start_wall_time)

        if self.duration_sec > 0:
            pos = pos % self.duration_sec

        return float(pos)

    def is_loaded(self):
        return self.loaded

    def is_playing(self):
        return self.playing and not self.paused

    def is_paused(self):
        return self.paused

    def close(self):
        self.stop()

    def _try_get_duration(self, path):
        """
        获取音频时长。
        WAV 优先使用 wave 标准库。
        MP3 尝试使用 mutagen；如果未安装，则返回 0。
        """
        import os
        import wave

        ext = os.path.splitext(path)[1].lower()

        if ext == ".wav":
            try:
                with wave.open(path, "rb") as wf:
                    frames = wf.getnframes()
                    rate = wf.getframerate()
                    if rate > 0:
                        return float(frames / rate)
            except Exception:
                pass

        if ext == ".mp3":
            try:
                from mutagen.mp3 import MP3
                audio = MP3(path)
                return float(audio.info.length)
            except Exception:
                # 没有 mutagen 或读取失败时，不影响播放，只是不显示总时长
                return 0.0

        return 0.0