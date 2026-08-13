# ui/breathing_dialog.py
# -*- coding: utf-8 -*-

import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

try:
    import pygame
    _HAVE_PYGAME = True
except ImportError:
    pygame = None
    _HAVE_PYGAME = False

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPainter, QBrush, QColor, QPen, QFont
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel

from qfluentwidgets import PrimaryPushButton, PushButton, StrongBodyLabel, CaptionLabel

from ui.base_dialog import ThemeAwareDialog


try:
    import winsound
except ImportError:
    winsound = None


def _find_sound_path(filename: str) -> str | None:
    ui_root = Path(__file__).resolve().parents[1]
    assets_path = ui_root / "assets" / "audio" / "breath" / filename
    if assets_path.exists():
        return str(assets_path)

    workspace_root = Path(__file__).resolve().parents[3]
    fallback = workspace_root / "情绪和呼吸调节音乐" / "sample" / filename
    if fallback.exists():
        return str(fallback)

    return None


def _find_wooden_fish_path() -> str | None:
    return _find_sound_path("wooden_fish.wav")


def _find_singing_bowl_path() -> str | None:
    return _find_sound_path("singing_bowl.wav")


def _play_wav(path: str) -> None:
    if not path or not os.path.exists(path):
        return

    if sys.platform == "win32" and winsound is not None:
        try:
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            return
        except Exception:
            pass

    if shutil.which("afplay") is not None:
        subprocess.Popen(["afplay", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return

    if shutil.which("powershell") is not None and sys.platform == "win32":
        quoted = path.replace("'", "''")
        cmd = [
            "powershell",
            "-NoProfile",
            "-Command",
            f"$player = New-Object -ComObject WMPlayer.OCX; $player.URL = '{quoted}'; $player.settings.volume = 80; $player.controls.play();"
        ]
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return


class BreathCircleWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._phase = "inhale"
        self._ratio = 0.0
        self.setFixedSize(280, 280)

    def set_state(self, phase: str, ratio: float):
        self._phase = phase
        self._ratio = max(0.0, min(1.0, ratio))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        rect = self.rect()
        center = rect.center()

        rmin = 46
        rmax = 96
        r = int(rmin + (rmax - rmin) * self._ratio)
        glow = int(r + 18)

        if self._phase == "inhale":
            glow_color = QColor("#f5d0b8")
            fill_color = QColor("#e8956d")
            label_text = "吸气"
        else:
            glow_color = QColor("#c8ddf0")
            fill_color = QColor("#7c9cbf")
            label_text = "呼气"

        painter.setBrush(QBrush(glow_color))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(center, glow, glow)

        painter.setBrush(QBrush(fill_color))
        painter.drawEllipse(center, r, r)

        painter.setPen(QPen(QColor("white")))
        font = QFont("Microsoft YaHei", 18, QFont.Bold)
        painter.setFont(font)
        painter.drawText(rect, Qt.AlignCenter, label_text)


class BreathingDialog(ThemeAwareDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("呼吸调节")
        self.resize(480, 560)

        self.wooden_fish_path = _find_wooden_fish_path()
        self.singing_bowl_path = _find_singing_bowl_path()
        self.total_minutes = 8
        self.total_seconds = self.total_minutes * 60
        self._running = False
        self._phase = "inhale"
        self._phase_start_time = 0.0
        self._phase_duration = 0.0
        self._start_time = 0.0
        self._bowl_looping = False

        self._build_ui()
        self._setup_timers()
        self._reset_session()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(16)

        title = StrongBodyLabel("呼吸调节")
        subtitle = CaptionLabel("木鱼声引导吸气/呼气节奏，配合动画练习。")
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("color: #6b7280;")

        self.circle = BreathCircleWidget()

        self.phase_label = StrongBodyLabel("准备开始")
        self.phase_label.setAlignment(Qt.AlignCenter)
        self.phase_label.setStyleSheet("font-size: 16px; color: #0f172a;")

        self.remaining_label = CaptionLabel("时长：8 分钟")
        self.remaining_label.setAlignment(Qt.AlignCenter)
        self.remaining_label.setStyleSheet("color: #475569;")

        info_label = CaptionLabel(
            "按“开始”启动呼吸引导。" 
            "木鱼声会在每次吸气与呼气开始时播放。"
        )
        info_label.setWordWrap(True)
        info_label.setStyleSheet("color: #475569;")

        button_row = QHBoxLayout()
        button_row.setSpacing(10)
        self.start_btn = PrimaryPushButton("开始")
        self.close_btn = PushButton("关闭")
        self.start_btn.setFixedHeight(36)
        self.close_btn.setFixedHeight(36)
        button_row.addWidget(self.close_btn)
        button_row.addWidget(self.start_btn)

        root.addWidget(title)
        root.addWidget(subtitle)
        root.addWidget(self.circle, alignment=Qt.AlignCenter)
        root.addWidget(self.phase_label)
        root.addWidget(self.remaining_label)
        root.addWidget(info_label)
        root.addLayout(button_row)

        self.start_btn.clicked.connect(self._toggle)
        self.close_btn.clicked.connect(self.reject)

    def _setup_timers(self):
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(50)
        self._refresh_timer.timeout.connect(self._refresh)

        self._phase_timer = QTimer(self)
        self._phase_timer.setSingleShot(True)
        self._phase_timer.timeout.connect(self._switch_phase)

    def _reset_session(self):
        self._running = False
        self._phase = "inhale"
        self._phase_start_time = 0.0
        self._phase_duration = self._breath_duration(0.0)[0]
        self._start_time = 0.0
        self.phase_label.setText("准备开始")
        self.remaining_label.setText(f"时长：{self.total_minutes} 分钟")
        self.circle.set_state("inhale", 0.0)
        self.start_btn.setText("开始")
        self._phase_timer.stop()
        self._refresh_timer.stop()

    def _toggle(self):
        if self._running:
            self._stop_session()
        else:
            self._start_session()

    def _start_session(self):
        self._running = True
        self._start_time = time.perf_counter()
        self._phase = "inhale"
        self._phase_start_time = self._start_time
        self._phase_duration = self._breath_duration(0.0)[0]
        self._start_bowl_loop()
        self._play_wooden_fish()
        self.phase_label.setText(f"吸气 {self._phase_duration:.1f}s")
        self._phase_timer.start(int(self._phase_duration * 1000))
        self._refresh_timer.start()
        self.start_btn.setText("停止")

    def _stop_session(self):
        self._stop_bowl_loop()
        self._running = False
        self._phase_timer.stop()
        self._refresh_timer.stop()
        if sys.platform == "win32" and winsound is not None:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
        self.phase_label.setText("已停止")
        self.start_btn.setText("开始")

    def _switch_phase(self):
        if not self._running:
            return

        elapsed = time.perf_counter() - self._start_time
        inhale, exhale = self._breath_duration(elapsed)

        if self._phase == "inhale":
            self._phase = "exhale"
            self._phase_duration = exhale
            self.phase_label.setText(f"呼气 {self._phase_duration:.1f}s")
        else:
            self._phase = "inhale"
            self._phase_duration = inhale
            self.phase_label.setText(f"吸气 {self._phase_duration:.1f}s")

        self._phase_start_time = time.perf_counter()
        self._play_wooden_fish()
        self._phase_timer.start(int(self._phase_duration * 1000))

    def _refresh(self):
        if not self._running:
            return

        now = time.perf_counter()
        elapsed = now - self._start_time
        if elapsed >= self.total_seconds:
            self._stop_session()
            self.phase_label.setText("呼吸引导已完成")
            self.remaining_label.setText("请慢慢放松，结束本次练习。")
            self.circle.set_state("exhale", 0.0)
            return

        remain = int(self.total_seconds - elapsed)
        minutes = remain // 60
        seconds = remain % 60
        self.remaining_label.setText(f"剩余：{minutes:d}分{seconds:d}秒")

        phase_elapsed = min((now - self._phase_start_time) / max(self._phase_duration, 0.1), 1.0)
        eased = 0.5 - 0.5 * math.cos(math.pi * phase_elapsed)
        ratio = eased if self._phase == "inhale" else 1.0 - eased
        self.circle.set_state(self._phase, ratio)

    def _breath_duration(self, elapsed_seconds: float) -> tuple[float, float]:
        p = min(elapsed_seconds / self.total_seconds, 1.0)
        inhale = 4.0 + p * 2.0
        exhale = 6.0 + p * 2.0
        return inhale, exhale

    def _play_wooden_fish(self):
        if not self.wooden_fish_path:
            print("木鱼音频文件未找到，无法播放。")
            return
        try:
            threading.Thread(target=_play_wav, args=(self.wooden_fish_path,), daemon=True).start()
        except Exception as exc:
            print(f"无法启动木鱼播放线程：{exc}")

    def _start_bowl_loop(self):
        if self._bowl_looping:
            return
        if not self.singing_bowl_path:
            print("颂钵音频文件未找到，无法播放背景颂钵。")
            return

        if sys.platform == "win32" and winsound is not None:
            try:
                success = winsound.PlaySound(
                    self.singing_bowl_path,
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP,
                )
                if success:
                    self._bowl_looping = True
                    return
                print("winsound 播放颂钵失败：PlaySound 返回 False")
            except Exception as exc:
                print(f"winsound 播放颂钵失败：{exc}")

        if _HAVE_PYGAME:
            try:
                pygame.mixer.init()
                pygame.mixer.music.load(self.singing_bowl_path)
                pygame.mixer.music.set_volume(0.4)
                pygame.mixer.music.play(-1)
                self._bowl_looping = True
                return
            except Exception as exc:
                print(f"pygame 播放颂钵失败：{exc}")

        if sys.platform == "win32" and shutil.which("powershell") is not None:
            quoted = self.singing_bowl_path.replace("'", "''")
            cmd = [
                "powershell",
                "-NoProfile",
                "-Command",
                f"$player = New-Object -ComObject WMPlayer.OCX; $player.URL = '{quoted}'; $player.settings.volume = 40; $player.controls.play(); while ($player.playState -eq 3) {{ Start-Sleep -Milliseconds 100 }}"
            ]
            try:
                self._bowl_process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self._bowl_looping = True
                return
            except Exception as exc:
                print(f"PowerShell 播放颂钵失败：{exc}")

        print("未能启动颂钵背景音。")

    def _stop_bowl_loop(self):
        if not self._bowl_looping:
            return

        if sys.platform == "win32" and winsound is not None:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass

        if _HAVE_PYGAME and pygame is not None:
            try:
                pygame.mixer.music.stop()
                pygame.mixer.quit()
            except Exception:
                pass

        if hasattr(self, "_bowl_process"):
            try:
                self._bowl_process.kill()
            except Exception:
                pass
            self._bowl_process = None

        self._bowl_looping = False

    def closeEvent(self, event):
        self._stop_session()
        super().closeEvent(event)
