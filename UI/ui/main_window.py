# ui/main_window.py
# -*- coding: utf-8 -*-

import os
import time
from collections import deque

import numpy as np
import pyqtgraph as pg

from PyQt5.QtCore import Qt, QTimer, QSettings
from PyQt5.QtGui import QIcon, QPixmap, QFont
from PyQt5.QtWidgets import (
    QMainWindow,
    QWidget,
    QLabel,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QDialog,
    QScrollArea,
    QSizePolicy,
    QLineEdit,
)

from qfluentwidgets import (
    setTheme,
    setThemeColor,
    Theme,
    ComboBox,
    CardWidget,
    PrimaryPushButton,
    PushButton,
    ComboBox,
    BodyLabel,
    CaptionLabel,
    StrongBodyLabel,
    SubtitleLabel,
    TitleLabel,
    ProgressBar,
    InfoBar,
    InfoBarPosition,
)

from algorithm import AlgorithmConfig, EEGAlgorithmManager
from app_config import RAW_CHANNEL_NAMES

from ui.base_dialog import ThemeAwareDialog
from ui.breathing_dialog import BreathingDialog
from ui.theme_utils import apply_pyqtgraph_theme, get_theme_palette


APP_TITLE = "四通道脑电实时监测 Demo"
ICON_PATH = r"assets\icon.png"

FS = 500
DISPLAY_SECONDS = 30
CHANNELS = list(RAW_CHANNEL_NAMES)
DISPLAY_SECONDS = 30
PHASE_DISPLAY_SECONDS = 10
PHASE_HIT_BAND_DEG = 20.0


class StatusPill(QLabel):
    def __init__(self, text="未连接", color="#8a8f98", parent=None):
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignCenter)
        self.setFixedHeight(28)
        self.setMinimumWidth(90)
        self.set_status(text, color)

    def set_status(self, text, color):
        self.setText(text)
        self.setStyleSheet(f"""
            QLabel {{
                color: white;
                background-color: {color};
                border-radius: 14px;
                padding-left: 12px;
                padding-right: 12px;
                font-weight: 600;
            }}
        """)


class MetricCard(CardWidget):
    def __init__(self, title, unit="", parent=None):
        super().__init__(parent)

        self.unit = unit
        self.setFixedHeight(80)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(8)

        self.title_label = CaptionLabel(title)

        self.value_label = QLabel("--")
        # 用 objectName 让外层 QSS 决定颜色（深色/浅色主题切换）
        self.value_label.setObjectName("metricValueLabel")
        self.value_label.setStyleSheet("""
            QLabel#metricValueLabel {
                font-size: 20px;
                font-weight: 700;
            }
        """)

        self.progress = ProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.progress)

    def set_value(self, value):
        """
        数值型指标显示：
        例如注意力、冥想值、情绪值、相位等。
        """
        if value is None:
            self.value_label.setText("--")
            self.progress.setValue(0)
            return

        try:
            value = float(value)
        except Exception:
            self.value_label.setText("--")
            self.progress.setValue(0)
            return

        if self.unit:
            self.value_label.setText(f"{value:.1f} {self.unit}")
        else:
            self.value_label.setText(f"{value:.1f}")

        self.progress.setValue(int(max(0, min(100, abs(value)))))

    def set_text_value(self, text, progress_value=None):
        """
        文本型指标显示：
        例如 信号质量：优秀 (100)
        """
        if text is None:
            self.value_label.setText("--")
        else:
            self.value_label.setText(str(text))

        if progress_value is None:
            self.progress.setValue(0)
        else:
            try:
                progress_value = float(progress_value)
                self.progress.setValue(int(max(0, min(100, progress_value))))
            except Exception:
                self.progress.setValue(0)
    
    def set_score_level(self, score, level=None):
        """
        显示格式：
            Good (76)
            Excellent (88)
            Unknown
        """

        if score is None:
            self.value_label.setText("Unknown")
            self.progress.setValue(0)
            return

        try:
            score = float(score)
        except Exception:
            self.value_label.setText("Unknown")
            self.progress.setValue(0)
            return

        if not np.isfinite(score):
            self.value_label.setText("Unknown")
            self.progress.setValue(0)
            return

        score_clip = int(max(0, min(100, score)))

        if level is None:
            self.value_label.setText(f"{score:.0f}")
        else:
            self.value_label.setText(f"{level} ({score:.0f})")

        self.progress.setValue(score_clip)

# TODO PlotCard is not well designed, need to be improved
# TODO PlotCard是采集之后显示在一个图中的 效果不是很好
class PlotCard(CardWidget):
    def __init__(self, title, subtitle="", parent=None):
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(8)

        self.title_label = StrongBodyLabel(title)
        self.subtitle_label = CaptionLabel(subtitle)
        self.subtitle_label.setStyleSheet("color: #7a7f88;")

        self.plot = pg.PlotWidget()
        self.plot.setBackground("w")
        self.plot.showGrid(x=True, y=True, alpha=0.22)
        self.plot.setMenuEnabled(False)
        self.plot.setMouseEnabled(x=False, y=False)

        layout.addWidget(self.title_label)
        layout.addWidget(self.subtitle_label)
        layout.addWidget(self.plot)

    def get_plot(self):
        return self.plot

class MultiEEGPlotCard(CardWidget):
    """
    四通道 EEG 独立横图卡片。
    一个卡片内部包含 4 个 pyqtgraph.PlotWidget。
    """

    def __init__(self, title, subtitle="", channels=None, parent=None):
        super().__init__(parent)

        if channels is None:
            channels = ["A1", "C3", "C4", "A2"]

        self.channels = channels
        self.plots = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(6)

        self.title_label = StrongBodyLabel(title)
        self.subtitle_label = CaptionLabel(subtitle)
        self.subtitle_label.setStyleSheet("color: #7a7f88;")

        layout.addWidget(self.title_label)
        layout.addWidget(self.subtitle_label)

        colors = ["#1769e0", "#00a6d6", "#7b61ff", "#ff8c1a"]

        for i, (ch, color) in enumerate(zip(self.channels, colors)):
            plot = pg.PlotWidget()
            plot.setBackground("w")
            plot.showGrid(x=True, y=True, alpha=0.22)
            plot.setMenuEnabled(False)
            plot.setMouseEnabled(x=False, y=False)

            plot.setLabel("left", ch, units="μV")
            plot.setYRange(-100, 100)
            plot.setXRange(-DISPLAY_SECONDS, 0)

            # 只有最后一行显示时间轴文字，前三行隐藏，界面更干净
            if i < len(self.channels) - 1:
                plot.getAxis("bottom").setStyle(showValues=False)
            else:
                # plot.setLabel("bottom", "Time", units="s")
                pass

            curve = plot.plot(
                pen=pg.mkPen(color=color, width=1.5),
                name=ch,
            )

            plot.curve = curve
            self.plots.append(plot)

            layout.addWidget(plot, stretch=1)

    def get_plots(self):
        return self.plots

class MetricTrendDialog(ThemeAwareDialog):
    """
    注意力 / 冥想值 / 情绪值 / VA / 效价侧化趋势弹窗。
    """

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle("脑状态趋势")
        self.resize(920, 540)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(12)

        title = StrongBodyLabel("脑状态趋势")
        subtitle = CaptionLabel("显示注意力、冥想值、情绪值及相关脑状态指标的实时变化趋势。")
        subtitle.setObjectName("subTitleLabel")

        self.plot = pg.PlotWidget()
        self.plot.setMenuEnabled(False)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.setLabel("left", "Score", units="0-100")
        self.plot.setLabel("bottom", "Time", units="s")
        self.plot.setYRange(0, 100)
        self.plot.setXRange(-60, 0)
        self.plot.addLegend(offset=(10, 10))

        self.attention_curve = self.plot.plot(
            pen=pg.mkPen(color="#e03131", width=2.0),
            name="Attention",
        )

        self.meditation_curve = self.plot.plot(
            pen=pg.mkPen(color="#2f9e44", width=2.0),
            name="Meditation",
        )

        self.emotion_curve = self.plot.plot(
            pen=pg.mkPen(color="#1971c2", width=2.0),
            name="Emotion",
        )

        self.arousal_curve = self.plot.plot(
            pen=pg.mkPen(color="#f08c00", width=2.0),
            name="VA Arousal",
        )

        self.valence_curve = self.plot.plot(
            pen=pg.mkPen(color="#ae3ec9", width=2.0),
            name="Valence Proxy",
        )

        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(self.plot, stretch=1)

        self.apply_theme()

    def update_curves(
        self,
        t,
        attention,
        meditation,
        emotion,
        arousal,
        valence,
    ):
        if len(t) == 0:
            return

        x = t - t[-1]

        self.attention_curve.setData(x, attention)
        self.meditation_curve.setData(x, meditation)
        self.emotion_curve.setData(x, emotion)
        
        if arousal is not None and hasattr(self, "arousal_curve"):
            self.arousal_curve.setData(x, arousal)

        if valence is not None and hasattr(self, "valence_curve"):
            self.valence_curve.setData(x, valence)

        self.plot.setXRange(-60, 0)
    
    def apply_theme(self):
        super().apply_theme()

        if hasattr(self, "plot"):
            apply_pyqtgraph_theme(self.plot)

            # 可选：同步 legend 文本颜色
            self._apply_legend_theme()
    
    def _apply_legend_theme(self):
        if not hasattr(self, "plot"):
            return

        c = get_theme_palette()

        try:
            legend = self.plot.legend
            if legend is None:
                return

            # 设置 legend 背景、边框和文字颜色
            legend.setBrush(pg.mkBrush(c["panel_bg"]))
            legend.setPen(pg.mkPen(c["border"]))

            for item in legend.items:
                label = item[1]
                label.setText(label.text, color=c["text"])
        except Exception:
            pass

class EEGMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        # -------------------------------
        # 基础状态
        # -------------------------------
        self.fs = FS
        self.display_seconds = DISPLAY_SECONDS
        self.max_samples = self.fs * self.display_seconds

        self.connected = False
        self.collecting = False
        self.start_time = None

        self.eeg_buffer = np.zeros((0, 4), dtype=float)

        self.metric_time = deque(maxlen=600)
        self.attention_history = deque(maxlen=600)
        self.meditation_history = deque(maxlen=600)
        self.emotion_history = deque(maxlen=600)
        self.phase_history = deque(maxlen=600)
        self.arousal_history = deque(maxlen=600)
        self.valence_history = deque(maxlen=600)
        
        self.trigger_time_history = deque(maxlen=300)
        self.trigger_phase_history = deque(maxlen=300)
        
        self.metric_trend_dialog = None
        
        self.metric_start_time = None

        # -------------------------------
        # 算法管理器
        # -------------------------------
        algorithm_config = AlgorithmConfig(
            fs=self.fs,
            window_sec=4.0,
        )
        self.algorithm_manager = EEGAlgorithmManager(algorithm_config)

        # -------------------------------
        # UI 初始化
        # -------------------------------
        self.settings = QSettings("TingdaoTech", "EEGRealtimeMonitor")
        self.current_theme_mode = self.settings.value("theme_mode", "浅色")
        self.current_theme_color = self.settings.value("theme_color", "青色")
        
        self._init_window()
        self._init_ui()
        self._init_plot_items()
        
        self._connect_theme_controls()
        self.apply_app_theme("浅色", "青色")
        
        self._init_timer()
        
        # IAF 历史初始化
        self.iaf_time_history = deque(maxlen=600)
        self.iaf_history = deque(maxlen=600)
        self.iaf_dialog = None
        
        

    # =========================================================
    # 窗口
    # =========================================================

    def _init_window(self):
        self.setWindowTitle(APP_TITLE)
        self.resize(1500, 1100)
        self.setMinimumSize(1280, 760)

        if os.path.exists(ICON_PATH):
            self.setWindowIcon(QIcon(ICON_PATH))

        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f7fb;
            }
            QLabel {
                color: #1f2329;
            }
        """)

    # =========================================================
    # UI
    # =========================================================

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(24, 20, 24, 20)
        root_layout.setSpacing(16)

        root_layout.addWidget(self._create_header())
        root_layout.addWidget(self._create_body(), stretch=1)

    def _create_header(self):
        header = CardWidget()
        header.setFixedHeight(116)

        layout = QHBoxLayout(header)
        layout.setContentsMargins(24, 14, 24, 14)
        layout.setSpacing(16)

        icon_label = QLabel()
        icon_label.setFixedSize(76, 76)
        icon_label.setAlignment(Qt.AlignCenter)

        if os.path.exists(ICON_PATH):
            pixmap = QPixmap(ICON_PATH).scaled(
                72,
                72,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            icon_label.setPixmap(pixmap)
        else:
            icon_label.setText("EEG")
            icon_label.setStyleSheet("""
                QLabel {
                    border-radius: 18px;
                    background-color: #e8f1ff;
                    color: #1769e0;
                    font-weight: 800;
                    font-size: 20px;
                }
            """)

        title_area = QVBoxLayout()
        title_area.setSpacing(4)

        title = TitleLabel("听道科技四通道脑电实时监测平台")
        # subtitle = CaptionLabel("听道科技")
        # subtitle.setStyleSheet("color: #69707d;")

        title_area.addWidget(title)
        # title_area.addWidget(subtitle)

        self.device_status_pill = StatusPill("未连接", "#8a8f98")
        self.collect_status_pill = StatusPill("未采集", "#8a8f98")

        self.fs_label = BodyLabel(f"采样率：{self.fs} Hz")
        self.runtime_label = BodyLabel("运行时间：00:00")
        self.cache_label = BodyLabel("缓存：0 点")

        layout.addWidget(icon_label)
        layout.addLayout(title_area)
        layout.addStretch()
        layout.addWidget(self.fs_label)
        layout.addSpacing(12)
        layout.addWidget(self.runtime_label)
        layout.addSpacing(12)
        layout.addWidget(self.cache_label)
        layout.addSpacing(16)
        
        self.theme_combo = ComboBox()
        self.theme_combo.addItems([
            "浅色",
            "深色",
            "跟随系统",
        ])
        self.theme_combo.setFixedWidth(95)
        self.theme_combo.setFixedHeight(32)

        self.theme_color_combo = ComboBox()
        self.theme_color_combo.addItems([
            "青色",
            "蓝色",
            "紫色",
            "绿色",
            "橙色",
            "红色",
        ])
        self.theme_color_combo.setFixedWidth(95)
        self.theme_color_combo.setFixedHeight(32)
        
        self.theme_combo.setCurrentText(self.current_theme_mode)
        self.theme_color_combo.setCurrentText(self.current_theme_color)

        layout.addWidget(self.fs_label)
        layout.addSpacing(12)
        layout.addWidget(self.runtime_label)
        layout.addSpacing(12)
        layout.addWidget(self.cache_label)
        layout.addSpacing(16)

        layout.addWidget(CaptionLabel("主题"))
        layout.addWidget(self.theme_combo)
        layout.addSpacing(8)
        layout.addWidget(CaptionLabel("主题色"))
        layout.addWidget(self.theme_color_combo)
        layout.addSpacing(16)

        layout.addWidget(self.device_status_pill)
        layout.addWidget(self.collect_status_pill)

        return header

    def _create_body(self):
        body = QWidget()

        layout = QHBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)

        layout.addWidget(self._create_left_panel(), stretch=0)
        layout.addWidget(self._create_center_panel(), stretch=1)
        layout.addWidget(self._create_right_panel(), stretch=0)

        return body

    def _create_left_panel(self):
        panel = QWidget()
        panel.setFixedWidth(320)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        layout.addWidget(self._create_device_card())
        layout.addWidget(self._create_algorithm_card())
        # TODO 不显示“显示配置”这个框框
        # layout.addWidget(self._create_display_card())
        layout.addStretch()

        return panel

    def _create_device_card(self):
        card = CardWidget()

        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 18)
        layout.setSpacing(12)

        title = SubtitleLabel("设备连接")
        # desc = CaptionLabel("这里只保留界面状态控制，蓝牙线程可后续接入 backThreads.py。")
        # desc.setWordWrap(True)
        # desc.setStyleSheet("color: #69707d;")

        self.device_combo = ComboBox()
        self.device_combo.addItems([
            "BLE 设备",
            "模拟 EEG 设备",
            "离线 EEG 文件",
            "串口设备",
        ])
        self.device_combo.currentTextChanged.connect(self.on_device_type_changed)

        self.serial_port_input = QLineEdit()
        self.serial_port_input.setPlaceholderText("COM3 或 /dev/ttyUSB0")
        self.serial_port_input.setFixedHeight(32)
        self.serial_port_input.setVisible(False)
        
        # TODO 控制是否显示背景噪声类型
        # self.background_noise_combo = ComboBox()
        # self.background_noise_combo.addItems([
        #     "背景：无",
        #     "背景：白噪声",
        #     "背景：粉红噪声",
        #     "背景：棕噪声",
        # ])

        self.connect_btn = PrimaryPushButton("连接设备")
        self.disconnect_btn = PushButton("断开设备")
        self.start_btn = PrimaryPushButton("开始采集")
        self.stop_btn = PushButton("停止采集")

        self.disconnect_btn.setEnabled(False)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)

        self.connect_btn.clicked.connect(self.connect_device)
        self.disconnect_btn.clicked.connect(self.disconnect_device)
        self.start_btn.clicked.connect(self.start_collecting)
        self.stop_btn.clicked.connect(self.stop_collecting)

        layout.addWidget(title)
        # layout.addWidget(desc)
        layout.addSpacing(4)
        layout.addWidget(CaptionLabel("设备类型"))
        layout.addWidget(self.device_combo)
        layout.addWidget(CaptionLabel("串口号"))
        layout.addWidget(self.serial_port_input)
        layout.addSpacing(8)
        layout.addWidget(self.connect_btn)
        layout.addWidget(self.disconnect_btn)
        layout.addSpacing(8)
        layout.addWidget(self.start_btn)
        layout.addWidget(self.stop_btn)
        
        # TODO 控制是否显示背景噪声类型
        # layout.addWidget(CaptionLabel("背景噪声"))
        # layout.addWidget(self.background_noise_combo)

        return card

    def _create_algorithm_card(self):
        card = CardWidget()

        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 18)
        layout.setSpacing(12)

        title = SubtitleLabel("算法选择")
        # desc = CaptionLabel("算法实现放在 algorithm/eeg_algorithm.py 中。")
        # desc.setWordWrap(True)
        # desc.setStyleSheet("color: #69707d;")

        self.attention_algo_combo = ComboBox()
        self.attention_algo_combo.addItems([
            "注意力算法 1：Engagement β/(α+θ)",
            "注意力算法 2：β/α",
            "注意力算法 3：1/TBR θ/β",
        ])
        # 默认使用注意力算法 2：β/α
        self.attention_algo_combo.setCurrentIndex(1)

        self.meditation_algo_combo = ComboBox()
        self.meditation_algo_combo.addItems([
            "冥想算法 1：relax_alpha_beta",
            "冥想算法 2：relax_alpha_theta",
            "冥想算法 3：前两者融合",
        ])

        self.emotion_algo_combo = ComboBox()
        self.emotion_algo_combo.addItems([
            "情绪算法 1：VA 唤醒度",
            "情绪算法 2：效价侧化",
            "情绪算法 3：VA + FAA 融合",
        ])

        self.phase_algo_combo = ComboBox()
        self.phase_algo_combo.addItems([
            "相位算法 1：C3-A1 Alpha 相位",
            "相位算法 2：C4-A2 Alpha 相位",
            "相位算法 3：C3-A1 与 C4-A2 相位差",
            "相位算法 4：中央区平均 Alpha 相位",
        ])
        
        self.target_phase_combo = ComboBox()
        self.target_phase_combo.addItems([
            "目标相位：0° 波峰",
            "目标相位：90°",
            "目标相位：180° 波谷",
            "目标相位：270°",
        ])
        
        # self._style_combo_box(self.attention_algo_combo)
        # self._style_combo_box(self.meditation_algo_combo)
        # self._style_combo_box(self.emotion_algo_combo)
        # self._style_combo_box(self.phase_algo_combo)

        self.attention_algo_combo.currentTextChanged.connect(self.on_algorithm_changed)
        self.meditation_algo_combo.currentTextChanged.connect(self.on_algorithm_changed)
        self.emotion_algo_combo.currentTextChanged.connect(self.on_algorithm_changed)
        self.phase_algo_combo.currentTextChanged.connect(self.on_algorithm_changed)

        layout.addWidget(title)
        # layout.addWidget(desc)

        layout.addWidget(CaptionLabel("注意力算法"))
        layout.addWidget(self.attention_algo_combo)

        layout.addWidget(CaptionLabel("冥想值算法"))
        layout.addWidget(self.meditation_algo_combo)

        layout.addWidget(CaptionLabel("情绪值算法"))
        layout.addWidget(self.emotion_algo_combo)

        layout.addWidget(CaptionLabel("相位算法"))
        layout.addWidget(self.phase_algo_combo)
        
        # TODO 增加声音触发设置！
        layout.addWidget(CaptionLabel("声音触发相位"))
        layout.addWidget(self.target_phase_combo)

        return card

    def _create_display_card(self):
        card = CardWidget()

        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 18)
        layout.setSpacing(10)

        title = SubtitleLabel("显示配置")
        desc = CaptionLabel("基础显示参数，后续可扩展为可调控件。")
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #69707d;")

        layout.addWidget(title)
        layout.addWidget(desc)
        layout.addWidget(BodyLabel(f"波形窗口：{self.display_seconds} s"))
        layout.addWidget(BodyLabel("通道顺序：O1, O2, T3, T4"))

        icon_info = BodyLabel(f"图标路径：{ICON_PATH}")
        icon_info.setWordWrap(True)
        layout.addWidget(icon_info)

        return card

    def _create_center_panel(self):
        panel = QWidget()

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        # 以下注释是单图版本
        # self.eeg_card = PlotCard(
        #     "四通道 EEG 实时波形",
        #     "显示最近 30 秒 A1 / C3 / C4 / A2 波形",
        # )
        
        # 多行显示版本
        self.eeg_card = MultiEEGPlotCard(
            "四通道 EEG 实时波形",
            "A1 / C3 / C4 / A2 四通道原始波形显示，最近 30 秒",
            channels=CHANNELS,
        )
        self.eeg_card.setMaximumWidth(900)
        self.eeg_card.setMaximumHeight(520)
        self.eeg_card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)

        self.metric_card = PlotCard(
            "注意力 / 冥想值 / 情绪值趋势",
            "这里只负责显示，不写算法逻辑",
        )
        self.metric_card.setMaximumWidth(900)
        self.metric_card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)

        self.phase_card = PlotCard(
            "Alpha 相位趋势",
            # "相位算法在 algorithm 模块中实现",
        )
        self.phase_card.setMaximumWidth(900)
        self.phase_card.setMaximumHeight(260)
        self.phase_card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

        layout.addWidget(self.eeg_card, 0, Qt.AlignHCenter | Qt.AlignTop)
        layout.addWidget(self.phase_card, 0, Qt.AlignHCenter | Qt.AlignTop)
        layout.addStretch(1)

        return panel

    def _create_intervention_card(self):
        """
        右侧顶部音乐干预控制区。

        布局：
            三个音乐选择按钮：三行
            播放/暂停/从头播放：一行
        """
        card = CardWidget()
        card.setObjectName("musicControlCard")
        # 这里给音乐控制卡片一个更紧凑的最小高度，
        # 由于音乐按钮已经改为两行两列，因此不再需要 310px 的高度。
        card.setMinimumHeight(220)
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(7)

        title = StrongBodyLabel("大脑响应音乐")
        title.setAlignment(Qt.AlignCenter) 
        # subtitle = CaptionLabel("选择训练目标音乐，并控制当前音乐播放")
        # subtitle.setObjectName("subTitleLabel")

        # 当前音乐状态，放在同一行显示，节省卡片高度。
        self.current_music_label = CaptionLabel("当前音乐：未选择")
        self.current_music_label.setObjectName("subTitleLabel")

        self.music_status_label = CaptionLabel("播放状态：未播放")
        self.music_status_label.setObjectName("subTitleLabel")

        status_layout = QHBoxLayout()
        status_layout.setContentsMargins(0, 0, 0, 0)
        status_layout.setSpacing(12)
        status_layout.addWidget(self.current_music_label)
        status_layout.addWidget(self.music_status_label)
        status_layout.addStretch(1)

        # 三类音乐按钮：两行两列。
        # 这样可以节省空间，避免右侧栏过长需要滚动。
        self.attention_music_btn = PushButton("注意力音乐")
        self.meditation_music_btn = PushButton("冥想音乐")
        self.emotion_music_btn = PushButton("情绪音乐")
        self.breathing_music_btn = PushButton("呼吸调节")

        music_type_buttons = [
            self.attention_music_btn,
            self.meditation_music_btn,
            self.emotion_music_btn,
            self.breathing_music_btn,
        ]

        for btn in music_type_buttons:
            btn.setFixedHeight(30)
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        music_type_widget = QWidget()
        music_type_widget.setFixedHeight(30 * 2 + 6)
        music_type_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        music_type_layout = QGridLayout(music_type_widget)
        music_type_layout.setContentsMargins(0, 0, 0, 0)
        music_type_layout.setSpacing(6)
        music_type_layout.addWidget(self.attention_music_btn, 0, 0)
        music_type_layout.addWidget(self.meditation_music_btn, 0, 1)
        music_type_layout.addWidget(self.emotion_music_btn, 1, 0)
        music_type_layout.addWidget(self.breathing_music_btn, 1, 1)
        self.breathing_music_btn.clicked.connect(self.open_breathing_dialog)

        # 播放控制按钮：保持一行
        self.music_play_btn = PushButton("播放")
        self.music_pause_btn = PushButton("暂停")
        self.music_stop_btn = PushButton("从头播放")

        control_buttons = [
            self.music_play_btn,
            self.music_pause_btn,
            self.music_stop_btn,
        ]

        for btn in control_buttons:
            btn.setFixedHeight(30)
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        control_layout = QHBoxLayout()
        control_layout.setContentsMargins(0, 0, 0, 0)
        control_layout.setSpacing(6)
        control_layout.addWidget(self.music_play_btn, 1)
        control_layout.addWidget(self.music_pause_btn, 1)
        control_layout.addWidget(self.music_stop_btn, 1)

        layout.addWidget(title, alignment=Qt.AlignCenter)
        # layout.addWidget(subtitle)
        layout.addWidget(music_type_widget)
        layout.addLayout(control_layout)
        layout.addLayout(status_layout)

        # 初始化按钮颜色
        self._apply_music_button_styles()

        return card
    
    def _apply_music_button_styles(self, is_dark=None):
        """
        为右侧音乐控制按钮设置分组颜色。

        音乐选择按钮：一组颜色
        播放控制按钮：另一组颜色
        """

        if is_dark is None:
            try:
                from qfluentwidgets import isDarkTheme
                is_dark = isDarkTheme()
            except Exception:
                is_dark = False

        if is_dark:
            # 深色模式
            music_qss = """
            QPushButton {
                background-color: #123A3A;
                color: #E6FFFF;
                border: 1px solid #00A6A6;
                border-radius: 8px;
                font-weight: 600;
                padding: 3px 8px;
            }
            QPushButton:hover {
                background-color: #164B4B;
                border: 1px solid #17C3C3;
            }
            QPushButton:pressed {
                background-color: #0D2E2E;
            }
            """

            control_qss = """
            QPushButton {
                background-color: #24324F;
                color: #EEF4FF;
                border: 1px solid #4C7DFF;
                border-radius: 8px;
                font-weight: 600;
                padding: 3px 8px;
            }
            QPushButton:hover {
                background-color: #2B3D63;
                border: 1px solid #6C95FF;
            }
            QPushButton:pressed {
                background-color: #1C2942;
            }
            """

        else:
            # 浅色模式
            music_qss = """
            QPushButton {
                background-color: #E6FAFA;
                color: #006D6D;
                border: 1px solid #00A6A6;
                border-radius: 8px;
                font-weight: 600;
                padding: 3px 8px;
            }
            QPushButton:hover {
                background-color: #D0F3F3;
                border: 1px solid #008F8F;
            }
            QPushButton:pressed {
                background-color: #B9EAEA;
            }
            """

            control_qss = """
            QPushButton {
                background-color: #EAF1FF;
                color: #174EA6;
                border: 1px solid #1769E0;
                border-radius: 8px;
                font-weight: 600;
                padding: 3px 8px;
            }
            QPushButton:hover {
                background-color: #DCE9FF;
                border: 1px solid #0F5BC7;
            }
            QPushButton:pressed {
                background-color: #C9DBFF;
            }
            """

        music_buttons = [
            getattr(self, "attention_music_btn", None),
            getattr(self, "meditation_music_btn", None),
            getattr(self, "emotion_music_btn", None),
            getattr(self, "breathing_music_btn", None),
        ]

        control_buttons = [
            getattr(self, "music_play_btn", None),
            getattr(self, "music_pause_btn", None),
            getattr(self, "music_stop_btn", None),
        ]

        for btn in music_buttons:
            if btn is not None:
                btn.setStyleSheet(music_qss)

        for btn in control_buttons:
            if btn is not None:
                btn.setStyleSheet(control_qss)
    
    def open_breathing_dialog(self):
        dialog = BreathingDialog(self)
        dialog.apply_theme()
        dialog.exec_()

    def _create_right_panel(self):
        # 右侧栏内容较多，不能让外层垂直布局硬压缩顶部音乐卡片。
        # 用 QScrollArea 承载内容：窗口高度不够时允许滚动，而不是把按钮挤在一起。
        scroll = QScrollArea()
        scroll.setObjectName("rightPanelScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(350)
        # 让 viewport 透明，颜色由 QMainWindow 背景决定
        scroll.setStyleSheet("""
            QScrollArea#rightPanelScroll {
                background: transparent;
                border: none;
            }
            QScrollArea#rightPanelScroll > QWidget > QWidget {
                background: transparent;
            }
        """)

        panel = QWidget()
        panel.setObjectName("rightPanelInner")
        panel.setMinimumWidth(330)
        # 透明背景，让 QMainWindow 的主题色透出来
        panel.setAttribute(Qt.WA_StyledBackground, True)
        panel.setStyleSheet(
            "QWidget#rightPanelInner { background: transparent; }"
        )

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.attention_card = MetricCard("注意力")
        self.meditation_card = MetricCard("冥想值")
        self.emotion_card = MetricCard("情绪值")
        self.phase_value_card = MetricCard("相位", "°")
        
        self.show_metric_trend_btn = PrimaryPushButton("查看脑状态趋势")
        self.show_metric_trend_btn.setFixedHeight(36)
        self.show_metric_trend_btn.clicked.connect(self.show_metric_trend_dialog)

        info_card = CardWidget()
        info_layout = QVBoxLayout(info_card)
        info_layout.setContentsMargins(18, 16, 18, 18)
        info_layout.setSpacing(8)

        info_layout.addWidget(SubtitleLabel("状态说明"))

        info_text = CaptionLabel(
            "当前版本完成 UI 与算法分离。\n\n"
            "UI 文件不再包含具体脑电指标计算逻辑。\n\n"
            "后续只需要修改 algorithm/eeg_algorithm.py 即可。"
        )
        info_text.setWordWrap(True)
        info_text.setStyleSheet("color: #69707d;")
        info_layout.addWidget(info_text)
        
        self.intervention_card = self._create_intervention_card()
        
        self.view_iaf_btn = PushButton("查看个性化 α 频率跟踪（IAF）")
        self.end_intervention_btn = PushButton("结束干预并查看效果")
        
        self.signal_quality_card = MetricCard("信号质量")

        layout.addWidget(self.intervention_card)
        
        layout.addWidget(self.signal_quality_card)
        layout.addWidget(self.attention_card)
        layout.addWidget(self.meditation_card)
        layout.addWidget(self.emotion_card)
        layout.addWidget(self.phase_value_card)
        # TODO 显示注意力趋势 如果不要这个功能直接注释掉下一行即可
        layout.addWidget(self.show_metric_trend_btn)
        # layout.addWidget(info_card)
        
        layout.addWidget(self.view_iaf_btn)
        layout.addWidget(self.end_intervention_btn)
        
        layout.addStretch()

        scroll.setWidget(panel)
        return scroll
    
    def _style_combo_box(self, combo):
        combo.setMinimumWidth(280)
        combo.setFixedHeight(28)
        combo.setMaxVisibleItems(8)
        
    def show_metric_trend_dialog(self):
        if not hasattr(self, "metric_trend_dialog") or self.metric_trend_dialog is None:
            self.metric_trend_dialog = MetricTrendDialog(self)

        self.metric_trend_dialog.apply_theme()

        self.metric_trend_dialog.show()
        self.metric_trend_dialog.raise_()
        self.metric_trend_dialog.activateWindow()

        self.update_metric_curves()
    
    # =========================================================
    # 界面主题调整
    # =========================================================
    def _connect_theme_controls(self):
        if hasattr(self, "theme_combo"):
            self.theme_combo.currentTextChanged.connect(self.on_theme_changed)

        if hasattr(self, "theme_color_combo"):
            self.theme_color_combo.currentTextChanged.connect(self.on_theme_color_changed)
    
    def on_theme_changed(self, theme_text):
        self.current_theme_mode = theme_text
        self.settings.setValue("theme_mode", theme_text)
        self.apply_app_theme(self.current_theme_mode, self.current_theme_color)


    def on_theme_color_changed(self, color_text):
        self.current_theme_color = color_text
        self.settings.setValue("theme_color", color_text)
        self.apply_app_theme(self.current_theme_mode, self.current_theme_color)
    
    def apply_app_theme(self, theme_mode="浅色", theme_color="青色"):
        """
        统一切换：
            1. qfluentwidgets 浅色/深色主题
            2. Fluent 主题强调色
            3. 主窗口背景色
            4. pyqtgraph 图表背景、坐标轴、网格
        """

        # -----------------------------
        # 1. qfluentwidgets 主题模式
        # -----------------------------
        if theme_mode == "深色":
            setTheme(Theme.DARK)
            is_dark = True
        elif theme_mode == "跟随系统":
            setTheme(Theme.AUTO)
            # AUTO 模式下，qfluentwidgets 会跟随系统主题，isDarkTheme() 返回的就是
            # 当前系统的真实明暗。必须据此设置 is_dark，否则系统是深色时，控件跟着
            # 变深、而这里的手动样式仍按浅色处理，导致半深半浅、文字看不清。
            from qfluentwidgets import isDarkTheme
            is_dark = isDarkTheme()
        else:
            setTheme(Theme.LIGHT)
            is_dark = False

        # -----------------------------
        # 2. 主题强调色
        # -----------------------------
        color_map = {
            "青色": "#00A6A6",
            "蓝色": "#1769E0",
            "紫色": "#7B61FF",
            "绿色": "#2F9E44",
            "橙色": "#F08C00",
            "红色": "#E03131",
        }

        accent_color = color_map.get(theme_color, "#00A6A6")
        setThemeColor(accent_color)

        # -----------------------------
        # 3. 主窗口和普通控件背景
        # -----------------------------
        if is_dark:
            window_bg = "#111318"
            card_bg = "#1b1d23"
            text_color = "#f1f3f5"
            sub_text_color = "#a6adb8"
            plot_bg = "#15171c"
            axis_color = "#d0d4dc"
            grid_alpha = 0.18
        else:
            window_bg = "#f5f7fb"
            card_bg = "#ffffff"
            text_color = "#1f2329"
            sub_text_color = "#69707d"
            plot_bg = "#ffffff"
            axis_color = "#4b5563"
            grid_alpha = 0.22

        self.setStyleSheet(f"""
            QMainWindow {{
                background-color: {window_bg};
                font-family: "Times New Roman", "Microsoft YaHei", "SimSun";
            }}

            QWidget {{
                font-family: "Times New Roman", "Microsoft YaHei", "SimSun";
                font-size: 14px;
                color: {text_color};
            }}

            QLabel {{
                color: {text_color};
                font-family: "Times New Roman", "Microsoft YaHei", "SimSun";
            }}

            /* 右侧指标卡片中的大号数值文本：随主题变色 */
            QLabel#metricValueLabel {{
                color: {text_color};
                font-size: 20px;
                font-weight: 700;
                background: transparent;
            }}

            QFrame {{
                background-color: transparent;
            }}

            /* 右侧栏 ScrollArea 透明，背景跟随 QMainWindow */
            QScrollArea#rightPanelScroll {{
                background: transparent;
                border: none;
            }}
            QScrollArea#rightPanelScroll > QWidget {{
                background: transparent;
            }}
            QWidget#rightPanelInner {{
                background: transparent;
            }}
        """)

        # -----------------------------
        # 4. 更新 pyqtgraph 颜色
        # -----------------------------
        self.apply_plot_theme(
            is_dark=is_dark,
            plot_bg=plot_bg,
            axis_color=axis_color,
            grid_alpha=grid_alpha,
        )
        
        self._apply_music_button_styles(is_dark=is_dark)
        
        self.refresh_child_dialog_themes()
    
    # TODO 此处尤其注意！！！ 注意只会刷新dialog_names里的界面！
    def refresh_child_dialog_themes(self):
        """
        主界面主题切换后，同步刷新所有已经创建的子界面主题。
        """
        dialog_names = [
            "music_dialog",
            "iaf_dialog",
            "phase_evaluation_dialog",
            "intervention_effect_dialog",
            "session_report_dialog",
            "metric_trend_dialog",
        ]

        for name in dialog_names:
            dlg = getattr(self, name, None)
            if dlg is not None:
                try:
                    if hasattr(dlg, "apply_theme"):
                        dlg.apply_theme()
                except Exception as e:
                    print(f"刷新子界面主题失败: {name}, {e}")
    
    def apply_plot_theme(self, is_dark=False, plot_bg="#ffffff", axis_color="#4b5563", grid_alpha=0.22):
        """
        同步更新所有 pyqtgraph 图表颜色。
        """

        plots = []

        if hasattr(self, "eeg_plots"):
            plots.extend(self.eeg_plots)

        if hasattr(self, "phase_plot"):
            plots.append(self.phase_plot)

        if hasattr(self, "metric_plot"):
            plots.append(self.metric_plot)

        # 如果弹窗已经打开，也同步更新
        if hasattr(self, "iaf_dialog") and self.iaf_dialog is not None:
            if hasattr(self.iaf_dialog, "plot"):
                plots.append(self.iaf_dialog.plot)

        if hasattr(self, "metric_trend_dialog") and self.metric_trend_dialog is not None:
            if hasattr(self.metric_trend_dialog, "plot"):
                plots.append(self.metric_trend_dialog.plot)

        tick_font = QFont("Times New Roman", 9)

        for plot in plots:
            plot.setBackground(plot_bg)

            for axis_name in ["left", "bottom"]:
                axis = plot.getAxis(axis_name)
                axis.setTextPen(axis_color)
                axis.setPen(axis_color)
                axis.setTickFont(tick_font)

            plot.showGrid(x=True, y=True, alpha=grid_alpha)

    # =========================================================
    # 图表初始化
    # =========================================================

    def _init_plot_items(self):
        pg.setConfigOptions(antialias=True)

        # EEG plot
        # TODO 单图逐个绘制版本
        # self.eeg_plot = self.eeg_card.get_plot()
        # self.eeg_plot.setLabel("left", "Amplitude + Offset", units="μV")
        # self.eeg_plot.setLabel("bottom", "Time", units="s")
        # self.eeg_plot.setYRange(-260, 260)
        # self.eeg_plot.setXRange(-self.display_seconds, 0)
        # self.eeg_plot.addLegend(offset=(10, 10))

        # self.eeg_curves = []

        # colors = ["#1769e0", "#00a6d6", "#7b61ff", "#ff8c1a"]

        # for ch, color in zip(CHANNELS, colors):
        #     curve = self.eeg_plot.plot(
        #         pen=pg.mkPen(color=color, width=1.6),
        #         name=ch,
        #     )
        #     self.eeg_curves.append(curve)
        
        # EEG 四通道独立横图
        self.eeg_plots = self.eeg_card.get_plots()
        self.eeg_curves = []

        for plot in self.eeg_plots:
            self.eeg_curves.append(plot.curve)

        # Metric plot
        self.metric_plot = self.metric_card.get_plot()
        self.metric_plot.setLabel("left", "Score", units="0-100")
        # TODO 显示秒数 但这样会导致界面波形显示不那么全面
        # self.metric_plot.setLabel("bottom", "Time", units="s")
        self.metric_plot.setYRange(0, 100)
        self.metric_plot.setXRange(-60, 0)
        self.metric_plot.addLegend(offset=(10, 10))

        self.attention_curve = self.metric_plot.plot(
            pen=pg.mkPen(color="#e03131", width=2.2),
            name="Attention",
        )

        self.meditation_curve = self.metric_plot.plot(
            pen=pg.mkPen(color="#2f9e44", width=2.2),
            name="Meditation",
        )

        self.emotion_curve = self.metric_plot.plot(
            pen=pg.mkPen(color="#1971c2", width=2.2),
            name="Emotion",
        )

        # Phase plot
        self.phase_plot = self.phase_card.get_plot()
        self.phase_plot.setLabel("left", "Phase", units="degree")
        # self.phase_plot.setLabel("bottom", "Time", units="s")
        self.phase_plot.setYRange(-180, 180)
        self.phase_plot.setXRange(-PHASE_DISPLAY_SECONDS, 0)
        self.phase_plot.addLegend(offset=(10, 10))

        # 目标相位 0° 的 ±20° 合理范围色带。
        # 这只影响主界面下方 Alpha 相位趋势图的显示，不改变真实触发算法。
        # mkBrush 的第 4 个参数是透明度 alpha：0 全透明，255 不透明。
        # 原值 38 过浅，这里提高到 90，使 Alpha 相位趋势带更明显。
        self.phase_hit_band = pg.LinearRegionItem(
            values=(-PHASE_HIT_BAND_DEG, PHASE_HIT_BAND_DEG),
            orientation="horizontal",
            movable=False,
            brush=pg.mkBrush(126, 207, 151, 90),
        )
        self.phase_hit_band.setZValue(-10)
        try:
            self.phase_hit_band.lines[0].setPen(pg.mkPen(126, 207, 151, 150, width=1.2))
            self.phase_hit_band.lines[1].setPen(pg.mkPen(126, 207, 151, 150, width=1.2))
        except Exception:
            pass
        self.phase_plot.addItem(self.phase_hit_band)

        self.phase_zero_line = pg.InfiniteLine(
            pos=0,
            angle=0,
            pen=pg.mkPen(80, 80, 80, 100, width=1),
            movable=False,
        )
        self.phase_zero_line.setZValue(-5)
        self.phase_plot.addItem(self.phase_zero_line)

        self.phase_curve = self.phase_plot.plot(
            pen=pg.mkPen(color="#7950f2", width=2.2),
            name="Alpha Phase",
        )
        
        self.phase_trigger_scatter = pg.ScatterPlotItem(
            size=10,
            brush=pg.mkBrush("#e03131"),
            pen=pg.mkPen("#ffffff", width=1),
            name="Trigger",
        )

        self.phase_plot.addItem(self.phase_trigger_scatter)

    def add_phase_trigger_marker(self, event):
        """
        在相位趋势图中添加触发标记。
        event 来自 PhaseTriggerDetector。
        """

        if event is None:
            return

        event_time = event.get("time", None)
        phase_deg = event.get("phase_deg", None)

        if event_time is None or phase_deg is None:
            return

        # 统一用 metric_start_time 作为显示横轴零点
        if hasattr(self, "metric_start_time") and self.metric_start_time is not None:
            # 如果 event_time 是采集内时间，不是 wall time，则不用减 metric_start_time
            # 这里建议 event["time"] 使用 estimator 的 current_time，即采集时间
            t_display = float(event_time)
        else:
            t_display = float(event_time)

        self.trigger_time_history.append(t_display)
        self.trigger_phase_history.append(float(phase_deg))

        self.update_phase_trigger_markers()
    
    def update_phase_trigger_markers(self):
        if not hasattr(self, "phase_trigger_scatter"):
            return

        if len(self.trigger_time_history) == 0:
            self.phase_trigger_scatter.setData([], [])
            return

        if len(self.metric_time) > 0:
            t_ref = float(self.metric_time[-1])
        else:
            t_ref = float(self.trigger_time_history[-1])

        t = np.asarray(self.trigger_time_history, dtype=float)
        y = np.asarray(self.trigger_phase_history, dtype=float)

        x = t - t_ref

        # 只显示最近 10 秒
        mask = x >= -PHASE_DISPLAY_SECONDS

        self.phase_trigger_scatter.setData(
            x=x[mask],
            y=y[mask],
        )
    
    # =========================================================
    # 定时器
    # =========================================================

    def _init_timer(self):
        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self.update_ui)
        self.ui_timer.start(20)

        self.algorithm_timer = QTimer(self)
        self.algorithm_timer.timeout.connect(self.update_algorithm_result)
        self.algorithm_timer.start(100)

    def on_device_type_changed(self, text):
        is_serial = "串口" in text or "Serial" in text
        self.serial_port_input.setVisible(is_serial)
        if is_serial:
            self.serial_port_input.setFocus()

    # =========================================================
    # 设备控制：当前只保留 UI 状态
    # =========================================================

    def connect_device(self):
        self.connected = True

        self.device_status_pill.set_status("已连接", "#2f9e44")

        self.connect_btn.setEnabled(False)
        self.disconnect_btn.setEnabled(True)
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.device_combo.setEnabled(False)

        InfoBar.success(
            title="设备已连接",
            content="当前只更新 UI 状态，真实蓝牙连接可后续接入 backThreads.py。",
            orient=Qt.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP_RIGHT,
            duration=2500,
            parent=self,
        )

    def disconnect_device(self):
        if self.collecting:
            self.stop_collecting()

        self.connected = False

        self.device_status_pill.set_status("未连接", "#8a8f98")
        self.collect_status_pill.set_status("未采集", "#8a8f98")

        self.connect_btn.setEnabled(True)
        self.disconnect_btn.setEnabled(False)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.device_combo.setEnabled(True)

    def start_collecting(self):
        if not self.connected:
            return

        self.collecting = True
        self.start_time = time.time()

        self.collect_status_pill.set_status("采集中", "#1769e0")

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.disconnect_btn.setEnabled(False)

    def stop_collecting(self):
        self.collecting = False

        self.collect_status_pill.set_status("未采集", "#8a8f98")

        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.disconnect_btn.setEnabled(True)

    # =========================================================
    # 算法配置更新
    # =========================================================

    def on_algorithm_changed(self):
        self.algorithm_manager.update_methods(
            attention_method=self.attention_algo_combo.currentText(),
            meditation_method=self.meditation_algo_combo.currentText(),
            emotion_method=self.emotion_algo_combo.currentText(),
            phase_method=self.phase_algo_combo.currentText(),
        )
        
        # self.reset_metric_histories()
        
        if self.collecting:
            # TODO 千万不要调用 self.algorithm_manager.reset_stream_states()
            self.update_algorithm_result()

    # =========================================================
    # 数据入口
    # =========================================================

    def append_eeg_batch(self, batch):
        """
        真实蓝牙线程或模拟数据线程都应调用这个接口。

        batch.shape = [n_samples, 4]
        通道顺序：A1, C3, C4, A2
        """

        if batch is None:
            return []

        batch = np.asarray(batch, dtype=float)

        if batch.ndim != 2 or batch.shape[1] != 4:
            return []

        self.eeg_buffer = np.vstack([self.eeg_buffer, batch])

        if len(self.eeg_buffer) > self.max_samples:
            self.eeg_buffer = self.eeg_buffer[-self.max_samples:]

        trigger_events = []

        if hasattr(self, "algorithm_manager"):
            trigger_events = self.algorithm_manager.update_stream(batch)
        
        if (
            hasattr(self, "recorder")
            and self.recorder is not None
            and getattr(self.recorder, "is_recording", False)
        ):
            t_sec = 0.0
            if self.start_time is not None:
                t_sec = time.time() - self.start_time

            self.recorder.write_raw_batch(
                batch=batch,
                current_time_sec=t_sec,
                source=getattr(self, "data_source", "unknown"),
    )

        return trigger_events
    

    # =========================================================
    # UI 刷新
    # =========================================================

    def update_ui(self):
        self.update_header()
        self.update_eeg_plot()
        self.update_metric_curves()

    def update_header(self):
        self.cache_label.setText(f"缓存：{len(self.eeg_buffer)} 点")

        if self.collecting and self.start_time is not None:
            elapsed = int(time.time() - self.start_time)
            mm = elapsed // 60
            ss = elapsed % 60
            self.runtime_label.setText(f"运行时间：{mm:02d}:{ss:02d}")

    # def update_eeg_plot(self):
    #     if len(self.eeg_buffer) == 0:
    #         return

    #     data = self.eeg_buffer
    #     n = len(data)

    #     x = np.arange(n) / self.fs
    #     x = x - x[-1]

    #     offsets = np.array([150.0, 50.0, -50.0, -150.0])

    #     for ch in range(4):
    #         self.eeg_curves[ch].setData(x, data[:, ch] + offsets[ch])

    #     self.eeg_plot.setXRange(-self.display_seconds, 0)
    
    def update_eeg_plot(self):
        if len(self.eeg_buffer) == 0:
            return

        data = self.eeg_buffer
        n = len(data)

        x = np.arange(n) / self.fs
        x = x - x[-1]

        for ch in range(4):
            y = data[:, ch]

            self.eeg_curves[ch].setData(x, y)
            self.eeg_plots[ch].setXRange(-self.display_seconds, 0)

            # 可选：动态调整每个通道的纵轴范围
            if len(y) > 10:
                peak = np.nanmax(np.abs(y))
                if peak < 20:
                    peak = 20
                if peak > 500:
                    peak = 500

                margin = peak * 1.2
                self.eeg_plots[ch].setYRange(-margin, margin)

    # =========================================================
    # 算法结果刷新
    # =========================================================

    def update_algorithm_result(self):
        """
        UI 层只调用算法管理器，不写具体算法。
        """

        if not self.collecting:
            return

        results = self.algorithm_manager.compute_all(self.eeg_buffer)

        self.update_metric_display(
            attention=results.get("attention"),
            attention_level=results.get("attention_level"),

            meditation=results.get("meditation"),
            meditation_level=results.get("meditation_level"),

            emotion=results.get("emotion"),
            emotion_level=results.get("emotion_level"),

            arousal_va=results.get("arousal_va"),
            arousal_va_level=results.get("arousal_va_level"),

            valence_faa=results.get("valence_faa"),
            valence_faa_level=results.get("valence_faa_level"),

            phase=results.get("phase"),
            phase_f_alpha=results.get("phase_f_alpha"),
            phase_amp=results.get("phase_amp"),

            signal_quality_score=results.get("signal_quality_score"),
            signal_quality_level=results.get("signal_quality_level"),
        )

    def update_metric_display(
        self,
        attention=None,
        attention_level=None,
        
        meditation=None,
        meditation_level=None,
        
        emotion=None,
        emotion_level=None,
        
        arousal_va=None,
        arousal_va_level=None,
        
        valence_faa=None,
        valence_faa_level=None,
        
        phase=None,
        phase_f_alpha=None,
        phase_amp=None,
        
        signal_quality_score=None,
        signal_quality_level=None,
    ):
        if all(v is None for v in [
            attention,
            meditation,
            emotion,
            arousal_va,
            valence_faa,
            phase,
            phase_f_alpha,
            phase_amp,
            signal_quality_score,
        ]):
            return

        t_now = 0.0

        if hasattr(self, "metric_start_time") and self.metric_start_time is not None:
            t_now = time.time() - self.metric_start_time
        elif self.start_time is not None:
            t_now = time.time() - self.start_time

        self.metric_time.append(t_now)

        self.attention_history.append(attention if attention is not None else np.nan)
        self.meditation_history.append(meditation if meditation is not None else np.nan)
        self.emotion_history.append(emotion if emotion is not None else np.nan)

        if hasattr(self, "arousal_history"):
            self.arousal_history.append(arousal_va if arousal_va is not None else np.nan)

        if hasattr(self, "valence_history"):
            self.valence_history.append(valence_faa if valence_faa is not None else np.nan)

        self.phase_history.append(phase if phase is not None else np.nan)

        self.attention_card.set_value(attention)
        self.meditation_card.set_value(meditation)

        # if hasattr(self, "emotion_card"):
        #     self.emotion_card.set_value(emotion)

        # if hasattr(self, "arousal_card"):
        #     self.arousal_card.set_value(arousal_va)

        # if hasattr(self, "valence_card"):
        #     self.valence_card.set_value(valence_faa)

        if hasattr(self, "phase_value_card"):
            self.phase_value_card.set_value(phase)

        # if hasattr(self, "alpha_freq_card"):
        #     self.alpha_freq_card.set_value(phase_f_alpha)

        # if hasattr(self, "alpha_amp_card"):
        #     self.alpha_amp_card.set_value(phase_amp)
        
        # TODO 优化为展示分级（分数）类型
        if hasattr(self, "attention_card"):
            self.attention_card.set_score_level(attention, attention_level)

        if hasattr(self, "meditation_card"):
            self.meditation_card.set_score_level(meditation, meditation_level)

        if hasattr(self, "emotion_card"):
            self.emotion_card.set_score_level(emotion, emotion_level)
            
        if hasattr(self, "arousal_card"):
            self.arousal_card.set_score_level(arousal_va, arousal_va_level)

        if hasattr(self, "valence_card"):
            self.valence_card.set_score_level(valence_faa, valence_faa_level)
        
        
        if phase_f_alpha is not None:
            self.iaf_time_history.append(t_now)
            self.iaf_history.append(phase_f_alpha)
        else:
            self.iaf_time_history.append(t_now)
            self.iaf_history.append(np.nan)
            
        if self.iaf_dialog is not None and self.iaf_dialog.isVisible():
            t = np.asarray(self.iaf_time_history, dtype=float)
            f = np.asarray(self.iaf_history, dtype=float)
            self.iaf_dialog.update_curve(t, f)
        
        # TODO 调试检验为何信号质量不刷新 排除初始化顺序问题
        # print("has signal_quality_card:", hasattr(self, "signal_quality_card"))
        # print("signal_quality_score:", signal_quality_score)
        # print("signal_quality_level:", signal_quality_level)
        if hasattr(self, "signal_quality_card"):
            if signal_quality_score is None:
                self.signal_quality_card.set_text_value("— —", progress_value=0)
            else:
                level = signal_quality_level if signal_quality_level is not None else "未知"
                self.signal_quality_card.set_text_value(
                    f"{level} ({signal_quality_score:.0f})",
                    progress_value=signal_quality_score,
                )
        
        if hasattr(self, "recorder") and self.recorder is not None:
            self.recorder.write_metrics(
                time_sec=t_now,

                attention=attention,
                attention_level=attention_level,

                meditation=meditation,
                meditation_level=meditation_level,

                emotion=emotion,
                emotion_level=emotion_level,

                arousal_va=arousal_va,
                arousal_va_level=arousal_va_level,

                valence_faa=valence_faa,
                valence_faa_level=valence_faa_level,

                phase_deg=phase,
                alpha_freq_hz=phase_f_alpha,

                signal_quality_score=signal_quality_score,
                signal_quality_level=signal_quality_level,
            )

    def update_metric_curves(self):
        if len(self.metric_time) == 0:
            return

        t = np.asarray(self.metric_time, dtype=float)
        x = t - t[-1]

        attention = np.asarray(self.attention_history, dtype=float)
        meditation = np.asarray(self.meditation_history, dtype=float)
        emotion = np.asarray(self.emotion_history, dtype=float)
        arousal = np.asarray(self.arousal_history, dtype=float)
        valence = np.asarray(self.valence_history, dtype=float)
        phase = np.asarray(self.phase_history, dtype=float)

        # 主界面只更新相位曲线
        if hasattr(self, "phase_curve"):
            self.phase_curve.setData(x, phase)
            self.phase_plot.setXRange(-PHASE_DISPLAY_SECONDS, 0)
        self.update_phase_trigger_markers()

        # 弹窗显示脑状态趋势
        if (
            hasattr(self, "metric_trend_dialog")
            and self.metric_trend_dialog is not None
            and self.metric_trend_dialog.isVisible()
        ):
            self.metric_trend_dialog.update_curves(
                t,
                attention,
                meditation,
                emotion,
                arousal,
                valence,
            )

    # =========================================================
    # 关闭
    # =========================================================

    def closeEvent(self, event):
        try:
            if hasattr(self, "sim_timer"):
                if self.sim_timer.isActive():
                    self.sim_timer.stop()

            if self.bt_thread is not None:
                self.bt_thread.stop_thread()
                self.bt_thread.wait(3000)
                self.bt_thread = None

            if hasattr(self, "noise_player"):
                self.noise_player.close()

            if hasattr(self, "algorithm_manager"):
                self.algorithm_manager.reset_stream_states()

            if hasattr(self, "ui_timer"):
                self.ui_timer.stop()

            if hasattr(self, "algorithm_timer"):
                self.algorithm_timer.stop()

        except Exception as e:
            print("关闭窗口时发生错误：", e)

        event.accept()

# 运行逻辑
# =========================================================
    # 模式 1：BLE 真实设备
# =========================================================
# 选择 BLE 设备
#     ↓
# 连接设备
#     ↓
# 扫描并连接 NeuroSDK 设备
#     ↓
# 开始采集
#     ↓
# bt_thread.data_ready.emit(batch)
#     ↓
# append_eeg_batch(batch)

# =========================================================
    # 模式 2：模拟 EEG 设备
# =========================================================
# 选择 模拟 EEG 设备
#     ↓
# 连接设备
#     ↓
# 开始采集
#     ↓
# sim_timer 每 20 ms 生成 batch
#     ↓
# append_eeg_batch(batch)

# append_eeg_batch(batch)
#     ↓
# 四通道 EEG 波形刷新
#     ↓
# 指标计算
#     ↓
# 实时相位估计
#     ↓
# α 波峰触发粉红噪声
#     ↓
# 相位趋势图标记触发点
