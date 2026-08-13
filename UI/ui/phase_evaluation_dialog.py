# ui/phase_evaluation_dialog.py
# -*- coding: utf-8 -*-
"""
干预相位效果评估对话框（合并版）。

提供两种统计方式，通过顶部 SegmentedWidget 切换：

  [在线统计]
    - 直接读取 triggers.csv 中保存的 phase_deg / phase_error_deg
    - 显示一张大图（两个极坐标子图，由
      eeg_phase.intervention_evaluation.plot_online_trigger_phase_summary 绘制）
    - 反映"算法在触发瞬间认为打到了哪"

  [离线重建]
    - 对 raw_eeg.csv 做离线零相位 (filtfilt) 滤波 + Hilbert 重建 Alpha 相位
    - 在 trigger 时刻取样得到"真实"相位
    - 显示两张图：左极坐标 = 目标 vs 实际，右直方图 = 相位误差分布
    - 反映"算法实际打到了哪"

两种方法对应的输入控件不同，会随 Tab 切换显示/隐藏。
后端函数全部来自 eeg_phase.intervention_evaluation，未做改动。
"""

import os
import numpy as np

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QDoubleSpinBox,
    QComboBox,
    QWidget,
    QStackedWidget,
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from qfluentwidgets import (
    StrongBodyLabel,
    CaptionLabel,
    PrimaryPushButton,
    PushButton,
    InfoBar,
    InfoBarPosition,
)

# SegmentedWidget 在 qfluentwidgets 1.x+ 都有；不存在时回退到 Pivot
try:
    from qfluentwidgets import SegmentedWidget
    _HAS_SEGMENTED = True
except ImportError:
    _HAS_SEGMENTED = False
    try:
        from qfluentwidgets import Pivot as SegmentedWidget  # noqa: F401
    except ImportError:
        SegmentedWidget = None  # 极端情况下也兜底

from eeg_phase.intervention_evaluation import (
    # 在线统计（v7 风格）
    evaluate_online_trigger_phase_from_csv,
    plot_online_trigger_phase_summary,
    # 离线重建（v8 风格）
    evaluate_session_phase,
    plot_target_vs_actual_polar,
    plot_phase_error_distribution,
)

from ui.base_dialog import ThemeAwareDialog
from ui.theme_utils import apply_matplotlib_theme


class PhaseEvaluationDialog(ThemeAwareDialog):
    """
    在线 / 离线 两种相位评估视图合并。
    构造参数与原 v7 / v8 版本完全一致，方便上层无感升级。
    """

    MODE_ONLINE = "online"
    MODE_OFFLINE = "offline"

    def __init__(
        self,
        session_dir,
        fs=500,
        default_channel="C3-A1",
        default_target_phase_deg=0.0,
        parent=None,
    ):
        super().__init__(parent)

        self.session_dir = session_dir
        self.fs = fs
        self.default_channel = default_channel
        self.default_target_phase_deg = default_target_phase_deg

        # 两种结果分别缓存，切换 tab 时无需重新计算
        self.online_result = None
        self.offline_result = None

        # 当前模式
        self._mode = self.MODE_ONLINE

        self.setWindowTitle("干预相位效果评估")
        self.resize(1280, 760)
        self._init_ui()

    # =========================================================
    # UI 构造
    # =========================================================

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        title = StrongBodyLabel("干预相位效果评估")
        self.subtitle_label = CaptionLabel("")  # 由 _refresh_subtitle 填
        self.subtitle_label.setStyleSheet("color: #69707d;")
        self.subtitle_label.setWordWrap(True)

        root.addWidget(title)
        root.addWidget(self.subtitle_label)

        # ---- 顶部切换 ----
        self._build_mode_switcher(root)

        # ---- 不同模式各自的控件容器 ----
        self.control_stack = QStackedWidget()
        self.control_stack.addWidget(self._build_online_controls())   # index 0
        self.control_stack.addWidget(self._build_offline_controls())  # index 1
        root.addWidget(self.control_stack)

        # ---- 结果信息 ----
        self.result_label = QLabel("尚未统计。")
        self.result_label.setStyleSheet("""
            QLabel {
                padding: 8px;
                background-color: #f5f7fb;
                border-radius: 8px;
                font-size: 14px;
            }
        """)
        root.addWidget(self.result_label)

        # ---- 图区：两张图都放在一个 StackedWidget 里切换 ----
        self.fig_stack = QStackedWidget()

        # 在线图：一张 Figure 内部有两个极坐标子图
        self.fig_online = Figure(figsize=(12.0, 5.2), dpi=110)
        self.canvas_online = FigureCanvas(self.fig_online)
        apply_matplotlib_theme(self.fig_online)
        self.fig_stack.addWidget(self.canvas_online)  # index 0

        # 离线图：两张 Figure 并排
        offline_canvas_container = QWidget()
        ofc_layout = QHBoxLayout(offline_canvas_container)
        ofc_layout.setContentsMargins(0, 0, 0, 0)
        ofc_layout.setSpacing(12)

        self.fig_target = Figure(figsize=(6.0, 5.0), dpi=110)
        self.canvas_target = FigureCanvas(self.fig_target)
        apply_matplotlib_theme(self.fig_target)

        self.fig_error = Figure(figsize=(6.0, 5.0), dpi=110)
        self.canvas_error = FigureCanvas(self.fig_error)
        apply_matplotlib_theme(self.fig_error)

        ofc_layout.addWidget(self.canvas_target, stretch=1)
        ofc_layout.addWidget(self.canvas_error, stretch=1)
        self.fig_stack.addWidget(offline_canvas_container)  # index 1

        root.addWidget(self.fig_stack, stretch=1)

        # ---- 初始模式 ----
        self._set_mode(self.MODE_ONLINE, run=True)

    def _build_mode_switcher(self, parent_layout):
        """顶部模式切换控件。优先 SegmentedWidget，缺失时退回两个按钮。"""
        if SegmentedWidget is not None:
            self.mode_switch = SegmentedWidget(self)
            self.mode_switch.addItem(
                routeKey=self.MODE_ONLINE,
                text="在线统计",
                onClick=lambda: self._set_mode(self.MODE_ONLINE, run=True),
            )
            self.mode_switch.addItem(
                routeKey=self.MODE_OFFLINE,
                text="离线重建",
                onClick=lambda: self._set_mode(self.MODE_OFFLINE, run=True),
            )
            self.mode_switch.setCurrentItem(self.MODE_ONLINE)
            parent_layout.addWidget(self.mode_switch)
        else:
            # 极端兜底：两个 push button
            row = QHBoxLayout()
            self.mode_btn_online = PrimaryPushButton("在线统计")
            self.mode_btn_offline = PushButton("离线重建")
            self.mode_btn_online.clicked.connect(
                lambda: self._set_mode(self.MODE_ONLINE, run=True)
            )
            self.mode_btn_offline.clicked.connect(
                lambda: self._set_mode(self.MODE_OFFLINE, run=True)
            )
            row.addWidget(self.mode_btn_online)
            row.addWidget(self.mode_btn_offline)
            row.addStretch(1)
            parent_layout.addLayout(row)

    def _build_online_controls(self):
        """在线统计模式的输入：目标相位、允许误差。"""
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(0, 0, 0, 0)
        g.setSpacing(10)

        self.online_target_spin = QDoubleSpinBox()
        self.online_target_spin.setRange(-180.0, 180.0)
        self.online_target_spin.setSingleStep(5.0)
        self.online_target_spin.setValue(float(self.default_target_phase_deg))
        self.online_target_spin.setSuffix(" °")

        self.online_allowed_spin = QDoubleSpinBox()
        self.online_allowed_spin.setRange(1.0, 180.0)
        self.online_allowed_spin.setSingleStep(5.0)
        self.online_allowed_spin.setValue(20.0)
        self.online_allowed_spin.setSuffix(" °")

        self.online_run_btn = PrimaryPushButton("重新统计")
        self.online_close_btn = PushButton("关闭")
        self.online_run_btn.clicked.connect(self._run_online)
        self.online_close_btn.clicked.connect(self.close)

        g.addWidget(QLabel("目标相位"), 0, 0)
        g.addWidget(self.online_target_spin, 0, 1)
        g.addWidget(QLabel("允许误差"), 0, 2)
        g.addWidget(self.online_allowed_spin, 0, 3)
        g.addWidget(self.online_run_btn, 0, 4)
        g.addWidget(self.online_close_btn, 0, 5)
        g.setColumnStretch(6, 1)

        return w

    def _build_offline_controls(self):
        """离线重建模式的输入：通道、Alpha 频带、滤波方式、目标相位、允许误差。"""
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(0, 0, 0, 0)
        g.setSpacing(10)

        self.offline_channel_combo = QComboBox()
        self.offline_channel_combo.addItems([
            "C3-A1",
            "C4-A2",
            "C3",
            "C4",
            "A1",
            "A2",
        ])
        self.offline_channel_combo.setCurrentText(self.default_channel)

        self.offline_target_spin = QDoubleSpinBox()
        self.offline_target_spin.setRange(-180.0, 180.0)
        self.offline_target_spin.setSingleStep(5.0)
        self.offline_target_spin.setValue(float(self.default_target_phase_deg))
        self.offline_target_spin.setSuffix(" °")

        self.offline_allowed_spin = QDoubleSpinBox()
        self.offline_allowed_spin.setRange(1.0, 180.0)
        self.offline_allowed_spin.setSingleStep(5.0)
        self.offline_allowed_spin.setValue(30.0)
        self.offline_allowed_spin.setSuffix(" °")

        self.offline_band_low_spin = QDoubleSpinBox()
        self.offline_band_low_spin.setRange(1.0, 30.0)
        self.offline_band_low_spin.setSingleStep(0.5)
        self.offline_band_low_spin.setValue(8.0)
        self.offline_band_low_spin.setSuffix(" Hz")

        self.offline_band_high_spin = QDoubleSpinBox()
        self.offline_band_high_spin.setRange(2.0, 45.0)
        self.offline_band_high_spin.setSingleStep(0.5)
        self.offline_band_high_spin.setValue(12.0)
        self.offline_band_high_spin.setSuffix(" Hz")

        self.offline_filter_combo = QComboBox()
        self.offline_filter_combo.addItems(["iir", "fir"])

        self.offline_run_btn = PrimaryPushButton("重新计算评估")
        self.offline_close_btn = PushButton("关闭")
        self.offline_run_btn.clicked.connect(self._run_offline)
        self.offline_close_btn.clicked.connect(self.close)

        g.addWidget(QLabel("评估通道"), 0, 0)
        g.addWidget(self.offline_channel_combo, 0, 1)
        g.addWidget(QLabel("目标相位"), 0, 2)
        g.addWidget(self.offline_target_spin, 0, 3)
        g.addWidget(QLabel("允许误差"), 0, 4)
        g.addWidget(self.offline_allowed_spin, 0, 5)
        g.addWidget(self.offline_run_btn, 0, 6)

        g.addWidget(QLabel("Alpha 下限"), 1, 0)
        g.addWidget(self.offline_band_low_spin, 1, 1)
        g.addWidget(QLabel("Alpha 上限"), 1, 2)
        g.addWidget(self.offline_band_high_spin, 1, 3)
        g.addWidget(QLabel("离线滤波"), 1, 4)
        g.addWidget(self.offline_filter_combo, 1, 5)
        g.addWidget(self.offline_close_btn, 1, 6)

        g.setColumnStretch(7, 1)

        return w

    # =========================================================
    # 模式切换
    # =========================================================

    def _set_mode(self, mode, run=True):
        """切到指定模式：刷新副标题、切换控件栈和绘图栈，并按需立即计算一次。"""
        self._mode = mode
        idx = 0 if mode == self.MODE_ONLINE else 1
        self.control_stack.setCurrentIndex(idx)
        self.fig_stack.setCurrentIndex(idx)
        self._refresh_subtitle()
        if run:
            if mode == self.MODE_ONLINE:
                self._run_online()
            else:
                self._run_offline()

    def _refresh_subtitle(self):
        if self._mode == self.MODE_ONLINE:
            self.subtitle_label.setText(
                "在线统计：直接读取 triggers.csv 中算法在触发瞬间记录的相位，"
                "用于查看主界面红点本身是否按目标相位分布。"
            )
        else:
            self.subtitle_label.setText(
                "离线重建：对 raw_eeg.csv 用零相位滤波重新计算 Alpha 瞬时相位，"
                "再在 trigger 时刻取样，反映触发实际打在的真实相位。"
            )

    # =========================================================
    # 执行
    # =========================================================

    def _check_session(self):
        if not self.session_dir or not os.path.exists(self.session_dir):
            self.result_label.setText("错误：session_dir 不存在，无法统计。")
            return False
        return True

    def _run_online(self):
        if not self._check_session():
            return

        target_phase_deg = float(self.online_target_spin.value())
        allowed_error_deg = float(self.online_allowed_spin.value())

        try:
            self.online_result = evaluate_online_trigger_phase_from_csv(
                session_dir=self.session_dir,
                target_phase_deg=target_phase_deg,
                allowed_error_deg=allowed_error_deg,
            )
            r = self.online_result

            online_mae = float(np.mean(np.abs(r.recorded_phase_error_deg)))
            online_median = float(np.median(np.abs(r.recorded_phase_error_deg)))

            self.result_label.setText(
                f"在线红点统计：触发点 {r.n_triggers} 个，"
                f"±{allowed_error_deg:.0f}°内 {r.n_hits} 个，"
                f"±{allowed_error_deg:.0f}°外 {r.n_misses} 个，"
                f"命中率 {r.hit_rate * 100:.1f}%；"
                f"MAE = {online_mae:.1f}°，"
                f"Median = {online_median:.1f}°。"
            )

            plot_online_trigger_phase_summary(r, fig=self.fig_online)
            self.canvas_online.draw()

        except Exception as e:
            self.result_label.setText(f"在线统计失败：{e}")
            InfoBar.error(
                title="在线统计失败",
                content=str(e),
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=5000,
                parent=self,
            )

    def _run_offline(self):
        if not self._check_session():
            return

        channel = self.offline_channel_combo.currentText()
        target_phase_deg = float(self.offline_target_spin.value())
        allowed_error_deg = float(self.offline_allowed_spin.value())
        band = (
            float(self.offline_band_low_spin.value()),
            float(self.offline_band_high_spin.value()),
        )
        filter_method = self.offline_filter_combo.currentText()

        try:
            self.offline_result = evaluate_session_phase(
                session_dir=self.session_dir,
                fs=self.fs,
                channel=channel,
                band=band,
                target_phase_deg=target_phase_deg,
                allowed_error_deg=allowed_error_deg,
                filter_method=filter_method,
                iir_order=4,
                fir_duration_sec=1.0,
                edge_sec=2.0,
            )
            r = self.offline_result

            self.result_label.setText(
                f"离线评估：触发点 {r.n_triggers} 个，"
                f"命中 {r.n_hits} 个，"
                f"命中率 {r.hit_rate * 100:.1f}%；"
                f"MAE = {r.mean_abs_error_deg:.1f}°，"
                f"RMSE = {r.rmse_error_deg:.1f}°，"
                f"Median = {r.median_abs_error_deg:.1f}°。"
            )

            plot_target_vs_actual_polar(r, fig=self.fig_target)
            plot_phase_error_distribution(r, fig=self.fig_error)
            self.canvas_target.draw()
            self.canvas_error.draw()

        except Exception as e:
            self.result_label.setText(f"离线评估失败：{e}")
            InfoBar.error(
                title="离线评估失败",
                content=str(e),
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=5000,
                parent=self,
            )

    # =========================================================
    # 兼容旧 API：保留 run_evaluation 入口
    # =========================================================

    def run_evaluation(self):
        """老代码可能直接调这个；按当前模式分发。"""
        if self._mode == self.MODE_ONLINE:
            self._run_online()
        else:
            self._run_offline()

    # =========================================================
    # 主题
    # =========================================================

    def apply_theme(self):
        super().apply_theme()
        for fig in (
            getattr(self, "fig_online", None),
            getattr(self, "fig_target", None),
            getattr(self, "fig_error", None),
        ):
            if fig is not None:
                apply_matplotlib_theme(fig)
        for canvas in (
            getattr(self, "canvas_online", None),
            getattr(self, "canvas_target", None),
            getattr(self, "canvas_error", None),
        ):
            if canvas is not None:
                canvas.draw_idle()
