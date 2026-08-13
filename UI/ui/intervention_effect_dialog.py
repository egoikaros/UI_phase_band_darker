# ui/intervention_effect_dialog.py
# -*- coding: utf-8 -*-

import os
import pandas as pd

from PyQt5.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QTextEdit,
    QDoubleSpinBox,
    QWidget,
    QTabWidget,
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

from ui.base_dialog import ThemeAwareDialog
from ui.theme_utils import apply_matplotlib_theme

from eeg_metrics.intervention_effects import (
    evaluate_intervention_effects,
    result_to_report_payload,
    plot_band_effects,
    plot_metric_trends,
)

from utils.deepseek_reporter import generate_deepseek_report

from PyQt5.QtWidgets import QProgressBar
from utils.deepseek_report_thread import DeepSeekReportThread

# 1. 前后频段能量变化图
# 2. 训练指标趋势图
# 3. 频段变化解释
# 4. DeepSeek 自动报告


class InterventionEffectDialog(ThemeAwareDialog):
    """
    训练效果综合评估界面。
    """

    def __init__(
        self,
        session_dir,
        fs=500,
        parent=None,
    ):
        super().__init__(parent)

        self.session_dir = session_dir
        self.fs = fs
        self.result = None
        self.payload = None
        
        self.report_thread = None

        self.setWindowTitle("训练效果综合评估")
        self.resize(1280, 760)

        self._init_ui()
        self.run_analysis()
        self.apply_theme()

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        title = StrongBodyLabel("训练效果综合评估")
        subtitle = CaptionLabel(
            "基于训练前后频段能量占比、过程指标趋势和自动化报告进行综合分析。"
        )
        subtitle.setObjectName("subTitleLabel")

        root.addWidget(title)
        root.addWidget(subtitle)

        # -----------------------------
        # 控制区
        # -----------------------------
        control_widget = QWidget()
        control_layout = QGridLayout(control_widget)
        control_layout.setContentsMargins(0, 0, 0, 0)
        control_layout.setSpacing(10)

        self.compare_window_spin = QDoubleSpinBox()
        self.compare_window_spin.setRange(0.0, 120.0)
        self.compare_window_spin.setSingleStep(5.0)
        self.compare_window_spin.setValue(0.0)
        self.compare_window_spin.setSuffix(" s")
        self.compare_window_spin.setToolTip("0 表示根据训练时长自动选择。")

        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.5, 30.0)
        self.threshold_spin.setSingleStep(0.5)
        self.threshold_spin.setValue(3.0)
        self.threshold_spin.setSuffix(" pp")
        self.threshold_spin.setToolTip("pp 表示百分点，例如 3 pp 即相对能量占比变化 3 个百分点。")

        self.recompute_btn = PrimaryPushButton("重新计算")
        self.report_btn = PrimaryPushButton("生成自动报告")
        self.close_btn = PushButton("关闭")

        self.recompute_btn.clicked.connect(self.run_analysis)
        self.report_btn.clicked.connect(self.generate_report)
        self.close_btn.clicked.connect(self.close)

        control_layout.addWidget(QLabel("前后对比窗口"), 0, 0)
        control_layout.addWidget(self.compare_window_spin, 0, 1)

        control_layout.addWidget(QLabel("变化判断阈值"), 0, 2)
        control_layout.addWidget(self.threshold_spin, 0, 3)

        control_layout.addWidget(self.recompute_btn, 0, 4)
        control_layout.addWidget(self.report_btn, 0, 5)
        control_layout.addWidget(self.close_btn, 0, 6)

        root.addWidget(control_widget)

        # -----------------------------
        # Tab 区
        # -----------------------------
        self.tabs = QTabWidget()

        self.tab_summary = QWidget()
        self.tab_plots = QWidget()
        self.tab_report = QWidget()

        self.tabs.addTab(self.tab_summary, "频段解释")
        self.tabs.addTab(self.tab_plots, "趋势图")
        self.tabs.addTab(self.tab_report, "自动报告")

        root.addWidget(self.tabs, stretch=1)

        self._init_summary_tab()
        self._init_plots_tab()
        self._init_report_tab()

    def _init_summary_tab(self):
        layout = QVBoxLayout(self.tab_summary)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)

        layout.addWidget(self.summary_text)

    def _init_plots_tab(self):
        layout = QHBoxLayout(self.tab_plots)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(12)

        self.fig_band = Figure(figsize=(6.0, 5.0), dpi=110)
        self.canvas_band = FigureCanvas(self.fig_band)

        self.fig_metric = Figure(figsize=(6.0, 5.0), dpi=110)
        self.canvas_metric = FigureCanvas(self.fig_metric)

        layout.addWidget(self.canvas_band, stretch=1)
        layout.addWidget(self.canvas_metric, stretch=1)

    def _init_report_tab(self):
        layout = QVBoxLayout(self.tab_report)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        self.report_status_label = CaptionLabel("点击“生成自动报告”后，将在此处显示自动化评估报告。")
        self.report_status_label.setObjectName("subTitleLabel")

        self.report_progress = QProgressBar()
        self.report_progress.setRange(0, 100)
        self.report_progress.setValue(0)
        self.report_progress.setTextVisible(False)
        self.report_progress.setFixedHeight(8)
        self.report_progress.hide()

        self.report_text = QTextEdit()
        self.report_text.setReadOnly(False)
        self.report_text.setPlaceholderText("报告生成后将在这里显示。")

        layout.addWidget(self.report_status_label)
        layout.addWidget(self.report_progress)
        layout.addWidget(self.report_text, stretch=1)

    def run_analysis(self):
        if not self.session_dir or not os.path.exists(self.session_dir):
            self.summary_text.setText("错误：session_dir 不存在。")
            return

        compare_window = float(self.compare_window_spin.value())
        if compare_window <= 0:
            compare_window = None

        threshold_pp = float(self.threshold_spin.value())

        try:
            self.result = evaluate_intervention_effects(
                session_dir=self.session_dir,
                fs=self.fs,
                compare_window_sec=compare_window,
                preferred_compare_window_sec=20.0,
                threshold_pp=threshold_pp,
            )

            self.payload = result_to_report_payload(self.result)

            self.update_summary_text()
            self.update_plots()

        except Exception as e:
            self.summary_text.setText(f"综合评估失败：{e}")

            InfoBar.error(
                title="综合评估失败",
                content=str(e),
                orient=0,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=5000,
                parent=self,
            )

    def update_summary_text(self):
        r = self.result
        if r is None:
            return

        lines = []

        lines.append("## 训练效果综合摘要")
        lines.append("")
        lines.append(f"- 本次训练总时长：{r.duration_sec:.1f} s")
        lines.append(f"- 前后对比窗口：{r.compare_window_sec:.1f} s")
        lines.append(f"- 变化判断阈值：±{r.threshold_pp:.1f} 个百分点")
        lines.append("")
        lines.append("## 各频段能量占比变化")
        lines.append("")

        for band in r.pre_band_ratio.keys():
            pre = r.pre_band_ratio[band] * 100
            post = r.post_band_ratio[band] * 100
            delta = r.delta_pp[band]
            direction = r.direction[band]
            interp = r.interpretation[band]

            lines.append(
                f"### {band.upper()}\n"
                f"- 训练前：{pre:.2f}%\n"
                f"- 训练后：{post:.2f}%\n"
                f"- 变化：{delta:+.2f} 个百分点\n"
                f"- 判断：{direction}\n"
                f"- 说明：{interp}\n"
            )

        lines.append("")
        lines.append("## 指标趋势摘要")
        lines.append("")

        metric_summary = r.metric_summary

        if not metric_summary:
            lines.append("未找到 metrics.csv 或指标数据不足。")
        else:
            for name, s in metric_summary.items():
                if not isinstance(s, dict):
                    continue

                if "start_mean" not in s:
                    continue

                lines.append(
                    f"- {name}: 前段均值 {s['start_mean']:.2f}，"
                    f"后段均值 {s['end_mean']:.2f}，"
                    f"变化 {s['delta']:+.2f}，"
                    f"全程均值 {s['mean']:.2f}。"
                )

        lines.append("")
        lines.append("## 解释原则")
        lines.append("")
        lines.append(
            "- Alpha 升高可提示放松相关趋势，但需结合闭眼状态和个体差异判断。\n"
            "- Beta 升高可提示激活或任务参与增强，也可能受到肌电伪迹影响。\n"
            "- Theta/Delta 升高需要结合困倦、低频漂移和运动伪迹进行解释。\n"
            "- Gamma 升高应谨慎解释，通常需要优先排查肌电和环境噪声。\n"
            "- 所有结果均为趋势性反馈，不构成医学诊断。"
        )

        self.summary_text.setMarkdown("\n".join(lines))

    def update_plots(self):
        if self.result is None:
            return

        plot_band_effects(self.result, self.fig_band)
        plot_metric_trends(self.session_dir, self.fig_metric)

        apply_matplotlib_theme(self.fig_band)
        apply_matplotlib_theme(self.fig_metric)

        self.canvas_band.draw()
        self.canvas_metric.draw()

    def generate_report(self):
        if self.payload is None:
            self.run_analysis()

        if self.payload is None:
            return

        # 防止重复点击
        if self.report_thread is not None and self.report_thread.isRunning():
            return

        self.report_btn.setEnabled(False)
        self.report_text.clear()
        self.report_status_label.setText("正在生成自动化评估报告，请稍候。界面仍可正常操作。")

        # 设置为不确定进度条
        self.report_progress.setRange(0, 0)
        self.report_progress.show()

        self.report_thread = DeepSeekReportThread(
            payload=self.payload,
            parent=self,
        )

        self.report_thread.report_finished.connect(self.on_report_finished)
        self.report_thread.report_failed.connect(self.on_report_failed)
        self.report_thread.finished.connect(self.on_report_thread_finished)

        self.report_thread.start()

    def apply_theme(self):
        super().apply_theme()

        if hasattr(self, "fig_band"):
            apply_matplotlib_theme(self.fig_band)

        if hasattr(self, "fig_metric"):
            apply_matplotlib_theme(self.fig_metric)

        if hasattr(self, "canvas_band"):
            self.canvas_band.draw_idle()

        if hasattr(self, "canvas_metric"):
            self.canvas_metric.draw_idle()
    
    
    def on_report_finished(self, report: str):
        self.report_text.setMarkdown(report)
        self.report_status_label.setText("报告生成完成。")

        # 可选：自动保存报告
        try:
            report_path = os.path.join(self.session_dir, "deepseek_intervention_report.md")
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report)
        except Exception:
            pass


    def on_report_failed(self, error_msg: str):
        self.report_status_label.setText("报告生成失败。")
        self.report_text.setPlainText(
            "自动化报告生成失败。\n\n"
            f"错误信息：{error_msg}\n\n"
            "你可以稍后重试，或检查网络连接和 DEEPSEEK_API_KEY 配置。"
        )


    def on_report_thread_finished(self):
        self.report_btn.setEnabled(True)

        self.report_progress.hide()
        self.report_progress.setRange(0, 100)
        self.report_progress.setValue(0)
    
    def closeEvent(self, event):
        try:
            if self.report_thread is not None and self.report_thread.isRunning():
                try:
                    self.report_thread.report_finished.disconnect()
                except Exception:
                    pass

                try:
                    self.report_thread.report_failed.disconnect()
                except Exception:
                    pass
        except Exception:
            pass

        event.accept()