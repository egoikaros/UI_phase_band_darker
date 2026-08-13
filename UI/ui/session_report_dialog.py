# ui/session_report_dialog.py
# -*- coding: utf-8 -*-

"""
统一的会话报告窗口。

把原先两个独立弹窗（PhaseEvaluationDialog + InterventionEffectDialog）
合并成一个带顶部 tab 的窗口，并加入 α-CLAS 指标全集中的新指标。

Tab 结构（对应 PDF 三级仪表盘）：

    Tab 1 · 相位锁定（一级 · 闭环回路）
        - 复用原 PhaseEvaluationDialog 的极坐标图
        - 新增 PLV / Mean / Median / RMSE 误差卡片

    Tab 2 · 频段变化（二级 · α 内源性变化）
        - 原 InterventionEffectDialog 的频段解释 + 趋势图
        - 新增 α 绝对功率 / IAF 稳定性 / FAA / 1/f 卡片

    Tab 3 · ERP 分析（三级 · α 相位因果作用）
        - trough-locked vs peak-locked ERP 波形对比
        - N1 / P2 振幅差异

    Tab 4 · 自动报告
        - 原 DeepSeek 报告生成
"""

import os
import numpy as np
import pandas as pd

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QTextEdit,
    QDoubleSpinBox,
    QWidget,
    QTabWidget,
    QFrame,
    QProgressBar,
    QScrollArea,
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
from ui.theme_utils import apply_matplotlib_theme, get_theme_palette

# 原有后端
from eeg_phase.intervention_evaluation import (
    evaluate_online_trigger_phase_from_csv,
    plot_online_trigger_phase_summary,
)
from eeg_metrics.intervention_effects import (
    evaluate_intervention_effects,
    result_to_report_payload,
    plot_band_effects,
    plot_metric_trends,
)

# 新增后端
from eeg_metrics.alpha_metrics import (
    compute_all_alpha_metrics,
    bundle_to_payload,
)
from eeg_metrics.erp_analysis import (
    compute_phase_locked_erp,
    plot_phase_locked_erp,
    result_to_payload as erp_result_to_payload,
)
from eeg_metrics.itpc import (
    compute_itpc_from_session,
    plot_itpc,
    itpc_result_to_payload,
)

from utils.deepseek_report_thread import DeepSeekReportThread


# =========================================================
# 小组件：指标卡（Title / Value / Status / Description）
# =========================================================

class MetricCard(QFrame):
    """
    简洁的指标展示卡片。颜色根据 level 自动变化。
    level: "good" | "warn" | "bad" | "neutral"

    所有文字色 / 卡片底色都从 get_theme_palette() 取，并且每个 QLabel 都
    显式写死 color。这样深色 / 浅色系统都不会出现“文字色没跟着主题走”导致
    的白底白字 / 黑底黑字问题。切换主题时调用 apply_theme() 即可重新着色。
    """

    LEVEL_COLORS = {
        "good":    "#3aa776",   # 绿
        "warn":    "#d99b3a",   # 橙
        "bad":     "#d96363",   # 红
        "neutral": "#69707d",   # 灰
    }

    def __init__(self, title: str, value: str = "—",
                 status: str = "", description: str = "",
                 level: str = "neutral", parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)
        self.setObjectName("metricCard")

        self._level = level

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        self.title_label = QLabel(title)
        self.value_label = QLabel(value)
        self.status_label = QLabel(status)
        self.desc_label = QLabel(description)
        self.desc_label.setWordWrap(True)

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.status_label)
        layout.addWidget(self.desc_label)

        # 统一按当前主题着色（首次构造时即应用）
        self.apply_theme()

    def update_content(self, value: str = None, status: str = None,
                       description: str = None, level: str = None):
        if value is not None:
            self.value_label.setText(value)
        if status is not None:
            self.status_label.setText(status)
        if description is not None:
            self.desc_label.setText(description)
        if level is not None:
            self._level = level

        # level / 文本变化后，重新着色（保证 status 颜色等同步刷新）
        self.apply_theme()

    def apply_theme(self):
        """根据当前主题（深 / 浅）重新着色整张卡片。"""
        c = get_theme_palette()
        status_color = self.LEVEL_COLORS.get(self._level, self.LEVEL_COLORS["neutral"])

        # 每个 label 都显式带 color —— 不依赖任何继承
        self.title_label.setStyleSheet(
            f"font-size: 12px; color: {c['sub_text']}; background: transparent;"
        )
        self.value_label.setStyleSheet(
            f"font-size: 22px; font-weight: 600; color: {c['text']}; background: transparent;"
        )
        self.status_label.setStyleSheet(
            f"font-size: 12px; font-weight: 600; color: {status_color}; background: transparent;"
        )
        self.desc_label.setStyleSheet(
            f"font-size: 11px; color: {c['muted_text']}; background: transparent;"
        )

        # 卡片底色 / 边框用主题里的纯色，不再用 rgba 透明叠加（透明叠加在不同
        # 底色上观感不可控，是之前看不清的根源之一）
        self.setStyleSheet(f"""
            QFrame#metricCard {{
                background-color: {c['card_bg']};
                border: 1px solid {c['border']};
                border-radius: 10px;
            }}
        """)


def _fmt(value, fmt="{:.2f}", default="—"):
    """安全格式化：NaN / None / inf 都显示为 —"""
    try:
        v = float(value)
        if not np.isfinite(v):
            return default
        return fmt.format(v)
    except (TypeError, ValueError):
        return default


# =========================================================
# 主对话框
# =========================================================

class SessionReportDialog(ThemeAwareDialog):
    """
    会话结束后的统一报告窗口（替代原来同时弹两个 dialog 的做法）。
    """

    def __init__(
        self,
        session_dir,
        fs=500,
        default_target_phase_deg=0.0,
        parent=None,
    ):
        super().__init__(parent)

        self.session_dir = session_dir
        self.fs = float(fs)
        self.default_target_phase_deg = float(default_target_phase_deg)

        # 缓存结果
        self.phase_result = None         # 来自 evaluate_online_trigger_phase_from_csv
        self.band_result = None          # BandEffectResult
        self.alpha_bundle = None         # AlphaMetricsBundle
        self.erp_result = None           # ERPResult
        self.itpc_result = None          # ITPCResult
        self.payload = None              # 给 DeepSeek 报告用

        self.report_thread = None

        self.setWindowTitle("会话报告 · α-CLAS 客观验证")
        self.resize(1320, 820)

        self._init_ui()

        # 启动首次完整分析
        self.run_full_analysis()

        self.apply_theme()

    # ---------- UI 构造 ----------

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(10)

        title = StrongBodyLabel("会话报告 · α-CLAS 客观验证")
        subtitle = CaptionLabel(
            "整合相位锁定 / 频段变化 / ERP 因果分析 / 自动报告。"
        )
        subtitle.setObjectName("subTitleLabel")
        root.addWidget(title)
        root.addWidget(subtitle)

        # ---- 顶部全局控制条 ----
        ctrl = QWidget()
        ctrl_lay = QGridLayout(ctrl)
        ctrl_lay.setContentsMargins(0, 0, 0, 0)
        ctrl_lay.setSpacing(10)

        self.target_phase_spin = QDoubleSpinBox()
        self.target_phase_spin.setRange(-180.0, 180.0)
        self.target_phase_spin.setSingleStep(5.0)
        self.target_phase_spin.setValue(self.default_target_phase_deg)
        self.target_phase_spin.setSuffix(" °")

        self.allowed_error_spin = QDoubleSpinBox()
        self.allowed_error_spin.setRange(1.0, 180.0)
        self.allowed_error_spin.setSingleStep(5.0)
        # 默认有效命中区间：±20°
        self.allowed_error_spin.setValue(20.0)
        self.allowed_error_spin.setSuffix(" °")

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

        self.recompute_btn = PrimaryPushButton("重新计算全部")
        self.close_btn = PushButton("关闭")

        self.recompute_btn.clicked.connect(self.run_full_analysis)
        self.close_btn.clicked.connect(self.close)

        ctrl_lay.addWidget(QLabel("目标相位"),     0, 0)
        ctrl_lay.addWidget(self.target_phase_spin, 0, 1)
        ctrl_lay.addWidget(QLabel("允许误差"),     0, 2)
        ctrl_lay.addWidget(self.allowed_error_spin, 0, 3)
        ctrl_lay.addWidget(QLabel("前后窗口"),     0, 4)
        ctrl_lay.addWidget(self.compare_window_spin, 0, 5)
        ctrl_lay.addWidget(QLabel("变化阈值"),     0, 6)
        ctrl_lay.addWidget(self.threshold_spin,    0, 7)
        ctrl_lay.addWidget(self.recompute_btn,     0, 8)
        ctrl_lay.addWidget(self.close_btn,         0, 9)

        root.addWidget(ctrl)

        # ---- Tab ----
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)   # 视觉上更像网页 tab

        self.tab_phase = QWidget()
        self.tab_band = QWidget()
        self.tab_erp = QWidget()
        self.tab_report = QWidget()

        self.tabs.addTab(self.tab_phase,  "① 相位锁定 (闭环有效性)")
        self.tabs.addTab(self.tab_band,   "② 频段变化 (α 内源变化)")
        self.tabs.addTab(self.tab_erp,    "③ ERP 分析 (因果作用)")
        self.tabs.addTab(self.tab_report, "④ 自动报告")

        root.addWidget(self.tabs, stretch=1)

        self._init_phase_tab()
        self._init_band_tab()
        self._init_erp_tab()
        self._init_report_tab()

    # ---- Tab 1: 相位锁定 ----

    def _init_phase_tab(self):
        layout = QVBoxLayout(self.tab_phase)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        # PLV / 误差 卡片行
        cards_row = QHBoxLayout()
        cards_row.setSpacing(10)

        self.card_plv = MetricCard(
            "PLV (相位锁定值)", "—", "",
            "α-CLAS 第一指标。≥ 0.70 良好；0.50–0.70 可用；< 0.50 建议重新校准。",
        )
        self.card_mean_err = MetricCard(
            "Mean |Phase Error|", "—", "",
            "α 频段平均相位误差。< 25° 良好；25–45° 可用；> 45° 建议重新校准。",
        )
        self.card_median_err = MetricCard(
            "Median |Phase Error|", "—", "",
            "对异常值更稳健，与 MAE 一起看更可信。",
        )
        self.card_rmse = MetricCard(
            "RMSE Phase Error", "—", "",
            "均方根误差。综合反映触发离散度。",
        )
        self.card_hit_rate = MetricCard(
            "Hit Rate", "—", "",
            "落入允许误差窗的触发比例（与上方控制条联动）。",
        )

        for c in [self.card_plv, self.card_mean_err,
                  self.card_median_err, self.card_rmse, self.card_hit_rate]:
            cards_row.addWidget(c, stretch=1)

        layout.addLayout(cards_row)

        # 文字摘要
        self.phase_summary_label = QLabel("尚未统计。")
        self.phase_summary_label.setObjectName("summaryPanel")
        self.phase_summary_label.setWordWrap(True)
        layout.addWidget(self.phase_summary_label)

        # 极坐标图（复用原 plot_online_trigger_phase_summary）
        self.fig_phase = Figure(figsize=(12.0, 5.0), dpi=110)
        self.canvas_phase = FigureCanvas(self.fig_phase)
        apply_matplotlib_theme(self.fig_phase)

        layout.addWidget(self.canvas_phase, stretch=1)

    # ---- Tab 2: 频段变化 + α 内源性变化新指标 ----

    def _init_band_tab(self):
        # 用 scroll，因为内容比较多
        outer = QVBoxLayout(self.tab_band)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        outer.addWidget(scroll)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        # ---- α-CLAS 新指标卡片：α power / IAF / FAA / 1/f ----
        section_label1 = StrongBodyLabel("α-CLAS 内源性变化指标")
        section_caption1 = CaptionLabel(
            "对应 PDF 第二类指标：α power · IAF · FAA · 1/f 斜率。"
            "回答『刺激是否改变了大脑节律』。"
        )
        section_caption1.setObjectName("subTitleLabel")
        layout.addWidget(section_label1)
        layout.addWidget(section_caption1)

        cards_grid = QGridLayout()
        cards_grid.setSpacing(10)

        self.card_alpha_power = MetricCard(
            "α 功率变化",
            "—", "",
            "",
        )
        self.card_iaf_drift = MetricCard(
            "IAF 漂移",
            "—", "",
            "训练前后 α 峰值频率差。短期内 ±0.5 Hz 内为正常。",
        )
        self.card_iaf_stability = MetricCard(
            "IAF 稳定性",
            "—", "",
            "实时 alpha_freq_hz 的标准差。σ < 0.5 Hz 视为稳定。",
        )
        self.card_faa = MetricCard(
            "FAA 不对称性变化",
            "—", "",
            "ln(P_right) - ln(P_left)。向负偏移 = 向积极情绪方向。",
        )
        self.card_one_over_f = MetricCard(
            "1/f 拐点漂移",
            "—", "",
            "兴奋/抑制平衡。指数变大 = 抑制增强、大脑趋于安静。",
        )

        cards_grid.addWidget(self.card_alpha_power,   0, 0)
        cards_grid.addWidget(self.card_iaf_drift,     0, 1)
        cards_grid.addWidget(self.card_iaf_stability, 0, 2)
        cards_grid.addWidget(self.card_faa,           1, 0)
        cards_grid.addWidget(self.card_one_over_f,    1, 1)

        layout.addLayout(cards_grid)

        # ---- 原始频段变化图 ----
        section_label2 = StrongBodyLabel("频段相对能量变化")
        section_label2.setContentsMargins(0, 12, 0, 0)
        layout.addWidget(section_label2)

        plots_row = QHBoxLayout()
        plots_row.setSpacing(10)

        self.fig_band = Figure(figsize=(6.0, 4.5), dpi=110)
        self.canvas_band = FigureCanvas(self.fig_band)

        self.fig_metric = Figure(figsize=(6.0, 4.5), dpi=110)
        self.canvas_metric = FigureCanvas(self.fig_metric)

        plots_row.addWidget(self.canvas_band, stretch=1)
        plots_row.addWidget(self.canvas_metric, stretch=1)

        layout.addLayout(plots_row)

        # ---- 频段解释文本 ----
        section_label3 = StrongBodyLabel("频段解释")
        section_label3.setContentsMargins(0, 8, 0, 0)
        layout.addWidget(section_label3)

        self.band_summary_text = QTextEdit()
        self.band_summary_text.setReadOnly(True)
        self.band_summary_text.setMinimumHeight(200)
        layout.addWidget(self.band_summary_text)

        scroll.setWidget(container)

    # ---- Tab 3: ERP 分析 ----

    def _init_erp_tab(self):
        # 用 scroll：卡片行 + ERP 图 + ITPC 图 内容较高，普通布局会把底部图挤出窗口外，
        # 与 Tab ② 一致改为可滚动容器。
        outer = QVBoxLayout(self.tab_erp)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        outer.addWidget(scroll)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        title_label = StrongBodyLabel(
            "Phase-locked ERP · α-CLAS 因果作用证据"
        )
        caption = CaptionLabel(
            "对应 PDF 第三类指标 8（Harlow 2024 核心方法）："
            "把触发按目标相位分到 trough-locked / peak-locked 组，"
            "对比两组的 N1（80–150ms）和 P2（150–250ms）振幅。"
            "N1 差异 ≥ 15% 是『算法+用户大脑都对了』的标志。"
        )
        caption.setObjectName("subTitleLabel")
        caption.setWordWrap(True)
        layout.addWidget(title_label)
        layout.addWidget(caption)

        # 卡片行
        cards_row = QHBoxLayout()
        cards_row.setSpacing(10)

        self.card_n1_diff = MetricCard(
            "N1 振幅差异",
            "—", "",
            "trough - peak 的相对百分比。Harlow 2024 报告典型 15-25%。",
        )
        self.card_p2_diff = MetricCard(
            "P2 振幅差异",
            "—", "",
            "次要指标，通常比 N1 小。",
        )
        self.card_n_trough = MetricCard(
            "Trough-locked 试次数",
            "—", "",
            "目标相位 |φ| > 90° 的触发数（≥30 较可信）。",
        )
        self.card_n_peak = MetricCard(
            "Peak-locked 试次数",
            "—", "",
            "目标相位 |φ| ≤ 90° 的触发数。",
        )

        self.card_itpc = MetricCard(
            "触发后 ITPC",
            "—", "",
            "跨试次相位一致性（0–1）。统计触发后窗口峰值，"
            "超过 p=0.05 阈值=刺激引起相位锁定响应（因果作用）。",
        )

        for c in [self.card_n1_diff, self.card_p2_diff,
                  self.card_n_trough, self.card_n_peak, self.card_itpc]:
            cards_row.addWidget(c, stretch=1)

        layout.addLayout(cards_row)

        # 结论标签
        self.erp_conclusion_label = QLabel("尚未分析。")
        self.erp_conclusion_label.setObjectName("summaryPanel")
        self.erp_conclusion_label.setWordWrap(True)
        layout.addWidget(self.erp_conclusion_label)

        # ERP 图
        self.fig_erp = Figure(figsize=(12.0, 5.0), dpi=110)
        self.canvas_erp = FigureCanvas(self.fig_erp)
        self.canvas_erp.setMinimumHeight(360)
        apply_matplotlib_theme(self.fig_erp)

        layout.addWidget(self.canvas_erp)

        # ---- ITPC：跨试次相位一致性（与 ERP 波形配套，回答“相位是否被锁定”）----
        itpc_caption = CaptionLabel(
            "ITPC(t) = |(1/N)·Σ exp(i·φₙ(t))|，逐时间点对各 epoch 的瞬时相位求合矢量。"
            "注意 t≈0 附近的高 ITPC 主要来自“按相位选点”本身（≈现有 PLV），不计入因果判断；"
            "真正的证据是触发【之后】ITPC 显著高于触发前基线与 p=0.05 阈值。"
        )
        itpc_caption.setObjectName("subTitleLabel")
        itpc_caption.setWordWrap(True)
        layout.addWidget(itpc_caption)

        self.fig_itpc = Figure(figsize=(12.0, 3.6), dpi=110)
        self.canvas_itpc = FigureCanvas(self.fig_itpc)
        self.canvas_itpc.setMinimumHeight(300)
        apply_matplotlib_theme(self.fig_itpc)

        layout.addWidget(self.canvas_itpc)

        scroll.setWidget(container)

    # ---- Tab 4: 自动报告 ----

    def _init_report_tab(self):
        layout = QVBoxLayout(self.tab_report)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        ctrl_row = QHBoxLayout()
        self.report_btn = PrimaryPushButton("生成 / 重新生成自动报告")
        self.report_btn.clicked.connect(self.generate_report)
        ctrl_row.addWidget(self.report_btn)
        ctrl_row.addStretch()
        layout.addLayout(ctrl_row)

        self.report_status_label = CaptionLabel(
            "点击上方按钮，将根据本会话所有指标生成自动报告。"
        )
        self.report_status_label.setObjectName("subTitleLabel")
        layout.addWidget(self.report_status_label)

        self.report_progress = QProgressBar()
        self.report_progress.setRange(0, 100)
        self.report_progress.setValue(0)
        self.report_progress.setTextVisible(False)
        self.report_progress.setFixedHeight(8)
        self.report_progress.hide()
        layout.addWidget(self.report_progress)

        self.report_text = QTextEdit()
        self.report_text.setReadOnly(False)
        self.report_text.setPlaceholderText("报告生成后将在这里显示。")
        layout.addWidget(self.report_text, stretch=1)

    # =====================================================
    # 计算入口（一次性跑完所有模块）
    # =====================================================

    def run_full_analysis(self):
        if not self.session_dir or not os.path.exists(self.session_dir):
            self.phase_summary_label.setText("错误：session_dir 不存在。")
            return

        # 1. 相位
        self._run_phase_analysis()

        # 2. 频段变化 + α-CLAS 新指标
        self._run_band_analysis()
        self._run_alpha_clas_metrics()

        # 3. ERP
        self._run_erp_analysis()

        # 4. 组装 payload（给 DeepSeek 用）
        self._build_payload()

    # ---- 1. 相位 ----

    def _run_phase_analysis(self):
        target = float(self.target_phase_spin.value())
        allowed = float(self.allowed_error_spin.value())

        try:
            self.phase_result = evaluate_online_trigger_phase_from_csv(
                session_dir=self.session_dir,
                target_phase_deg=target,
                allowed_error_deg=allowed,
            )

            r = self.phase_result
            mae = float(np.mean(np.abs(r.recorded_phase_error_deg)))
            med = float(np.median(np.abs(r.recorded_phase_error_deg)))

            self.phase_summary_label.setText(
                f"触发点 {r.n_triggers} 个，命中率 {r.hit_rate * 100:.1f}%（"
                f"±{allowed:.0f}° 内 {r.n_hits}，外 {r.n_misses}）。"
                f"MAE = {mae:.1f}°，Median = {med:.1f}°。"
            )

            plot_online_trigger_phase_summary(self.phase_result, fig=self.fig_phase)
            apply_matplotlib_theme(self.fig_phase)
            self.canvas_phase.draw()

            # 更新卡片（PLV/误差等用 alpha_metrics 算的更标准；这里先填命中率）
            hit_level = ("good" if r.hit_rate >= 0.7
                         else "warn" if r.hit_rate >= 0.5
                         else "bad")
            self.card_hit_rate.update_content(
                value=f"{r.hit_rate * 100:.1f}%",
                status=f"±{allowed:.0f}° 内 {r.n_hits} / {r.n_triggers}",
                level=hit_level,
            )

        except Exception as e:
            self.phase_result = None
            self.phase_summary_label.setText(f"相位统计失败：{e}")
            InfoBar.error(
                title="相位统计失败", content=str(e),
                orient=Qt.Horizontal, isClosable=True,
                position=InfoBarPosition.TOP_RIGHT, duration=4000, parent=self,
            )

    # ---- 2a. 频段变化（原有） ----

    def _run_band_analysis(self):
        compare_win = float(self.compare_window_spin.value())
        if compare_win <= 0:
            compare_win = None
        threshold = float(self.threshold_spin.value())

        try:
            self.band_result = evaluate_intervention_effects(
                session_dir=self.session_dir,
                fs=self.fs,
                compare_window_sec=compare_win,
                preferred_compare_window_sec=20.0,
                threshold_pp=threshold,
            )

            # 频段变化图
            plot_band_effects(self.band_result, self.fig_band)
            plot_metric_trends(self.session_dir, self.fig_metric)
            apply_matplotlib_theme(self.fig_band)
            apply_matplotlib_theme(self.fig_metric)
            self.canvas_band.draw()
            self.canvas_metric.draw()

            # 文字摘要
            self.band_summary_text.setMarkdown(
                self._build_band_summary_md(self.band_result)
            )

        except Exception as e:
            self.band_result = None
            self.band_summary_text.setMarkdown(f"频段评估失败：{e}")

    def _build_band_summary_md(self, r):
        lines = []
        lines.append(f"- 本次训练总时长：{r.duration_sec:.1f} s")
        lines.append(f"- 前后对比窗口：{r.compare_window_sec:.1f} s")
        lines.append(f"- 变化判断阈值：±{r.threshold_pp:.1f} 个百分点")
        lines.append("")

        for band in r.pre_band_ratio.keys():
            pre = r.pre_band_ratio[band] * 100
            post = r.post_band_ratio[band] * 100
            delta = r.delta_pp[band]
            lines.append(
                f"### {band.upper()}\n"
                f"- 训练前：{pre:.2f}%  →  训练后：{post:.2f}%\n"
                f"- 变化：{delta:+.2f} pp · {r.direction[band]}\n"
                f"- 说明：{r.interpretation[band]}\n"
            )

        return "\n".join(lines)

    # ---- 2b. α-CLAS 新指标 ----

    def _run_alpha_clas_metrics(self):
        compare_win = float(self.compare_window_spin.value())
        if compare_win <= 0:
            compare_win = 20.0   # 与 band 分析的默认偏好保持一致

        try:
            self.alpha_bundle = compute_all_alpha_metrics(
                session_dir=self.session_dir,
                fs=self.fs,
                compare_window_sec=compare_win,
            )

            self._update_phase_cards_from_plv()
            self._update_alpha_clas_cards()

        except Exception as e:
            self.alpha_bundle = None
            print(f"α-CLAS 指标计算失败: {e}")

    def _update_phase_cards_from_plv(self):
        """从 alpha_bundle.plv 更新 Tab1 上方四张卡片。"""
        b = self.alpha_bundle
        if b is None or b.plv is None:
            return

        plv = b.plv

        # PLV
        # 阈值已放宽：≥0.70 良好，0.50–0.70 可用，<0.50 有提升空间
        plv_level = ("good" if plv.plv >= plv.pass_threshold
                     else "warn" if plv.plv >= plv.warn_threshold
                     else "warn")  # 即便低也不用红色 bad，保持温和
        self.card_plv.update_content(
            value=_fmt(plv.plv, "{:.3f}"),
            status=plv.level_zh,
            level=plv_level,
        )

        # Mean abs err
        # 阈值已放宽：< 25° 良好，25–45° 可用，> 45° 有提升空间
        mae_level = ("good" if plv.mean_abs_error_deg < 25
                     else "warn" if plv.mean_abs_error_deg < 45
                     else "warn")
        self.card_mean_err.update_content(
            value=_fmt(plv.mean_abs_error_deg, "{:.1f}°"),
            status=("良好 (< 25°)" if plv.mean_abs_error_deg < 25
                    else "可用 (25–45°)" if plv.mean_abs_error_deg < 45
                    else "有提升空间 (建议延长干预)"),
            level=mae_level,
        )

        self.card_median_err.update_content(
            value=_fmt(plv.median_abs_error_deg, "{:.1f}°"),
            status=f"n = {plv.n_triggers}",
            level="neutral",
        )

        self.card_rmse.update_content(
            value=_fmt(plv.rmse_error_deg, "{:.1f}°"),
            status="",
            level="neutral",
        )

    def _update_alpha_clas_cards(self):
        b = self.alpha_bundle
        if b is None:
            return

        # α 功率变化：优先展示稳健的相对 α 占比；
        # 绝对值在被判为疑似伪迹时降级为副说明（橙色提示），
        # 若没有相对值（旧版数据）则自动回退到原来的绝对显示。
        if b.alpha_power is not None:
            ap = b.alpha_power
            pct = ap.change_percent
            db = ap.change_db
            rel_pp = getattr(ap, "rel_change_pp", float("nan"))
            pre_rel = getattr(ap, "pre_rel_percent", float("nan"))
            post_rel = getattr(ap, "post_rel_percent", float("nan"))
            suspected = bool(getattr(ap, "suspected_artifact", False))
            rel_dir_zh = {
                "Enhancement": "α 增强",
                "Suppression": "α 抑制",
                "Stable":      "α 变化不显著",
                "Unknown":     "—",
            }.get(getattr(ap, "rel_direction", "Unknown"), "—")

            abs_text = f"{pct:+.0f}% / {db:+.2f} dB" if np.isfinite(pct) else "—"

            if np.isfinite(rel_pp):
                # 主显示：相对 α 占比变化（抗整段幅度缩放，更稳健）
                value = f"{rel_pp:+.1f}%"
                status = rel_dir_zh
                if np.isfinite(pre_rel) and np.isfinite(post_rel):
                    base = f"相对 α 占比 {pre_rel:.1f}% → {post_rel:.1f}%"
                else:
                    base = "相对 α 占比"

                if suspected:
                    description = base + f"（绝对值 {abs_text} 波动较大，已降级，仅供参考）"
                    level = "warn"
                else:
                    description = base + f"（绝对值 {abs_text}）"
                    level = "good" if abs(rel_pp) >= 2.0 else "neutral"
            else:
                # 回退：无相对值时沿用原绝对显示
                value = abs_text
                status = ap.direction_zh
                if not np.isfinite(pct):
                    level = "neutral"
                elif abs(pct) >= 10:
                    level = "good"
                elif abs(pct) >= 5:
                    level = "warn"
                else:
                    level = "neutral"
                description = None

            self.card_alpha_power.update_content(
                value=value,
                status=status,
                description=description,
                level=level,
            )

        # IAF
        if b.iaf is not None:
            iaf = b.iaf
            if np.isfinite(iaf.iaf_drift_hz):
                self.card_iaf_drift.update_content(
                    value=f"{iaf.iaf_drift_hz:+.2f} Hz",
                    status=f"前 {_fmt(iaf.iaf_pre_hz, '{:.2f}')} Hz → "
                           f"后 {_fmt(iaf.iaf_post_hz, '{:.2f}')} Hz",
                    level="neutral",
                )

            if iaf.iaf_realtime_n_samples > 0:
                stab_level = ("good" if iaf.stability == "Very Stable"
                              else "good" if iaf.stability == "Stable"
                              else "warn")
                self.card_iaf_stability.update_content(
                    value=f"σ = {_fmt(iaf.iaf_realtime_std_hz, '{:.2f}')} Hz",
                    status=iaf.stability_zh,
                    level=stab_level,
                )

        # FAA
        if b.faa is not None:
            faa = b.faa
            if np.isfinite(faa.delta_faa):
                level = ("good" if faa.direction == "Toward Positive"
                         else "warn" if faa.direction == "Toward Negative"
                         else "neutral")
                self.card_faa.update_content(
                    value=f"Δ = {faa.delta_faa:+.3f}",
                    status=(f"{faa.direction_zh}  "
                            f"(基于 {faa.left_ch}/{faa.right_ch}，central α)"),
                    level=level,
                )

        # 1/f
        if b.one_over_f is not None:
            oof = b.one_over_f
            if np.isfinite(oof.delta_exponent):
                self.card_one_over_f.update_content(
                    value=f"Δexp = {oof.delta_exponent:+.3f}",
                    status=oof.direction_zh,
                    level="neutral",
                )

    # ---- 3. ERP ----

    def _run_erp_analysis(self):
        try:
            self.erp_result = compute_phase_locked_erp(
                session_dir=self.session_dir,
                fs=self.fs,
            )

            plot_phase_locked_erp(self.erp_result, self.fig_erp)
            apply_matplotlib_theme(self.fig_erp)
            self.canvas_erp.draw()

            self._update_erp_cards()

        except Exception as e:
            self.erp_result = None
            self.erp_conclusion_label.setText(
                f"ERP 分析失败：{e}\n\n"
                "常见原因：触发点过少、目标相位单一未覆盖两组、信号边界截断。"
            )
            self.fig_erp.clear()
            self.canvas_erp.draw()

        # ITPC 独立于 ERP 分组，单独跑（即使 ERP 失败也可能成功）
        self._run_itpc_analysis()

    def _run_itpc_analysis(self):
        try:
            self.itpc_result = compute_itpc_from_session(
                session_dir=self.session_dir,
                fs=self.fs,
                band=(8.0, 12.0),
            )

            plot_itpc(self.itpc_result, self.fig_itpc)
            apply_matplotlib_theme(self.fig_itpc)
            self.canvas_itpc.draw()

            self._update_itpc_card()

        except Exception as e:
            self.itpc_result = None
            self.card_itpc.update_content(value="—", status=f"ITPC 失败：{e}",
                                          level="neutral")
            self.fig_itpc.clear()
            self.canvas_itpc.draw()

    def _update_itpc_card(self):
        r = self.itpc_result
        if r is None:
            return

        if not np.isfinite(r.post_peak_itpc):
            self.card_itpc.update_content(value="—", status="数据不足", level="neutral")
            return

        lat_txt = (f"峰值出现在触发后 {r.post_peak_latency_sec * 1000:.0f} ms"
                   if np.isfinite(r.post_peak_latency_sec) else "峰值潜伏期未知")

        if r.n_trials < 10:
            level = "warn"
            status = f"{lat_txt} · N={r.n_trials} 偏少，仅供参考"
        elif r.post_significant:
            level = "good"
            status = (f"{lat_txt} · 高于 p<0.05 阈值 {r.sig_threshold_itpc:.2f}"
                      f"（基线 {r.baseline_itpc_mean:.2f}）")
        else:
            level = "warn"
            status = (f"{lat_txt} · 未超过 p<0.05 阈值 {r.sig_threshold_itpc:.2f}"
                      f"（基线 {r.baseline_itpc_mean:.2f}）")

        self.card_itpc.update_content(
            value=f"{r.post_peak_itpc:.3f}",
            status=status,
            level=level,
        )

    def _update_erp_cards(self):
        r = self.erp_result
        if r is None:
            return

        # N1 / P2 差异
        if np.isfinite(r.n1_diff_percent):
            level = ("good" if abs(r.n1_diff_percent) >= 15
                     else "warn" if abs(r.n1_diff_percent) >= 5
                     else "neutral")
            # < 5% 时不再使用刺耳的工程师口吻，改为温和说明
            if abs(r.n1_diff_percent) < 5:
                n1_status = (f"trough {_fmt(r.n1_trough_uV, '{:.2f}')} μV vs "
                             f"peak {_fmt(r.n1_peak_uV, '{:.2f}')} μV"
                             f"（相位效应较弱，可能与本次相位条件单一有关）")
            else:
                n1_status = (f"trough {_fmt(r.n1_trough_uV, '{:.2f}')} μV vs "
                             f"peak {_fmt(r.n1_peak_uV, '{:.2f}')} μV")
            self.card_n1_diff.update_content(
                value=f"{r.n1_diff_percent:+.1f}%",
                status=n1_status,
                level=level,
            )
        else:
            self.card_n1_diff.update_content(value="—", status="数据不足")

        if np.isfinite(r.p2_diff_percent):
            self.card_p2_diff.update_content(
                value=f"{r.p2_diff_percent:+.1f}%",
                status=(f"trough {_fmt(r.p2_trough_uV, '{:.2f}')} μV vs "
                        f"peak {_fmt(r.p2_peak_uV, '{:.2f}')} μV"),
                level="neutral",
            )
        else:
            self.card_p2_diff.update_content(value="—", status="数据不足")

        # 试次数：语气温和化
        # ≥30 充足，10–30 样本有限仅供参考，<10 也使用 warn 而不是 bad
        trough_lvl = ("good" if r.n_trough >= 30 else
                      "warn" if r.n_trough >= 10 else "warn")
        peak_lvl = ("good" if r.n_peak >= 30 else
                    "warn" if r.n_peak >= 10 else "warn")

        self.card_n_trough.update_content(
            value=str(r.n_trough),
            status=("充足 ≥30" if r.n_trough >= 30
                    else "样本有限，仅供参考" if r.n_trough >= 10
                    else "样本较少，建议延长干预"),
            level=trough_lvl,
        )
        self.card_n_peak.update_content(
            value=str(r.n_peak),
            status=("充足 ≥30" if r.n_peak >= 30
                    else "样本有限，仅供参考" if r.n_peak >= 10
                    else "样本较少，建议延长干预"),
            level=peak_lvl,
        )

        self.erp_conclusion_label.setText(
            f"{r.conclusion_zh}\n\n"
            f"分组方式：按目标相位（|φ|≤90° = peak, |φ|>90° = trough）。"
            f"分析通道：{r.channel}。"
            f"被剔除的高振幅 epoch：{r.n_rejected} / {r.n_total_triggers}。"
        )

    # ---- 4. 组装 payload ----

    def _build_payload(self):
        payload = {}

        if self.band_result is not None:
            payload.update(result_to_report_payload(self.band_result))

        if self.alpha_bundle is not None:
            payload.update(bundle_to_payload(self.alpha_bundle))

        if self.erp_result is not None:
            payload["phase_locked_erp"] = erp_result_to_payload(self.erp_result)

        if self.itpc_result is not None:
            payload["inter_trial_phase_coherence"] = itpc_result_to_payload(self.itpc_result)

        self.payload = payload if payload else None

    # =====================================================
    # 自动报告
    # =====================================================

    def generate_report(self):
        if self.payload is None:
            self._build_payload()
        if self.payload is None:
            InfoBar.warning(
                title="无可用数据",
                content="没有可用于生成报告的分析结果。",
                orient=Qt.Horizontal, isClosable=True,
                position=InfoBarPosition.TOP_RIGHT, duration=3000, parent=self,
            )
            return

        if self.report_thread is not None and self.report_thread.isRunning():
            return

        self.report_btn.setEnabled(False)
        self.report_text.clear()
        self.report_status_label.setText(
            "正在生成自动化评估报告，请稍候。界面仍可正常操作。"
        )
        self.report_progress.setRange(0, 0)
        self.report_progress.show()

        # 切到 Tab 4
        self.tabs.setCurrentWidget(self.tab_report)

        self.report_thread = DeepSeekReportThread(payload=self.payload, parent=self)
        self.report_thread.report_finished.connect(self.on_report_finished)
        self.report_thread.report_failed.connect(self.on_report_failed)
        self.report_thread.finished.connect(self.on_report_thread_finished)
        self.report_thread.start()

    def on_report_finished(self, report: str):
        self.report_text.setMarkdown(report)
        self.report_status_label.setText("报告生成完成。")

        try:
            report_path = os.path.join(self.session_dir,
                                       "deepseek_intervention_report.md")
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report)
        except Exception:
            pass

    def on_report_failed(self, error_msg: str):
        self.report_status_label.setText("报告生成失败。")
        self.report_text.setPlainText(
            "自动化报告生成失败。\n\n"
            f"错误信息：{error_msg}"
        )

    def on_report_thread_finished(self):
        self.report_btn.setEnabled(True)
        self.report_progress.hide()
        self.report_progress.setRange(0, 100)
        self.report_progress.setValue(0)

    # =====================================================
    # 主题
    # =====================================================

    def apply_theme(self):
        super().apply_theme()

        c = get_theme_palette()

        # 1. 指标卡片：逐个重新着色（深 / 浅主题切换都跟着走）
        for card in self.findChildren(MetricCard):
            card.apply_theme()

        # 2. 文字摘要 / 结论面板：显式着色，避免继承导致的看不清
        panel_qss = (
            "QLabel#summaryPanel {{"
            "padding: 10px;"
            "background-color: {bg};"
            "color: {fg};"
            "border: 1px solid {border};"
            "border-radius: 8px;"
            "font-size: 13px;"
            "}}"
        ).format(bg=c["panel_bg"], fg=c["text"], border=c["border"])
        for lbl in [getattr(self, "phase_summary_label", None),
                    getattr(self, "erp_conclusion_label", None)]:
            if lbl is not None:
                lbl.setStyleSheet(panel_qss)

        # 3. matplotlib 图（含之前漏掉的 fig_itpc）
        for fig in [getattr(self, "fig_phase", None),
                    getattr(self, "fig_band", None),
                    getattr(self, "fig_metric", None),
                    getattr(self, "fig_erp", None),
                    getattr(self, "fig_itpc", None)]:
            if fig is not None:
                apply_matplotlib_theme(fig)
        for canvas in [getattr(self, "canvas_phase", None),
                       getattr(self, "canvas_band", None),
                       getattr(self, "canvas_metric", None),
                       getattr(self, "canvas_erp", None),
                       getattr(self, "canvas_itpc", None)]:
            if canvas is not None:
                canvas.draw_idle()

    def closeEvent(self, event):
        try:
            if (self.report_thread is not None
                    and self.report_thread.isRunning()):
                for sig in ("report_finished", "report_failed"):
                    try:
                        getattr(self.report_thread, sig).disconnect()
                    except Exception:
                        pass
        except Exception:
            pass
        event.accept()
