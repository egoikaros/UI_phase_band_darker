# ui/theme_utils.py
# -*- coding: utf-8 -*-

from PyQt5.QtGui import QFont
from qfluentwidgets import isDarkTheme


def get_theme_palette():
    """
    返回当前主题下的一组颜色配置。
    """
    if isDarkTheme():
        return {
            "is_dark": True,
            "dialog_bg": "#1b1d23",
            "panel_bg": "#23262d",
            "card_bg": "#20232a",
            "border": "#3a3f4b",
            "text": "#f3f4f6",
            "sub_text": "#b8bec9",
            "muted_text": "#9aa3af",
            "list_bg": "#1f2229",
            "input_bg": "#242832",
            "button_text": "#ffffff",
            "plot_bg": "#15171c",
            "axis": "#d0d4dc",
            "grid_alpha": 0.18,
            "matplotlib_face": "#15171c",
        }
    else:
        return {
            "is_dark": False,
            "dialog_bg": "#f5f7fb",
            "panel_bg": "#ffffff",
            "card_bg": "#ffffff",
            "border": "#d7dbe3",
            "text": "#1f2329",
            "sub_text": "#69707d",
            "muted_text": "#8b95a7",
            "list_bg": "#ffffff",
            "input_bg": "#ffffff",
            "button_text": "#1f2329",
            "plot_bg": "#ffffff",
            "axis": "#4b5563",
            "grid_alpha": 0.22,
            "matplotlib_face": "#ffffff",
        }


def dialog_stylesheet():
    """
    返回通用子窗口样式表。
    """
    c = get_theme_palette()

    return f"""
    QDialog {{
        background-color: {c['dialog_bg']};
        color: {c['text']};
        font-family: "Times New Roman", "Microsoft YaHei", "SimSun";
        font-size: 14px;
    }}

    QWidget {{
        color: {c['text']};
        font-family: "Times New Roman", "Microsoft YaHei", "SimSun";
    }}

    QLabel {{
        color: {c['text']};
        background: transparent;
        font-family: "Times New Roman", "Microsoft YaHei", "SimSun";
    }}
    
    QLabel#subTitleLabel {{
        color: {c['sub_text']};
    }}

    QListWidget {{
        background-color: {c['list_bg']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 8px;
        padding: 4px;
        outline: none;
    }}

    QListWidget::item {{
        padding: 8px 10px;
        border-radius: 6px;
    }}

    QListWidget::item:selected {{
        background-color: rgba(0, 166, 166, 0.20);
        color: {c['text']};
    }}

    QListWidget::item:hover {{
        background-color: rgba(0, 166, 166, 0.10);
    }}

    QComboBox {{
        background-color: {c['input_bg']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 8px;
        padding: 6px 10px;
        min-height: 30px;
    }}

    QComboBox QAbstractItemView {{
        background-color: {c['list_bg']};
        color: {c['text']};
        border: 1px solid {c['border']};
        selection-background-color: rgba(0, 166, 166, 0.20);
        selection-color: {c['text']};
    }}

    QDoubleSpinBox, QSpinBox, QLineEdit {{
        background-color: {c['input_bg']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 8px;
        padding: 6px 8px;
        min-height: 28px;
    }}

    /* 文本框：必须显式给底色和文字色，否则深色系统下会白底白字。 */
    QTextEdit, QPlainTextEdit {{
        background-color: {c['input_bg']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 8px;
        padding: 6px;
        selection-background-color: rgba(0, 166, 166, 0.30);
        selection-color: {c['text']};
    }}

    /* Tab 栏：随主题变色，避免选中/未选中文字看不清。 */
    QTabWidget::pane {{
        border: 1px solid {c['border']};
        border-radius: 8px;
        top: -1px;
    }}

    QTabBar::tab {{
        background: transparent;
        color: {c['sub_text']};
        padding: 6px 14px;
        margin-right: 2px;
        border: 1px solid transparent;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
    }}

    QTabBar::tab:selected {{
        background-color: {c['panel_bg']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-bottom-color: {c['panel_bg']};
    }}

    QTabBar::tab:hover {{
        color: {c['text']};
    }}

    /* 滚动容器透明，跟随对话框底色。 */
    QScrollArea {{
        background: transparent;
        border: none;
    }}

    QScrollArea > QWidget > QWidget {{
        background: transparent;
    }}

    QScrollBar:vertical {{
        background: transparent;
        width: 10px;
        margin: 0px;
    }}

    QScrollBar::handle:vertical {{
        background: {c['border']};
        border-radius: 5px;
        min-height: 28px;
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}

    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: transparent;
    }}

    /* =========================
    Music dialog style
       ========================= */

    QFrame#musicListPanel, QFrame#playerPanel {{
        background-color: {c['panel_bg']};
        border: 1px solid {c['border']};
        border-radius: 12px;
    }}

    QLabel#musicTitleLabel {{
        font-size: 18px;
        font-weight: 700;
        color: {c['text']};
    }}

    QLabel#musicArtistLabel, QLabel#musicInfoLabel {{
        color: {c['sub_text']};
        font-size: 13px;
    }}

    QLabel#timeLabel {{
        color: {c['muted_text']};
        font-size: 12px;
    }}

    QProgressBar {{
        background-color: {c['input_bg']};
        border: 1px solid {c['border']};
        border-radius: 5px;
        height: 10px;
        text-align: center;
        color: {c['muted_text']};
    }}

    QProgressBar::chunk {{
        background-color: #00A6A6;
        border-radius: 5px;
    }}

    QSlider::groove:horizontal {{
        height: 6px;
        background: {c['input_bg']};
        border-radius: 3px;
    }}

    QSlider::handle:horizontal {{
        width: 16px;
        height: 16px;
        margin: -5px 0;
        border-radius: 8px;
        background: #00A6A6;
    }}

    QSlider::sub-page:horizontal {{
        background: #00A6A6;
        border-radius: 3px;
    }}

    QSlider::add-page:horizontal {{
        background: {c['input_bg']};
        border-radius: 3px;
    }}
    """


def apply_pyqtgraph_theme(plot):
    """
    给 pyqtgraph PlotWidget 同步主题。
    """
    c = get_theme_palette()

    plot.setBackground(c["plot_bg"])
    plot.showGrid(x=True, y=True, alpha=c["grid_alpha"])

    tick_font = QFont("Times New Roman", 9)

    for axis_name in ["left", "bottom"]:
        axis = plot.getAxis(axis_name)
        axis.setTextPen(c["axis"])
        axis.setPen(c["axis"])
        axis.setTickFont(tick_font)


def apply_matplotlib_theme(fig):
    """
    给 matplotlib Figure 同步主题。
    """
    c = get_theme_palette()

    fig.patch.set_facecolor(c["matplotlib_face"])

    for ax in fig.axes:
        ax.set_facecolor(c["matplotlib_face"])

        # 普通直角坐标轴
        try:
            ax.tick_params(colors=c["axis"])
            ax.xaxis.label.set_color(c["text"])
            ax.yaxis.label.set_color(c["text"])
            ax.title.set_color(c["text"])
        except Exception:
            pass

        # 极坐标也走这一套
        try:
            for spine in ax.spines.values():
                spine.set_color(c["axis"])
        except Exception:
            pass

        try:
            ax.grid(alpha=c["grid_alpha"], color=c["axis"])
        except Exception:
            pass

        try:
            legend = ax.get_legend()
            if legend is not None:
                frame = legend.get_frame()
                frame.set_facecolor(c["matplotlib_face"])
                frame.set_edgecolor(c["axis"])
                for txt in legend.get_texts():
                    txt.set_color(c["text"])
        except Exception:
            pass