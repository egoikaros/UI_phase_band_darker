# ui/iaf_dialog.py
import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import QDialog, QVBoxLayout
from qfluentwidgets import StrongBodyLabel, CaptionLabel

from ui.base_dialog import ThemeAwareDialog
from ui.theme_utils import apply_pyqtgraph_theme

class IAFDialog(ThemeAwareDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("中央区个性化 α 波频率跟踪（C3-A1 / C4-A2）")   
        self.setWindowTitle("中央区个性化 α 波频率跟踪（C3-A1 / C4-A2））")
        self.resize(900, 520)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(12)

        title = StrongBodyLabel("IAF 跟踪效果")
        subtitle = CaptionLabel("显示实时估计的个体 α 主频变化趋势")
        subtitle.setStyleSheet("color: #69707d;")

        self.plot = pg.PlotWidget()
        self.plot.setBackground("w")
        self.plot.showGrid(x=True, y=True, alpha=0.22)
        self.plot.setLabel("left", "Frequency", units="Hz")
        self.plot.setLabel("bottom", "Time", units="s")
        self.plot.setYRange(6, 14)

        self.curve = self.plot.plot(
            pen=pg.mkPen(width=2),
            name="IAF"
        )

        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(self.plot, stretch=1)
        
        apply_pyqtgraph_theme(self.plot)

    def update_curve(self, t, f_alpha):
        if len(t) == 0:
            return
        x = t - t[-1]
        self.curve.setData(x, f_alpha)
        self.plot.setXRange(-60, 0)
    
    def apply_theme(self):
        super().apply_theme()
        if hasattr(self, "plot"):
            apply_pyqtgraph_theme(self.plot)