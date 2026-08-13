# ui/edf_player_dialog.py
# -*- coding: utf-8 -*-
"""
离线 EEG 文件回放设置对话框。

在用户选择"离线 EEG 文件"作为数据源后，先弹这个对话框：
    1. 选 .edf / .edf+ / .bdf 文件
    2. 选回放速度 1x / 2x / 4x
    3. 是否循环播放

返回（path, speed, loop） 或 None（取消）。
"""

import os

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QFileDialog,
)

from qfluentwidgets import (
    StrongBodyLabel,
    CaptionLabel,
    LineEdit,
    PushButton,
    PrimaryPushButton,
    ComboBox,
    CheckBox,
)


class EDFPlayerDialog(QDialog):
    """文件选择 + 回放速度 + 循环。"""

    def __init__(self, default_path=None, default_speed=1.0, default_loop=False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("离线 EEG 文件回放")
        self.setModal(True)
        self.resize(560, 240)

        self._result = None

        self._init_ui()

        if default_path:
            self.path_edit.setText(default_path)

        idx = self.speed_combo.findText(self._speed_to_text(default_speed))
        if idx >= 0:
            self.speed_combo.setCurrentIndex(idx)

        self.loop_check.setChecked(bool(default_loop))

    # ---------------- UI ----------------

    @staticmethod
    def _speed_to_text(speed):
        if abs(speed - 1.0) < 1e-6:
            return "1x（真实时间）"
        if abs(speed - 2.0) < 1e-6:
            return "2x"
        if abs(speed - 4.0) < 1e-6:
            return "4x"
        return "1x（真实时间）"

    @staticmethod
    def _text_to_speed(text):
        if "1x" in text:
            return 1.0
        if "2x" in text:
            return 2.0
        if "4x" in text:
            return 4.0
        return 1.0

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(12)

        title = StrongBodyLabel("离线 EEG 文件回放")
        subtitle = CaptionLabel(
            "选一个 .edf 文件，按设定速度回放进算法管线。"
            "程序会自动找文件中的 C3 / C4 通道，A1 / A2 槽位填 0。"
        )
        subtitle.setStyleSheet("color: #69707d;")
        subtitle.setWordWrap(True)

        root.addWidget(title)
        root.addWidget(subtitle)

        # 文件选择行
        file_row = QHBoxLayout()
        file_row.setSpacing(8)
        self.path_edit = LineEdit()
        self.path_edit.setPlaceholderText("请选择 .edf 文件...")
        browse_btn = PushButton("浏览...")
        browse_btn.clicked.connect(self._on_browse)
        file_row.addWidget(self.path_edit, stretch=1)
        file_row.addWidget(browse_btn)

        # 选项行
        opt_row = QGridLayout()
        opt_row.setHorizontalSpacing(12)
        opt_row.setVerticalSpacing(8)

        opt_row.addWidget(QLabel("回放速度"), 0, 0)
        self.speed_combo = ComboBox()
        self.speed_combo.addItems(["1x（真实时间）", "2x", "4x"])
        opt_row.addWidget(self.speed_combo, 0, 1)

        self.loop_check = CheckBox("到末尾循环播放")
        opt_row.addWidget(self.loop_check, 0, 2)

        opt_row.setColumnStretch(3, 1)

        # 按钮行
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.cancel_btn = PushButton("取消")
        self.cancel_btn.clicked.connect(self.reject)
        self.ok_btn = PrimaryPushButton("开始回放")
        self.ok_btn.clicked.connect(self._on_ok)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.ok_btn)

        root.addLayout(file_row)
        root.addLayout(opt_row)
        root.addStretch(1)
        root.addLayout(btn_row)

    # ---------------- callbacks ----------------

    def _on_browse(self):
        current = self.path_edit.text().strip()
        start_dir = ""
        if current and os.path.exists(current):
            start_dir = os.path.dirname(current)
        elif current and os.path.isdir(current):
            start_dir = current

        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 EEG 文件",
            start_dir,
            "EEG files (*.edf *.EDF *.bdf *.BDF);;All files (*.*)",
        )
        if path:
            self.path_edit.setText(path)

    def _on_ok(self):
        path = self.path_edit.text().strip()
        if not path or not os.path.exists(path):
            # 简单红框提示
            self.path_edit.setStyleSheet("LineEdit { border: 1px solid #e24b4a; }")
            return

        speed = self._text_to_speed(self.speed_combo.currentText())
        loop = bool(self.loop_check.isChecked())

        self._result = (path, speed, loop)
        self.accept()

    # ---------------- API ----------------

    def get_result(self):
        return self._result
