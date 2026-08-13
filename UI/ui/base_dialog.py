# ui/base_dialog.py
# -*- coding: utf-8 -*-

from PyQt5.QtWidgets import QDialog
from ui.theme_utils import dialog_stylesheet


class ThemeAwareDialog(QDialog):
    """
    所有子界面都可以继承这个类，
    自动应用当前深色/浅色主题。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.apply_theme()

    def apply_theme(self):
        self.setStyleSheet(dialog_stylesheet())