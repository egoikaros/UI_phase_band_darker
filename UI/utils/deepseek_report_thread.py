# utils/deepseek_report_thread.py
# -*- coding: utf-8 -*-

from PyQt5.QtCore import QThread, pyqtSignal

from utils.deepseek_reporter import generate_deepseek_report


class DeepSeekReportThread(QThread):
    """
    DeepSeek 报告生成线程。

    作用：
        避免在 UI 线程中直接调用 requests.post，
        从而避免界面卡顿。
    """

    report_finished = pyqtSignal(str)
    report_failed = pyqtSignal(str)

    def __init__(self, payload, parent=None):
        super().__init__(parent)
        self.payload = payload

    def run(self):
        try:
            report = generate_deepseek_report(self.payload)
            self.report_finished.emit(report)
        except Exception as e:
            self.report_failed.emit(str(e))