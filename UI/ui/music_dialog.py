# ui/music_dialog.py
# -*- coding: utf-8 -*-

# https://www.aigei.com/ 可供音乐源
# https://pixabay.com/


from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QVBoxLayout,
    QHBoxLayout,
    QListWidget,
    QSlider,
)

from qfluentwidgets import (
    PrimaryPushButton,
    PushButton,
    StrongBodyLabel,
    CaptionLabel,
)

from ui.base_dialog import ThemeAwareDialog


# 目前重点兼容 MP3 和 WAV
SUPPORTED_AUDIO_EXTS = {
    ".mp3",
    ".wav",
}


MUSIC_TYPE_INFO = {
    "attention": {
        "title": "注意力音乐",
        "description": "适用于专注、任务投入和警觉性训练的背景音乐。",
        "folder": "attention",
    },
    "meditation": {
        "title": "冥想音乐",
        "description": "适用于放松、冥想和身心稳定训练的背景音乐。",
        "folder": "meditation",
    },
    "emotion": {
        "title": "情绪音乐",
        "description": "适用于情绪调节、平静体验和氛围引导的背景音乐。",
        "folder": "emotion",
    },
}


class MusicSelectDialog(ThemeAwareDialog):
    """
    按训练目标选择音乐。

    music_type:
        attention   注意力音乐
        meditation  冥想音乐
        emotion     情绪音乐
    """

    def __init__(
        self,
        music_type="attention",
        parent=None,
        current_music_volume=0.45,
    ):
        super().__init__(parent)

        self.music_type = music_type
        self.selected_item = None

        info = MUSIC_TYPE_INFO.get(music_type, MUSIC_TYPE_INFO["attention"])

        self.type_title = info["title"]
        self.type_description = info["description"]
        self.folder_name = info["folder"]

        # 当前文件位于 UI/ui/music_dialog.py 时：
        # Path(__file__).resolve().parents[1] 通常指向 UI 根目录
        self.music_root = Path(__file__).resolve().parents[1] / "assets" / "music"
        self.music_dir = self.music_root / self.folder_name

        self.setWindowTitle(self.type_title)
        self.resize(620, 460)

        self.current_music_volume = float(current_music_volume)

        self.music_items = self.scan_music_files()

        self._init_ui()
        self.refresh_music_list()
        self.apply_theme()

    def scan_music_files(self):
        """
        递归扫描该类型目录下所有 MP3 / WAV 文件。
        例如：
            assets/music/attention/*.mp3
            assets/music/attention/*.wav
            assets/music/attention/subfolder/*.mp3
        """
        items = []

        if not self.music_dir.exists():
            return items

        for path in sorted(self.music_dir.rglob("*")):
            if not path.is_file():
                continue

            if path.suffix.lower() not in SUPPORTED_AUDIO_EXTS:
                continue

            try:
                label = path.relative_to(self.music_dir).as_posix()
            except Exception:
                label = path.name

            items.append({
                "label": label,
                "path": str(path),
                "music_type": self.music_type,
                "type": "file",
                "format": path.suffix.lower().replace(".", ""),
            })

        return items

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        title = StrongBodyLabel(self.type_title)

        subtitle = CaptionLabel(self.type_description)
        subtitle.setObjectName("subTitleLabel")

        self.path_label = CaptionLabel(f"音乐目录：{self.music_dir}")
        self.path_label.setObjectName("subTitleLabel")

        self.format_label = CaptionLabel("支持格式：MP3 / WAV")
        self.format_label.setObjectName("subTitleLabel")

        self.music_list = QListWidget()
        self.music_list.setMinimumHeight(260)

        self.selected_label = CaptionLabel("当前选择：--")
        self.selected_label.setObjectName("subTitleLabel")

        # 只保留音乐音量
        self.music_volume_label = CaptionLabel(
            f"音乐音量：{int(self.current_music_volume * 100)}%"
        )
        self.music_volume_label.setObjectName("subTitleLabel")

        self.music_volume_slider = QSlider(Qt.Horizontal)
        self.music_volume_slider.setRange(0, 100)
        self.music_volume_slider.setValue(int(self.current_music_volume * 100))

        self.ok_btn = PrimaryPushButton("确定选择")
        self.cancel_btn = PushButton("取消")

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        btn_layout.addWidget(self.cancel_btn)
        btn_layout.addWidget(self.ok_btn)

        root.addWidget(title)
        root.addWidget(subtitle)
        root.addWidget(self.path_label)
        root.addWidget(self.format_label)
        root.addWidget(self.music_list, stretch=1)
        root.addWidget(self.selected_label)
        root.addWidget(self.music_volume_label)
        root.addWidget(self.music_volume_slider)
        root.addLayout(btn_layout)

        self.music_list.currentRowChanged.connect(self.on_music_changed)
        self.music_list.itemDoubleClicked.connect(lambda _: self.on_ok())

        self.music_volume_slider.valueChanged.connect(self.on_volume_changed)

        self.ok_btn.clicked.connect(self.on_ok)
        self.cancel_btn.clicked.connect(self.reject)

    def refresh_music_list(self):
        self.music_list.clear()

        if not self.music_items:
            self.music_list.addItem("未找到 MP3 或 WAV 音乐文件，请检查 assets/music 目录")
            self.music_list.setEnabled(False)
            return

        self.music_list.setEnabled(True)

        for item in self.music_items:
            self.music_list.addItem(item["label"])

        self.music_list.setCurrentRow(0)

    def on_music_changed(self, row):
        if row < 0 or row >= len(self.music_items):
            self.selected_label.setText("当前选择：--")
            return

        item = self.music_items[row]
        self.selected_label.setText(f"当前选择：{item['label']}")

    def on_volume_changed(self):
        music_volume = self.music_volume_slider.value() / 100.0
        self.music_volume_label.setText(f"音乐音量：{int(music_volume * 100)}%")

    def on_ok(self):
        row = self.music_list.currentRow()

        if row < 0 or row >= len(self.music_items):
            return

        music_volume = self.music_volume_slider.value() / 100.0

        item = dict(self.music_items[row])
        item["music_volume"] = music_volume

        self.selected_item = item
        self.accept()