# main.py
# -*- coding: utf-8 -*-

import sys
import time
import os

import numpy as np
import pyqtgraph as pg

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QApplication, QFileDialog
from PyQt5.QtGui import QFont

from qfluentwidgets import (
    setTheme,
    Theme,
    InfoBar,
    InfoBarPosition,
)

from ui import EEGMainWindow
from backThreads import NeuroSDKEEGThread, SerialEEGThread
from audio import NoisePlayer
from ui.music_dialog import MusicSelectDialog
from ui.iaf_dialog import IAFDialog
from utils.data_recorder import SessionDataRecorder
from utils.edf_player import EDFPlayer, EDFLoadError
from ui.phase_evaluation_dialog import PhaseEvaluationDialog
from ui.edf_player_dialog import EDFPlayerDialog

from audio import MusicPlayer
from ui.music_dialog import MusicSelectDialog

from ui.phase_evaluation_dialog import PhaseEvaluationDialog
from ui.intervention_effect_dialog import InterventionEffectDialog
from ui.session_report_dialog import SessionReportDialog

try:
    from pythonosc.udp_client import SimpleUDPClient
except Exception:
    SimpleUDPClient = None

class EEGAppWindow(EEGMainWindow):
    """
    顶层应用窗口。

    这个类继承 EEGMainWindow，但不直接写 UI 布局。
    它只负责把：
        UI
        蓝牙通信线程
        算法模块
    连接起来。

    这样做的好处：
        1. ui/main_window.py 保持干净
        2. backThreads.py 独立负责通信
        3. main.py 负责应用级调度
    """

    def __init__(self):
        super().__init__()

        self.bt_thread = None
        self.serial_thread = None
        
        # 模拟数据定时器
        self.data_source = None
        self.sim_timer = QTimer(self)
        self.sim_timer.timeout.connect(self.generate_simulated_eeg_batch)
        self.sim_sample_index = 0

        # 离线 EEG 文件回放
        self.edf_player = None
        self.edf_timer = QTimer(self)
        self.edf_timer.timeout.connect(self.generate_edf_eeg_batch)
        self.edf_playback_speed = 1.0      # 1.0 / 2.0 / 4.0
        self.edf_loop = False
        self.edf_last_path = None          # 记住上次选过的路径，方便复选
        
        # 噪声设置
        self.noise_player = NoisePlayer()
        self.noise_player.init()
        self.noise_player.set_background("none")
        
        # 音乐状态
        self.music_player = MusicPlayer()
        self.music_player.init()

        # 音乐与噪声混合状态
        self.current_music_item = None
        self.music_volume = 0.45
        self.noise_volume = 0.18

        # Ableton / Max for Live OSC 输出设置
        # Max 里使用 [udpreceive 7401]，所以这里发送到 127.0.0.1:7401。
        self.osc_host = "127.0.0.1"
        self.osc_port = 7401
        self.osc_client = None

        # 方案 B（钢琴单音映射）：/peak_trigger 在 Max 里被转成一个 C5 音符
        # 送进下游 MultiSampler。音高固定在 Max 设备里（72 = C5），Python 不发音高，
        # 只需控制音符时长。文档给了 50 / 110ms 两个值，先默认 110。
        # 以后想做"短/长两种条件"，把这里按需切换或随机化即可。
        self.clas_note_dur_ms = 110

        if SimpleUDPClient is not None:
            try:
                self.osc_client = SimpleUDPClient(self.osc_host, self.osc_port)
                print(f"[OSC] Ableton OSC client ready: {self.osc_host}:{self.osc_port}")
            except Exception as e:
                print("[OSC] Ableton OSC client init failed:", e)
        else:
            print("[OSC] python-osc 未安装，运行：pip install python-osc")
        
        if hasattr(self, "background_noise_combo"):
            # self.background_noise_combo.currentTextChanged.connect(
            #     self.on_background_noise_changed
            # )
            pass
        
        if hasattr(self, "target_phase_combo"):
            self.target_phase_combo.currentTextChanged.connect(
                self.on_target_phase_changed
            )
        
        # self.music_select_btn.clicked.connect(self.open_music_dialog)
        self.view_iaf_btn.clicked.connect(self.open_iaf_dialog)
        self.end_intervention_btn.clicked.connect(self.end_intervention)
        
        self.recorder = SessionDataRecorder(root_dir="logs")
        
        self.phase_volume_control_enabled = True
        self.last_volume_update_time = 0.0
        self.volume_update_interval_sec = 0.03
        
        if hasattr(self, "phase_volume_combo"):
            self.phase_volume_combo.currentTextChanged.connect(
                self.on_phase_volume_control_changed
            )
        
        # TODO 0510 新增六个按钮
        if hasattr(self, "attention_music_btn"):
            self.attention_music_btn.clicked.connect(
                lambda: self.open_music_type_dialog("attention")
            )

        if hasattr(self, "meditation_music_btn"):
            self.meditation_music_btn.clicked.connect(
                lambda: self.open_music_type_dialog("meditation")
            )

        if hasattr(self, "emotion_music_btn"):
            self.emotion_music_btn.clicked.connect(
                lambda: self.open_music_type_dialog("emotion")
            )

        # 右侧音乐控制按钮：现在改为控制 Ableton Live 的全局 transport。
        # 注意：Python 只发送 OSC 指令；Ableton/Max for Live 端需要接收
        # /live_play、/live_pause、/live_restart 并连接到 [live.object]。
        if hasattr(self, "music_play_btn"):
            self.music_play_btn.clicked.connect(
                lambda: self.send_ableton_transport("play")
            )

        if hasattr(self, "music_pause_btn"):
            self.music_pause_btn.clicked.connect(
                lambda: self.send_ableton_transport("pause")
            )

        if hasattr(self, "music_stop_btn"):
            self.music_stop_btn.clicked.connect(
                lambda: self.send_ableton_transport("restart")
            )

        # 如果你的 EEGMainWindow 里面还有模拟数据定时器，
        # 建议在这里关闭，避免模拟数据和真实蓝牙数据混在一起。
        self._disable_demo_timer_if_exists()

    # =========================================================
    # 初始化辅助
    # =========================================================

    def _disable_demo_timer_if_exists(self):
        if hasattr(self, "demo_timer"):
            try:
                self.demo_timer.stop()
            except Exception:
                pass

    # =========================================================
    # 重写设备连接逻辑
    # =========================================================

    def connect_device(self):
        device_type = self.device_combo.currentText()

        # =========================
        # 1. 模拟 EEG 设备
        # =========================
        if "模拟" in device_type:
            self.connect_simulated_device()
            return

        # =========================
        # 2. BLE 真实设备
        # =========================
        if "BLE" in device_type or "蓝牙" in device_type:
            self.connect_ble_device()
            return

        # =========================
        # 3. 离线 EEG 文件
        # =========================
        if "离线" in device_type or "文件" in device_type or "EDF" in device_type.upper():
            self.connect_edf_file_device()
            return

        # =========================
        # 4. 串口设备
        # =========================
        if "串口" in device_type or "Serial" in device_type:
            self.connect_serial_device()
            return

        # =========================
        # 5. 其他设备暂不支持
        # =========================
        InfoBar.warning(
            title="设备类型暂不支持",
            content="当前仅支持 BLE 设备、模拟 EEG 设备、离线 EEG 文件、串口设备。",
            orient=Qt.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP_RIGHT,
            duration=3000,
            parent=self,
        )
    
    def connect_ble_device(self):
        if self.bt_thread is not None and self.bt_thread.isRunning():
            InfoBar.info(
                title="蓝牙线程已运行",
                content="当前正在扫描或已经连接设备。",
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=2500,
                parent=self,
            )
            return

        self.data_source = "ble"

        self.device_status_pill.set_status("扫描中", "#f08c00")
        self.collect_status_pill.set_status("未采集", "#8a8f98")

        self.connect_btn.setEnabled(False)
        self.disconnect_btn.setEnabled(True)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.device_combo.setEnabled(False)

        self.bt_thread = NeuroSDKEEGThread(
            scan_seconds=10,
            fs=self.fs,
            use_filter=True,
            save_csv=False,
            csv_path="eeg_log.csv",
            device_index=0,
            parent=self,
        )

        self.bt_thread.data_ready.connect(self.on_bt_data_ready)
        self.bt_thread.packet_ready.connect(self.on_bt_packet_ready)

        self.bt_thread.status_changed.connect(self.on_bt_status)
        self.bt_thread.error_occurred.connect(self.on_bt_error)
        self.bt_thread.device_found.connect(self.on_bt_device_found)
        self.bt_thread.connected_changed.connect(self.on_bt_connected_changed)
        self.bt_thread.recording_changed.connect(self.on_bt_recording_changed)
        self.bt_thread.battery_changed.connect(self.on_bt_battery_changed)

        self.bt_thread.start()

        InfoBar.info(
            title="开始扫描设备",
            content="正在扫描 NeuroSDK EEG 蓝牙设备，请保持设备处于开机和可连接状态。",
            orient=Qt.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP_RIGHT,
            duration=3500,
            parent=self,
        )
    
    def connect_serial_device(self):
        if self.serial_thread is not None and self.serial_thread.isRunning():
            InfoBar.info(
                title="串口连接进行中",
                content="串口线程已启动，请稍候。",
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=2500,
                parent=self,
            )
            return

        port = None
        if hasattr(self, "serial_port_input"):
            port = self.serial_port_input.text().strip()

        if not port:
            InfoBar.warning(
                title="串口号未设置",
                content="请先在界面上输入串口号，例如 COM3 或 /dev/ttyUSB0。",
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=3000,
                parent=self,
            )
            return

        self.data_source = "serial"

        self.device_status_pill.set_status("连接中", "#f08c00")
        self.collect_status_pill.set_status("未采集", "#8a8f98")

        self.connect_btn.setEnabled(False)
        self.disconnect_btn.setEnabled(True)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.device_combo.setEnabled(False)

        try:
            self.serial_thread = SerialEEGThread(
                port=port,
                baudrate=921600,
                fs=self.fs,
                use_filter=True,
                save_csv=False,
                csv_path="eeg_log.csv",
                parent=self,
            )
        except Exception as e:
            InfoBar.error(
                title="串口初始化失败",
                content=str(e),
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=5000,
                parent=self,
            )
            self.device_combo.setEnabled(True)
            return

        self.serial_thread.data_ready.connect(self.on_bt_data_ready)
        self.serial_thread.packet_ready.connect(self.on_bt_packet_ready)

        self.serial_thread.status_changed.connect(self.on_bt_status)
        self.serial_thread.error_occurred.connect(self.on_bt_error)
        self.serial_thread.connected_changed.connect(self.on_bt_connected_changed)
        self.serial_thread.recording_changed.connect(self.on_bt_recording_changed)
        self.serial_thread.battery_changed.connect(self.on_bt_battery_changed)

        self.serial_thread.start()

        InfoBar.info(
            title="开始连接串口设备",
            content=f"正在连接 {port}，请确保 MCU 串口已经启动并发送 EEG 数据。",
            orient=Qt.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP_RIGHT,
            duration=3500,
            parent=self,
        )

    def connect_simulated_device(self):
        """
        连接模拟 EEG 设备。
        这里只更新 UI 状态，不启动真实通信线程。
        """

        self.data_source = "sim"
        self.connected = True
        self.collecting = False
        self.sim_sample_index = 0

        self.device_status_pill.set_status("模拟已连接", "#2f9e44")
        self.collect_status_pill.set_status("未采集", "#8a8f98")

        self.connect_btn.setEnabled(False)
        self.disconnect_btn.setEnabled(True)
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.device_combo.setEnabled(False)

        InfoBar.success(
            title="模拟设备已连接",
            content="当前使用模拟 EEG 数据源，可用于测试界面、指标和相位触发逻辑。",
            orient=Qt.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP_RIGHT,
            duration=3000,
            parent=self,
        )

    # =========================================================
    # 离线 EEG 文件回放
    # =========================================================

    def connect_edf_file_device(self):
        """
        弹出对话框选 .edf 文件 + 回放速度 + 是否循环，然后加载。
        加载成功后 UI 进入"已连接"状态，等待用户点"开始采集"。
        """
        dlg = EDFPlayerDialog(
            default_path=self.edf_last_path,
            default_speed=self.edf_playback_speed,
            default_loop=self.edf_loop,
            parent=self,
        )
        if dlg.exec_() != dlg.Accepted:
            return
        result = dlg.get_result()
        if not result:
            return

        path, speed, loop = result
        self.edf_last_path = path
        self.edf_playback_speed = float(speed)
        self.edf_loop = bool(loop)

        # 加载文件
        try:
            player = EDFPlayer(path, target_fs=self.fs, loop=loop)
            player.open()
        except EDFLoadError as e:
            InfoBar.error(
                title="加载 EDF 失败",
                content=str(e),
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=5000,
                parent=self,
            )
            return
        except Exception as e:
            InfoBar.error(
                title="加载 EDF 异常",
                content=f"{type(e).__name__}: {e}",
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=5000,
                parent=self,
            )
            return

        self.edf_player = player
        self.data_source = "edf"
        self.connected = True
        self.collecting = False

        self.device_status_pill.set_status("EDF 已加载", "#2f9e44")
        self.collect_status_pill.set_status("未采集", "#8a8f98")

        self.connect_btn.setEnabled(False)
        self.disconnect_btn.setEnabled(True)
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.device_combo.setEnabled(False)

        InfoBar.success(
            title="EDF 文件已加载",
            content=(
                f"文件：{os.path.basename(path)}；"
                f"原 fs={player.file_fs:.0f} Hz，已重采样到 {player.target_fs} Hz；"
                f"总时长 {player.duration_sec:.1f} s；"
                f"速度 {speed:g}x；"
                f"{'循环' if loop else '到末尾停止'}。"
                f"\n通道映射：{player.describe_mapping()}"
            ),
            orient=Qt.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP_RIGHT,
            duration=6000,
            parent=self,
        )

    def disconnect_device(self):
        # 1. 如果正在采集，先停止采集
        if self.collecting:
            self.stop_collecting()

        # 2. 确保模拟 timer 停止
        if hasattr(self, "sim_timer") and self.sim_timer.isActive():
            self.sim_timer.stop()

        # 2b. 确保 EDF 回放 timer 停止 + 释放文件
        if hasattr(self, "edf_timer") and self.edf_timer.isActive():
            self.edf_timer.stop()
        if self.edf_player is not None:
            try:
                self.edf_player.close()
            except Exception:
                pass
            self.edf_player = None

        # 3. 关闭 BLE 线程
        if self.data_source == "ble":
            if self.bt_thread is not None:
                self.bt_thread.stop_thread()
                self.bt_thread.wait(3000)
                self.bt_thread = None

        # 4. 关闭串口线程
        if self.data_source == "serial":
            if self.serial_thread is not None:
                self.serial_thread.stop_thread()
                self.serial_thread.wait(3000)
                self.serial_thread = None

        # 5. 确保 recorder 关闭
        if hasattr(self, "recorder") and self.recorder is not None:
            self.recorder.close()

        # 5. 重置算法状态
        if hasattr(self, "algorithm_manager"):
            self.algorithm_manager.reset_stream_states()

        self.data_source = None
        self.connected = False
        self.collecting = False

        self.device_status_pill.set_status("未连接", "#8a8f98")
        self.collect_status_pill.set_status("未采集", "#8a8f98")

        self.connect_btn.setEnabled(True)
        self.disconnect_btn.setEnabled(False)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.device_combo.setEnabled(True)

    def start_collecting(self):
        self.recorder.start_session(
            fs=self.fs,
            channel_names=["O1", "O2", "T3", "T4"],
            device_type=self.device_combo.currentText(),
        )
        
        if not self.connected:
            InfoBar.warning(
                title="设备未连接",
                content="请先连接设备。",
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=2500,
                parent=self,
            )
            return
        
        self.recorder.start_session(
                fs=self.fs,
                channel_names=["O1", "O2", "T3", "T4"],
                device_type=self.device_combo.currentText(),
            )

        self.collecting = True
        self.start_time = time.time()

        if hasattr(self, "metric_start_time"):
            self.metric_start_time = time.time()

        # 清空 EEG 缓存
        self.eeg_buffer = np.zeros((0, 4), dtype=float)

        # 清空指标历史
        self.metric_time.clear()
        self.attention_history.clear()
        self.meditation_history.clear()
        self.emotion_history.clear()

        if hasattr(self, "arousal_history"):
            self.arousal_history.clear()

        if hasattr(self, "valence_history"):
            self.valence_history.clear()

        self.phase_history.clear()

        if hasattr(self, "trigger_time_history"):
            self.trigger_time_history.clear()

        if hasattr(self, "trigger_phase_history"):
            self.trigger_phase_history.clear()

        # 重置相位估计器状态
        if hasattr(self, "algorithm_manager"):
            self.algorithm_manager.reset_stream_states()

        # =========================
        # BLE 模式
        # =========================
        if self.data_source == "ble":
            if self.bt_thread is None:
                InfoBar.error(
                    title="蓝牙线程不存在",
                    content="请重新连接 BLE 设备。",
                    orient=Qt.Horizontal,
                    isClosable=True,
                    position=InfoBarPosition.TOP_RIGHT,
                    duration=3000,
                    parent=self,
                )
                return

            self.bt_thread.start_recording()

        # =========================
        # 模拟模式
        # =========================
        elif self.data_source == "sim":
            self.sim_sample_index = 0

            # 20 ms 生成一次数据，约等价于 50 Hz batch 更新
            self.sim_timer.start(20)

        # =========================
        # 离线 EDF 文件回放
        # =========================
        elif self.data_source == "edf":
            if self.edf_player is None or not self.edf_player.is_ready:
                InfoBar.error(
                    title="EDF 文件未加载",
                    content="请重新连接 EDF 文件。",
                    orient=Qt.Horizontal,
                    isClosable=True,
                    position=InfoBarPosition.TOP_RIGHT,
                    duration=3000,
                    parent=self,
                )
                return

            # 回到文件开头（用户可能上次已读到末尾）
            self.edf_player.reset()
            # 同步循环开关：用户可能改了对话框里的开关后重新连接，
            # 但 player 里的 loop 是创建时就锁定的，这里再同步一次
            self.edf_player.loop = bool(self.edf_loop)

            # 与模拟模式一样按 20 ms 触发；
            # 实际每个 tick 取多少样本由 speed 控制（详见 generate_edf_eeg_batch）
            self.edf_timer.start(20)

        else:
            InfoBar.warning(
                title="未知数据源",
                content="当前数据源未设置。",
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=2500,
                parent=self,
            )
            return

        self.collect_status_pill.set_status("采集中", "#1769e0")

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.disconnect_btn.setEnabled(False)

    def stop_collecting(self):
        # 1. 先停止采集状态，防止新的模拟数据进入
        self.collecting = False

        # 2. 停止数据源
        if self.data_source == "ble":
            if self.bt_thread is not None:
                self.bt_thread.stop_recording()

        elif self.data_source == "sim":
            if hasattr(self, "sim_timer") and self.sim_timer.isActive():
                self.sim_timer.stop()

        elif self.data_source == "edf":
            if hasattr(self, "edf_timer") and self.edf_timer.isActive():
                self.edf_timer.stop()

        # 3. 再关闭数据保存
        if hasattr(self, "recorder") and self.recorder is not None:
            self.recorder.close()

        # 4. 更新 UI
        self.collect_status_pill.set_status("未采集", "#8a8f98")

        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.disconnect_btn.setEnabled(True)
    
    def generate_simulated_eeg_batch(self):
        """
        生成模拟四通道 EEG 数据。

        输出：
            batch.shape = [n_samples, 4]
            通道顺序：O1, O2, T3, T4
            TODO 此处已修改！！！ 上方通道顺序需要进行更新
        """

        if not self.collecting:
            return

        if self.data_source != "sim":
            return

        if not hasattr(self, "sim_timer"):
            return

        # 每 20 ms 生成一批数据
        batch_sec = 0.02
        n = max(1, int(self.fs * batch_sec))

        idx = np.arange(
            self.sim_sample_index,
            self.sim_sample_index + n
        )

        t = idx / self.fs

        batch = np.zeros((n, 4), dtype=float)

        f_alpha = 10.0

        # 参考电极信号，幅值较小，包含共同噪声
        a1 = 5.0 * np.sin(2 * np.pi * 1.0 * t) + np.random.normal(0, 2.0, size=n)
        a2 = 5.0 * np.sin(2 * np.pi * 1.2 * t) + np.random.normal(0, 2.0, size=n)

        # 中央区脑电成分
        c3_eeg = (
            25.0 * np.sin(2 * np.pi * f_alpha * t + 0.0)
            + 8.0 * np.sin(2 * np.pi * 20.0 * t)
            + 6.0 * np.sin(2 * np.pi * 6.0 * t)
            + np.random.normal(0, 4.0, size=n)
        )

        c4_eeg = (
            23.0 * np.sin(2 * np.pi * f_alpha * t + 0.35)
            + 7.0 * np.sin(2 * np.pi * 20.0 * t + 0.2)
            + 6.0 * np.sin(2 * np.pi * 6.0 * t + 0.1)
            + np.random.normal(0, 4.0, size=n)
        )

        # 原始通道：A1, C3, C4, A2
        # C3/C4 含有参考成分，后续算法会做 C3-A1 / C4-A2
        batch[:, 0] = a1
        batch[:, 1] = a1 + c3_eeg
        batch[:, 2] = a2 + c4_eeg
        batch[:, 3] = a2

        self.sim_sample_index += n

        # 统一走真实数据入口：
        # 1. 更新 EEG 波形
        # 2. 更新相位估计
        # 3. 检测相位触发
        trigger_events = self.append_eeg_batch(batch)
        
        self.update_phase_locked_background_volume()

        if trigger_events:
            for event in trigger_events:
                self.handle_phase_trigger_event(event)

    # =========================================================
    # 离线 EDF 文件回放：定时回调
    # =========================================================

    def generate_edf_eeg_batch(self):
        """
        QTimer 回调：从 EDFPlayer 取下一批数据，按 speed 控制每 tick 样本数。

        Tick 间隔固定 20 ms。每 tick 取的样本数 = fs * 0.02 * speed：
            1x → 5 个样本（=0.02 s 真实数据，回放 1 秒钟文件耗时 1 秒）
            2x → 10
            4x → 20

        这种"提高每 tick 样本数"的做法比"提高 timer 频率"对 UI 更友好，
        因为 timer 频率不变（20 ms），不会把事件循环挤爆。
        """

        if not self.collecting:
            return
        if self.data_source != "edf":
            return
        if self.edf_player is None or not self.edf_player.is_ready:
            return

        batch_sec = 0.02
        speed = float(self.edf_playback_speed)
        n = max(1, int(round(self.fs * batch_sec * speed)))

        batch = self.edf_player.read_batch(n)

        # 到末尾且非循环模式 → 自动停止
        if batch.shape[0] == 0:
            self._on_edf_finished()
            return

        # 即使不足 n（最后一小段），也照样喂进算法
        trigger_events = self.append_eeg_batch(batch)

        self.update_phase_locked_background_volume()

        if trigger_events:
            for event in trigger_events:
                self.handle_phase_trigger_event(event)

        # 喂完之后再检查一次是否到末尾，如果是、就停掉 timer
        if self.edf_player.is_finished:
            self._on_edf_finished()

    def _on_edf_finished(self):
        """EDF 回放到末尾（非循环模式）的统一收尾。"""
        if hasattr(self, "edf_timer") and self.edf_timer.isActive():
            self.edf_timer.stop()
        # 让 UI 像用户手动按了"停止采集"一样
        if self.collecting:
            self.stop_collecting()
        InfoBar.info(
            title="EDF 回放完成",
            content="已读到文件末尾。可在评估窗口查看本次离线结果。",
            orient=Qt.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP_RIGHT,
            duration=4000,
            parent=self,
        )

    # =========================================================
    # 蓝牙线程回调
    # =========================================================

    def on_bt_data_ready(self, batch):
        """
        蓝牙线程发回 EEG 数据时调用。

        batch.shape = [n_samples, 4]

        当前对应关系：
            Ch1 -> O1
            Ch2 -> O2
            Ch3 -> T3
            Ch4 -> T4
        """

        trigger_events = self.append_eeg_batch(batch)
        
        # 根据最新相位调节背景音乐音量
        self.update_phase_locked_background_volume()

        if trigger_events:
            for event in trigger_events:
                self.handle_phase_trigger_event(event)

    def on_bt_packet_ready(self, packet):
        """
        完整数据包回调。

        packet 中包含：
            timestamp
            eeg
            pack_num
            marker

        当前暂时不用，后续可以用于：
            1. 丢包检测
            2. Marker 保存
            3. 数据落盘
            4. 实验事件同步
        """
        pass

    def on_bt_device_found(self, text):
        print("[BT FOUND]", text)

    def on_bt_status(self, text):
        print("[BT STATUS]", text)

    def on_bt_error(self, text):
        print("[BT ERROR]", text)

        self.connected = False
        self.collecting = False

        self.device_status_pill.set_status("错误", "#e03131")
        self.collect_status_pill.set_status("未采集", "#8a8f98")

        self.connect_btn.setEnabled(True)
        self.disconnect_btn.setEnabled(False)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.device_combo.setEnabled(True)

        InfoBar.error(
            title="蓝牙通信错误",
            content=text,
            orient=Qt.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP_RIGHT,
            duration=6000,
            parent=self,
        )

    def on_bt_connected_changed(self, connected):
        self.connected = connected

        if connected:
            self.device_status_pill.set_status("已连接", "#2f9e44")
            self.collect_status_pill.set_status("未采集", "#8a8f98")

            self.connect_btn.setEnabled(False)
            self.disconnect_btn.setEnabled(True)
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.device_combo.setEnabled(False)

            InfoBar.success(
                title="设备已连接",
                content="BLE EEG 设备连接成功，可以开始采集。",
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=3000,
                parent=self,
            )

        else:
            self.connected = False
            self.collecting = False

            self.device_status_pill.set_status("未连接", "#8a8f98")
            self.collect_status_pill.set_status("未采集", "#8a8f98")

            self.connect_btn.setEnabled(True)
            self.disconnect_btn.setEnabled(False)
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(False)
            self.device_combo.setEnabled(True)

    def on_bt_recording_changed(self, recording):
        self.collecting = recording

        if recording:
            self.collect_status_pill.set_status("采集中", "#1769e0")
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.disconnect_btn.setEnabled(False)
        else:
            self.collect_status_pill.set_status("未采集", "#8a8f98")
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.disconnect_btn.setEnabled(True)

    def on_bt_battery_changed(self, battery):
        print("[BT BATTERY]", battery)

    # =========================================================
    # 关闭窗口
    # =========================================================

    def closeEvent(self, event):
        try:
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

            if hasattr(self, "demo_timer"):
                self.demo_timer.stop()
                
            if hasattr(self, "recorder") and self.recorder is not None:
                self.recorder.close()
            
            if hasattr(self, "music_player") and self.music_player is not None:
                self.music_player.close()

        except Exception as e:
            print("关闭窗口时发生错误：", e)

        event.accept()
    
    # =========================================================
    # 音乐播放
    # =========================================================
    def send_ableton_transport(self, command: str):
        """
        通过 OSC 控制 Ableton Live 的全局播放状态。

        Max for Live 端建议使用：
            [udpreceive 7401]
            |
            [route /alpha_amp /noise_gain /peak_trigger /phase_error /live_play /live_pause /live_restart]

        三个 transport 指令：
            /live_play 1     -> call start_playing
            /live_pause 1    -> call stop_playing
            /live_restart 1  -> set current_song_time 0. 后再 call start_playing
        """

        if getattr(self, "osc_client", None) is None:
            InfoBar.warning(
                title="Ableton OSC 未连接",
                content="未找到 OSC 客户端。请确认已安装 python-osc，并重新运行程序。",
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=3000,
                parent=self,
            )
            print("[OSC] Ableton OSC client is not available.")
            return

        try:
            if command == "play":
                self.osc_client.send_message("/live_play", 1)
                print("[OSC] sent /live_play 1")

                if hasattr(self, "music_status_label"):
                    self.music_status_label.setText("播放状态：Ableton 正在播放")

                if hasattr(self, "music_pause_btn"):
                    self.music_pause_btn.setText("暂停")

            elif command == "pause":
                self.osc_client.send_message("/live_pause", 1)
                print("[OSC] sent /live_pause 1")

                if hasattr(self, "music_status_label"):
                    self.music_status_label.setText("播放状态：Ableton 已暂停/停止")

                if hasattr(self, "music_pause_btn"):
                    self.music_pause_btn.setText("暂停")

            elif command == "restart":
                self.osc_client.send_message("/live_restart", 1)
                print("[OSC] sent /live_restart 1")

                if hasattr(self, "music_status_label"):
                    self.music_status_label.setText("播放状态：Ableton 从头播放")

                if hasattr(self, "music_pause_btn"):
                    self.music_pause_btn.setText("暂停")

            else:
                print(f"[OSC] unknown Ableton transport command: {command}")

        except Exception as e:
            print("[OSC] failed to send Ableton transport command:", e)
            InfoBar.error(
                title="Ableton 控制失败",
                content=str(e),
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=4000,
                parent=self,
            )

    def send_ableton_phase_trigger(self, event):
        """
        把 GUI 红点对应的同一个相位触发事件发送给 Ableton / Max for Live。

        方案 B（钢琴单音映射）：
            Python 不直接出声，只发抽象事件。Max for Live 设备收到后，把
            /peak_trigger 转成一个 C5（MIDI 72）音符送进下游的 MultiSampler，
            由已配好的 Sampler + EQ8 + Utility 整成文档要求的音色。

        Max patch 对应接收：
            [udpreceive 7401]
            |
            [route /alpha_amp /noise_gain /note_dur /peak_trigger /phase_error
                   /live_play /live_pause /live_restart]

        其中：
            /peak_trigger 1  -> 触发一个 C5 音符（事件本体）
            /noise_gain      -> 0~1，在 Max 里 scale 成 velocity（力度）
            /note_dur        -> 音符时长（ms，50 / 110），喂给 makenote 的时长入口
            /alpha_amp       -> 归一化 Alpha 幅值，0~1，纯遥测/显示
            /phase_error     -> 当前触发相位误差，单位 degree，纯遥测/显示

        发送顺序很重要：先发 velocity、时长等参数，最后发 /peak_trigger 脉冲，
        这样 makenote 在收到音高（触发）之前已经拿到正确的力度和时长。
        """

        if event is None:
            return

        if getattr(self, "osc_client", None) is None:
            return

        try:
            phase_error_deg = float(event.get("phase_error_deg", 0.0))

            amp = event.get("amp", None)
            if amp is None:
                alpha_amp_norm = 1.0
            else:
                # 按约 30 µV 作为满量程做简单归一化。
                alpha_amp_norm = float(amp) / 30.0
                alpha_amp_norm = max(0.0, min(1.0, alpha_amp_norm))

            # 力度：文档要求 velocity 固定，这里给满量程 1.0（Max 里 scale 成 127）。
            # 想让力度随 Alpha 幅值变化，把下一行改成 alpha_amp_norm 即可。
            note_velocity_norm = 1.0

            note_dur_ms = float(getattr(self, "clas_note_dur_ms", 110))

            # 先发连续/参数，最后发触发脉冲。
            self.osc_client.send_message("/alpha_amp", alpha_amp_norm)
            self.osc_client.send_message("/phase_error", phase_error_deg)
            self.osc_client.send_message("/noise_gain", note_velocity_norm)
            self.osc_client.send_message("/note_dur", note_dur_ms)
            self.osc_client.send_message("/peak_trigger", 1)

            # 调试需要时可以打开这一行
            # print(f"[OSC-B] C5 note: vel={note_velocity_norm:.2f}, "
            #       f"dur={note_dur_ms:.0f}ms, err={phase_error_deg:.1f}deg")

        except Exception as e:
            print("[OSC] send to Ableton failed:", e)

    def handle_phase_trigger_event(self, event):
        """
        相位到达目标点时触发：
            1. 播放粉红噪声短声
            2. 在相位趋势图中标记触发点
        """

        if event is None:
            return

        # 1. 本地 pygame 粉红噪声保持关闭，避免和 Ableton 里的粉红噪声重复发声。
        #    如果以后不走 Ableton，而是想直接用 Python 播放粉噪，再打开 self.noise_player.trigger_pink()。
        # if hasattr(self, "noise_player") and self.noise_player is not None:
        #     self.noise_player.trigger_pink()

        # 2. 相位图中标记触发点，也就是 GUI 上看到的红点。
        if hasattr(self, "add_phase_trigger_marker"):
            self.add_phase_trigger_marker(event)

        # 3. 把同一个触发事件发给 Ableton / Max for Live。
        #    这样红点、粉噪、主音乐变闷由同一个 trigger event 驱动。
        self.send_ableton_phase_trigger(event)

        # print(
        #     "[PHASE TRIGGER]",
        #     f't={event.get("time"):.3f}s',
        #     f'phase={event.get("phase_deg"):.1f}°',
        #     f'target={event.get("target_phase_deg"):.1f}°',
        #     f'err={event.get("phase_error_deg"):.1f}°',
        #     f'f_alpha={event.get("f_alpha")}',
        # )
        
        if hasattr(self, "recorder") and self.recorder is not None:
            self.recorder.write_trigger(event)
        
    def on_background_noise_changed(self, text):
        if not hasattr(self, "noise_player"):
            return

        if "白噪声" in text:
            self.noise_player.set_background("white")
        elif "粉红噪声" in text:
            self.noise_player.set_background("pink")
        elif "棕噪声" in text:
            self.noise_player.set_background("brown")
        else:
            self.noise_player.set_background("none")

    def on_target_phase_changed(self, text):
        if "90" in text:
            phase_deg = 90.0
        elif "180" in text:
            phase_deg = 180.0
        elif "270" in text:
            phase_deg = 270.0
        else:
            phase_deg = 0.0

        if hasattr(self, "algorithm_manager"):
            self.algorithm_manager.set_phase_trigger_target_deg(phase_deg)

        print(f"[PHASE TARGET] {phase_deg} deg")
        
    def open_music_dialog(self):
        self.music_dialog = MusicSelectDialog(
            parent=self,
            noise_player=self.noise_player,
            music_player=self.music_player,
        )

        self.music_dialog.apply_theme()

        if self.music_dialog.exec_():
            item = self.music_dialog.selected_item
            if item is None:
                return

            self.set_audio_mix(
                music_volume=item.get("music_volume", self.music_volume),
                noise_volume=item.get("noise_volume", self.noise_volume),
                total_volume=item.get("total_volume", self.total_audio_volume),
                mix_ratio=item.get("mix_ratio", self.audio_mix_ratio),
            )

            InfoBar.success(
                title="音乐设置完成",
                content=f"当前选择：{item.get('label', '--')}",
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=2500,
                parent=self,
            )
    
    def set_audio_mix(
        self,
        music_volume,
        noise_volume,
        total_volume=None,
        mix_ratio=None,
    ):
        """
        保存音乐 / 噪声的相对音量配置。

        注意：
            如果开启了相位锁定音量调制，
            noise_volume 可以作为噪声音量的基础缩放系数。
        """

        self.music_volume = float(max(0.0, min(1.0, music_volume)))
        self.noise_volume = float(max(0.0, min(1.0, noise_volume)))

        if total_volume is not None:
            self.total_audio_volume = float(max(0.0, min(1.0, total_volume)))

        if mix_ratio is not None:
            self.audio_mix_ratio = float(max(0.0, min(1.0, mix_ratio)))

        if hasattr(self, "music_player") and self.music_player is not None:
            self.music_player.set_volume(self.music_volume)

        if hasattr(self, "noise_player") and self.noise_player is not None:
            # 如果没有开启相位音量调制，则直接设置噪声音量
            if not getattr(self, "phase_volume_control_enabled", False):
                # self.noise_player.set_background_volume(self.noise_volume)
                # TODO 此处需要后续修改
                base_noise_volume = getattr(self, "noise_volume", 1.0)
                final_noise_volume = self.noise_volume * base_noise_volume
                final_noise_volume = max(0.0, min(1.0, final_noise_volume))

                self.noise_player.set_background_volume(final_noise_volume)
    
    def open_iaf_dialog(self):
        if self.iaf_dialog is None:
            self.iaf_dialog = IAFDialog(self)

        self.iaf_dialog.apply_theme()
        self.iaf_dialog.show()
        self.iaf_dialog.raise_()
        self.iaf_dialog.activateWindow()

        if hasattr(self, "iaf_time_history") and hasattr(self, "iaf_history"):
            t = np.asarray(self.iaf_time_history, dtype=float)
            f = np.asarray(self.iaf_history, dtype=float)
            self.iaf_dialog.update_curve(t, f)
    
    def end_intervention(self):
        """
        结束干预并查看效果：
            1. 停止采集；
            2. 关闭数据保存；
            3. 打开统一的 SessionReportDialog（合并了原来的相位评估
               + 干预效果两个窗口，并新增 α-CLAS 指标全集中的
               PLV / α 绝对功率 / IAF / FAA / 1/f / Phase-locked ERP 等指标）。
        """

        session_dir = None

        if hasattr(self, "recorder") and self.recorder is not None:
            session_dir = getattr(self.recorder, "session_dir", None)

        if self.collecting:
            self.stop_collecting()

        # stop_collecting() 后 recorder 可能已经关闭，但 session_dir 应该仍然保留
        if session_dir is None:
            if hasattr(self, "recorder") and self.recorder is not None:
                session_dir = getattr(self.recorder, "session_dir", None)

        if session_dir is None:
            InfoBar.warning(
                title="无可评估数据",
                content="当前没有找到本次干预的 session 数据。",
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=3500,
                parent=self,
            )
            return

        default_target_phase_deg = 0.0

        if hasattr(self, "target_phase_combo"):
            text = self.target_phase_combo.currentText()
            if "90" in text:
                default_target_phase_deg = 90.0
            elif "180" in text:
                default_target_phase_deg = 180.0
            elif "270" in text:
                default_target_phase_deg = 270.0
            else:
                default_target_phase_deg = 0.0

        # 单一窗口；以前的 phase_evaluation_dialog / intervention_effect_dialog
        # 现在合并到 session_report_dialog（带顶部 tab，像网页一样切换页面）。
        self.session_report_dialog = SessionReportDialog(
            session_dir=session_dir,
            fs=self.fs,
            default_target_phase_deg=default_target_phase_deg,
            parent=self,
        )

        self.session_report_dialog.apply_theme()
        self.session_report_dialog.show()
        self.session_report_dialog.raise_()
        self.session_report_dialog.activateWindow()
    
    def update_phase_locked_background_volume(self):
        """
        用户设置噪声基础音量
                ↓
        相位调制根据 cos(phase-target) 生成动态系数
                ↓
        最终噪声音量 = 用户基础噪声音量 × 相位调制音量
        """
        if not self.phase_volume_control_enabled:
            return

        if not hasattr(self, "algorithm_manager"):
            return

        if not hasattr(self, "noise_player"):
            return

        now = time.time()

        if now - self.last_volume_update_time < self.volume_update_interval_sec:
            return

        self.last_volume_update_time = now

        volume_info = self.algorithm_manager.compute_phase_locked_volume()

        if volume_info is None:
            return

        phase_volume = volume_info["volume"]

        # 关键：把播放器中的噪声音量作为缩放系数
        base_noise_volume = getattr(self, "noise_volume", 1.0)

        final_noise_volume = phase_volume * base_noise_volume
        final_noise_volume = max(0.0, min(1.0, final_noise_volume))

        self.noise_player.set_background_volume(final_noise_volume)

        if hasattr(self, "phase_volume_label"):
            self.phase_volume_label.setText(
                f"相位音量：{final_noise_volume:.2f} | "
                f"误差：{volume_info['phase_error_deg']:.1f}°"
            )
    
    def on_phase_volume_control_changed(self, text):
        enabled = "开启" in text

        self.phase_volume_control_enabled = enabled

        if hasattr(self, "algorithm_manager"):
            self.algorithm_manager.config.phase_volume_enabled = enabled

        if not enabled and hasattr(self, "noise_player"):
            # 关闭后恢复一个固定背景音量
            self.noise_player.set_background_volume(0.18)

        InfoBar.info(
            title="相位音量调制",
            content="已开启" if enabled else "已关闭",
            orient=Qt.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP_RIGHT,
            duration=2000,
            parent=self,
        )
    
    # TODO 打开音乐选择子界面
    def open_music_type_dialog(self, music_type):
        dialog = MusicSelectDialog(
            music_type=music_type,
            parent=self,
            current_music_volume=getattr(self, "music_volume", 0.45),
            # current_noise_volume=getattr(self, "noise_volume", 0.18),
        )

        dialog.apply_theme()

        if not dialog.exec_():
            return

        item = dialog.selected_item

        if item is None:
            return

        self.current_music_item = item
        self.music_volume = float(item.get("music_volume", self.music_volume))
        # self.noise_volume = float(item.get("noise_volume", self.noise_volume))

        # TODO 此处逻辑注意！！
        try:
            self.music_player.load(item["path"])
            self.music_player.set_volume(self.music_volume)

            if hasattr(self, "noise_player") and self.noise_player is not None:
                if hasattr(self.noise_player, "set_background_volume"):
                    # self.noise_player.set_background_volume(self.noise_volume)
                    pass

                if hasattr(self.noise_player, "set_trigger_volume"):
                    # self.noise_player.set_trigger_volume(self.noise_volume)
                    pass

            if hasattr(self, "current_music_label"):
                self.current_music_label.setText(f"当前音乐：{item['label']}")

            if hasattr(self, "music_status_label"):
                self.music_status_label.setText("播放状态：已选择，等待播放")

            InfoBar.success(
                title="音乐已选择",
                content=f"当前选择：{item['label']}",
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=2500,
                parent=self,
            )

        except Exception as e:
            InfoBar.error(
                title="音乐加载失败",
                content=str(e),
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=4000,
                parent=self,
            )
    
    def play_current_music(self):
        if self.current_music_item is None:
            InfoBar.warning(
                title="未选择音乐",
                content="请先选择注意力音乐、冥想音乐或情绪音乐。",
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=2500,
                parent=self,
            )
            return

        try:
            if not self.music_player.is_loaded():
                self.music_player.load(self.current_music_item["path"])

            self.music_player.set_volume(self.music_volume)
            self.music_player.play(loop=True)

            if hasattr(self, "music_status_label"):
                self.music_status_label.setText("播放状态：正在播放")

            if hasattr(self, "music_pause_btn"):
                self.music_pause_btn.setText("暂停")

        except Exception as e:
            InfoBar.error(
                title="播放失败",
                content=str(e),
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP_RIGHT,
                duration=4000,
                parent=self,
            )

    def pause_or_resume_music(self):
        if self.current_music_item is None:
            return

        if not self.music_player.is_loaded():
            return

        if self.music_player.is_paused():
            self.music_player.resume()

            if hasattr(self, "music_pause_btn"):
                self.music_pause_btn.setText("暂停")

            if hasattr(self, "music_status_label"):
                self.music_status_label.setText("播放状态：正在播放")

        elif self.music_player.is_playing():
            self.music_player.pause()

            if hasattr(self, "music_pause_btn"):
                self.music_pause_btn.setText("继续")

            if hasattr(self, "music_status_label"):
                self.music_status_label.setText("播放状态：已暂停")


    def stop_current_music(self):
        if hasattr(self, "music_player") and self.music_player is not None:
            self.music_player.stop()

        if hasattr(self, "music_status_label"):
            self.music_status_label.setText("播放状态：已结束")

        if hasattr(self, "music_pause_btn"):
            self.music_pause_btn.setText("暂停")

def main():
    app = QApplication(sys.argv)
    
    font = QFont("Times New Roman")
    font.setPointSize(8)
    app.setFont(font)

    setTheme(Theme.LIGHT)
    pg.setConfigOptions(antialias=True)

    window = EEGAppWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()