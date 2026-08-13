# backThreads.py
# -*- coding: utf-8 -*-

import time
import re
import csv
import threading
import concurrent.futures

import numpy as np

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None

from PyQt5.QtCore import QThread, pyqtSignal

from neurosdk.scanner import Scanner
from filters_lib import filters_sdk, filter_types
from neurosdk.cmn_types import *


class NeuroSDKEEGThread(QThread):
    """
    NeuroSDK EEG 蓝牙通信线程。

    功能：
        1. 扫描设备
        2. 连接设备
        3. 启动 / 停止 EEG 信号采集
        4. 接收 Ch1-Ch4
        5. 可选滤波
        6. 将数据通过 PyQt 信号发送给主界面

    输出：
        data_ready.emit(batch)

    batch 格式：
        shape = [n_samples, 4]

        当前输出顺序：
        batch[:, 0] = A1
        batch[:, 1] = C3
        batch[:, 2] = C4
        batch[:, 3] = A2
    """

    data_ready = pyqtSignal(object)
    packet_ready = pyqtSignal(object)

    status_changed = pyqtSignal(str)
    error_occurred = pyqtSignal(str)
    device_found = pyqtSignal(str)

    connected_changed = pyqtSignal(bool)
    recording_changed = pyqtSignal(bool)
    battery_changed = pyqtSignal(object)

    def __init__(
        self,
        scan_seconds=10,
        fs=500,
        use_filter=True,
        save_csv=False,
        csv_path="eeg_log.csv",
        device_index=0,
        parent=None,
    ):
        super().__init__(parent)

        self.scan_seconds = scan_seconds
        self.fs = fs
        self.use_filter = use_filter

        self.save_csv = save_csv
        self.csv_path = csv_path
        self.csv_file = None
        self.csv_writer = None
        self.csv_lock = threading.Lock()

        self.device_index = device_index

        self.scanner = None
        self.sensor = None

        self._quit_event = threading.Event()
        self._start_record_event = threading.Event()
        self._stop_record_event = threading.Event()

        self._connected = False
        self._recording = False

        self.filter_lists = self._create_filter_lists()

    # =========================================================
    # 外部控制接口
    # =========================================================

    def start_recording(self):
        """
        UI 点击“开始采集”时调用。
        """
        self._stop_record_event.clear()
        self._start_record_event.set()

    def stop_recording(self):
        """
        UI 点击“停止采集”时调用。
        """
        self._start_record_event.clear()
        self._stop_record_event.set()

    def stop_thread(self):
        """
        UI 点击“断开设备”或关闭窗口时调用。
        """
        self._quit_event.set()
        self._stop_record_event.set()

    # =========================================================
    # 滤波器
    # =========================================================

    def _create_filter_lists(self):
        """
        每个通道独立创建一套滤波链。

            60 Hz 陷波
            50 Hz 陷波
            30 Hz 低通
            4 Hz 高通

        注意：
            如果后续要分析 Delta 或慢波，建议把 4 Hz 高通改为 0.5 Hz。
        """

        filter_lists = []

        for _ in range(4):
            flist = filters_sdk.FilterList()

            params = [
                (filter_types.FilterType.ft_band_stop, self.fs, 60),
                (filter_types.FilterType.ft_band_stop, self.fs, 50),
                (filter_types.FilterType.ft_lp, self.fs, 30),
                (filter_types.FilterType.ft_hp, self.fs, 4),
            ]

            for ftype, fs, fc in params:
                f = filters_sdk.Filter()
                f.init_by_param(filter_types.FilterParam(ftype, fs, fc))
                flist.add_filter(f)

            filter_lists.append(flist)

        return filter_lists

    def _apply_filters(self, raw_batch):
        """
        raw_batch:
            shape = [n_samples, 4]
        """

        if not self.use_filter:
            return raw_batch

        filtered_channels = []

        for ch in range(4):
            ch_data = raw_batch[:, ch].astype(float).tolist()
            filtered = self.filter_lists[ch].filter_array(ch_data)
            filtered_channels.append(np.asarray(filtered, dtype=np.float64))

        return np.column_stack(filtered_channels)

    # =========================================================
    # NeuroSDK 回调函数
    # =========================================================

    def _on_sensors_changed(self, scanner, sensors):
        for sensor_info in sensors:
            text = str(sensor_info)
            self.device_found.emit(text)
            self.status_changed.emit(f"发现设备：{text}")

    def _on_sensor_state_changed(self, sensor, state):
        name = getattr(sensor, "name", "Unknown")
        self.status_changed.emit(f"设备状态变化：{name} -> {state}")

    def _on_battery_changed(self, sensor, battery):
        self.battery_changed.emit(battery)
        self.status_changed.emit(f"电池电量：{battery}")

    def _on_signal_received(self, sensor, data):
        """
        NeuroSDK 数据回调。

        注意：
            这里处于后台线程 / SDK 回调环境，不能直接操作 GUI。
            必须通过 pyqtSignal 发给主线程。
        """

        if data is None or len(data) == 0:
            return

        try:
            # NeuroSDK 原始值转换为 μV
            ch1 = np.asarray([x.Ch1 for x in data], dtype=np.float64) * 1e6
            ch2 = np.asarray([x.Ch2 for x in data], dtype=np.float64) * 1e6
            ch3 = np.asarray([x.Ch3 for x in data], dtype=np.float64) * 1e6
            ch4 = np.asarray([x.Ch4 for x in data], dtype=np.float64) * 1e6

            # 当前输出顺序：
            # batch[:, 0] = A1
            # batch[:, 1] = C3
            # batch[:, 2] = C4
            # batch[:, 3] = A2
            raw_batch = np.column_stack([ch1, ch2, ch3, ch4])
            eeg_batch = self._apply_filters(raw_batch)

            pack_nums = [getattr(x, "PackNum", None) for x in data]
            markers = [getattr(x, "Marker", None) for x in data]
            timestamp = time.time()

            if self.save_csv:
                self._write_csv(timestamp, pack_nums, eeg_batch, markers)

            # 给 UI 绘图使用
            self.data_ready.emit(eeg_batch)

            # 给后续保存、丢包检查、事件标记使用
            self.packet_ready.emit({
                "timestamp": timestamp,
                "eeg": eeg_batch,
                "pack_num": pack_nums,
                "marker": markers,
            })

        except Exception as e:
            self.error_occurred.emit(f"EEG 数据解析失败：{e}")

    def _write_csv(self, timestamp, pack_nums, eeg_batch, markers):
        if self.csv_writer is None:
            return

        with self.csv_lock:
            for i in range(eeg_batch.shape[0]):
                pack = pack_nums[i] if i < len(pack_nums) else None
                marker = markers[i] if i < len(markers) else None

                self.csv_writer.writerow([
                    timestamp,
                    pack,
                    eeg_batch[i, 0],
                    eeg_batch[i, 1],
                    eeg_batch[i, 2],
                    eeg_batch[i, 3],
                    marker,
                ])

    # =========================================================
    # 线程主体
    # =========================================================

    def run(self):
        try:
            self._prepare_runtime_state()
            self._open_csv_if_needed()

            self.status_changed.emit("正在初始化 NeuroSDK Scanner...")

            self.scanner = Scanner([SensorFamily.LEHeadPhones2])
            self.scanner.sensorsChanged = self._on_sensors_changed

            # -------------------------------------------------
            # 1. 扫描设备
            # -------------------------------------------------
            self.status_changed.emit(f"开始扫描设备，持续 {self.scan_seconds} 秒...")
            self.scanner.start()

            t0 = time.time()
            while not self._quit_event.is_set():
                if time.time() - t0 >= self.scan_seconds:
                    break
                self.msleep(100)

            self.scanner.stop()
            self.status_changed.emit("设备扫描结束")

            if self._quit_event.is_set():
                return

            sensors_info = self.scanner.sensors()

            if sensors_info is None or len(sensors_info) == 0:
                self.error_occurred.emit("未发现 EEG 蓝牙设备")
                return

            self.status_changed.emit(f"共发现 {len(sensors_info)} 个设备")

            if self.device_index >= len(sensors_info):
                self.device_index = 0

            current_sensor_info = sensors_info[self.device_index]
            self.status_changed.emit(f"正在连接设备：{current_sensor_info}")

            # -------------------------------------------------
            # 2. 创建 sensor 对象
            # -------------------------------------------------
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(self.scanner.create_sensor, current_sensor_info)

                while not future.done():
                    if self._quit_event.is_set():
                        return
                    self.msleep(50)

                self.sensor = future.result()

            if self.sensor is None:
                self.error_occurred.emit("设备连接失败：sensor 对象为空")
                return

            self.sensor.sensorStateChanged = self._on_sensor_state_changed
            self.sensor.batteryChanged = self._on_battery_changed

            if self.sensor.is_supported_feature(SensorFeature.Signal):
                self.sensor.signalDataReceived = self._on_signal_received
            else:
                self.error_occurred.emit("当前设备不支持 Signal 数据流")
                return

            self._connected = True
            self.connected_changed.emit(True)

            sensor_name = getattr(self.sensor, "name", str(current_sensor_info))
            self.status_changed.emit(f"设备已连接：{sensor_name}")

            # -------------------------------------------------
            # 3. 等待 UI 的开始 / 停止采集命令
            # -------------------------------------------------
            while not self._quit_event.is_set():

                if self._start_record_event.is_set() and not self._recording:
                    self._start_record_event.clear()
                    self._start_signal()

                if self._stop_record_event.is_set() and self._recording:
                    self._stop_record_event.clear()
                    self._stop_signal()

                self.msleep(50)

        except Exception as e:
            self.error_occurred.emit(f"蓝牙线程异常：{e}")

        finally:
            self._cleanup()

    def _prepare_runtime_state(self):
        self._quit_event.clear()
        self._start_record_event.clear()
        self._stop_record_event.clear()

        self._connected = False
        self._recording = False

    def _open_csv_if_needed(self):
        if not self.save_csv:
            return

        self.csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            "timestamp",
            "PackNum",
            "Ch1",
            "Ch2",
            "Ch3",
            "Ch4",
            "Marker",
        ])

    def _start_signal(self):
        if self.sensor is None:
            self.error_occurred.emit("无法开始采集：设备未连接")
            return

        try:
            if self.sensor.is_supported_command(SensorCommand.StartSignal):
                self.sensor.exec_command(SensorCommand.StartSignal)
                self._recording = True
                self.recording_changed.emit(True)
                self.status_changed.emit("EEG 信号采集已开始")
            else:
                self.error_occurred.emit("当前设备不支持 StartSignal 命令")

        except Exception as e:
            self.error_occurred.emit(f"启动 EEG 采集失败：{e}")

    def _stop_signal(self):
        if self.sensor is None:
            return

        try:
            if self.sensor.is_supported_command(SensorCommand.StopSignal):
                self.sensor.exec_command(SensorCommand.StopSignal)

            self._recording = False
            self.recording_changed.emit(False)
            self.status_changed.emit("EEG 信号采集已停止")

        except Exception as e:
            self.error_occurred.emit(f"停止 EEG 采集失败：{e}")

    def _cleanup(self):
        try:
            if self.sensor is not None:
                if self._recording:
                    try:
                        self._stop_signal()
                    except Exception:
                        pass

                try:
                    self.sensor.disconnect()
                except Exception:
                    pass

                self.sensor = None

            if self.scanner is not None:
                try:
                    self.scanner.stop()
                except Exception:
                    pass

                self.scanner = None

            if self.csv_file is not None:
                try:
                    self.csv_file.flush()
                    self.csv_file.close()
                except Exception:
                    pass

                self.csv_file = None
                self.csv_writer = None

        finally:
            self._connected = False
            self._recording = False

            self.recording_changed.emit(False)
            self.connected_changed.emit(False)
            self.status_changed.emit("蓝牙通信线程已退出")


class SerialEEGThread(QThread):
    """
    串口 EEG 通信线程。

    期望 MCU 每行发送 4 个 EEG 通道值，逗号或空白分隔，例如：
        100.0, -50.2, 120.5, -48.7\n
    如果 MCU 的数据格式不同，请根据实际协议修改 _parse_line。
    """

    data_ready = pyqtSignal(object)
    packet_ready = pyqtSignal(object)

    status_changed = pyqtSignal(str)
    error_occurred = pyqtSignal(str)
    connected_changed = pyqtSignal(bool)
    recording_changed = pyqtSignal(bool)
    battery_changed = pyqtSignal(object)

    def __init__(
        self,
        port,
        baudrate=921600,
        fs=500,
        use_filter=True,
        save_csv=False,
        csv_path="eeg_log.csv",
        parent=None,
    ):
        super().__init__(parent)

        self.port = port
        self.baudrate = baudrate
        self.fs = fs
        self.use_filter = use_filter

        self.save_csv = save_csv
        self.csv_path = csv_path
        self.csv_file = None
        self.csv_writer = None
        self.csv_lock = threading.Lock()

        self.serial = None
        self._quit_event = threading.Event()
        self._start_record_event = threading.Event()
        self._stop_record_event = threading.Event()
        self._connected = False
        self._recording = False

        self.filter_lists = self._create_filter_lists()

    def start_recording(self):
        self._stop_record_event.clear()
        self._start_record_event.set()

    def stop_recording(self):
        self._start_record_event.clear()
        self._stop_record_event.set()

    def stop_thread(self):
        self._quit_event.set()
        self._stop_record_event.set()

    def _create_filter_lists(self):
        filter_lists = []

        for _ in range(4):
            flist = filters_sdk.FilterList()

            params = [
                (filter_types.FilterType.ft_band_stop, self.fs, 60),
                (filter_types.FilterType.ft_band_stop, self.fs, 50),
                (filter_types.FilterType.ft_lp, self.fs, 30),
                (filter_types.FilterType.ft_hp, self.fs, 4),
            ]

            for ftype, fs, fc in params:
                f = filters_sdk.Filter()
                f.init_by_param(filter_types.FilterParam(ftype, fs, fc))
                flist.add_filter(f)

            filter_lists.append(flist)

        return filter_lists

    def _apply_filters(self, raw_batch):
        if not self.use_filter:
            return raw_batch

        filtered_channels = []
        for ch in range(4):
            ch_data = raw_batch[:, ch].astype(float).tolist()
            filtered = self.filter_lists[ch].filter_array(ch_data)
            filtered_channels.append(np.asarray(filtered, dtype=np.float64))

        return np.column_stack(filtered_channels)

    def _open_port(self):
        if serial is None:
            raise RuntimeError("pyserial 未安装，请运行：pip install pyserial")

        self.serial = serial.Serial(self.port, self.baudrate, timeout=1.0)
        if not self.serial.is_open:
            self.serial.open()

    def _close_port(self):
        try:
            if self.serial is not None and self.serial.is_open:
                self.serial.close()
        except Exception:
            pass

    def _parse_line(self, line):
        text = line.strip()

        if not text:
            return None

        # 去掉ESP32发送的数据标签
        if "channel_uV:" in text:
            text = text.split("channel_uV:")[-1]

        # 按逗号、空格、分号分割
        parts = [p for p in re.split(r"[\s,;]+", text) if p]

        if len(parts) < 4:
            return None

        try:
            values = [float(parts[i]) for i in range(4)]
        except ValueError:
            return None

        return values

    def run(self):
        if serial is None:
            self.error_occurred.emit("pyserial 未安装，请运行：pip install pyserial")
            return

        try:
            self._open_port()
        except Exception as e:
            self.error_occurred.emit(f"串口打开失败：{e}")
            return

        self.status_changed.emit(f"串口已打开：{self.port}@{self.baudrate}")
        self.connected_changed.emit(True)
        self._connected = True

        try:
            while not self._quit_event.is_set():
                try:
                    if self.serial is None or not self.serial.is_open:
                        self._open_port()

                    raw_line = self.serial.readline()
                    if not raw_line:
                        continue

                    try:
                        line = raw_line.decode("utf-8", errors="ignore")
                    except Exception:
                        continue

                    values = self._parse_line(line)
                    if values is None:
                        continue

                    raw_batch = np.asarray([values], dtype=np.float64)
                    eeg_batch = self._apply_filters(raw_batch)
                    timestamp = time.time()

                    self.data_ready.emit(eeg_batch)
                    self.packet_ready.emit({
                        "timestamp": timestamp,
                        "eeg": eeg_batch,
                        "source": "serial",
                    })
                except Exception as inner_exc:
                    self.error_occurred.emit(f"串口读取失败：{inner_exc}")
                    time.sleep(0.5)
                    continue
        finally:
            self._close_port()
            self._connected = False
            self.connected_changed.emit(False)
            self.status_changed.emit("串口线程已退出")
