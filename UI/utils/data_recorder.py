# utils/data_recorder.py
# -*- coding: utf-8 -*-

import os
import csv
import json
from datetime import datetime
import numpy as np


class SessionDataRecorder:
    """
    Session recorder.

    Key change in this version:
    - raw_eeg.csv uses sample_index / fs as the per-sample timestamp.
      This avoids assigning the same wall-clock time to every sample in a batch.
    - triggers.csv records the trigger sample_index when it is available.
      Offline phase evaluation can then align triggers to raw EEG by sample index,
      instead of relying on wall-clock/UI callback timing.
    """

    def __init__(self, root_dir="logs"):
        self.root_dir = root_dir
        self.session_dir = None

        self.raw_file = None
        self.metric_file = None
        self.trigger_file = None

        self.raw_writer = None
        self.metric_writer = None
        self.trigger_writer = None

        self.sample_index = 0
        self.fs = None
        self.channel_names = None
        self.device_type = None

        self.is_recording = False

    def start_session(self, fs, channel_names, device_type):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = os.path.join(self.root_dir, f"session_{ts}")
        os.makedirs(self.session_dir, exist_ok=True)

        self.fs = float(fs) if fs is not None else None
        self.channel_names = list(channel_names) if channel_names is not None else ["A1", "C3", "C4", "A2"]
        self.device_type = device_type

        self.raw_file = open(os.path.join(self.session_dir, "raw_eeg.csv"), "w", newline="", encoding="utf-8")
        self.metric_file = open(os.path.join(self.session_dir, "metrics.csv"), "w", newline="", encoding="utf-8")
        self.trigger_file = open(os.path.join(self.session_dir, "triggers.csv"), "w", newline="", encoding="utf-8")

        self.raw_writer = csv.writer(self.raw_file)
        self.metric_writer = csv.writer(self.metric_file)
        self.trigger_writer = csv.writer(self.trigger_file)

        self.raw_writer.writerow([
            "timestamp_sec",       # strict sample clock: sample_index / fs
            "sample_index",
            "A1_uV",
            "C3_uV",
            "C4_uV",
            "A2_uV",
            "source",
        ])
        self.metric_writer.writerow([
            "time_sec",

            "attention",
            "attention_level",

            "meditation",
            "meditation_level",

            "emotion",
            "emotion_level",

            "arousal_va",
            "arousal_va_level",

            "valence_faa",
            "valence_faa_level",

            "phase_deg",
            "alpha_freq_hz",

            "signal_quality_score",
            "signal_quality_level",
        ])
        self.trigger_writer.writerow([
            "time_sec",            # strict sample clock when sample_index is available
            "sample_index",        # preferred key for offline alignment
            "phase_deg",
            "target_phase_deg",
            "phase_error_deg",
            "f_alpha",
            "amp",
            "phase_method",
            "phase_source",
        ])

        meta = {
            "fs": self.fs,
            "channel_names": ["A1", "C3", "C4", "A2"],
            "device_type": device_type,
            "created_at": ts,
            "derived_channel_names": ["C3-A1", "C4-A2"],
            "algorithm_reference": "central_bipolar",
            "time_base": "sample_index/fs",
            "trigger_alignment": "sample_index_preferred",
        }
        with open(os.path.join(self.session_dir, "session_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        self.sample_index = 0
        self.is_recording = True

    def write_raw_batch(self, batch, current_time_sec=None, source="unknown"):
        """
        Write raw EEG samples.

        current_time_sec is kept for API compatibility, but it is no longer used
        as the timestamp for every sample in a batch. The stored timestamp is
        sample_index / fs, which is the same clock used by the phase estimator.
        """
        if not self.is_recording:
            return

        if self.raw_writer is None or self.raw_file is None:
            return

        if self.raw_file.closed:
            return

        batch = np.asarray(batch)

        if batch.ndim != 2 or batch.shape[1] != 4:
            return

        fs = self.fs
        n = batch.shape[0]

        for i in range(n):
            sample_idx = int(self.sample_index)
            if fs is not None and fs > 0:
                timestamp_sec = sample_idx / float(fs)
            elif current_time_sec is not None:
                timestamp_sec = float(current_time_sec)
            else:
                timestamp_sec = float(sample_idx)

            self.raw_writer.writerow([
                timestamp_sec,
                sample_idx,
                # 含义 A1, C3, C4, A2
                batch[i, 0],
                batch[i, 1],
                batch[i, 2],
                batch[i, 3],
                source,
            ])
            self.sample_index += 1

    def write_metrics(
        self,
        time_sec,

        attention,
        attention_level,

        meditation,
        meditation_level,

        emotion,
        emotion_level,

        arousal_va,
        arousal_va_level,

        valence_faa,
        valence_faa_level,

        phase_deg,
        alpha_freq_hz,

        signal_quality_score,
        signal_quality_level,
    ):
        if not self.is_recording:
            return

        if self.metric_writer is None or self.metric_file is None:
            return

        if self.metric_file.closed:
            return

        self.metric_writer.writerow([
            time_sec,

            attention,
            attention_level,

            meditation,
            meditation_level,

            emotion,
            emotion_level,

            arousal_va,
            arousal_va_level,

            valence_faa,
            valence_faa_level,

            phase_deg,
            alpha_freq_hz,

            signal_quality_score,
            signal_quality_level,
        ])

    def write_trigger(self, event):
        if not self.is_recording:
            return

        if self.trigger_writer is None or self.trigger_file is None:
            return

        if self.trigger_file.closed:
            return

        if event is None:
            return

        # New trigger events should already expose sample_index at top level.
        # Keep compatibility with nested extra_info produced by older code.
        sample_index = event.get("sample_index", None)
        extra_info = event.get("extra_info", None)
        if sample_index is None and isinstance(extra_info, dict):
            sample_index = extra_info.get("sample_index", None)

        try:
            sample_index_int = int(sample_index) if sample_index is not None and np.isfinite(float(sample_index)) else None
        except Exception:
            sample_index_int = None

        if sample_index_int is not None and self.fs is not None and self.fs > 0:
            time_sec = sample_index_int / float(self.fs)
        else:
            time_sec = event.get("time")

        phase_method = event.get("phase_method", None)
        phase_source = event.get("phase_source", None)
        if isinstance(extra_info, dict):
            if phase_method is None:
                phase_method = extra_info.get("phase_method", None)
            if phase_source is None:
                phase_source = extra_info.get("phase_source", None)

        self.trigger_writer.writerow([
            time_sec,
            sample_index_int,
            event.get("phase_deg"),
            event.get("target_phase_deg"),
            event.get("phase_error_deg"),
            event.get("f_alpha"),
            event.get("amp"),
            phase_method,
            phase_source,
        ])

    def close(self):
        self.is_recording = False

        for f in [self.raw_file, self.metric_file, self.trigger_file]:
            if f is not None:
                try:
                    if not f.closed:
                        f.flush()
                        f.close()
                except Exception:
                    pass

        self.raw_file = None
        self.metric_file = None
        self.trigger_file = None

        self.raw_writer = None
        self.metric_writer = None
        self.trigger_writer = None
