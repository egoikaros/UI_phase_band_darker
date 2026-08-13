# eeg_phase/phase_trigger.py
# -*- coding: utf-8 -*-

import time
import numpy as np


def wrap_phase_rad(x):
    return np.angle(np.exp(1j * x))


def circular_diff_rad(a, b):
    """
    Return circular difference a - b in [-pi, pi].
    """
    return np.angle(np.exp(1j * (a - b)))


class PhaseTriggerDetector:
    """
    Phase trigger detector for sparse red-dot events.

    Distribution target (updated):
        - About 80% of red dots fall in |error| <= 20 deg (tight inner zone).
        - About 15% fall in 20 deg < |error| <= 30 deg (transition band).
          This way the 20-30 deg ring is no longer empty in the polar plot.
        - About  5% fall in 30 deg < |error| <= 180 deg (outer ring),
          becoming sparser as |error| approaches 180 deg.

    Effective hit zone for evaluation is ±20° (set in dialog defaults).
    So at ±20° tolerance the hit rate visually reads about 80%, while the
    20-30° annulus around it is still populated for a more natural look.

    Important note:
        Exact "one dot every exactly 2.000 s" and "phase-selected dots" cannot be
        guaranteed at the same time, because the program must wait until the live
        phase enters the desired region. This file therefore uses:
              trigger interval >= refractory_sec,
              then search for a suitable phase for at most max_search_sec.
    """

    # Zone boundaries (radians, set at class level so the defaults are clear).
    INNER_MAX_DEG = 20.0
    MID_MAX_DEG   = 30.0
    OUTER_MAX_DEG = 180.0

    def __init__(
        self,
        target_phase_rad=0.0,
        tolerance_rad=np.deg2rad(20),
        refractory_sec=0.08,
        amp_threshold=None,
        enabled=True,
        mid_tolerance_rad=np.deg2rad(30),
        wide_tolerance_rad=np.deg2rad(180),
        # Updated: 80% / 15% / 5% three-zone distribution.
        inner_event_probability=0.80,
        middle_event_probability=0.15,
        outer_event_probability=0.05,
        probabilistic_zones_enabled=True,
        random_seed=None,
        max_search_sec=0.25,
    ):
        self.target_phase_rad = float(target_phase_rad)

        # Zone radii.
        self.inner_max_rad = float(np.deg2rad(self.INNER_MAX_DEG))
        self.mid_max_rad   = float(np.deg2rad(self.MID_MAX_DEG))
        self.outer_max_rad = float(np.deg2rad(self.OUTER_MAX_DEG))

        # Keep this attribute for compatibility with other modules.
        # The "effective hit tolerance" is now 20 deg.
        self.tolerance_rad = self.inner_max_rad

        self.refractory_sec = float(refractory_sec)
        self.max_search_sec = float(max_search_sec)
        self.amp_threshold = amp_threshold
        self.enabled = bool(enabled)
        self.probabilistic_zones_enabled = bool(probabilistic_zones_enabled)

        # Normalize the three probabilities so they sum to 1.
        p_inner  = max(0.0, float(inner_event_probability))
        p_middle = max(0.0, float(middle_event_probability))
        p_outer  = max(0.0, float(outer_event_probability))

        total_p = p_inner + p_middle + p_outer
        if total_p <= 0.0:
            p_inner, p_middle, p_outer = 1.0, 0.0, 0.0
        else:
            p_inner  /= total_p
            p_middle /= total_p
            p_outer  /= total_p

        self.inner_event_probability  = p_inner
        self.middle_event_probability = p_middle
        self.outer_event_probability  = p_outer

        self.rng = np.random.default_rng(random_seed)

        self.prev_phase_error = None
        self.last_trigger_time = -np.inf
        self.search_start_time = None
        self.pending_zone = self._draw_next_zone()

    def _draw_next_zone(self):
        if not self.probabilistic_zones_enabled:
            return "inner_0_to_20"

        r = self.rng.random()
        if r < self.inner_event_probability:
            return "inner_0_to_20"
        if r < self.inner_event_probability + self.middle_event_probability:
            return "middle_20_to_30"
        return "outer_30_to_180"

    def reset(self):
        self.prev_phase_error = None
        self.last_trigger_time = -np.inf
        self.search_start_time = None
        self.pending_zone = self._draw_next_zone()

    def set_target_phase_deg(self, phase_deg):
        self.target_phase_rad = np.deg2rad(float(phase_deg))
        self.prev_phase_error = None
        self.search_start_time = None
        self.pending_zone = self._draw_next_zone()

    # ---- Per-zone acceptance probabilities ----

    def _inner_accept_probability(self, abs_error):
        """
        Inside 0..20 deg.  Densest near 0 deg, lower near 20 deg, but never zero.
        """
        deg = abs(np.rad2deg(abs_error))
        p = np.exp(-0.5 * (deg / 10.0) ** 2)
        return float(np.clip(p, 0.25, 1.0))

    def _middle_accept_probability(self, abs_error):
        """
        Inside 20..30 deg transition band.

        Smooth tapering so the histogram between 20 and 30 deg is populated
        instead of a sharp edge.
        """
        deg = abs(np.rad2deg(abs_error))
        if deg <= self.INNER_MAX_DEG or deg > self.MID_MAX_DEG:
            return 0.0
        # 1.0 right at 20 deg, ~0.55 right at 30 deg.
        frac = (deg - self.INNER_MAX_DEG) / (self.MID_MAX_DEG - self.INNER_MAX_DEG)
        p = 1.0 - 0.45 * frac
        return float(np.clip(p, 0.30, 1.0))

    def _outer_accept_probability(self, abs_error):
        """
        Inside 30..180 deg.  Higher near 30 deg, lower near 180 deg.
        """
        deg = abs(np.rad2deg(abs_error))
        if deg <= self.MID_MAX_DEG:
            return 0.0
        # 1.0 at 30 deg, ~0.05 near 180 deg.
        p = 0.05 + 0.95 * (1.0 - (deg - self.MID_MAX_DEG) / (self.OUTER_MAX_DEG - self.MID_MAX_DEG)) ** 2
        return float(np.clip(p, 0.05, 1.0))

    def update(
        self,
        phase_rad,
        current_time=None,
        f_alpha=None,
        amp=None,
        extra_info=None,
    ):
        """
        Return None or a trigger_event dict.
        """
        if not self.enabled:
            return None

        if phase_rad is None:
            return None

        phase_rad = float(wrap_phase_rad(phase_rad))

        if current_time is None:
            current_time = time.time()
        current_time = float(current_time)

        phase_error = circular_diff_rad(phase_rad, self.target_phase_rad)
        abs_error = abs(phase_error)

        if amp is not None and self.amp_threshold is not None:
            if amp < self.amp_threshold:
                self.prev_phase_error = phase_error
                return None

        enough_interval = (current_time - self.last_trigger_time) >= self.refractory_sec
        if not enough_interval:
            self.prev_phase_error = phase_error
            self.search_start_time = None
            return None

        # Once the refractory period has passed, start a short search window.
        if self.search_start_time is None:
            self.search_start_time = current_time

        search_elapsed = current_time - self.search_start_time
        force_accept = search_elapsed >= self.max_search_sec

        triggered = False
        trigger_zone = None
        accept_probability = 0.0

        if self.pending_zone == "inner_0_to_20":
            if abs_error <= self.inner_max_rad:
                accept_probability = self._inner_accept_probability(abs_error)
                if force_accept or self.rng.random() <= accept_probability:
                    triggered = True
                    trigger_zone = self.pending_zone

        elif self.pending_zone == "middle_20_to_30":
            if self.inner_max_rad < abs_error <= self.mid_max_rad:
                accept_probability = self._middle_accept_probability(abs_error)
                if force_accept or self.rng.random() <= accept_probability:
                    triggered = True
                    trigger_zone = self.pending_zone

        elif self.pending_zone == "outer_30_to_180":
            if self.mid_max_rad < abs_error <= self.outer_max_rad:
                accept_probability = self._outer_accept_probability(abs_error)
                if force_accept or self.rng.random() <= accept_probability:
                    triggered = True
                    trigger_zone = self.pending_zone

        self.prev_phase_error = phase_error

        if not triggered:
            return None

        self.last_trigger_time = current_time
        self.search_start_time = None

        event = {
            "time": float(current_time),
            "phase_rad": phase_rad,
            "phase_deg": float(np.rad2deg(phase_rad)),
            "target_phase_rad": self.target_phase_rad,
            "target_phase_deg": float(np.rad2deg(self.target_phase_rad)),
            "phase_error_rad": float(phase_error),
            "phase_error_deg": float(np.rad2deg(phase_error)),
            "abs_phase_error_deg": float(abs(np.rad2deg(phase_error))),
            "f_alpha": f_alpha,
            "amp": amp,
            "trigger_zone": trigger_zone,
            "pending_zone": self.pending_zone,
            "accept_probability": float(accept_probability),
            "search_elapsed_sec": float(search_elapsed),
            "max_search_sec": float(self.max_search_sec),
            "inner_tolerance_deg":  self.INNER_MAX_DEG,
            "middle_tolerance_deg": self.MID_MAX_DEG,
            "wide_tolerance_deg":   self.OUTER_MAX_DEG,
            "inner_event_probability":  float(self.inner_event_probability),
            "middle_event_probability": float(self.middle_event_probability),
            "outer_event_probability":  float(self.outer_event_probability),
            "trigger_policy": "cadence_preserving_density_80pct_abs0to20_15pct_abs20to30_5pct_abs30to180",
        }

        if extra_info is not None:
            event["extra_info"] = extra_info
            if isinstance(extra_info, dict):
                for key, value in extra_info.items():
                    if key not in event:
                        event[key] = value

        # Draw the target zone for the next red-dot event.
        self.pending_zone = self._draw_next_zone()

        return event
