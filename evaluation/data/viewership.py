"""
Model viewership surge patterns triggered by match events.
Calibrated to reported FIFA World Cup and UEFA Champions League data.
"""

import numpy as np
from config import (
    BASE_VIEWERS, SURGE_MULTIPLIERS,
    SURGE_RISE_SEC, SURGE_SUSTAIN_SEC, SURGE_DECAY_SEC,
    SEGMENT_DURATION_SEC
)


class ViewershipModel:
    """Model viewer count over time based on match events."""

    def __init__(self, base_viewers=None, match_importance=0.5, seed=None):
        self.base_viewers = base_viewers or BASE_VIEWERS
        self.match_importance = match_importance
        self.rng = np.random.RandomState(seed)

    def generate_viewership_trace(self, match_duration_sec, events):
        """
        Generate viewer count at each segment boundary.

        Args:
            match_duration_sec: total match duration.
            events: list of (time_sec, event_type) tuples.

        Returns:
            numpy array of viewer counts, one per segment.
        """
        n_segments = int(match_duration_sec / SEGMENT_DURATION_SEC)
        viewers = np.full(n_segments, self.base_viewers, dtype=np.float64)

        for event_time, event_type in events:
            surge = self._compute_surge_profile(
                event_time, event_type, n_segments, match_duration_sec
            )
            viewers += surge

        # Add small random fluctuation
        noise = self.rng.randn(n_segments) * self.base_viewers * 0.02
        viewers = np.maximum(viewers + noise, self.base_viewers * 0.5)

        return viewers

    def _compute_surge_profile(self, event_time, event_type,
                               n_segments, match_duration_sec):
        """Compute the viewership surge caused by one event."""
        surge = np.zeros(n_segments)
        mult_range = SURGE_MULTIPLIERS.get(event_type, (1.0, 1.0))

        # Scale multiplier by match importance and timing
        # Late-game events get bigger surges
        time_factor = 0.7 + 0.6 * (event_time / match_duration_sec)
        importance_factor = 0.6 + 0.8 * self.match_importance

        multiplier = self.rng.uniform(mult_range[0], mult_range[1])
        multiplier = multiplier * time_factor * importance_factor
        peak_additional = self.base_viewers * (multiplier - 1.0)

        if peak_additional <= 0:
            return surge

        event_seg = int(event_time / SEGMENT_DURATION_SEC)

        for seg in range(n_segments):
            t = seg * SEGMENT_DURATION_SEC - event_time

            if t < 0:
                continue
            elif t < SURGE_RISE_SEC:
                # Rising phase
                frac = t / SURGE_RISE_SEC
                surge[seg] = peak_additional * frac
            elif t < SURGE_RISE_SEC + SURGE_SUSTAIN_SEC:
                # Sustain phase
                surge[seg] = peak_additional
            elif t < SURGE_RISE_SEC + SURGE_SUSTAIN_SEC + SURGE_DECAY_SEC:
                # Decay phase
                decay_t = t - SURGE_RISE_SEC - SURGE_SUSTAIN_SEC
                frac = 1.0 - (decay_t / SURGE_DECAY_SEC)
                surge[seg] = peak_additional * max(frac, 0)

        return surge

    def compute_congestion_factor(self, viewer_count, edge_capacity):
        """
        Compute network congestion based on viewer load vs capacity.

        Returns:
            float in (0, 1]. 1.0 = no congestion.
        """
        if edge_capacity <= 0:
            return 0.1
        load_ratio = viewer_count / edge_capacity
        if load_ratio <= 0.8:
            return 1.0
        elif load_ratio <= 1.0:
            return 1.0 - 0.5 * (load_ratio - 0.8) / 0.2
        else:
            return max(0.1, 0.5 / load_ratio)
