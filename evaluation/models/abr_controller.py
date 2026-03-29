"""
Event-Importance-Aware ABR Controller.
Extends conventional ABR with event importance weighting
and proactive buffer management.
"""

import numpy as np
from config import (
    BITRATE_LEVELS, VMAF_PER_BITRATE, EVENT_IMPORTANCE,
    IMPORTANCE_DECAY_LAMBDA, QOE_ALPHA, QOE_BETA,
    BUFFER_MIN_SEC, BUFFER_DELTA, SEGMENT_DURATION_SEC,
    MAX_QUALITY_SWITCH_PER_5SEC
)


class EventAwareABR:
    """
    ABR controller with event-importance awareness.
    Maximizes QoE during high-importance events.
    Builds buffer reserves during low-importance periods.
    """

    def __init__(self):
        self.bitrates = np.array(BITRATE_LEVELS)
        self.vmaf = np.array(VMAF_PER_BITRATE)
        self.prev_bitrate_idx = 2  # start at medium quality
        self.recent_switches = []  # timestamps of recent switches

    def reset(self):
        self.prev_bitrate_idx = 2
        self.recent_switches = []

    def get_importance_weight(self, event_type, time_since_event):
        """Compute decaying importance weight."""
        base_weight = EVENT_IMPORTANCE.get(event_type, 0.3)
        decay = np.exp(-IMPORTANCE_DECAY_LAMBDA * time_since_event)
        return base_weight * decay

    def select_bitrate(self, throughput_mbps, buffer_sec, event_type,
                       time_since_event, current_time, available_capacity=None):
        """
        Select bitrate for the next segment.

        Args:
            throughput_mbps: estimated available throughput.
            buffer_sec: current buffer level in seconds.
            event_type: most recent detected event type.
            time_since_event: seconds since the event.
            current_time: current time for oscillation tracking.
            available_capacity: CDN capacity info (optional).

        Returns:
            bitrate_idx: index into BITRATE_LEVELS
            qoe_score: estimated QoE for this decision
        """
        w_t = self.get_importance_weight(event_type, time_since_event)

        best_idx = 0
        best_qoe = -np.inf

        for idx, (br, vmaf) in enumerate(zip(self.bitrates, self.vmaf)):
            # Check feasibility: download time must fit within deadline
            download_time = (br * SEGMENT_DURATION_SEC) / throughput_mbps
            if download_time > SEGMENT_DURATION_SEC * 1.5:
                continue  # would cause rebuffering

            # Estimate buffer after download
            buffer_after = buffer_sec - download_time + SEGMENT_DURATION_SEC
            if buffer_after < 0:
                continue  # would rebuffer

            # Rebuffering penalty
            rebuffer_time = max(0, download_time - buffer_sec)
            r_t = rebuffer_time

            # Quality switch penalty
            switch_penalty = abs(self.vmaf[idx] - self.vmaf[self.prev_bitrate_idx])

            # QoE with event importance weighting (Eq. 7)
            qoe = (0.5 + 0.5 * w_t) * vmaf - QOE_ALPHA * r_t - QOE_BETA * switch_penalty

            # During high importance: push for quality
            if w_t > 0.7 and buffer_sec > 3.0:
                qoe += 5.0 * (idx / len(self.bitrates))

            # Buffer constraint during low-importance periods (Eq. 8)
            buffer_requirement = BUFFER_MIN_SEC + BUFFER_DELTA * (1.0 - w_t)
            if w_t < 0.5 and buffer_after < buffer_requirement:
                qoe -= 8.0

            # Oscillation control
            if not self._check_oscillation_ok(idx, current_time, w_t):
                qoe -= 5.0

            if qoe > best_qoe:
                best_qoe = qoe
                best_idx = idx

        # Track switches
        if best_idx != self.prev_bitrate_idx:
            self.recent_switches.append(current_time)

        self.prev_bitrate_idx = best_idx
        return best_idx, best_qoe

    def _check_oscillation_ok(self, new_idx, current_time, importance):
        """Check if a quality switch is allowed under oscillation control."""
        # Clean old entries
        self.recent_switches = [
            t for t in self.recent_switches if current_time - t < 5.0
        ]

        if new_idx == self.prev_bitrate_idx:
            return True

        # During high importance, allow upward shifts freely
        if importance > 0.7 and new_idx > self.prev_bitrate_idx:
            return True

        return len(self.recent_switches) < MAX_QUALITY_SWITCH_PER_5SEC
