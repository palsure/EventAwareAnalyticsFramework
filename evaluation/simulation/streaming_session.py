"""
Per-viewer streaming session model.
Tracks buffer level, bitrate selection, rebuffering, and quality switches.
"""

import numpy as np
from config import (
    BITRATE_LEVELS, VMAF_PER_BITRATE, SEGMENT_DURATION_SEC, BUFFER_TARGET_SEC
)


class StreamingSession:
    """Simulates a single viewer's streaming session."""

    def __init__(self):
        self.buffer_sec = BUFFER_TARGET_SEC  # start with some buffer
        self.current_bitrate_idx = 2  # medium quality
        self.total_stall_time = 0.0
        self.total_play_time = 0.0
        self.vmaf_samples = []
        self.quality_switches = 0
        self.prev_bitrate_idx = 2
        self.rebuffer_events = []  # timestamps of rebuffering

    def step(self, bitrate_idx, throughput_mbps, current_time):
        """
        Simulate downloading and playing one segment.

        Args:
            bitrate_idx: selected bitrate level index.
            throughput_mbps: available throughput in Mbps.
            current_time: current simulation time in seconds.

        Returns:
            dict with metrics for this step.
        """
        bitrate = BITRATE_LEVELS[bitrate_idx]
        vmaf = VMAF_PER_BITRATE[bitrate_idx]

        # Download time for this segment
        segment_size_mb = bitrate * SEGMENT_DURATION_SEC  # Megabits
        download_time = segment_size_mb / max(throughput_mbps, 0.1)

        # Rebuffering if download takes longer than buffer allows
        stall_time = max(0.0, download_time - self.buffer_sec)

        # Update buffer
        self.buffer_sec = max(0.0, self.buffer_sec - download_time)
        self.buffer_sec += SEGMENT_DURATION_SEC

        # Cap buffer
        self.buffer_sec = min(self.buffer_sec, 30.0)

        # Track metrics
        self.total_stall_time += stall_time
        self.total_play_time += SEGMENT_DURATION_SEC
        self.vmaf_samples.append(vmaf)

        if stall_time > 0:
            self.rebuffer_events.append(current_time)

        if bitrate_idx != self.prev_bitrate_idx:
            self.quality_switches += 1
        self.prev_bitrate_idx = bitrate_idx

        return {
            "vmaf": vmaf,
            "stall_time": stall_time,
            "buffer_level": self.buffer_sec,
            "bitrate_mbps": bitrate,
            "rebuffered": stall_time > 0,
        }

    def get_metrics(self):
        """Return summary metrics for the session."""
        avg_vmaf = np.mean(self.vmaf_samples) if self.vmaf_samples else 0.0
        rb_ratio = (
            self.total_stall_time / max(self.total_play_time, 1.0)
        ) * 100.0
        switches_per_min = (
            self.quality_switches / max(self.total_play_time / 60.0, 0.01)
        )

        return {
            "avg_vmaf": float(avg_vmaf),
            "rebuffer_ratio_pct": float(rb_ratio),
            "quality_switches_per_min": float(switches_per_min),
            "total_stall_sec": float(self.total_stall_time),
            "total_play_sec": float(self.total_play_time),
            "n_rebuffer_events": len(self.rebuffer_events),
        }
