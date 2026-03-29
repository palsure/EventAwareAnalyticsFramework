"""
BOLA: Buffer Occupancy based Lyapunov Algorithm.
Buffer-based ABR selecting bitrate primarily from buffer level.
Reference: Spiteri et al., IEEE/ACM ToN 2020.
"""

import numpy as np
from config import BITRATE_LEVELS, VMAF_PER_BITRATE, SEGMENT_DURATION_SEC


class BolaABR:
    """Simplified BOLA implementation for evaluation."""

    def __init__(self):
        self.bitrates = np.array(BITRATE_LEVELS)
        self.vmaf = np.array(VMAF_PER_BITRATE)
        self.prev_bitrate_idx = 2
        self.buffer_target = 15.0  # seconds

    def reset(self):
        self.prev_bitrate_idx = 2

    def select_bitrate(self, throughput_mbps, buffer_sec,
                       event_type=None, time_since_event=None,
                       current_time=None, available_capacity=None):
        """
        BOLA selects bitrate based on buffer level.
        Ignores event information (baseline behavior).
        """
        # BOLA utility: higher buffer -> allow higher bitrate
        best_idx = 0
        best_score = -np.inf

        for idx in range(len(self.bitrates)):
            br = self.bitrates[idx]
            vmaf = self.vmaf[idx]

            # Feasibility: throughput must support this bitrate
            download_time = (br * SEGMENT_DURATION_SEC) / max(throughput_mbps, 0.1)

            if download_time > buffer_sec + SEGMENT_DURATION_SEC * 0.8:
                continue

            # BOLA buffer-based utility
            buffer_ratio = min(buffer_sec / self.buffer_target, 1.5)
            utility = vmaf * buffer_ratio - 2.0 * max(0, download_time - buffer_sec)

            # Conservative: stay at lower bitrate when buffer is draining
            if buffer_sec < 5.0 and idx > 2:
                utility -= 15.0
            elif buffer_sec < 8.0 and idx > 3:
                utility -= 8.0

            # Switch penalty
            utility -= 1.0 * abs(idx - self.prev_bitrate_idx)

            if utility > best_score:
                best_score = utility
                best_idx = idx

        self.prev_bitrate_idx = best_idx
        return best_idx, best_score
