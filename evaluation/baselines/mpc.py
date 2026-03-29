"""
RobustMPC: Model Predictive Control for ABR.
Uses throughput prediction over a planning horizon.
Reference: Yin et al., ACM SIGCOMM 2015.
"""

import numpy as np
from config import (
    BITRATE_LEVELS, VMAF_PER_BITRATE, SEGMENT_DURATION_SEC,
    QOE_ALPHA, QOE_BETA
)


class RobustMpcABR:
    """Simplified RobustMPC for evaluation."""

    def __init__(self):
        self.bitrates = np.array(BITRATE_LEVELS)
        self.vmaf = np.array(VMAF_PER_BITRATE)
        self.prev_bitrate_idx = 2
        self.throughput_history = []
        self.horizon = 5  # segments lookahead

    def reset(self):
        self.prev_bitrate_idx = 2
        self.throughput_history = []

    def select_bitrate(self, throughput_mbps, buffer_sec,
                       event_type=None, time_since_event=None,
                       current_time=None, available_capacity=None):
        """
        MPC: optimize QoE over a horizon using throughput prediction.
        Ignores event information (baseline behavior).
        """
        self.throughput_history.append(throughput_mbps)

        # Predict future throughput (harmonic mean of recent)
        recent = self.throughput_history[-5:]
        predicted_tp = len(recent) / max(sum(1.0 / max(t, 0.1) for t in recent), 0.01)

        # Conservative estimate (robust)
        predicted_tp *= 0.85

        best_idx = 0
        best_qoe = -np.inf

        for idx in range(len(self.bitrates)):
            br = self.bitrates[idx]
            vmaf = self.vmaf[idx]

            # Download time estimate
            download_time = (br * SEGMENT_DURATION_SEC) / max(predicted_tp, 0.1)
            rebuffer = max(0, download_time - buffer_sec)

            # Switch penalty
            switch = abs(vmaf - self.vmaf[self.prev_bitrate_idx])

            # MPC objective
            qoe = vmaf - QOE_ALPHA * rebuffer - QOE_BETA * switch

            # Multi-step lookahead (greedy approximation)
            future_buffer = buffer_sec - download_time + SEGMENT_DURATION_SEC
            if future_buffer < 2.0:
                qoe -= 10.0  # penalize risky choices

            if qoe > best_qoe:
                best_qoe = qoe
                best_idx = idx

        self.prev_bitrate_idx = best_idx
        return best_idx, best_qoe
