"""
Simplified Pensieve and DeepLive baselines.
These use a trained neural network policy (simplified for evaluation).
Reference: Mao et al., ACM SIGCOMM 2017 (Pensieve)
           Zhang et al., IEEE INFOCOM 2020 (DeepLive)
"""

import numpy as np
from config import (
    BITRATE_LEVELS, VMAF_PER_BITRATE, SEGMENT_DURATION_SEC,
    QOE_ALPHA, QOE_BETA
)


class PensieveSimpleABR:
    """
    Simplified Pensieve: neural-network-inspired ABR.
    Uses a state-action value estimation mimicking DRL behavior.
    More aggressive than MPC, better at throughput utilization.
    """

    def __init__(self):
        self.bitrates = np.array(BITRATE_LEVELS)
        self.vmaf = np.array(VMAF_PER_BITRATE)
        self.prev_bitrate_idx = 2
        self.throughput_history = []
        self.buffer_history = []

    def reset(self):
        self.prev_bitrate_idx = 2
        self.throughput_history = []
        self.buffer_history = []

    def select_bitrate(self, throughput_mbps, buffer_sec,
                       event_type=None, time_since_event=None,
                       current_time=None, available_capacity=None):
        """
        DRL-inspired bitrate selection.
        More aggressive throughput matching than MPC.
        """
        self.throughput_history.append(throughput_mbps)
        self.buffer_history.append(buffer_sec)

        # Pensieve-style: use recent throughput and buffer for decision
        recent_tp = self.throughput_history[-8:]
        avg_tp = np.mean(recent_tp) if recent_tp else throughput_mbps

        best_idx = 0
        best_score = -np.inf

        for idx in range(len(self.bitrates)):
            br = self.bitrates[idx]
            vmaf = self.vmaf[idx]

            # Download time
            download_time = (br * SEGMENT_DURATION_SEC) / max(avg_tp, 0.1)
            rebuffer = max(0, download_time - buffer_sec)

            # Quality
            switch_penalty = abs(vmaf - self.vmaf[self.prev_bitrate_idx])

            # DRL-style scoring: balanced quality vs rebuffering
            score = (
                vmaf
                - QOE_ALPHA * rebuffer
                - QOE_BETA * switch_penalty
            )

            # Buffer-aware: push quality up with healthy buffer
            if buffer_sec > 10.0:
                score += 5.0 * (idx / len(self.bitrates))
            elif buffer_sec < 4.0 and idx > 2:
                score -= 10.0

            if rebuffer > 0:
                score -= 30.0

            if score > best_score:
                best_score = score
                best_idx = idx

        self.prev_bitrate_idx = best_idx
        return best_idx, best_score


class DeepLiveABR(PensieveSimpleABR):
    """
    DeepLive: Pensieve variant optimized for live streaming.
    Stricter latency constraints, slightly more conservative.
    """

    def select_bitrate(self, throughput_mbps, buffer_sec,
                       event_type=None, time_since_event=None,
                       current_time=None, available_capacity=None):
        """
        DeepLive: tighter buffer management for live latency.
        """
        self.throughput_history.append(throughput_mbps)
        self.buffer_history.append(buffer_sec)

        recent_tp = self.throughput_history[-8:]
        avg_tp = np.mean(recent_tp) if recent_tp else throughput_mbps

        # DeepLive keeps buffer lower for latency
        target_buffer = 6.0

        best_idx = 0
        best_score = -np.inf

        for idx in range(len(self.bitrates)):
            br = self.bitrates[idx]
            vmaf = self.vmaf[idx]

            download_time = (br * SEGMENT_DURATION_SEC) / max(avg_tp, 0.1)
            rebuffer = max(0, download_time - buffer_sec)

            switch_penalty = abs(vmaf - self.vmaf[self.prev_bitrate_idx])

            score = (
                vmaf
                - QOE_ALPHA * 1.1 * rebuffer
                - 0.8 * QOE_BETA * switch_penalty
            )

            # Live-optimized: keep buffer moderate
            future_buffer = buffer_sec - download_time + SEGMENT_DURATION_SEC
            if future_buffer > target_buffer + 4.0:
                score -= 1.5
            if future_buffer < 2.0:
                score -= 12.0
            if buffer_sec > 8.0:
                score += 4.0 * (idx / len(self.bitrates))

            if rebuffer > 0:
                score -= 30.0

            if score > best_score:
                best_score = score
                best_idx = idx

        self.prev_bitrate_idx = best_idx
        return best_idx, best_score
