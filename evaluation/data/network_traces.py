"""
Generate realistic network throughput traces.
Models broadband, 4G/LTE, and 5G profiles with temporal correlation.
"""

import numpy as np
from config import NETWORK_PROFILES, NETWORK_MIX, SEGMENT_DURATION_SEC


class NetworkTraceGenerator:
    """Generate per-viewer network throughput traces."""

    def __init__(self, seed=None):
        self.rng = np.random.RandomState(seed)

    def generate_trace(self, duration_sec, profile=None):
        """
        Generate a throughput trace for one viewer.

        Args:
            duration_sec: total duration in seconds.
            profile: one of 'broadband', '4g_lte', '5g', or None for random.

        Returns:
            numpy array of throughput values in Mbps, one per segment.
        """
        if profile is None:
            profile = self._sample_profile()

        params = NETWORK_PROFILES[profile]
        n_segments = int(duration_sec / SEGMENT_DURATION_SEC)

        # Correlated random walk for throughput
        throughput = np.zeros(n_segments)
        throughput[0] = params["mean_mbps"]

        for i in range(1, n_segments):
            # AR(1) process with mean reversion
            innovation = self.rng.randn() * params["std_mbps"] * 0.3
            throughput[i] = (
                0.85 * throughput[i - 1]
                + 0.15 * params["mean_mbps"]
                + innovation
            )
            throughput[i] = max(throughput[i], params["min_mbps"])

        return throughput

    def generate_congested_trace(self, base_trace, congestion_factor):
        """
        Apply congestion to a base trace.
        Used during viewership surges when bandwidth is shared.

        Args:
            base_trace: original throughput array.
            congestion_factor: value in (0, 1]. 1.0 = no congestion.

        Returns:
            congested throughput array.
        """
        congested = base_trace * congestion_factor
        # Add extra variance during congestion
        noise = self.rng.randn(len(base_trace)) * (1 - congestion_factor) * 2
        congested = np.maximum(congested + noise, 0.5)
        return congested

    def _sample_profile(self):
        """Sample a network profile based on the configured mix."""
        profiles = list(NETWORK_MIX.keys())
        probs = list(NETWORK_MIX.values())
        return self.rng.choice(profiles, p=probs)
