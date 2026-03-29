"""
Generate realistic match event sequences for simulation.
Models event frequency and timing distributions from real soccer match data.
"""

import numpy as np
from config import (
    MATCH_DURATION_MINUTES, EVENT_CLASSES, RANDOM_SEED
)


class MatchEventGenerator:
    """Generate a sequence of events for a simulated soccer match."""

    # Average events per 90-minute match (from SoccerNet-v2 statistics)
    EVENT_RATES = {
        "Goal": 2.7,
        "Penalty": 0.3,
        "Red/Yellow Card": 3.5,
        "Corner Kick": 10.0,
        "Free Kick": 25.0,
        "Substitution": 5.5,
    }

    def __init__(self, seed=None):
        self.rng = np.random.RandomState(seed)
        self.match_duration_sec = MATCH_DURATION_MINUTES * 60

    def generate_match(self, match_importance=0.5):
        """
        Generate events for one match.

        Args:
            match_importance: float in [0, 1]. Higher values increase event drama.

        Returns:
            List of (time_sec, event_type) tuples sorted by time.
        """
        events = []

        for event_type, base_rate in self.EVENT_RATES.items():
            # Scale rate by match importance for drama
            rate = base_rate * (0.8 + 0.4 * match_importance)
            n_events = self.rng.poisson(rate)

            for _ in range(n_events):
                # Goals cluster toward end of halves
                if event_type == "Goal":
                    t = self._sample_goal_time()
                elif event_type == "Penalty":
                    t = self._sample_penalty_time()
                else:
                    t = self.rng.uniform(0, self.match_duration_sec)

                events.append((float(t), event_type))

        events.sort(key=lambda x: x[0])
        return events

    def _sample_goal_time(self):
        """Goals are more likely near end of halves (added time effect)."""
        # Mixture of uniform + peaks at 45min and 90min
        if self.rng.random() < 0.3:
            # Near end of first half
            return self.rng.normal(42 * 60, 5 * 60)
        elif self.rng.random() < 0.5:
            # Near end of second half
            return self.rng.normal(85 * 60, 5 * 60)
        else:
            return self.rng.uniform(0, self.match_duration_sec)

    def _sample_penalty_time(self):
        """Penalties are roughly uniform with slight late-game bias."""
        if self.rng.random() < 0.4:
            return self.rng.normal(75 * 60, 10 * 60)
        return self.rng.uniform(0, self.match_duration_sec)

    def generate_ground_truth_labels(self, events, fps=1):
        """
        Convert event list to per-second label array.

        Returns:
            numpy array of shape (match_duration_sec * fps,) with class indices.
            Class 6 = No-Event.
        """
        n_frames = int(self.match_duration_sec * fps)
        labels = np.full(n_frames, EVENT_CLASSES.index("No-Event"), dtype=np.int64)

        for t_sec, event_type in events:
            idx = int(t_sec * fps)
            if 0 <= idx < n_frames:
                class_idx = EVENT_CLASSES.index(event_type)
                # Event label persists for a few seconds
                duration = 3 if event_type in ("Goal", "Penalty") else 2
                for d in range(duration):
                    if idx + d < n_frames:
                        labels[idx + d] = class_idx

        return labels

    def generate_feature_sequence(self, labels):
        """
        Simulate ResNet-18 features for each frame.
        In real deployment these come from the frozen backbone.
        Here we generate features with class-dependent distributions.

        Returns:
            numpy array of shape (n_frames, 512)
        """
        n_frames = len(labels)
        features = np.zeros((n_frames, 512), dtype=np.float32)

        # Each class has a distinct mean direction in feature space
        class_centers = {}
        rng = self.rng
        for i in range(len(EVENT_CLASSES)):
            center = rng.randn(512).astype(np.float32)
            center = center / np.linalg.norm(center) * 3.0
            class_centers[i] = center

        for i in range(n_frames):
            label = labels[i]
            noise = rng.randn(512).astype(np.float32) * 0.8
            features[i] = class_centers[label] + noise

        return features
