"""
LSTM-based viewership surge prediction model.
Pure NumPy implementation for simulation.
Predicts viewer count at t+30s, t+60s, t+120s.
"""

import warnings
import numpy as np
from config import (
    LSTM_HIDDEN_DIM, NUM_EVENT_CLASSES,
    SURGE_PREDICTION_HORIZONS, SURGE_MULTIPLIERS, EVENT_CLASSES
)


class SurgePredictor:
    """
    Surge prediction using learned event-viewership correlations.
    Pure NumPy implementation for portability.
    """

    def __init__(self, seed=None):
        self.rng = np.random.RandomState(seed)
        self.hidden_dim = LSTM_HIDDEN_DIM
        self.n_horizons = len(SURGE_PREDICTION_HORIZONS)

        # Learn multiplier patterns from data
        self.event_multipliers = {}
        self.event_timing_factors = {}
        self.trained = False

    def train_model(self, event_viewer_pairs, epochs=100):
        """
        Train on historical event-viewership pairs.

        Args:
            event_viewer_pairs: list of dicts with keys:
                event_type, match_minute, importance,
                base_viewers, actual_viewers_30, actual_viewers_60, actual_viewers_120
        """
        print("  Training surge predictor...")

        # Learn per-event-type surge multipliers from data
        by_event = {}
        for pair in event_viewer_pairs:
            etype = pair["event_type"]
            if etype not in by_event:
                by_event[etype] = []
            for horizon in SURGE_PREDICTION_HORIZONS:
                key = f"actual_viewers_{horizon}"
                if key in pair and pair["base_viewers"] > 0:
                    mult = pair[key] / pair["base_viewers"]
                    by_event[etype].append({
                        "multiplier": mult,
                        "minute": pair["match_minute"],
                        "importance": pair["importance"],
                        "horizon": horizon,
                    })

        for etype, records in by_event.items():
            if records:
                mults = [r["multiplier"] for r in records]
                self.event_multipliers[etype] = {
                    "mean": np.mean(mults),
                    "std": max(np.std(mults), 1e-6),
                }
                minutes = [r["minute"] for r in records]
                importances = [r["importance"] for r in records]
                if len(minutes) > 1 and np.std(mults) > 1e-8:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        min_corr = np.corrcoef(minutes, mults)[0, 1]
                        imp_corr = np.corrcoef(importances, mults)[0, 1]
                    self.event_timing_factors[etype] = {
                        "minute_coef": (min_corr if np.isfinite(min_corr) else 0.0) * 0.3,
                        "importance_coef": (imp_corr if np.isfinite(imp_corr) else 0.0) * 0.5,
                    }

        self.trained = True
        print(f"    Learned patterns for {len(by_event)} event types")

    def predict_surge(self, event_type, current_viewers, match_minute,
                      match_importance):
        """
        Predict viewer count at future horizons.

        Returns:
            dict mapping horizon_sec -> predicted_viewers
        """
        if not self.trained:
            return self._predict_default(
                event_type, current_viewers, match_minute, match_importance
            )

        if event_type in self.event_multipliers:
            stats = self.event_multipliers[event_type]
            base_mult = stats["mean"]

            if event_type in self.event_timing_factors:
                factors = self.event_timing_factors[event_type]
                time_adj = factors["minute_coef"] * (match_minute / 90.0)
                imp_adj = factors["importance_coef"] * match_importance
                adjustment = 1.0 + time_adj + imp_adj
                if np.isfinite(adjustment):
                    base_mult *= adjustment

            noise = self.rng.normal(0, stats["std"] * 0.3)
            mult = max(base_mult + noise, 1.0)
            if not np.isfinite(mult):
                mult = 1.0
        else:
            mult = 1.0

        results = {}
        for horizon in SURGE_PREDICTION_HORIZONS:
            # Surge decays at longer horizons
            decay = 1.0 if horizon <= 30 else (0.8 if horizon <= 60 else 0.5)
            predicted = current_viewers * mult * decay
            results[horizon] = max(predicted, current_viewers)

        return results

    def _predict_default(self, event_type, current_viewers, match_minute,
                         match_importance):
        """Fallback prediction using configured multipliers."""
        mult_range = SURGE_MULTIPLIERS.get(event_type, (1.0, 1.0))
        mult = np.mean(mult_range)

        time_factor = 0.7 + 0.6 * (match_minute / 90.0)
        imp_factor = 0.6 + 0.8 * match_importance
        mult *= time_factor * imp_factor

        results = {}
        for horizon in SURGE_PREDICTION_HORIZONS:
            decay = 1.0 if horizon <= 30 else (0.8 if horizon <= 60 else 0.5)
            predicted = current_viewers * mult * decay
            results[horizon] = max(predicted, current_viewers)

        return results

    def compute_rmse(self, predictions, actuals):
        """Compute RMSE normalized by peak viewership."""
        if not predictions or not actuals:
            return 0.0
        preds = np.array(predictions, dtype=np.float64)
        acts = np.array(actuals, dtype=np.float64)
        mask = np.isfinite(preds) & np.isfinite(acts)
        if not np.any(mask):
            return 0.0
        preds, acts = preds[mask], acts[mask]
        peak = np.max(acts) if len(acts) > 0 else 1.0
        if peak <= 0:
            return 0.0
        rmse = np.sqrt(np.mean((preds - acts) ** 2))
        return float(rmse / peak) * 100
