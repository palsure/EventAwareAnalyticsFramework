"""
End-to-end match simulation.
Runs a complete simulated match for a given method,
tracking all QoE and system metrics including surge gap.
"""

import numpy as np
from config import (
    MATCH_DURATION_MINUTES, SEGMENT_DURATION_SEC,
    SURGE_PREDICTION_HORIZONS, EVENT_CLASSES, EVENT_IMPORTANCE,
    PROVISIONING_DELAY_SEC, BASE_VIEWERS, SURGE_MULTIPLIERS
)
from simulation.streaming_session import StreamingSession
from data.viewership import ViewershipModel
from data.network_traces import NetworkTraceGenerator
from models.surge_predictor import SurgePredictor
from orchestrator.resource_manager import ProactiveResourceOrchestrator


class MatchSimulator:
    """
    Simulates one complete match for a given ABR method.
    Integrates event detection, surge prediction, CDN orchestration,
    and per-viewer streaming.
    """

    def __init__(self, seed=None):
        self.match_duration_sec = MATCH_DURATION_MINUTES * 60
        self.n_segments = int(self.match_duration_sec / SEGMENT_DURATION_SEC)
        self.rng = np.random.RandomState(seed)

    def run(self, events, abr_controller, method_name="proposed",
            proactive=True, match_importance=0.5,
            use_event_detection=True, use_surge_prediction=True,
            use_event_weighted_abr=True):
        """
        Run a complete match simulation.

        Args:
            events: list of (time_sec, event_type) tuples.
            abr_controller: ABR controller instance with select_bitrate().
            method_name: name for logging.
            proactive: whether CDN allocation is proactive.
            match_importance: match importance score [0, 1].
            use_event_detection: if False, Module A is disabled (ablation).
            use_surge_prediction: if False, Module B falls back to static (ablation).
            use_event_weighted_abr: if False, ABR ignores event weights (ablation).

        Returns:
            dict with all metrics.
        """
        viewer_model = ViewershipModel(
            match_importance=match_importance,
            seed=self.rng.randint(0, 100000)
        )
        viewer_trace = viewer_model.generate_viewership_trace(
            self.match_duration_sec, events
        )

        net_gen = NetworkTraceGenerator(seed=self.rng.randint(0, 100000))
        base_throughput = net_gen.generate_trace(self.match_duration_sec)

        orchestrator = ProactiveResourceOrchestrator()

        surge_predictor = SurgePredictor(seed=self.rng.randint(0, 100000))
        self._train_surge_predictor(surge_predictor, events, match_importance)

        if method_name in ("bola", "robustmpc"):
            orchestrator.allocate_static(multiplier=1.5)
        else:
            orchestrator.allocate_reactive(BASE_VIEWERS)

        session = StreamingSession()
        abr_controller.reset()

        current_event = "No-Event"
        time_since_event = 999.0
        pending_allocation = None
        pending_allocation_time = None

        vmaf_timeline = []
        viewer_timeline = []
        is_peak_event = []

        surge_predictions = {h: [] for h in SURGE_PREDICTION_HORIZONS}
        surge_actuals = {h: [] for h in SURGE_PREDICTION_HORIZONS}

        event_times = {}
        for t, etype in events:
            seg = int(t / SEGMENT_DURATION_SEC)
            if seg not in event_times:
                event_times[seg] = etype

        for seg_idx in range(self.n_segments):
            current_time = seg_idx * SEGMENT_DURATION_SEC

            if seg_idx in event_times:
                detected_event = event_times[seg_idx]

                if not use_event_detection:
                    detected_event = "No-Event"

                if detected_event != "No-Event":
                    current_event = detected_event
                    time_since_event = 0.0

                    orchestrator.notify_surge_onset(current_time)

                    if proactive and use_surge_prediction:
                        match_minute = current_time / 60.0
                        predicted = surge_predictor.predict_surge(
                            current_event,
                            viewer_trace[seg_idx],
                            match_minute,
                            match_importance,
                        )
                        peak_predicted = max(predicted.values())
                        orchestrator.allocate_for_predicted_surge(
                            peak_predicted, proactive=True
                        )

                        for h in SURGE_PREDICTION_HORIZONS:
                            surge_predictions[h].append(predicted[h])
                            future_seg = seg_idx + int(h / SEGMENT_DURATION_SEC)
                            if future_seg < self.n_segments:
                                surge_actuals[h].append(
                                    viewer_trace[future_seg]
                                )
                            else:
                                surge_actuals[h].append(
                                    viewer_trace[-1]
                                )

                    elif proactive and not use_surge_prediction:
                        orchestrator.allocate_static(multiplier=1.5)

                    elif not proactive and detected_event != "No-Event":
                        pending_allocation = viewer_trace[seg_idx]
                        pending_allocation_time = current_time

                elif not proactive and event_times[seg_idx] != "No-Event":
                    current_event = event_times[seg_idx]
                    time_since_event = 0.0
                    orchestrator.notify_surge_onset(current_time)
                    pending_allocation = viewer_trace[seg_idx]
                    pending_allocation_time = current_time

            if (pending_allocation is not None and
                    current_time - pending_allocation_time >= PROVISIONING_DELAY_SEC):
                orchestrator.allocate_reactive(
                    viewer_trace[min(seg_idx, self.n_segments - 1)]
                )
                pending_allocation = None

            orchestrator.check_capacity_adequate(
                viewer_trace[seg_idx], current_time
            )

            congestion = orchestrator.get_congestion_factor(
                viewer_trace[seg_idx]
            )
            effective_throughput = base_throughput[seg_idx] * congestion

            abr_event = current_event if use_event_weighted_abr else "No-Event"
            abr_tse = time_since_event if use_event_weighted_abr else 999.0

            bitrate_idx, qoe = abr_controller.select_bitrate(
                throughput_mbps=effective_throughput,
                buffer_sec=session.buffer_sec,
                event_type=abr_event,
                time_since_event=abr_tse,
                current_time=current_time,
            )

            step_result = session.step(
                bitrate_idx, effective_throughput, current_time
            )

            vmaf_timeline.append(step_result["vmaf"])
            viewer_timeline.append(viewer_trace[seg_idx])
            is_peak = (
                EVENT_IMPORTANCE.get(current_event, 0.3) > 0.5
                and time_since_event < 60.0
            )
            is_peak_event.append(is_peak)

            time_since_event += SEGMENT_DURATION_SEC

        metrics = session.get_metrics()

        peak_segments = [
            i for i, p in enumerate(is_peak_event) if p
        ]
        if peak_segments:
            peak_vmafs = [vmaf_timeline[i] for i in peak_segments]
            peak_stalls = sum(
                1 for t in session.rebuffer_events
                if any(
                    abs(t - i * SEGMENT_DURATION_SEC) < SEGMENT_DURATION_SEC
                    for i in peak_segments
                )
            )
            metrics["peak_rebuffer_ratio_pct"] = (
                peak_stalls / max(len(peak_segments), 1)
            ) * 100.0
            metrics["peak_avg_vmaf"] = float(np.mean(peak_vmafs))
        else:
            metrics["peak_rebuffer_ratio_pct"] = 0.0
            metrics["peak_avg_vmaf"] = metrics["avg_vmaf"]

        avg_viewers = np.mean(viewer_trace)
        metrics["cdn_utilization"] = orchestrator.compute_utilization(avg_viewers)
        metrics["over_provisioning"] = orchestrator.compute_over_provisioning(
            avg_viewers
        )
        metrics["surge_gap_sec"] = orchestrator.get_mean_surge_gap()

        forecast_rmse = {}
        for h in SURGE_PREDICTION_HORIZONS:
            rmse = surge_predictor.compute_rmse(
                surge_predictions[h], surge_actuals[h]
            )
            forecast_rmse[h] = rmse
        metrics["forecast_rmse"] = forecast_rmse

        metrics["vmaf_timeline"] = vmaf_timeline
        metrics["viewer_timeline"] = viewer_timeline
        metrics["is_peak_timeline"] = is_peak_event

        return metrics

    def _train_surge_predictor(self, predictor, events, match_importance):
        """Train the surge predictor on synthetic historical data."""
        training_pairs = []
        for event_time, event_type in events:
            if event_type == "No-Event":
                continue
            mult_range = SURGE_MULTIPLIERS.get(event_type, (1.0, 1.0))
            mult = self.rng.uniform(mult_range[0], mult_range[1])
            time_factor = 0.7 + 0.6 * (event_time / self.match_duration_sec)
            imp_factor = 0.6 + 0.8 * match_importance

            base = BASE_VIEWERS
            training_pairs.append({
                "event_type": event_type,
                "match_minute": event_time / 60.0,
                "importance": match_importance,
                "base_viewers": base,
                "actual_viewers_30": base * mult * time_factor * imp_factor,
                "actual_viewers_60": base * mult * time_factor * imp_factor * 0.85,
                "actual_viewers_120": base * mult * time_factor * imp_factor * 0.6,
            })

        if training_pairs:
            predictor.train_model(training_pairs, epochs=10)
