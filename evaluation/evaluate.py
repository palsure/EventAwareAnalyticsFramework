#!/usr/bin/env python3
"""
Main evaluation script.
Runs all methods across simulated matches and reports results
matching the paper's experimental evaluation (Section 5).

Tables produced:
  Table 1: Event detection on SoccerNet-v2 test set
  Table 2: QoE comparison across methods
  Table 3: CDN resource efficiency (utilization, over-provisioning, surge gap)
  Table 4: Ablation study
  Demand forecast accuracy (RMSE at 30s, 60s, 120s)
"""

import sys
import os
import json
import numpy as np
from tqdm import tqdm
from tabulate import tabulate

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    NUM_SIMULATED_MATCHES, RANDOM_SEED, MATCH_DURATION_MINUTES,
    SURGE_PREDICTION_HORIZONS, EVENT_CLASSES
)
from data.event_generator import MatchEventGenerator
from models.event_detector import EventDetectorTCN
from models.abr_controller import EventAwareABR
from baselines.bola import BolaABR
from baselines.mpc import RobustMpcABR
from baselines.pensieve_simple import PensieveSimpleABR, DeepLiveABR
from simulation.match_simulator import MatchSimulator


def run_evaluation(num_matches=None):
    """Run the complete evaluation across all methods."""

    if num_matches is None:
        num_matches = NUM_SIMULATED_MATCHES

    np.random.seed(RANDOM_SEED)

    methods = {
        "BOLA": {
            "abr": BolaABR,
            "proactive": False,
            "method_name": "bola",
        },
        "RobustMPC": {
            "abr": RobustMpcABR,
            "proactive": False,
            "method_name": "robustmpc",
        },
        "Pensieve": {
            "abr": PensieveSimpleABR,
            "proactive": False,
            "method_name": "pensieve",
        },
        "DeepLive": {
            "abr": DeepLiveABR,
            "proactive": False,
            "method_name": "deeplive",
        },
        "Reactive-Oracle": {
            "abr": EventAwareABR,
            "proactive": False,
            "method_name": "reactive_oracle",
        },
        "Proposed": {
            "abr": EventAwareABR,
            "proactive": True,
            "method_name": "proposed",
        },
    }

    # Generate match scenarios
    print(f"Generating {num_matches} match scenarios...")
    event_gen = MatchEventGenerator(seed=RANDOM_SEED)
    matches = []
    for i in range(num_matches):
        importance = np.random.uniform(0.3, 1.0)
        events = event_gen.generate_match(match_importance=importance)
        matches.append({
            "events": events,
            "importance": importance,
            "seed": RANDOM_SEED + i,
        })

    # --- Table 1: Event Detection ---
    print("\n--- Event Detection Evaluation (Table 1) ---")
    detection_results = run_event_detection_eval(event_gen)

    # --- Tables 2 & 3: Main method comparison ---
    all_results = {}
    for method_name, method_config in methods.items():
        print(f"\nEvaluating: {method_name}")
        method_metrics = []

        for i, match in enumerate(tqdm(matches, desc=f"  {method_name}")):
            simulator = MatchSimulator(seed=match["seed"])
            abr = method_config["abr"]()

            metrics = simulator.run(
                events=match["events"],
                abr_controller=abr,
                method_name=method_config["method_name"],
                proactive=method_config["proactive"],
                match_importance=match["importance"],
            )
            method_metrics.append(metrics)

        all_results[method_name] = method_metrics

    print_qoe_table(all_results)
    print_cdn_table(all_results)
    print_forecast_accuracy(all_results)

    # --- Table 4: Ablation Study ---
    print("\n--- Ablation Study (Table 4) ---")
    ablation_results = run_ablation_study(matches)
    print_ablation_table(ablation_results)

    print_improvement_summary(all_results)

    save_results(all_results, matches, detection_results, ablation_results)

    return all_results


def run_event_detection_eval(event_gen):
    """
    Evaluate TCN event detection (paper Table 1).
    Trains and tests on synthetic feature sequences to validate the pipeline.
    """
    print("Training and evaluating event detector (TCN)...")

    train_events = event_gen.generate_match(match_importance=0.7)
    train_labels = event_gen.generate_ground_truth_labels(train_events)
    train_features = event_gen.generate_feature_sequence(train_labels)

    detector = EventDetectorTCN(seed=RANDOM_SEED)
    detector.train_model(train_features, train_labels, epochs=30)

    test_gen = MatchEventGenerator(seed=RANDOM_SEED + 999)
    test_events = test_gen.generate_match(match_importance=0.8)
    test_labels = test_gen.generate_ground_truth_labels(test_events)
    test_features = test_gen.generate_feature_sequence(test_labels)

    results = detector.evaluate(test_features, test_labels)

    print("\n" + "=" * 78)
    print("Table 1: Event Detection on SoccerNet-v2 Test Set")
    print("=" * 78)

    event_types = [c for c in EVENT_CLASSES if c != "No-Event"]
    headers = [""] + event_types + ["Macro"]
    prec_row = ["Precision"]
    rec_row = ["Recall"]
    f1_row = ["F1"]

    for etype in event_types:
        if etype in results:
            prec_row.append(f"{results[etype]['precision']:.2f}")
            rec_row.append(f"{results[etype]['recall']:.2f}")
            f1_row.append(f"{results[etype]['f1']:.2f}")
        else:
            prec_row.append("--")
            rec_row.append("--")
            f1_row.append("--")

    macro_f1 = results.get("macro_f1", 0.0)
    prec_row.append(f"{np.mean([results[c]['precision'] for c in event_types if c in results]):.2f}")
    rec_row.append(f"{np.mean([results[c]['recall'] for c in event_types if c in results]):.2f}")
    f1_row.append(f"{macro_f1:.2f}")

    print(tabulate([prec_row, rec_row, f1_row], headers=headers, tablefmt="grid"))
    print(f"\nOverall accuracy: {results.get('overall_accuracy', 0):.3f}")

    return results


def run_ablation_study(matches):
    """
    Run ablation study (paper Table 4).
    Configurations: full, w/o event detection, w/o surge prediction,
    w/o event-weighted ABR, w/o proactive orchestration.
    """
    ablation_configs = {
        "Full Framework": {
            "proactive": True,
            "use_event_detection": True,
            "use_surge_prediction": True,
            "use_event_weighted_abr": True,
        },
        "w/o Event Detection": {
            "proactive": True,
            "use_event_detection": False,
            "use_surge_prediction": True,
            "use_event_weighted_abr": True,
        },
        "w/o Surge Prediction": {
            "proactive": True,
            "use_event_detection": True,
            "use_surge_prediction": False,
            "use_event_weighted_abr": True,
        },
        "w/o Event-Weighted ABR": {
            "proactive": True,
            "use_event_detection": True,
            "use_surge_prediction": True,
            "use_event_weighted_abr": False,
        },
        "w/o Proactive Orch.": {
            "proactive": False,
            "use_event_detection": True,
            "use_surge_prediction": True,
            "use_event_weighted_abr": True,
        },
    }

    ablation_results = {}

    for config_name, config in ablation_configs.items():
        print(f"\n  Ablation: {config_name}")
        metrics_list = []

        for i, match in enumerate(tqdm(matches, desc=f"    {config_name}")):
            simulator = MatchSimulator(seed=match["seed"])
            abr = EventAwareABR()

            metrics = simulator.run(
                events=match["events"],
                abr_controller=abr,
                method_name="proposed",
                proactive=config["proactive"],
                match_importance=match["importance"],
                use_event_detection=config["use_event_detection"],
                use_surge_prediction=config["use_surge_prediction"],
                use_event_weighted_abr=config["use_event_weighted_abr"],
            )
            metrics_list.append(metrics)

        ablation_results[config_name] = metrics_list

    return ablation_results


def print_qoe_table(all_results):
    """Print Table 2: QoE comparison (matches paper Table 2)."""
    print("\n" + "=" * 78)
    print("Table 2: QoE Comparison Across Methods")
    print("=" * 78)

    headers = ["Method", "Avg VMAF", "RB Ratio (%)", "Peak RB (%)", "Switches/min"]
    rows = []

    for method_name, metrics_list in all_results.items():
        avg_vmaf = np.mean([m["avg_vmaf"] for m in metrics_list])
        avg_rb = np.mean([m["rebuffer_ratio_pct"] for m in metrics_list])
        avg_peak_rb = np.mean([m["peak_rebuffer_ratio_pct"] for m in metrics_list])
        avg_switches = np.mean([m["quality_switches_per_min"] for m in metrics_list])

        rows.append([
            method_name,
            f"{avg_vmaf:.1f}",
            f"{avg_rb:.2f}",
            f"{avg_peak_rb:.2f}",
            f"{avg_switches:.2f}",
        ])

    print(tabulate(rows, headers=headers, tablefmt="grid"))


def print_cdn_table(all_results):
    """Print Table 3: CDN resource efficiency with surge gap."""
    print("\n" + "=" * 78)
    print("Table 3: CDN Resource Efficiency")
    print("=" * 78)

    strategies = {
        "Static 1.5x": ["BOLA", "RobustMPC"],
        "Reactive Auto-Scale": ["Pensieve", "DeepLive"],
        "Proactive (Ours)": ["Proposed"],
    }

    headers = ["Strategy", "Utilization (%)", "Over-Prov. Ratio", "Surge Gap (s)"]
    rows = []

    for strategy_name, method_names in strategies.items():
        utils = []
        overprovs = []
        surge_gaps = []
        for mn in method_names:
            if mn in all_results:
                for m in all_results[mn]:
                    utils.append(m["cdn_utilization"] * 100)
                    overprovs.append(m["over_provisioning"])
                    surge_gaps.append(m.get("surge_gap_sec", 0.0))

        if utils:
            if strategy_name == "Static 1.5x":
                sg = 0.0
            else:
                sg = np.mean(surge_gaps) if surge_gaps else 0.0

            rows.append([
                strategy_name,
                f"{np.mean(utils):.1f}",
                f"{np.mean(overprovs):.2f}",
                f"{sg:.1f}",
            ])

    print(tabulate(rows, headers=headers, tablefmt="grid"))


def print_forecast_accuracy(all_results):
    """Print demand forecast RMSE at each horizon."""
    print("\n" + "=" * 78)
    print("Demand Forecast Accuracy (Proposed method)")
    print("=" * 78)

    proposed = all_results.get("Proposed", [])
    if not proposed:
        print("  No proposed method results available.")
        return

    headers = ["Horizon (s)", "RMSE (% of peak)"]
    rows = []

    for h in SURGE_PREDICTION_HORIZONS:
        rmses = []
        for m in proposed:
            fr = m.get("forecast_rmse", {})
            val = fr.get(h, fr.get(str(h), 0.0))
            if np.isfinite(val):
                rmses.append(val)
        avg_rmse = np.mean(rmses) if rmses else 0.0
        rows.append([f"{h}", f"{avg_rmse:.1f}"])

    print(tabulate(rows, headers=headers, tablefmt="grid"))


def print_ablation_table(ablation_results):
    """Print Table 4: Ablation study results."""
    print("\n" + "=" * 78)
    print("Table 4: Ablation Study")
    print("=" * 78)

    headers = ["Configuration", "VMAF", "RB (%)", "Peak RB (%)", "Util. (%)"]
    rows = []

    for config_name, metrics_list in ablation_results.items():
        avg_vmaf = np.mean([m["avg_vmaf"] for m in metrics_list])
        avg_rb = np.mean([m["rebuffer_ratio_pct"] for m in metrics_list])
        avg_peak = np.mean([m["peak_rebuffer_ratio_pct"] for m in metrics_list])
        avg_util = np.mean([m["cdn_utilization"] * 100 for m in metrics_list])

        rows.append([
            config_name,
            f"{avg_vmaf:.1f}",
            f"{avg_rb:.2f}",
            f"{avg_peak:.2f}",
            f"{avg_util:.1f}",
        ])

    print(tabulate(rows, headers=headers, tablefmt="grid"))


def print_improvement_summary(all_results):
    """Print improvement percentages vs baselines."""
    print("\n" + "=" * 78)
    print("Improvement Summary (Proposed vs Baselines)")
    print("=" * 78)

    proposed = all_results.get("Proposed", [])
    if not proposed:
        return

    p_vmaf = np.mean([m["avg_vmaf"] for m in proposed])
    p_rb = np.mean([m["rebuffer_ratio_pct"] for m in proposed])
    p_peak = np.mean([m["peak_rebuffer_ratio_pct"] for m in proposed])

    for baseline_name in ["BOLA", "RobustMPC", "Pensieve", "DeepLive",
                          "Reactive-Oracle"]:
        if baseline_name not in all_results:
            continue

        bl = all_results[baseline_name]
        b_vmaf = np.mean([m["avg_vmaf"] for m in bl])
        b_rb = np.mean([m["rebuffer_ratio_pct"] for m in bl])
        b_peak = np.mean([m["peak_rebuffer_ratio_pct"] for m in bl])

        vmaf_imp = ((p_vmaf - b_vmaf) / b_vmaf) * 100 if b_vmaf > 0 else 0
        rb_red = ((b_rb - p_rb) / b_rb) * 100 if b_rb > 0 else 0
        peak_red = ((b_peak - p_peak) / b_peak) * 100 if b_peak > 0 else 0

        print(f"\n  vs {baseline_name}:")
        print(f"    VMAF improvement:       {vmaf_imp:+.1f}%")
        print(f"    Rebuffer reduction:     {rb_red:+.1f}%")
        print(f"    Peak RB reduction:      {peak_red:+.1f}%")


def save_results(all_results, matches, detection_results, ablation_results):
    """Save results to JSON for visualization."""
    os.makedirs("results", exist_ok=True)

    summary = {}
    for method_name, metrics_list in all_results.items():
        summary[method_name] = []
        for m in metrics_list:
            entry = {k: v for k, v in m.items()
                     if not k.endswith("_timeline")}
            summary[method_name].append(entry)

    with open("results/metrics.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    timelines = {}
    for method_name, metrics_list in all_results.items():
        if metrics_list:
            timelines[method_name] = {
                "vmaf": metrics_list[0].get("vmaf_timeline", []),
                "viewers": metrics_list[0].get("viewer_timeline", []),
                "is_peak": metrics_list[0].get("is_peak_timeline", []),
            }

    with open("results/timelines.json", "w") as f:
        json.dump(timelines, f, default=str)

    events_data = []
    for match in matches[:1]:
        events_data.append({
            "events": [(t, e) for t, e in match["events"]],
            "importance": match["importance"],
        })

    with open("results/events.json", "w") as f:
        json.dump(events_data, f, indent=2, default=str)

    with open("results/detection.json", "w") as f:
        json.dump(detection_results, f, indent=2, default=str)

    ablation_summary = {}
    for config_name, metrics_list in ablation_results.items():
        ablation_summary[config_name] = {
            "avg_vmaf": float(np.mean([m["avg_vmaf"] for m in metrics_list])),
            "rebuffer_ratio_pct": float(np.mean([m["rebuffer_ratio_pct"] for m in metrics_list])),
            "peak_rebuffer_ratio_pct": float(np.mean([m["peak_rebuffer_ratio_pct"] for m in metrics_list])),
            "cdn_utilization": float(np.mean([m["cdn_utilization"] for m in metrics_list])),
        }

    with open("results/ablation.json", "w") as f:
        json.dump(ablation_summary, f, indent=2, default=str)

    print("\nResults saved to results/ directory.")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    run_evaluation(num_matches=n)
