#!/usr/bin/env python3
"""
Generate paper figures from evaluation results.
Produces:
  - Figure 4: VMAF timeline during a match with goal events
  - QoE comparison bar charts
  - Peak event rebuffering analysis
  - CDN efficiency comparison
  - Ablation study bar chart (Table 4)
  - Demand forecast accuracy plot
"""

import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import SEGMENT_DURATION_SEC, SURGE_PREDICTION_HORIZONS

HAS_MATPLOTLIB = False
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except (ImportError, AttributeError):
    print("matplotlib not available. Generating text-based results only.")


def load_results():
    """Load saved evaluation results."""
    with open("results/metrics.json", "r") as f:
        metrics = json.load(f)
    with open("results/timelines.json", "r") as f:
        timelines = json.load(f)
    with open("results/events.json", "r") as f:
        events = json.load(f)

    ablation = None
    if os.path.exists("results/ablation.json"):
        with open("results/ablation.json", "r") as f:
            ablation = json.load(f)

    return metrics, timelines, events, ablation


def plot_vmaf_timeline(timelines, events):
    """
    Figure 4: VMAF score over time during a match.
    Shows how quality drops during goal events for baselines.
    """
    fig, ax = plt.subplots(figsize=(12, 5))

    methods_to_plot = ["Proposed", "Pensieve", "BOLA"]
    colors = {"Proposed": "#2c3e50", "Pensieve": "#7f8c8d", "BOLA": "#bdc3c7"}
    styles = {"Proposed": "-", "Pensieve": "--", "BOLA": ":"}

    for method_name in methods_to_plot:
        if method_name not in timelines:
            continue
        vmaf = timelines[method_name]["vmaf"]
        if not vmaf:
            continue
        time_min = np.arange(len(vmaf)) * SEGMENT_DURATION_SEC / 60.0
        ax.plot(time_min, vmaf, styles[method_name],
                color=colors[method_name], linewidth=2, label=method_name)

    if events:
        for event_time, event_type in events[0]["events"]:
            if event_type == "Goal":
                t_min = event_time / 60.0
                ax.axvline(x=t_min, color='red', linestyle='--',
                           alpha=0.7, linewidth=1.5)
                ax.text(t_min, ax.get_ylim()[1] - 2, 'Goal',
                        color='red', fontsize=9, ha='center',
                        fontweight='bold')

    ax.set_xlabel("Match Time (minutes)", fontsize=12)
    ax.set_ylabel("VMAF Score", fontsize=12)
    ax.set_title("Video Quality Timeline During Simulated Match", fontsize=13)
    ax.legend(fontsize=11, loc='lower left')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(20, 100)

    plt.tight_layout()
    plt.savefig("results/fig4_vmaf_timeline.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/fig4_vmaf_timeline.png")


def plot_qoe_comparison(metrics):
    """Bar chart comparing QoE metrics across methods (paper Figure 5)."""
    methods = list(metrics.keys())
    avg_vmafs = [np.mean([m["avg_vmaf"] for m in metrics[mn]]) for mn in methods]
    rb_ratios = [np.mean([m["rebuffer_ratio_pct"] for m in metrics[mn]])
                 for mn in methods]
    peak_rbs = [np.mean([m["peak_rebuffer_ratio_pct"] for m in metrics[mn]])
                for mn in methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    colors = ['#bdc3c7', '#95a5a6', '#7f8c8d', '#566573',
              '#2e4053', '#1a252f']

    bars1 = ax1.bar(range(len(methods)), avg_vmafs, color=colors)
    ax1.set_xticks(range(len(methods)))
    ax1.set_xticklabels(methods, rotation=30, ha='right', fontsize=9)
    ax1.set_ylabel("Average VMAF", fontsize=11)
    ax1.set_title("Average Video Quality", fontsize=12)
    ax1.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars1, avg_vmafs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{val:.1f}', ha='center', fontsize=9)

    x = np.arange(len(methods))
    w = 0.35
    bars2a = ax2.bar(x - w/2, rb_ratios, w, color='#7f8c8d', label='Session RB')
    bars2b = ax2.bar(x + w/2, peak_rbs, w, color='#2c3e50', label='Peak RB')
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=30, ha='right', fontsize=9)
    ax2.set_ylabel("Rebuffering Ratio (%)", fontsize=11)
    ax2.set_title("Session vs Peak Rebuffering", fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig("results/fig_qoe_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/fig_qoe_comparison.png")


def plot_peak_event_analysis(metrics):
    """Compare rebuffering specifically during peak events."""
    methods = list(metrics.keys())
    peak_rbs = [np.mean([m["peak_rebuffer_ratio_pct"] for m in metrics[mn]])
                for mn in methods]

    fig, ax = plt.subplots(figsize=(8, 5))

    colors = ['#e74c3c', '#e67e22', '#f39c12', '#27ae60',
              '#2980b9', '#1a252f']

    bars = ax.barh(range(len(methods)), peak_rbs, color=colors)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=10)
    ax.set_xlabel("Peak Event Rebuffering (%)", fontsize=11)
    ax.set_title("Rebuffering During Goal/Penalty Events", fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')
    ax.invert_yaxis()

    for bar, val in zip(bars, peak_rbs):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                f'{val:.2f}%', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig("results/fig_peak_rebuffer.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/fig_peak_rebuffer.png")


def plot_cdn_efficiency(metrics):
    """CDN utilization, over-provisioning, and surge gap comparison."""
    strategies = {
        "Static\n(BOLA/MPC)": {"methods": ["BOLA", "RobustMPC"], "static": True},
        "Reactive\n(Pensieve)": {"methods": ["Pensieve", "DeepLive"], "static": False},
        "Proactive\n(Proposed)": {"methods": ["Proposed"], "static": False},
    }

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    colors = ['#95a5a6', '#3498db', '#1a252f']

    utils = []
    overprovs = []
    surge_gaps = []
    labels = list(strategies.keys())

    for info in strategies.values():
        u, o, sg = [], [], []
        for mn in info["methods"]:
            if mn in metrics:
                for m in metrics[mn]:
                    u.append(m["cdn_utilization"] * 100)
                    o.append(m["over_provisioning"])
                    sg.append(m.get("surge_gap_sec", 0.0))
        utils.append(np.mean(u) if u else 0)
        overprovs.append(np.mean(o) if o else 0)
        surge_gaps.append(0.0 if info["static"] else (np.mean(sg) if sg else 0.0))

    ax1.bar(range(len(labels)), utils, color=colors)
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_ylabel("CDN Utilization (%)", fontsize=11)
    ax1.set_title("Resource Utilization", fontsize=12)
    ax1.grid(True, alpha=0.3, axis='y')

    ax2.bar(range(len(labels)), overprovs, color=colors)
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, fontsize=10)
    ax2.set_ylabel("Over-provisioning Ratio", fontsize=11)
    ax2.set_title("Wasted CDN Capacity", fontsize=12)
    ax2.grid(True, alpha=0.3, axis='y')

    ax3.bar(range(len(labels)), surge_gaps, color=colors)
    ax3.set_xticks(range(len(labels)))
    ax3.set_xticklabels(labels, fontsize=10)
    ax3.set_ylabel("Surge Gap (s)", fontsize=11)
    ax3.set_title("Time to Adequate Capacity", fontsize=12)
    ax3.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig("results/fig_cdn_efficiency.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/fig_cdn_efficiency.png")


def plot_ablation_study(ablation):
    """Bar chart for ablation study results (paper Table 4)."""
    if ablation is None:
        print("No ablation results found. Skipping ablation figure.")
        return

    configs = list(ablation.keys())
    short_labels = [
        "Full", "w/o Detect", "w/o Surge", "w/o ABR", "w/o Orch."
    ]
    if len(short_labels) < len(configs):
        short_labels = configs

    vmafs = [ablation[c]["avg_vmaf"] for c in configs]
    rbs = [ablation[c]["rebuffer_ratio_pct"] for c in configs]
    peak_rbs = [ablation[c]["peak_rebuffer_ratio_pct"] for c in configs]
    utils = [ablation[c]["cdn_utilization"] * 100 for c in configs]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 9))

    bar_colors = ['#1a252f', '#e74c3c', '#e67e22', '#f39c12', '#3498db']

    ax1.bar(range(len(configs)), vmafs, color=bar_colors)
    ax1.set_xticks(range(len(configs)))
    ax1.set_xticklabels(short_labels, rotation=20, ha='right', fontsize=9)
    ax1.set_ylabel("Average VMAF", fontsize=11)
    ax1.set_title("Video Quality", fontsize=12)
    ax1.grid(True, alpha=0.3, axis='y')

    ax2.bar(range(len(configs)), rbs, color=bar_colors)
    ax2.set_xticks(range(len(configs)))
    ax2.set_xticklabels(short_labels, rotation=20, ha='right', fontsize=9)
    ax2.set_ylabel("Rebuffering Ratio (%)", fontsize=11)
    ax2.set_title("Overall Rebuffering", fontsize=12)
    ax2.grid(True, alpha=0.3, axis='y')

    ax3.bar(range(len(configs)), peak_rbs, color=bar_colors)
    ax3.set_xticks(range(len(configs)))
    ax3.set_xticklabels(short_labels, rotation=20, ha='right', fontsize=9)
    ax3.set_ylabel("Peak Rebuffer (%)", fontsize=11)
    ax3.set_title("Peak-Event Rebuffering", fontsize=12)
    ax3.grid(True, alpha=0.3, axis='y')

    ax4.bar(range(len(configs)), utils, color=bar_colors)
    ax4.set_xticks(range(len(configs)))
    ax4.set_xticklabels(short_labels, rotation=20, ha='right', fontsize=9)
    ax4.set_ylabel("CDN Utilization (%)", fontsize=11)
    ax4.set_title("CDN Efficiency", fontsize=12)
    ax4.grid(True, alpha=0.3, axis='y')

    plt.suptitle("Ablation Study: Module Contributions", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig("results/fig_ablation.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/fig_ablation.png")


def plot_forecast_accuracy(metrics):
    """Plot demand forecast RMSE at each horizon."""
    proposed = metrics.get("Proposed", [])
    if not proposed:
        print("No Proposed results for forecast plot. Skipping.")
        return

    horizons = SURGE_PREDICTION_HORIZONS
    avg_rmses = []
    for h in horizons:
        rmses = [
            m.get("forecast_rmse", {}).get(str(h), 0.0)
            for m in proposed
        ]
        avg_rmses.append(np.mean(rmses) if rmses else 0.0)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar([str(h) for h in horizons], avg_rmses, color=['#27ae60', '#f39c12', '#e74c3c'])
    ax.set_xlabel("Prediction Horizon (seconds)", fontsize=12)
    ax.set_ylabel("RMSE (% of peak viewership)", fontsize=12)
    ax.set_title("Demand Forecast Accuracy by Horizon", fontsize=13)
    ax.grid(True, alpha=0.3, axis='y')

    for i, (h, v) in enumerate(zip(horizons, avg_rmses)):
        ax.text(i, v + 0.2, f'{v:.1f}%', ha='center', fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig("results/fig_forecast_accuracy.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: results/fig_forecast_accuracy.png")


def print_text_summary(metrics, ablation):
    """Print text-based summary when matplotlib is unavailable."""
    print("\n=== Text-Based Results Summary ===\n")

    print("QoE Comparison:")
    print(f"{'Method':<20} {'VMAF':>8} {'RB%':>8} {'PeakRB%':>10} {'Sw/min':>8}")
    print("-" * 58)
    for mn in metrics:
        v = np.mean([m["avg_vmaf"] for m in metrics[mn]])
        r = np.mean([m["rebuffer_ratio_pct"] for m in metrics[mn]])
        p = np.mean([m["peak_rebuffer_ratio_pct"] for m in metrics[mn]])
        s = np.mean([m["quality_switches_per_min"] for m in metrics[mn]])
        print(f"{mn:<20} {v:>8.1f} {r:>8.2f} {p:>10.2f} {s:>8.2f}")

    if ablation:
        print("\nAblation Study:")
        print(f"{'Configuration':<25} {'VMAF':>8} {'RB%':>8} {'PeakRB%':>10} {'Util%':>8}")
        print("-" * 63)
        for cn, vals in ablation.items():
            print(f"{cn:<25} {vals['avg_vmaf']:>8.1f} "
                  f"{vals['rebuffer_ratio_pct']:>8.2f} "
                  f"{vals['peak_rebuffer_ratio_pct']:>10.2f} "
                  f"{vals['cdn_utilization']*100:>8.1f}")

    with open("results/summary.csv", "w") as f:
        f.write("Method,Avg_VMAF,RB_Ratio_Pct,Peak_RB_Pct,Switches_Per_Min\n")
        for mn in metrics:
            v = np.mean([m["avg_vmaf"] for m in metrics[mn]])
            r = np.mean([m["rebuffer_ratio_pct"] for m in metrics[mn]])
            p = np.mean([m["peak_rebuffer_ratio_pct"] for m in metrics[mn]])
            s = np.mean([m["quality_switches_per_min"] for m in metrics[mn]])
            f.write(f"{mn},{v:.2f},{r:.4f},{p:.4f},{s:.2f}\n")
    print("\nSaved: results/summary.csv")


def main():
    """Generate all paper figures."""
    os.makedirs("results", exist_ok=True)

    if not os.path.exists("results/metrics.json"):
        print("No results found. Run evaluate.py first.")
        print("  Quick test:  python evaluate.py 10")
        print("  Full run:    python evaluate.py")
        return

    print("Loading results...")
    metrics, timelines, events, ablation = load_results()

    if HAS_MATPLOTLIB:
        print("Generating figures...")
        plot_vmaf_timeline(timelines, events)
        plot_qoe_comparison(metrics)
        plot_peak_event_analysis(metrics)
        plot_cdn_efficiency(metrics)
        plot_ablation_study(ablation)
        plot_forecast_accuracy(metrics)
        print("\nAll figures saved to results/ directory.")
    else:
        print_text_summary(metrics, ablation)


if __name__ == "__main__":
    main()
