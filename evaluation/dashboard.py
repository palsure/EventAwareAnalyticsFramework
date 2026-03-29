#!/usr/bin/env python3
"""
Interactive web dashboard for the evaluation results.
Serves a single-page app with charts and tables from results/ JSON files.
"""

import os
import json
import numpy as np
from flask import Flask, jsonify, render_template

app = Flask(__name__, template_folder="templates", static_folder="static")

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load_json(filename):
    path = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/qoe")
def api_qoe():
    metrics = load_json("metrics.json")
    if not metrics:
        return jsonify({"error": "No results. Run evaluate.py first."}), 404

    summary = {}
    for method, entries in metrics.items():
        summary[method] = {
            "avg_vmaf": round(float(np.mean([m["avg_vmaf"] for m in entries])), 1),
            "rebuffer_ratio_pct": round(float(np.mean([m["rebuffer_ratio_pct"] for m in entries])), 2),
            "peak_rebuffer_ratio_pct": round(float(np.mean([m["peak_rebuffer_ratio_pct"] for m in entries])), 2),
            "quality_switches_per_min": round(float(np.mean([m["quality_switches_per_min"] for m in entries])), 2),
        }
    return jsonify(summary)


@app.route("/api/cdn")
def api_cdn():
    metrics = load_json("metrics.json")
    if not metrics:
        return jsonify({"error": "No results"}), 404

    strategies = {
        "Static 1.5x": {"methods": ["BOLA", "RobustMPC"], "static": True},
        "Reactive Auto-Scale": {"methods": ["Pensieve", "DeepLive"], "static": False},
        "Proactive (Ours)": {"methods": ["Proposed"], "static": False},
    }

    result = {}
    for name, info in strategies.items():
        u, o, sg = [], [], []
        for mn in info["methods"]:
            if mn in metrics:
                for m in metrics[mn]:
                    u.append(m["cdn_utilization"] * 100)
                    o.append(m["over_provisioning"])
                    sg.append(m.get("surge_gap_sec", 0.0))
        result[name] = {
            "utilization": round(float(np.mean(u)), 1) if u else 0,
            "over_provisioning": round(float(np.mean(o)), 2) if o else 0,
            "surge_gap": 0.0 if info["static"] else round(float(np.mean(sg)), 1),
        }
    return jsonify(result)


@app.route("/api/timeline")
def api_timeline():
    timelines = load_json("timelines.json")
    events = load_json("events.json")
    if not timelines:
        return jsonify({"error": "No timeline data"}), 404

    methods_to_include = ["Proposed", "Pensieve", "BOLA", "DeepLive", "Reactive-Oracle"]
    out = {}
    for m in methods_to_include:
        if m in timelines and timelines[m].get("vmaf"):
            vmaf = timelines[m]["vmaf"]
            step = 2.0 / 60.0
            out[m] = {
                "time_min": [round(i * step, 2) for i in range(len(vmaf))],
                "vmaf": vmaf,
            }

    goal_times = []
    if events:
        for t, etype in events[0].get("events", []):
            if etype == "Goal":
                goal_times.append(round(t / 60.0, 2))

    return jsonify({"methods": out, "goals": goal_times})


@app.route("/api/ablation")
def api_ablation():
    ablation = load_json("ablation.json")
    if not ablation:
        return jsonify({"error": "No ablation data"}), 404

    result = {}
    for config, vals in ablation.items():
        result[config] = {
            "avg_vmaf": round(vals["avg_vmaf"], 1),
            "rebuffer_ratio_pct": round(vals["rebuffer_ratio_pct"], 2),
            "peak_rebuffer_ratio_pct": round(vals["peak_rebuffer_ratio_pct"], 2),
            "cdn_utilization": round(vals["cdn_utilization"] * 100, 1),
        }
    return jsonify(result)


@app.route("/api/detection")
def api_detection():
    detection = load_json("detection.json")
    if not detection:
        return jsonify({"error": "No detection data"}), 404
    return jsonify(detection)


@app.route("/api/forecast")
def api_forecast():
    metrics = load_json("metrics.json")
    if not metrics:
        return jsonify({"error": "No results"}), 404

    proposed = metrics.get("Proposed", [])
    horizons = [30, 60, 120]
    result = {}
    for h in horizons:
        rmses = []
        for m in proposed:
            fr = m.get("forecast_rmse", {})
            val = fr.get(str(h), fr.get(h, 0.0))
            if val and np.isfinite(val):
                rmses.append(val)
        result[str(h)] = round(float(np.mean(rmses)), 1) if rmses else 0.0
    return jsonify(result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
