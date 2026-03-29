# Event-Aware Analytics Framework for Live Sports Streaming

Sample evaluation project for the ICBDA 2026 paper:
"An Event-Aware Analytics Framework for Proactive QoE Optimization in Large-Scale Live Sports Streaming"

## Setup

```bash
cd evaluation
pip install -r requirements.txt
```

## Run Full Evaluation

```bash
python evaluate.py
```

This runs 100 simulated matches, compares all methods, and prints result tables matching the paper:
- Table 1: Event detection performance (per-class precision, recall, F1)
- Table 2: QoE comparison across methods
- Table 3: CDN resource efficiency (utilization, over-provisioning, surge gap)
- Table 4: Ablation study
- Demand forecast accuracy (RMSE at 30s, 60s, 120s horizons)

## Generate Figures

```bash
python visualize.py
```

Produces PNG figures in the `results/` directory.

## Project Structure

```
evaluation/
├── config.py                # All parameters from the paper
├── data/
│   ├── event_generator.py   # Simulate match events (goals, cards, etc.)
│   ├── network_traces.py    # Generate realistic network conditions
│   └── viewership.py        # Model viewership surge patterns
├── models/
│   ├── event_detector.py    # Temporal CNN for event detection (Module A)
│   ├── surge_predictor.py   # LSTM for viewership surge prediction (Module B)
│   └── abr_controller.py    # Event-importance-aware ABR (Module D)
├── orchestrator/
│   └── resource_manager.py  # Proactive CDN resource allocation (Module C)
├── simulation/
│   ├── match_simulator.py   # End-to-end match simulation
│   └── streaming_session.py # Per-viewer buffer/quality model
├── baselines/
│   ├── bola.py              # BOLA baseline
│   ├── mpc.py               # RobustMPC baseline
│   └── pensieve_simple.py   # Simplified Pensieve & DeepLive baselines
├── evaluate.py              # Main evaluation entry point
└── visualize.py             # Generate paper figures and tables
```

## Methods Evaluated

1. **BOLA** — buffer-based ABR, static 1.5x CDN over-provisioning
2. **RobustMPC** — throughput-predictive ABR, static CDN
3. **Pensieve** — DRL-based ABR, reactive CDN auto-scaling (30s delay)
4. **DeepLive** — DRL live-optimized ABR, reactive CDN
5. **Reactive-Oracle** — our event-weighted ABR + CDN logic, triggered by observed surge onset
6. **Proposed** — our event-weighted ABR + proactive CDN allocation from predicted events

## Ablation Configurations

- Full Framework (all four modules)
- w/o Event Detection (Module A removed; Module B falls back to time-series extrapolation)
- w/o Surge Prediction (Module B removed; CDN uses static allocation)
- w/o Event-Weighted ABR (Module D replaced with standard MPC-style ABR)
- w/o Proactive Orchestration (Module C uses reactive auto-scaling)
