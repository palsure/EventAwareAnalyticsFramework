"""
Configuration parameters for the evaluation framework.
All parameters from the paper are centralized here.
"""

# --- Match Simulation ---
MATCH_DURATION_MINUTES = 90
SEGMENT_DURATION_SEC = 2.0
FPS_KEYFRAME = 1  # keyframes per second for event detection

# --- Event Detection (TCN) ---
EVENT_CLASSES = [
    "Goal", "Penalty", "Red/Yellow Card",
    "Corner Kick", "Free Kick", "Substitution", "No-Event"
]
NUM_EVENT_CLASSES = len(EVENT_CLASSES)
TCN_FEATURE_DIM = 512       # ResNet-18 feature dimension
TCN_WINDOW_SIZE = 10         # sliding window in seconds
TCN_NUM_LAYERS = 4
TCN_HIDDEN_DIM = 128
TCN_DILATION_BASE = 2
EVENT_DETECTION_THRESHOLD = 0.6

# --- Surge Prediction (LSTM) ---
LSTM_EVENT_EMBED_DIM = 16
LSTM_HIDDEN_DIM = 128
LSTM_NUM_LAYERS = 2
SURGE_PREDICTION_HORIZONS = [30, 60, 120]  # seconds ahead

# --- Event Importance Weights ---
EVENT_IMPORTANCE = {
    "Goal": 1.0,
    "Penalty": 0.9,
    "Red/Yellow Card": 0.7,
    "Corner Kick": 0.5,
    "Free Kick": 0.4,
    "Substitution": 0.3,
    "No-Event": 0.3,
}
IMPORTANCE_DECAY_LAMBDA = 0.05  # exponential decay rate

# --- ABR Parameters ---
BITRATE_LEVELS = [0.4, 1.0, 2.5, 5.0, 8.0, 12.0]  # Mbps
VMAF_PER_BITRATE = [30.0, 48.0, 65.0, 78.0, 88.0, 95.0]  # approximate VMAF
QOE_ALPHA = 4.3       # rebuffering penalty weight
QOE_BETA = 1.0        # quality switch penalty weight
BUFFER_MIN_SEC = 2.0   # minimum safe buffer
BUFFER_TARGET_SEC = 8.0
BUFFER_DELTA = 4.0     # buffer reserve scaling factor
MAX_QUALITY_SWITCH_PER_5SEC = 1

# --- CDN Simulation ---
NUM_EDGE_NODES = 50
NUM_REGIONS = 5
BASE_VIEWERS = 500_000
CDN_COST_PER_GBPS = 1.0  # normalized cost
REBUFFER_EPSILON = 0.005  # max 0.5% rebuffering probability
PROVISIONING_DELAY_SEC = 30  # for reactive baselines

# --- Viewership Surge Profiles ---
SURGE_MULTIPLIERS = {
    "Goal": (3.0, 10.0),       # min, max multiplier
    "Penalty": (2.0, 5.0),
    "Red/Yellow Card": (1.5, 3.0),
    "Corner Kick": (1.1, 1.5),
    "Free Kick": (1.05, 1.3),
    "Substitution": (1.0, 1.1),
    "No-Event": (1.0, 1.0),
}
SURGE_RISE_SEC = 10      # seconds to reach peak
SURGE_SUSTAIN_SEC = 30   # seconds at peak
SURGE_DECAY_SEC = 60     # seconds to decay back

# --- Network Traces ---
NETWORK_PROFILES = {
    "broadband": {"mean_mbps": 50.0, "std_mbps": 15.0, "min_mbps": 5.0},
    "4g_lte": {"mean_mbps": 15.0, "std_mbps": 8.0, "min_mbps": 1.0},
    "5g": {"mean_mbps": 80.0, "std_mbps": 25.0, "min_mbps": 10.0},
}
NETWORK_MIX = {"broadband": 0.5, "4g_lte": 0.35, "5g": 0.15}

# --- Training ---
TCN_EPOCHS = 50
TCN_LR = 1e-3
TCN_BATCH_SIZE = 64
LSTM_EPOCHS = 100
LSTM_LR = 5e-4

# --- Evaluation ---
NUM_SIMULATED_MATCHES = 100
RANDOM_SEED = 42
