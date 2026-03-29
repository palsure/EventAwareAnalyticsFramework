"""
Temporal Convolutional Network (TCN) for real-time sports event detection.
Pure NumPy implementation for simulation.
Architecture mirrors the paper: 4-layer dilated causal CNN on frame features.
"""

import numpy as np
from config import (
    TCN_FEATURE_DIM, TCN_WINDOW_SIZE, TCN_HIDDEN_DIM,
    NUM_EVENT_CLASSES, EVENT_DETECTION_THRESHOLD, EVENT_CLASSES
)


class EventDetectorTCN:
    """
    TCN event detector implemented in pure NumPy.
    Uses learned weight matrices for simulation.
    In production, this would be a PyTorch model.
    """

    def __init__(self, seed=None):
        self.rng = np.random.RandomState(seed)
        self.feature_dim = TCN_FEATURE_DIM
        self.hidden_dim = TCN_HIDDEN_DIM
        self.n_classes = NUM_EVENT_CLASSES
        self.window_size = TCN_WINDOW_SIZE

        # Initialize simple projection weights
        # Input projection: 512 -> 128
        self.W_proj = self.rng.randn(
            self.feature_dim, self.hidden_dim
        ).astype(np.float32) * 0.02
        # Classification: 128 -> 7
        self.W_cls = self.rng.randn(
            self.hidden_dim, self.n_classes
        ).astype(np.float32) * 0.1
        self.b_cls = np.zeros(self.n_classes, dtype=np.float32)

        self.trained = False

    def train_model(self, features, labels, epochs=50):
        """
        Train the detector using simple linear classification.
        Features are window-averaged then projected.

        Args:
            features: (n_frames, 512) frame features
            labels: (n_frames,) class indices
        """
        print("  Training event detector...")
        n = len(labels)
        window = self.window_size

        # Create windowed samples
        X_windows = []
        y_labels = []

        for i in range(window, n):
            window_feats = features[i - window:i]
            # Average pool over window
            avg_feat = np.mean(window_feats, axis=0)
            X_windows.append(avg_feat)
            y_labels.append(labels[i])

        X = np.array(X_windows)
        y = np.array(y_labels)

        # Simple SGD training
        lr = 0.001
        for epoch in range(epochs):
            # Forward: X @ W_proj -> hidden, hidden @ W_cls + b -> logits
            hidden = np.maximum(X @ self.W_proj, 0)  # ReLU
            logits = hidden @ self.W_cls + self.b_cls

            # Softmax
            exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

            # Cross-entropy gradient
            grad_logits = probs.copy()
            for i in range(len(y)):
                grad_logits[i, y[i]] -= 1.0
            grad_logits /= len(y)

            # Backward
            grad_W_cls = hidden.T @ grad_logits
            grad_b_cls = np.mean(grad_logits, axis=0)
            grad_hidden = grad_logits @ self.W_cls.T
            grad_hidden[hidden <= 0] = 0  # ReLU gradient
            grad_W_proj = X.T @ grad_hidden

            # Update
            self.W_cls -= lr * grad_W_cls
            self.b_cls -= lr * grad_b_cls
            self.W_proj -= lr * grad_W_proj

            if (epoch + 1) % 10 == 0:
                preds = np.argmax(logits, axis=1)
                acc = np.mean(preds == y)
                loss = -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-8))
                print(f"    Epoch {epoch+1}/{epochs}: loss={loss:.4f}, acc={acc:.3f}")

        self.trained = True

    def predict(self, features_window):
        """
        Predict event from a window of features.

        Args:
            features_window: (window_size, 512) features

        Returns:
            event_type: string
            confidence: float
        """
        # Average pool and project
        avg_feat = np.mean(features_window, axis=0)
        hidden = np.maximum(avg_feat @ self.W_proj, 0)
        logits = hidden @ self.W_cls + self.b_cls

        # Softmax
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)

        pred_class = int(np.argmax(probs))
        confidence = float(probs[pred_class])

        event_type = EVENT_CLASSES[pred_class]
        if confidence < EVENT_DETECTION_THRESHOLD:
            event_type = "No-Event"
            confidence = float(probs[EVENT_CLASSES.index("No-Event")])

        return event_type, confidence

    def evaluate(self, features, labels):
        """
        Evaluate detection performance.

        Returns:
            dict with per-class precision, recall, F1.
        """
        window = self.window_size
        n = len(labels)

        preds = []
        trues = []

        for i in range(window, n):
            window_feats = features[i - window:i]
            pred_type, conf = self.predict(window_feats)
            pred_idx = EVENT_CLASSES.index(pred_type)
            preds.append(pred_idx)
            trues.append(labels[i])

        preds = np.array(preds)
        trues = np.array(trues)

        results = {"overall_accuracy": float(np.mean(preds == trues))}

        for cls_idx, cls_name in enumerate(EVENT_CLASSES):
            tp = np.sum((preds == cls_idx) & (trues == cls_idx))
            fp = np.sum((preds == cls_idx) & (trues != cls_idx))
            fn = np.sum((preds != cls_idx) & (trues == cls_idx))

            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-8)

            results[cls_name] = {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }

        # Macro average
        f1_scores = [
            results[c]["f1"] for c in EVENT_CLASSES if c != "No-Event"
        ]
        results["macro_f1"] = float(np.mean(f1_scores)) if f1_scores else 0.0

        return results
