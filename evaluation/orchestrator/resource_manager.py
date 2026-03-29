"""
Proactive Edge Resource Orchestrator.
Solves a convex optimization to allocate CDN edge capacity
based on predicted viewership surges.
"""

import numpy as np
from config import (
    NUM_EDGE_NODES, NUM_REGIONS, CDN_COST_PER_GBPS,
    REBUFFER_EPSILON, BITRATE_LEVELS, BASE_VIEWERS
)


class ProactiveResourceOrchestrator:
    """
    Allocates CDN edge node capacity to meet predicted demand.
    Minimizes cost while keeping rebuffering probability below epsilon.
    """

    def __init__(self):
        # Region-to-edge assignment (roughly equal distribution)
        self.edge_to_region = np.arange(NUM_EDGE_NODES) % NUM_REGIONS
        # Per-region viewer share (not perfectly uniform)
        self.region_share = np.array([0.25, 0.22, 0.20, 0.18, 0.15])
        # Cost per edge node (varies by region)
        self.edge_cost = np.ones(NUM_EDGE_NODES) * CDN_COST_PER_GBPS
        # Current allocations in Gbps
        self.current_capacity = np.ones(NUM_EDGE_NODES) * 10.0
        # Average bitrate per viewer in Gbps
        self.avg_bitrate_gbps = np.mean(BITRATE_LEVELS) / 1000.0
        # Surge gap tracking: time from surge onset to adequate capacity
        self._surge_onset_time = None
        self._adequate_time = None
        self.surge_gaps = []

    def allocate_for_predicted_surge(self, predicted_viewers, proactive=True):
        """
        Allocate capacity based on predicted viewership.

        Args:
            predicted_viewers: expected total viewer count.
            proactive: if True, pre-allocate. If False, use current capacity.

        Returns:
            capacity_per_node: numpy array of capacity in Gbps per node.
            total_cost: total provisioning cost.
        """
        if not proactive:
            return self.current_capacity.copy(), np.sum(
                self.current_capacity * self.edge_cost
            )

        # Distribute viewers to edge nodes via regions
        demand_per_node = self._compute_demand(predicted_viewers)

        # Solve optimization: min cost s.t. rebuffer prob < epsilon
        capacity = self._optimize_allocation(demand_per_node)

        total_cost = float(np.sum(capacity * self.edge_cost))
        self.current_capacity = capacity.copy()

        return capacity, total_cost

    def allocate_static(self, multiplier=1.5):
        """Static over-provisioning at multiplier x average demand."""
        base_demand = self._compute_demand(BASE_VIEWERS)
        capacity = base_demand * multiplier
        capacity = np.maximum(capacity, 1.0)  # minimum 1 Gbps
        self.current_capacity = capacity.copy()
        return capacity, float(np.sum(capacity * self.edge_cost))

    def allocate_reactive(self, current_viewers):
        """
        Reactive allocation: scale to current observed demand.
        Introduces provisioning delay handled by the simulator.
        """
        demand = self._compute_demand(current_viewers)
        capacity = demand * 1.2  # 20% headroom
        capacity = np.maximum(capacity, 1.0)
        self.current_capacity = capacity.copy()
        return capacity, float(np.sum(capacity * self.edge_cost))

    def get_congestion_factor(self, viewer_count):
        """Compute congestion factor based on current capacity vs load."""
        demand = self._compute_demand(viewer_count)
        load_ratios = demand / np.maximum(self.current_capacity, 0.01)
        avg_ratio = float(np.mean(load_ratios))

        if avg_ratio <= 0.8:
            return 1.0
        elif avg_ratio <= 1.0:
            return 1.0 - 0.6 * (avg_ratio - 0.8) / 0.2
        else:
            return max(0.05, 0.4 / avg_ratio)

    def _compute_demand(self, total_viewers):
        """Distribute viewer demand across edge nodes."""
        demand = np.zeros(NUM_EDGE_NODES)
        for node_idx in range(NUM_EDGE_NODES):
            region = self.edge_to_region[node_idx]
            nodes_in_region = np.sum(self.edge_to_region == region)
            viewers_at_node = (
                total_viewers * self.region_share[region] / nodes_in_region
            )
            demand[node_idx] = viewers_at_node * self.avg_bitrate_gbps
        return demand

    def _optimize_allocation(self, demand_per_node):
        """
        Solve: min sum(c_i * r_i)
               s.t. Pr(rebuffer_i | d_i, r_i) <= epsilon for all i

        Rebuffer probability modeled as sigmoid of demand/capacity ratio.
        """
        demand_per_node = np.nan_to_num(demand_per_node, nan=0.0, posinf=1e6, neginf=0.0)
        n = len(demand_per_node)

        def rebuffer_prob(demand, capacity):
            """Empirical rebuffer probability model."""
            if capacity <= 0:
                return 1.0
            ratio = demand / capacity
            if ratio <= 0.7:
                return 0.0
            return 1.0 / (1.0 + np.exp(-10.0 * (ratio - 0.95)))

        capacity = np.zeros(n)
        for i in range(n):
            if demand_per_node[i] <= 0.001:
                capacity[i] = 1.0
                continue

            lo, hi = demand_per_node[i] * 0.5, demand_per_node[i] * 3.0
            for _ in range(50):
                mid = (lo + hi) / 2.0
                if rebuffer_prob(demand_per_node[i], mid) > REBUFFER_EPSILON:
                    lo = mid
                else:
                    hi = mid
            capacity[i] = hi

        return capacity

    def compute_utilization(self, actual_viewers):
        """Compute CDN utilization efficiency."""
        actual_demand = self._compute_demand(actual_viewers)
        total_demand = np.sum(actual_demand)
        total_capacity = np.sum(self.current_capacity)
        if total_capacity <= 0:
            return 0.0
        return min(float(total_demand / total_capacity), 1.0)

    def compute_over_provisioning(self, actual_viewers):
        """Compute over-provisioning ratio."""
        actual_demand = self._compute_demand(actual_viewers)
        total_demand = np.sum(actual_demand)
        total_capacity = np.sum(self.current_capacity)
        if total_demand <= 0:
            return 0.0
        return max(0.0, float((total_capacity - total_demand) / total_demand))

    def notify_surge_onset(self, time_sec):
        """Mark the onset of a viewership surge for gap tracking."""
        self._surge_onset_time = time_sec
        self._adequate_time = None

    def check_capacity_adequate(self, actual_viewers, time_sec):
        """
        Check if current capacity meets demand during a surge.
        Records the surge gap when capacity first becomes adequate.
        """
        if self._surge_onset_time is None:
            return
        if self._adequate_time is not None:
            return
        demand = self._compute_demand(actual_viewers)
        load_ratios = demand / np.maximum(self.current_capacity, 0.01)
        if np.all(load_ratios < 1.0):
            self._adequate_time = time_sec
            gap = self._adequate_time - self._surge_onset_time
            self.surge_gaps.append(max(gap, 0.0))
            self._surge_onset_time = None

    def get_mean_surge_gap(self):
        """Return average surge gap across all recorded surges."""
        if not self.surge_gaps:
            return 0.0
        return float(np.mean(self.surge_gaps))
