"""
Route Optimizer: TSP solver with fixed start/end support and incremental insertion.

Algorithms:
- Exact: Held-Karp DP for N <= 15 (O(2^n * n^2))
- Heuristic: Nearest-neighbor seed + 2-opt + or-opt local search for N > 15
- Incremental: Cheapest insertion with optional local search refinement

All operations work on a precomputed distance/duration matrix.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum
import time


class Metric(Enum):
    DISTANCE = "distance"
    DURATION = "duration"


@dataclass
class RouteResult:
    order: list[int]           # indices into the original location list
    total_cost: float          # total distance (m) or duration (s)
    metric: Metric
    computation_ms: float
    algorithm: str
    is_exact: bool

    def __repr__(self):
        return (
            f"RouteResult(algo={self.algorithm}, cost={self.total_cost:.1f}, "
            f"stops={len(self.order)}, exact={self.is_exact}, "
            f"time={self.computation_ms:.1f}ms)"
        )


@dataclass
class TimeWindow:
    earliest: float  # earliest arrival time (seconds from start)
    latest: float    # latest arrival time (seconds from start)


@dataclass
class InsertionResult:
    best_position: int         # index in current route to insert after
    added_cost: float          # marginal cost of insertion
    new_route: RouteResult     # full new route after insertion + local search
    cost_without: float        # original route cost
    cost_with: float           # new route cost


class RouteOptimizer:
    """
    Core optimizer operating on a cost matrix.

    The matrix can represent either distances or durations.
    All algorithms are matrix-agnostic.
    """

    EXACT_THRESHOLD = 15  # max nodes for exact DP solution

    def __init__(self, cost_matrix: np.ndarray):
        assert cost_matrix.ndim == 2
        assert cost_matrix.shape[0] == cost_matrix.shape[1]
        self.matrix = cost_matrix
        self.n = cost_matrix.shape[0]

    def optimize(
        self,
        metric: Metric = Metric.DURATION,
        fixed_start: Optional[int] = None,
        fixed_end: Optional[int] = None,
        force_exact: bool = False,
    ) -> RouteResult:
        t0 = time.perf_counter()

        if self.n <= 1:
            return RouteResult(
                order=list(range(self.n)),
                total_cost=0.0,
                metric=metric,
                computation_ms=0.0,
                algorithm="trivial",
                is_exact=True,
            )

        use_exact = self.n <= self.EXACT_THRESHOLD or force_exact

        if use_exact:
            order, cost = self._held_karp(fixed_start, fixed_end)
            algo = "held_karp_dp"
        else:
            order, cost = self._heuristic(fixed_start, fixed_end)
            algo = "nn_2opt_oropt"

        elapsed = (time.perf_counter() - t0) * 1000

        return RouteResult(
            order=order,
            total_cost=cost,
            metric=metric,
            computation_ms=elapsed,
            algorithm=algo,
            is_exact=use_exact,
        )

    def evaluate_insertion(
        self,
        current_route: list[int],
        new_index: int,
        metric: Metric = Metric.DURATION,
    ) -> InsertionResult:
        t0 = time.perf_counter()
        n_route = len(current_route)
        original_cost = self._route_cost(current_route)

        best_pos = 0
        best_delta = float("inf")

        for i in range(n_route - 1):
            a, b = current_route[i], current_route[i + 1]
            delta = (
                self.matrix[a][new_index]
                + self.matrix[new_index][b]
                - self.matrix[a][b]
            )
            if delta < best_delta:
                best_delta = delta
                best_pos = i + 1

        last = current_route[-1]
        delta_end = self.matrix[last][new_index]
        if delta_end < best_delta:
            best_delta = delta_end
            best_pos = n_route

        first = current_route[0]
        delta_start = self.matrix[new_index][first]
        if delta_start < best_delta:
            best_delta = delta_start
            best_pos = 0

        new_order = current_route[:best_pos] + [new_index] + current_route[best_pos:]

        fixed_start = new_order[0]
        fixed_end = new_order[-1]
        refined_order = self._local_search_2opt(new_order, fixed_start, fixed_end)
        refined_order = self._local_search_or_opt(refined_order, fixed_start, fixed_end)
        refined_cost = self._route_cost(refined_order)

        elapsed = (time.perf_counter() - t0) * 1000

        return InsertionResult(
            best_position=best_pos,
            added_cost=refined_cost - original_cost,
            new_route=RouteResult(
                order=refined_order,
                total_cost=refined_cost,
                metric=metric,
                computation_ms=elapsed,
                algorithm="cheapest_insertion+2opt+oropt",
                is_exact=False,
            ),
            cost_without=original_cost,
            cost_with=refined_cost,
        )

    # -- Exact: Held-Karp DP --

    def _held_karp(
        self, fixed_start: Optional[int], fixed_end: Optional[int]
    ) -> tuple[list[int], float]:
        n = self.n
        M = self.matrix

        if fixed_start is not None and fixed_end is not None and fixed_start == fixed_end:
            return self._held_karp_round_trip(fixed_start)

        if fixed_start is not None and fixed_end is not None:
            return self._held_karp_fixed_both(fixed_start, fixed_end)

        if fixed_end is not None and fixed_start is None:
            rev_optimizer = RouteOptimizer(M.T)
            order, cost = rev_optimizer._held_karp(fixed_end, None)
            return order[::-1], cost

        starts = [fixed_start] if fixed_start is not None else range(n)
        best_cost = float("inf")
        best_order = []

        for start in starts:
            cost, order = self._dp_path(start)
            if cost < best_cost:
                best_cost = cost
                best_order = order

        return best_order, best_cost

    def _dp_path(self, start: int) -> tuple[float, list[int]]:
        n = self.n
        M = self.matrix
        INF = float("inf")

        dp = np.full((1 << n, n), INF)
        parent = np.full((1 << n, n), -1, dtype=np.int32)
        dp[1 << start][start] = 0

        for S in range(1 << n):
            for u in range(n):
                if dp[S][u] == INF:
                    continue
                if not (S & (1 << u)):
                    continue
                for v in range(n):
                    if S & (1 << v):
                        continue
                    new_S = S | (1 << v)
                    new_cost = dp[S][u] + M[u][v]
                    if new_cost < dp[new_S][v]:
                        dp[new_S][v] = new_cost
                        parent[new_S][v] = u

        full_mask = (1 << n) - 1
        best_end = np.argmin(dp[full_mask])
        best_cost = dp[full_mask][best_end]

        path = []
        S = full_mask
        node = int(best_end)
        while node != -1:
            path.append(node)
            prev = int(parent[S][node])
            S = S ^ (1 << node)
            node = prev
        path.reverse()

        return float(best_cost), path

    def _held_karp_round_trip(self, start: int) -> tuple[list[int], float]:
        n = self.n
        M = self.matrix
        INF = float("inf")

        dp = np.full((1 << n, n), INF)
        parent = np.full((1 << n, n), -1, dtype=np.int32)
        dp[1 << start][start] = 0

        for S in range(1 << n):
            for u in range(n):
                if dp[S][u] == INF or not (S & (1 << u)):
                    continue
                for v in range(n):
                    if S & (1 << v):
                        continue
                    new_S = S | (1 << v)
                    new_cost = dp[S][u] + M[u][v]
                    if new_cost < dp[new_S][v]:
                        dp[new_S][v] = new_cost
                        parent[new_S][v] = u

        full_mask = (1 << n) - 1
        best_cost = INF
        best_last = -1
        for u in range(n):
            if u == start:
                continue
            c = dp[full_mask][u] + M[u][start]
            if c < best_cost:
                best_cost = c
                best_last = u

        path = []
        S = full_mask
        node = best_last
        while node != -1:
            path.append(node)
            prev = int(parent[S][node])
            S ^= (1 << node)
            node = prev
        path.reverse()
        path.append(start)

        return path, float(best_cost)

    def _held_karp_fixed_both(
        self, start: int, end: int
    ) -> tuple[list[int], float]:
        n = self.n
        M = self.matrix
        INF = float("inf")

        dp = np.full((1 << n, n), INF)
        parent = np.full((1 << n, n), -1, dtype=np.int32)
        dp[1 << start][start] = 0

        for S in range(1 << n):
            for u in range(n):
                if dp[S][u] == INF or not (S & (1 << u)):
                    continue
                for v in range(n):
                    if S & (1 << v):
                        continue
                    new_S = S | (1 << v)
                    new_cost = dp[S][u] + M[u][v]
                    if new_cost < dp[new_S][v]:
                        dp[new_S][v] = new_cost
                        parent[new_S][v] = u

        full_mask = (1 << n) - 1
        best_cost = dp[full_mask][end]

        path = []
        S = full_mask
        node = end
        while node != -1:
            path.append(node)
            prev = int(parent[S][node])
            S ^= (1 << node)
            node = prev
        path.reverse()

        return path, float(best_cost)

    # -- Heuristic: NN + 2-opt + or-opt --

    def _heuristic(
        self, fixed_start: Optional[int], fixed_end: Optional[int]
    ) -> tuple[list[int], float]:
        if fixed_start is not None:
            starts = [fixed_start]
        else:
            starts = list(range(min(self.n, 10)))

        best_cost = float("inf")
        best_order = []

        for start in starts:
            order = self._nearest_neighbor(start)

            if fixed_end is not None and order[-1] != fixed_end:
                order = self._force_end(order, fixed_end, fixed_start)

            order = self._local_search_2opt(order, fixed_start, fixed_end)
            order = self._local_search_or_opt(order, fixed_start, fixed_end)
            cost = self._route_cost(order)

            if cost < best_cost:
                best_cost = cost
                best_order = order

        return best_order, best_cost

    def _nearest_neighbor(self, start: int) -> list[int]:
        visited = np.zeros(self.n, dtype=bool)
        visited[start] = True
        order = [start]
        current = start

        for _ in range(self.n - 1):
            row = self.matrix[current].copy()
            row[visited] = np.inf
            best_next = int(np.argmin(row))
            visited[best_next] = True
            order.append(best_next)
            current = best_next

        return order

    def _force_end(
        self, order: list[int], fixed_end: int, fixed_start: Optional[int]
    ) -> list[int]:
        if fixed_end in order:
            order.remove(fixed_end)
            order.append(fixed_end)
        if fixed_start is not None and order[0] != fixed_start:
            order.remove(fixed_start)
            order.insert(0, fixed_start)
        return order

    def _local_search_2opt(
        self,
        order: list[int],
        fixed_start: Optional[int],
        fixed_end: Optional[int],
    ) -> list[int]:
        improved = True
        n = len(order)
        lo = 1 if fixed_start is not None else 0
        hi = n - 1 if fixed_end is not None else n

        while improved:
            improved = False
            for i in range(lo, hi - 1):
                for j in range(i + 1, hi):
                    a, b = order[i - 1] if i > 0 else -1, order[i]
                    c, d = order[j], order[j + 1] if j + 1 < n else -1

                    old_cost = 0.0
                    new_cost = 0.0

                    if a >= 0:
                        old_cost += self.matrix[a][b]
                        new_cost += self.matrix[a][order[j]]
                    if d >= 0:
                        old_cost += self.matrix[c][d]
                        new_cost += self.matrix[order[i]][d]

                    if new_cost < old_cost - 1e-10:
                        order[i : j + 1] = order[i : j + 1][::-1]
                        improved = True

        return order

    def _local_search_or_opt(
        self,
        order: list[int],
        fixed_start: Optional[int],
        fixed_end: Optional[int],
    ) -> list[int]:
        n = len(order)
        lo = 1 if fixed_start is not None else 0
        hi = n - 1 if fixed_end is not None else n
        improved = True

        while improved:
            improved = False
            for seg_len in [1, 2, 3]:
                for i in range(lo, hi - seg_len + 1):
                    segment = order[i : i + seg_len]

                    prev_node = order[i - 1] if i > 0 else None
                    next_node = order[i + seg_len] if i + seg_len < n else None

                    remove_cost = 0.0
                    if prev_node is not None and next_node is not None:
                        remove_cost = self.matrix[prev_node][next_node]
                    old_cost = 0.0
                    if prev_node is not None:
                        old_cost += self.matrix[prev_node][segment[0]]
                    if next_node is not None:
                        old_cost += self.matrix[segment[-1]][next_node]

                    removal_saving = old_cost - remove_cost

                    remaining = order[:i] + order[i + seg_len :]
                    for j in range(lo, len(remaining)):
                        if j == i:
                            continue
                        before = remaining[j - 1] if j > 0 else None
                        after = remaining[j] if j < len(remaining) else None

                        old_edge = 0.0
                        if before is not None and after is not None:
                            old_edge = self.matrix[before][after]

                        insert_cost = 0.0
                        if before is not None:
                            insert_cost += self.matrix[before][segment[0]]
                        if after is not None:
                            insert_cost += self.matrix[segment[-1]][after]

                        delta = insert_cost - old_edge - removal_saving
                        if delta < -1e-10:
                            new_order = remaining[:j] + segment + remaining[j:]
                            order = new_order
                            n = len(order)
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break

        return order

    def optimize_with_time_windows(
        self,
        time_windows: dict[int, TimeWindow],
        service_times: Optional[dict[int, float]] = None,
        metric: Metric = Metric.DURATION,
        fixed_start: Optional[int] = None,
        fixed_end: Optional[int] = None,
    ) -> RouteResult:
        """
        Optimize route respecting time windows.

        Uses the base optimizer then validates and repairs with a greedy
        insertion approach if windows are violated.

        Args:
            time_windows: {node_index: TimeWindow} for constrained stops
            service_times: {node_index: seconds} spent at each stop
            metric: optimization metric (should be DURATION for time windows)
            fixed_start: fixed first stop
            fixed_end: fixed last stop
        """
        t0 = time.perf_counter()
        svc = service_times or {}

        base = self.optimize(metric=metric, fixed_start=fixed_start, fixed_end=fixed_end)

        if self._check_time_feasibility(base.order, time_windows, svc):
            elapsed = (time.perf_counter() - t0) * 1000
            return RouteResult(
                order=base.order,
                total_cost=base.total_cost,
                metric=metric,
                computation_ms=elapsed,
                algorithm=base.algorithm + "+tw_ok",
                is_exact=base.is_exact,
            )

        order = self._repair_time_windows(
            base.order, time_windows, svc, fixed_start, fixed_end
        )
        cost = self._route_cost(order)
        elapsed = (time.perf_counter() - t0) * 1000

        return RouteResult(
            order=order,
            total_cost=cost,
            metric=metric,
            computation_ms=elapsed,
            algorithm="tw_greedy_insertion",
            is_exact=False,
        )

    def _check_time_feasibility(
        self,
        order: list[int],
        time_windows: dict[int, TimeWindow],
        service_times: dict[int, float],
    ) -> bool:
        current_time = 0.0
        for i, node in enumerate(order):
            if node in time_windows:
                tw = time_windows[node]
                if current_time > tw.latest:
                    return False
                current_time = max(current_time, tw.earliest)
            current_time += service_times.get(node, 0.0)
            if i < len(order) - 1:
                current_time += self.matrix[node][order[i + 1]]
        return True

    def compute_arrival_times(
        self,
        order: list[int],
        service_times: Optional[dict[int, float]] = None,
        time_windows: Optional[dict[int, TimeWindow]] = None,
    ) -> list[float]:
        """Return arrival time at each stop in the order."""
        svc = service_times or {}
        tw = time_windows or {}
        arrivals = []
        current_time = 0.0
        for i, node in enumerate(order):
            arrivals.append(current_time)
            if node in tw:
                current_time = max(current_time, tw[node].earliest)
            current_time += svc.get(node, 0.0)
            if i < len(order) - 1:
                current_time += self.matrix[node][order[i + 1]]
        return arrivals

    def _repair_time_windows(
        self,
        order: list[int],
        time_windows: dict[int, TimeWindow],
        service_times: dict[int, float],
        fixed_start: Optional[int],
        fixed_end: Optional[int],
    ) -> list[int]:
        """Greedy insertion repair: build route by inserting nodes in TW order."""
        constrained = sorted(
            [(idx, tw) for idx, tw in time_windows.items() if idx in order],
            key=lambda x: x[1].earliest,
        )
        unconstrained = [n for n in order if n not in time_windows]

        built: list[int] = []
        if fixed_start is not None:
            if fixed_start in [c[0] for c in constrained]:
                constrained = [(i, t) for i, t in constrained if i != fixed_start]
            elif fixed_start in unconstrained:
                unconstrained.remove(fixed_start)
            built.append(fixed_start)

        for idx, _ in constrained:
            best_pos = len(built)
            best_cost = float("inf")
            for pos in range(len(built) + 1):
                if fixed_start is not None and pos == 0:
                    continue
                candidate = built[:pos] + [idx] + built[pos:]
                if self._check_time_feasibility(candidate, time_windows, service_times):
                    cost = self._route_cost(candidate)
                    if cost < best_cost:
                        best_cost = cost
                        best_pos = pos
            built.insert(best_pos, idx)

        for idx in unconstrained:
            if idx == fixed_start:
                continue
            best_pos = len(built)
            best_cost = float("inf")
            for pos in range(len(built) + 1):
                if fixed_start is not None and pos == 0:
                    continue
                candidate = built[:pos] + [idx] + built[pos:]
                if self._check_time_feasibility(candidate, time_windows, service_times):
                    cost = self._route_cost(candidate)
                    if cost < best_cost:
                        best_cost = cost
                        best_pos = pos
            built.insert(best_pos, idx)

        if fixed_end is not None and built[-1] != fixed_end:
            if fixed_end in built:
                built.remove(fixed_end)
            built.append(fixed_end)

        return built

    def _route_cost(self, order: list[int]) -> float:
        if len(order) <= 1:
            return 0.0
        arr = np.asarray(order)
        return float(np.sum(self.matrix[arr[:-1], arr[1:]]))
