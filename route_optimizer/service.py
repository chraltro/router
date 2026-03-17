"""
RouteService: High-level API combining geocoding, matrix management, and optimization.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from .matrix import (
    Geocoder,
    Location,
    HaversineProvider,
    OSRMProvider,
    CachedMatrixManager,
    MatrixProvider,
)
from .optimizer import RouteOptimizer, RouteResult, InsertionResult, Metric


@dataclass
class Stop:
    index: int
    address: str
    lat: float
    lon: float
    order_position: int


@dataclass
class OptimizedRoute:
    stops: list[Stop]
    total_distance_m: float
    total_duration_s: float
    algorithm: str
    is_exact: bool
    computation_ms: float
    metric_used: str

    @property
    def total_distance_km(self) -> float:
        return self.total_distance_m / 1000

    @property
    def total_duration_min(self) -> float:
        return self.total_duration_s / 60

    def summary(self) -> str:
        lines = [
            f"Route: {len(self.stops)} stops, "
            f"{self.total_distance_km:.1f} km, "
            f"{self.total_duration_min:.1f} min",
            f"Algorithm: {self.algorithm} ({'exact' if self.is_exact else 'heuristic'})",
            f"Computed in {self.computation_ms:.1f} ms",
            "",
        ]
        for s in self.stops:
            lines.append(f"  {s.order_position + 1}. {s.address}")
        return "\n".join(lines)


@dataclass
class InsertionEvaluation:
    new_address: str
    added_distance_m: float
    added_duration_s: float
    insert_position: int
    optimized_route: OptimizedRoute
    original_cost: float
    new_cost: float
    metric_used: str

    @property
    def added_distance_km(self) -> float:
        return self.added_distance_m / 1000

    @property
    def added_duration_min(self) -> float:
        return self.added_duration_s / 60

    def summary(self) -> str:
        return (
            f"Adding '{self.new_address}':\n"
            f"  Extra {self.metric_used}: "
            f"{self.added_distance_km:.1f} km / {self.added_duration_min:.1f} min\n"
            f"  Best insertion: position {self.insert_position + 1}\n"
            f"  New route total: {self.optimized_route.total_distance_km:.1f} km, "
            f"{self.optimized_route.total_duration_min:.1f} min"
        )


class RouteService:
    def __init__(
        self,
        provider: Optional[MatrixProvider] = None,
        geocoder: Optional[Geocoder] = None,
        metric: str = "duration",
    ):
        self.provider = provider or HaversineProvider()
        self.geocoder = geocoder or Geocoder()
        self.matrix_mgr = CachedMatrixManager(self.provider)
        self.metric = Metric.DURATION if metric == "duration" else Metric.DISTANCE
        self._current_result: Optional[RouteResult] = None
        self._address_to_idx: dict[str, int] = {}

    def optimize(
        self,
        addresses: list[str],
        fixed_start: Optional[str] = None,
        fixed_end: Optional[str] = None,
        metric: Optional[str] = None,
    ) -> OptimizedRoute:
        use_metric = self.metric
        if metric:
            use_metric = Metric.DURATION if metric == "duration" else Metric.DISTANCE

        locations = self.geocoder.geocode_batch(addresses)
        self.matrix_mgr.set_locations(locations)
        self._address_to_idx = {addr: i for i, addr in enumerate(addresses)}

        start_idx = self._address_to_idx[fixed_start] if fixed_start else None
        end_idx = self._address_to_idx[fixed_end] if fixed_end else None

        cost_matrix = self.matrix_mgr.get_matrix(use_metric.value)
        optimizer = RouteOptimizer(cost_matrix)
        result = optimizer.optimize(
            metric=use_metric, fixed_start=start_idx, fixed_end=end_idx,
        )
        self._current_result = result

        other_matrix = self.matrix_mgr.get_matrix(
            "distance" if use_metric == Metric.DURATION else "duration"
        )
        other_cost = sum(
            other_matrix[result.order[i]][result.order[i + 1]]
            for i in range(len(result.order) - 1)
        )

        if use_metric == Metric.DURATION:
            total_dur = result.total_cost
            total_dist = other_cost
        else:
            total_dist = result.total_cost
            total_dur = other_cost

        return self._build_optimized_route(
            result, locations, addresses, total_dist, total_dur, use_metric.value
        )

    def optimize_from_coords(
        self,
        coords: list[tuple[float, float]],
        labels: Optional[list[str]] = None,
        fixed_start: Optional[int] = None,
        fixed_end: Optional[int] = None,
        metric: Optional[str] = None,
    ) -> OptimizedRoute:
        use_metric = self.metric
        if metric:
            use_metric = Metric.DURATION if metric == "duration" else Metric.DISTANCE

        locations = [
            Location(
                address=labels[i] if labels else f"Point {i}",
                lat=lat, lon=lon,
            )
            for i, (lat, lon) in enumerate(coords)
        ]
        self.matrix_mgr.set_locations(locations)
        addresses = [loc.address for loc in locations]
        self._address_to_idx = {addr: i for i, addr in enumerate(addresses)}

        cost_matrix = self.matrix_mgr.get_matrix(use_metric.value)
        optimizer = RouteOptimizer(cost_matrix)
        result = optimizer.optimize(
            metric=use_metric, fixed_start=fixed_start, fixed_end=fixed_end,
        )
        self._current_result = result

        other_matrix = self.matrix_mgr.get_matrix(
            "distance" if use_metric == Metric.DURATION else "duration"
        )
        other_cost = sum(
            other_matrix[result.order[i]][result.order[i + 1]]
            for i in range(len(result.order) - 1)
        )

        if use_metric == Metric.DURATION:
            total_dur, total_dist = result.total_cost, other_cost
        else:
            total_dist, total_dur = result.total_cost, other_cost

        return self._build_optimized_route(
            result, locations, addresses, total_dist, total_dur, use_metric.value
        )

    def evaluate_addition(
        self,
        new_address: str,
        metric: Optional[str] = None,
    ) -> InsertionEvaluation:
        if self._current_result is None:
            raise RuntimeError("Call optimize() first to establish a base route.")

        use_metric = self.metric
        if metric:
            use_metric = Metric.DURATION if metric == "duration" else Metric.DISTANCE

        new_loc = self.geocoder.geocode(new_address)
        new_idx = self.matrix_mgr.add_location(new_loc)

        cost_matrix = self.matrix_mgr.get_matrix(use_metric.value)
        optimizer = RouteOptimizer(cost_matrix)

        insertion = optimizer.evaluate_insertion(
            current_route=self._current_result.order,
            new_index=new_idx,
            metric=use_metric,
        )

        self._current_result = insertion.new_route

        locations = self.matrix_mgr.locations
        addresses = [loc.address for loc in locations]
        other_matrix = self.matrix_mgr.get_matrix(
            "distance" if use_metric == Metric.DURATION else "duration"
        )
        other_cost = sum(
            other_matrix[insertion.new_route.order[i]][insertion.new_route.order[i + 1]]
            for i in range(len(insertion.new_route.order) - 1)
        )

        if use_metric == Metric.DURATION:
            total_dur = insertion.new_route.total_cost
            total_dist = other_cost
            added_dur = insertion.added_cost
            added_dist = 0
        else:
            total_dist = insertion.new_route.total_cost
            total_dur = other_cost
            added_dist = insertion.added_cost
            added_dur = 0

        opt_route = self._build_optimized_route(
            insertion.new_route, locations, addresses, total_dist, total_dur, use_metric.value
        )

        return InsertionEvaluation(
            new_address=new_address,
            added_distance_m=abs(insertion.added_cost) if use_metric == Metric.DISTANCE else abs(added_dist),
            added_duration_s=abs(insertion.added_cost) if use_metric == Metric.DURATION else abs(added_dur),
            insert_position=insertion.best_position,
            optimized_route=opt_route,
            original_cost=insertion.cost_without,
            new_cost=insertion.cost_with,
            metric_used=use_metric.value,
        )

    def _build_optimized_route(
        self,
        result: RouteResult,
        locations: list[Location],
        addresses: list[str],
        total_dist: float,
        total_dur: float,
        metric_used: str,
    ) -> OptimizedRoute:
        stops = [
            Stop(
                index=idx,
                address=addresses[idx],
                lat=locations[idx].lat,
                lon=locations[idx].lon,
                order_position=pos,
            )
            for pos, idx in enumerate(result.order)
        ]
        return OptimizedRoute(
            stops=stops,
            total_distance_m=total_dist,
            total_duration_s=total_dur,
            algorithm=result.algorithm,
            is_exact=result.is_exact,
            computation_ms=result.computation_ms,
            metric_used=metric_used,
        )
