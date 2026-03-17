"""
RouteService: High-level API combining geocoding, matrix management, and optimization.
"""

import json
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

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "address": self.address,
            "lat": self.lat,
            "lon": self.lon,
            "order_position": self.order_position,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Stop":
        return cls(**d)


@dataclass
class RouteLeg:
    from_stop: Stop
    to_stop: Stop
    distance_m: float
    duration_s: float

    @property
    def distance_km(self) -> float:
        return self.distance_m / 1000

    @property
    def duration_min(self) -> float:
        return self.duration_s / 60

    def to_dict(self) -> dict:
        return {
            "from_stop": self.from_stop.to_dict(),
            "to_stop": self.to_stop.to_dict(),
            "distance_m": self.distance_m,
            "duration_s": self.duration_s,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RouteLeg":
        return cls(
            from_stop=Stop.from_dict(d["from_stop"]),
            to_stop=Stop.from_dict(d["to_stop"]),
            distance_m=d["distance_m"],
            duration_s=d["duration_s"],
        )


@dataclass
class OptimizedRoute:
    stops: list[Stop]
    total_distance_m: float
    total_duration_s: float
    algorithm: str
    is_exact: bool
    computation_ms: float
    metric_used: str
    legs: list[RouteLeg] = field(default_factory=list)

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
        if self.legs:
            lines.append("")
            for leg in self.legs:
                lines.append(
                    f"  {leg.from_stop.address} -> {leg.to_stop.address}: "
                    f"{leg.distance_km:.2f} km, {leg.duration_min:.1f} min"
                )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "stops": [s.to_dict() for s in self.stops],
            "legs": [l.to_dict() for l in self.legs],
            "total_distance_m": self.total_distance_m,
            "total_duration_s": self.total_duration_s,
            "total_distance_km": self.total_distance_km,
            "total_duration_min": self.total_duration_min,
            "algorithm": self.algorithm,
            "is_exact": self.is_exact,
            "computation_ms": self.computation_ms,
            "metric_used": self.metric_used,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OptimizedRoute":
        return cls(
            stops=[Stop.from_dict(s) for s in d["stops"]],
            legs=[RouteLeg.from_dict(l) for l in d.get("legs", [])],
            total_distance_m=d["total_distance_m"],
            total_duration_s=d["total_duration_s"],
            algorithm=d["algorithm"],
            is_exact=d["is_exact"],
            computation_ms=d["computation_ms"],
            metric_used=d["metric_used"],
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> "OptimizedRoute":
        return cls.from_dict(json.loads(json_str))

    @staticmethod
    def compare(route_a: "OptimizedRoute", route_b: "OptimizedRoute") -> dict:
        """Compare two routes side-by-side, returning deltas and a summary."""
        dist_delta = route_b.total_distance_m - route_a.total_distance_m
        dur_delta = route_b.total_duration_s - route_a.total_duration_s
        stop_delta = len(route_b.stops) - len(route_a.stops)

        return {
            "route_a": {
                "stops": len(route_a.stops),
                "distance_km": route_a.total_distance_km,
                "duration_min": route_a.total_duration_min,
                "algorithm": route_a.algorithm,
            },
            "route_b": {
                "stops": len(route_b.stops),
                "distance_km": route_b.total_distance_km,
                "duration_min": route_b.total_duration_min,
                "algorithm": route_b.algorithm,
            },
            "delta": {
                "distance_km": dist_delta / 1000,
                "duration_min": dur_delta / 60,
                "stops": stop_delta,
                "distance_pct": (dist_delta / route_a.total_distance_m * 100) if route_a.total_distance_m else 0.0,
                "duration_pct": (dur_delta / route_a.total_duration_s * 100) if route_a.total_duration_s else 0.0,
            },
            "summary": (
                f"Route B is {abs(dist_delta/1000):.2f} km "
                f"{'longer' if dist_delta > 0 else 'shorter'} and "
                f"{abs(dur_delta/60):.1f} min "
                f"{'slower' if dur_delta > 0 else 'faster'} than Route A"
            ),
        }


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

    def remove_stops(
        self,
        remove_indices: list[int],
        metric: Optional[str] = None,
        fixed_start: Optional[int] = None,
        fixed_end: Optional[int] = None,
    ) -> OptimizedRoute:
        """
        Remove stops by their original indices and re-optimize the remaining route.

        Args:
            remove_indices: list of original location indices to remove
            metric: override metric
            fixed_start: index in the *new* reduced set (or None)
            fixed_end: index in the *new* reduced set (or None)
        Returns:
            Re-optimized route over remaining stops.
        """
        if self._current_result is None:
            raise RuntimeError("Call optimize() first to establish a base route.")

        use_metric = self.metric
        if metric:
            use_metric = Metric.DURATION if metric == "duration" else Metric.DISTANCE

        remove_set = set(remove_indices)
        all_locs = self.matrix_mgr.locations
        keep_indices = [i for i in range(len(all_locs)) if i not in remove_set]

        if not keep_indices:
            raise ValueError("Cannot remove all stops.")

        kept_locations = [all_locs[i] for i in keep_indices]
        self.matrix_mgr.set_locations(kept_locations)
        addresses = [loc.address for loc in kept_locations]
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
            result, kept_locations, addresses, total_dist, total_dur, use_metric.value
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

        dist_matrix = self.matrix_mgr.get_matrix("distance")
        dur_matrix = self.matrix_mgr.get_matrix("duration")
        legs = []
        for i in range(len(stops) - 1):
            a_idx = result.order[i]
            b_idx = result.order[i + 1]
            legs.append(RouteLeg(
                from_stop=stops[i],
                to_stop=stops[i + 1],
                distance_m=float(dist_matrix[a_idx][b_idx]) if dist_matrix is not None else 0.0,
                duration_s=float(dur_matrix[a_idx][b_idx]) if dur_matrix is not None else 0.0,
            ))

        return OptimizedRoute(
            stops=stops,
            total_distance_m=total_dist,
            total_duration_s=total_dur,
            algorithm=result.algorithm,
            is_exact=result.is_exact,
            computation_ms=result.computation_ms,
            metric_used=metric_used,
            legs=legs,
        )
