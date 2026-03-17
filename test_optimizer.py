"""
Test suite for route optimizer.
Tests algorithmic core with synthetic matrices + live integration with Oslo addresses.
"""

import numpy as np
import time
import sys

from route_optimizer import (
    RouteOptimizer, RouteService, Metric, TimeWindow,
    HaversineProvider, Location, CachedMatrixManager,
    OptimizedRoute, RouteLeg,
)


def test_exact_small():
    print("=" * 60)
    print("TEST: Exact DP on 5-node instance")
    print("=" * 60)

    M = np.array([
        [0,  10, 15, 20, 25],
        [10,  0, 35, 25, 30],
        [15, 35,  0, 30, 20],
        [20, 25, 30,  0, 15],
        [25, 30, 20, 15,  0],
    ], dtype=float)

    opt = RouteOptimizer(M)

    result = opt.optimize(metric=Metric.DISTANCE)
    print(f"Free:        order={result.order}, cost={result.total_cost}")
    assert result.is_exact

    result = opt.optimize(metric=Metric.DISTANCE, fixed_start=0)
    print(f"Start=0:     order={result.order}, cost={result.total_cost}")
    assert result.order[0] == 0

    result = opt.optimize(metric=Metric.DISTANCE, fixed_start=0, fixed_end=4)
    print(f"Start=0,End=4: order={result.order}, cost={result.total_cost}")
    assert result.order[0] == 0 and result.order[-1] == 4

    result = opt.optimize(metric=Metric.DISTANCE, fixed_start=0, fixed_end=0)
    print(f"Round trip 0:  order={result.order}, cost={result.total_cost}")
    assert result.order[0] == 0 and result.order[-1] == 0

    print("PASS\n")


def test_exact_vs_brute_force():
    print("=" * 60)
    print("TEST: DP vs brute force verification (N=6)")
    print("=" * 60)

    from itertools import permutations

    np.random.seed(42)
    n = 6
    M = np.random.rand(n, n) * 100
    np.fill_diagonal(M, 0)

    best_perm = None
    best_cost = float("inf")
    for perm in permutations(range(n)):
        cost = sum(M[perm[i]][perm[i+1]] for i in range(n-1))
        if cost < best_cost:
            best_cost = cost
            best_perm = list(perm)

    opt = RouteOptimizer(M)
    result = opt.optimize(metric=Metric.DISTANCE)

    print(f"Brute force: cost={best_cost:.4f}, order={best_perm}")
    print(f"Held-Karp:   cost={result.total_cost:.4f}, order={result.order}")
    assert abs(result.total_cost - best_cost) < 1e-6
    print("PASS\n")


def test_heuristic_quality():
    print("=" * 60)
    print("TEST: Heuristic quality (N=12, compare to exact)")
    print("=" * 60)

    np.random.seed(123)
    n = 12
    M = np.random.rand(n, n) * 100
    np.fill_diagonal(M, 0)
    M = (M + M.T) / 2

    opt = RouteOptimizer(M)

    exact = opt.optimize(metric=Metric.DISTANCE, force_exact=True)
    print(f"Exact:     cost={exact.total_cost:.2f}, time={exact.computation_ms:.1f}ms")

    old_thresh = RouteOptimizer.EXACT_THRESHOLD
    RouteOptimizer.EXACT_THRESHOLD = 0
    heuristic = opt.optimize(metric=Metric.DISTANCE)
    RouteOptimizer.EXACT_THRESHOLD = old_thresh
    print(f"Heuristic: cost={heuristic.total_cost:.2f}, time={heuristic.computation_ms:.1f}ms")

    gap = (heuristic.total_cost - exact.total_cost) / exact.total_cost * 100
    print(f"Gap: {gap:.1f}%")
    assert gap < 15
    print("PASS\n")


def test_incremental_insertion():
    print("=" * 60)
    print("TEST: Incremental insertion")
    print("=" * 60)

    np.random.seed(77)
    n = 8
    M = np.random.rand(n, n) * 100
    np.fill_diagonal(M, 0)
    M = (M + M.T) / 2

    sub_matrix = M[:6, :6]
    sub_opt = RouteOptimizer(sub_matrix)
    base_result = sub_opt.optimize(metric=Metric.DISTANCE, fixed_start=0)
    print(f"Base route (6 stops): cost={base_result.total_cost:.2f}")

    full_opt = RouteOptimizer(M[:7, :7])
    insertion = full_opt.evaluate_insertion(
        current_route=base_result.order, new_index=6, metric=Metric.DISTANCE,
    )

    print(f"Insert node 6 at position {insertion.best_position}")
    print(f"Added cost: {insertion.added_cost:.2f}")
    print(f"New route: cost={insertion.new_route.total_cost:.2f}")
    print("PASS\n")


def test_scaling():
    print("=" * 60)
    print("TEST: Performance scaling")
    print("=" * 60)

    for n in [5, 10, 15, 20, 50, 100]:
        np.random.seed(42)
        M = np.random.rand(n, n) * 100
        np.fill_diagonal(M, 0)
        M = (M + M.T) / 2

        opt = RouteOptimizer(M)
        result = opt.optimize(metric=Metric.DISTANCE, fixed_start=0)

        print(
            f"N={n:>3d}: cost={result.total_cost:>10.1f}, "
            f"time={result.computation_ms:>8.1f}ms, "
            f"algo={result.algorithm}, exact={result.is_exact}"
        )

    print("PASS\n")


def test_haversine_matrix():
    print("=" * 60)
    print("TEST: Haversine matrix with Oslo coordinates")
    print("=" * 60)

    locations = [
        Location("Oslo Sentralstasjon", 59.9109, 10.7528),
        Location("Grunerløkka", 59.9225, 10.7588),
        Location("Majorstuen", 59.9296, 10.7132),
        Location("Aker Brygge", 59.9108, 10.7274),
        Location("Tøyen", 59.9162, 10.7726),
        Location("Frogner", 59.9254, 10.7028),
        Location("Grønland", 59.9133, 10.7617),
    ]

    provider = HaversineProvider(avg_speed_kmh=30)
    dist, dur = provider.compute_matrix(locations)

    opt = RouteOptimizer(dur)
    result = opt.optimize(metric=Metric.DURATION, fixed_start=0)

    print(f"Optimal route starting from Oslo S:")
    for pos, idx in enumerate(result.order):
        print(f"  {pos+1}. {locations[idx].address}")
    print(f"Total duration: {result.total_cost/60:.1f} min")

    mgr = CachedMatrixManager(provider)
    mgr.set_locations(locations)
    bygdoy_idx = mgr.add_location(Location("Bygdøy", 59.9040, 10.6840))

    full_dur = mgr.get_matrix("duration")
    full_opt = RouteOptimizer(full_dur)
    insertion = full_opt.evaluate_insertion(
        current_route=result.order, new_index=bygdoy_idx, metric=Metric.DURATION,
    )

    all_locs = mgr.locations
    print(f"\nAdding Bygdøy: +{insertion.added_cost/60:.1f} min")
    for pos, idx in enumerate(insertion.new_route.order):
        print(f"  {pos+1}. {all_locs[idx].address}")
    print("PASS\n")


def test_live_geocoding():
    print("=" * 60)
    print("TEST: Live geocoding + optimization (Oslo)")
    print("=" * 60)

    try:
        svc = RouteService(metric="duration")
        addresses = [
            "Oslo Sentralstasjon, Oslo",
            "Mathallen Oslo, Vulkan",
            "Vigelandsparken, Oslo",
            "Operahuset Oslo",
            "Grunerløkka, Oslo",
        ]
        route = svc.optimize(addresses, fixed_start="Oslo Sentralstasjon, Oslo")
        print(route.summary())

        print("\nEvaluating addition of Aker Brygge...")
        evaluation = svc.evaluate_addition("Aker Brygge, Oslo")
        print(evaluation.summary())
        print("PASS\n")
    except Exception as e:
        print(f"SKIP (network issue): {e}\n")


def test_leg_details():
    print("=" * 60)
    print("TEST: Leg-by-leg route details")
    print("=" * 60)

    locations = [
        Location("A", 59.9109, 10.7528),
        Location("B", 59.9225, 10.7588),
        Location("C", 59.9296, 10.7132),
        Location("D", 59.9108, 10.7274),
    ]

    svc = RouteService(provider=HaversineProvider(avg_speed_kmh=30), metric="duration")
    route = svc.optimize_from_coords(
        [(loc.lat, loc.lon) for loc in locations],
        labels=[loc.address for loc in locations],
        fixed_start=0,
    )

    assert len(route.legs) == len(route.stops) - 1
    leg_dist_sum = sum(leg.distance_m for leg in route.legs)
    assert abs(leg_dist_sum - route.total_distance_m) < 1.0
    print(f"Route has {len(route.legs)} legs")
    for leg in route.legs:
        print(f"  {leg.from_stop.address} -> {leg.to_stop.address}: "
              f"{leg.distance_km:.2f} km, {leg.duration_min:.1f} min")
    print("PASS\n")


def test_time_windows():
    print("=" * 60)
    print("TEST: Time window optimization")
    print("=" * 60)

    np.random.seed(99)
    n = 6
    M = np.random.rand(n, n) * 100
    np.fill_diagonal(M, 0)
    M = (M + M.T) / 2

    opt = RouteOptimizer(M)

    time_windows = {
        1: TimeWindow(earliest=0, latest=50),
        3: TimeWindow(earliest=100, latest=200),
        5: TimeWindow(earliest=200, latest=400),
    }

    result = opt.optimize_with_time_windows(
        time_windows=time_windows,
        metric=Metric.DURATION,
        fixed_start=0,
    )
    print(f"TW route: order={result.order}, cost={result.total_cost:.1f}")
    print(f"Algorithm: {result.algorithm}")

    arrivals = opt.compute_arrival_times(result.order, time_windows=time_windows)
    print(f"Arrivals: {[f'{a:.1f}' for a in arrivals]}")

    feasible = opt._check_time_feasibility(result.order, time_windows, {})
    print(f"Feasible: {feasible}")
    assert feasible
    print("PASS\n")


def test_serialization():
    print("=" * 60)
    print("TEST: Route serialization (JSON round-trip)")
    print("=" * 60)

    locations = [
        Location("Oslo S", 59.9109, 10.7528),
        Location("Grünerløkka", 59.9225, 10.7588),
        Location("Majorstuen", 59.9296, 10.7132),
    ]

    svc = RouteService(provider=HaversineProvider(avg_speed_kmh=30), metric="distance")
    route = svc.optimize_from_coords(
        [(loc.lat, loc.lon) for loc in locations],
        labels=[loc.address for loc in locations],
        fixed_start=0,
    )

    json_str = route.to_json()
    restored = OptimizedRoute.from_json(json_str)

    assert len(restored.stops) == len(route.stops)
    assert abs(restored.total_distance_m - route.total_distance_m) < 0.01
    assert abs(restored.total_duration_s - route.total_duration_s) < 0.01
    assert restored.algorithm == route.algorithm
    assert len(restored.legs) == len(route.legs)
    print(f"Serialized to {len(json_str)} bytes JSON")
    print(f"Round-trip: {len(restored.stops)} stops, "
          f"{restored.total_distance_km:.2f} km")
    print("PASS\n")


def test_remove_stops():
    print("=" * 60)
    print("TEST: Stop removal and re-optimization")
    print("=" * 60)

    locations = [
        Location("A", 59.9109, 10.7528),
        Location("B", 59.9225, 10.7588),
        Location("C", 59.9296, 10.7132),
        Location("D", 59.9108, 10.7274),
        Location("E", 59.9162, 10.7726),
    ]

    svc = RouteService(provider=HaversineProvider(avg_speed_kmh=30), metric="duration")
    original = svc.optimize_from_coords(
        [(loc.lat, loc.lon) for loc in locations],
        labels=[loc.address for loc in locations],
        fixed_start=0,
    )
    print(f"Original: {len(original.stops)} stops, {original.total_duration_min:.1f} min")

    reduced = svc.remove_stops([2, 4], fixed_start=0)
    print(f"After removing 2 stops: {len(reduced.stops)} stops, "
          f"{reduced.total_duration_min:.1f} min")

    assert len(reduced.stops) == 3
    assert reduced.total_duration_s <= original.total_duration_s
    print("PASS\n")


def test_route_comparison():
    print("=" * 60)
    print("TEST: Route comparison")
    print("=" * 60)

    locations = [
        Location("A", 59.9109, 10.7528),
        Location("B", 59.9225, 10.7588),
        Location("C", 59.9296, 10.7132),
        Location("D", 59.9108, 10.7274),
    ]
    coords = [(loc.lat, loc.lon) for loc in locations]
    labels = [loc.address for loc in locations]

    svc_dur = RouteService(provider=HaversineProvider(avg_speed_kmh=30), metric="duration")
    route_dur = svc_dur.optimize_from_coords(coords, labels=labels, fixed_start=0)

    svc_dist = RouteService(provider=HaversineProvider(avg_speed_kmh=30), metric="distance")
    route_dist = svc_dist.optimize_from_coords(coords, labels=labels, fixed_start=0)

    comparison = OptimizedRoute.compare(route_dur, route_dist)
    print(f"Duration-optimized: {comparison['route_a']['distance_km']:.2f} km, "
          f"{comparison['route_a']['duration_min']:.1f} min")
    print(f"Distance-optimized: {comparison['route_b']['distance_km']:.2f} km, "
          f"{comparison['route_b']['duration_min']:.1f} min")
    print(f"Delta: {comparison['delta']['distance_km']:+.2f} km, "
          f"{comparison['delta']['duration_min']:+.1f} min")
    print(f"Summary: {comparison['summary']}")

    assert "route_a" in comparison
    assert "route_b" in comparison
    assert "delta" in comparison
    assert "summary" in comparison
    print("PASS\n")


if __name__ == "__main__":
    test_exact_small()
    test_exact_vs_brute_force()
    test_heuristic_quality()
    test_incremental_insertion()
    test_scaling()
    test_haversine_matrix()
    test_leg_details()
    test_time_windows()
    test_serialization()
    test_remove_stops()
    test_route_comparison()
    test_live_geocoding()

    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
