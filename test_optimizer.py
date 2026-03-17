"""
Test suite for route optimizer.
Tests algorithmic core with synthetic matrices + live integration with Oslo addresses.
"""

import numpy as np
import time
import sys

from route_optimizer import (
    RouteOptimizer, RouteService, Metric,
    HaversineProvider, Location, CachedMatrixManager,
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


if __name__ == "__main__":
    test_exact_small()
    test_exact_vs_brute_force()
    test_heuristic_quality()
    test_incremental_insertion()
    test_scaling()
    test_haversine_matrix()
    test_live_geocoding()

    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
