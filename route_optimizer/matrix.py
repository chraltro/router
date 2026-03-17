"""
Distance/duration matrix providers.

Pluggable backends:
- HaversineProvider: Fast, no external deps. Uses great-circle distance.
- OSRMProvider: Uses OSRM /table endpoint for real road distances/durations.
- CachedMatrixManager: Wraps any provider with incremental row/column updates.
"""

import numpy as np
import requests
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
from math import radians, sin, cos, sqrt, atan2


@dataclass
class Location:
    address: str
    lat: float
    lon: float
    raw_geocode: Optional[dict] = None

    @property
    def coord_key(self) -> str:
        return f"{self.lat:.6f},{self.lon:.6f}"


class Geocoder:
    """Geocode addresses via Nominatim (OSM). Rate-limited, cacheable."""

    BASE_URL = "https://nominatim.openstreetmap.org/search"

    def __init__(self, user_agent: str = "RouteOptimizer/1.0"):
        self.user_agent = user_agent
        self._cache: dict[str, Location] = {}

    def geocode(self, address: str) -> Location:
        cache_key = address.strip().lower()
        if cache_key in self._cache:
            return self._cache[cache_key]

        resp = requests.get(
            self.BASE_URL,
            params={"q": address, "format": "json", "limit": 1},
            headers={"User-Agent": self.user_agent},
            timeout=10,
        )
        resp.raise_for_status()
        results = resp.json()

        if not results:
            raise ValueError(f"Could not geocode: {address}")

        r = results[0]
        loc = Location(
            address=address,
            lat=float(r["lat"]),
            lon=float(r["lon"]),
            raw_geocode=r,
        )
        self._cache[cache_key] = loc
        return loc

    def geocode_batch(self, addresses: list[str]) -> list[Location]:
        import time
        locations = []
        for addr in addresses:
            loc = self.geocode(addr)
            locations.append(loc)
            time.sleep(0.1)  # respect Nominatim rate limit
        return locations


class MatrixProvider(ABC):
    @abstractmethod
    def compute_matrix(
        self, locations: list[Location]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns (distance_matrix_meters, duration_matrix_seconds)."""
        ...

    @abstractmethod
    def compute_row_col(
        self, existing: list[Location], new_location: Location
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns (dist_row, dist_col, dur_row, dur_col) each of shape (N,)."""
        ...


class HaversineProvider(MatrixProvider):
    """
    Fast great-circle distance matrix. No network calls.
    Duration estimated assuming average speed.
    Vectorized with numpy for O(n^2) batch computation.
    """

    R = 6_371_000  # Earth radius in meters

    def __init__(self, avg_speed_kmh: float = 40.0):
        self.avg_speed_ms = avg_speed_kmh / 3.6

    @staticmethod
    def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        R = 6_371_000
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
        return R * 2 * atan2(sqrt(a), sqrt(1 - a))

    @staticmethod
    def _haversine_vectorized(
        lats1: np.ndarray, lons1: np.ndarray,
        lats2: np.ndarray, lons2: np.ndarray,
    ) -> np.ndarray:
        R = 6_371_000
        lats1, lons1 = np.radians(lats1), np.radians(lons1)
        lats2, lons2 = np.radians(lats2), np.radians(lons2)
        dlat = lats2 - lats1
        dlon = lons2 - lons1
        a = np.sin(dlat / 2) ** 2 + np.cos(lats1) * np.cos(lats2) * np.sin(dlon / 2) ** 2
        return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    def compute_matrix(
        self, locations: list[Location]
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(locations)
        lats = np.array([loc.lat for loc in locations])
        lons = np.array([loc.lon for loc in locations])

        lats_i, lats_j = np.meshgrid(lats, lats, indexing="ij")
        lons_i, lons_j = np.meshgrid(lons, lons, indexing="ij")

        dist = self._haversine_vectorized(lats_i, lons_i, lats_j, lons_j)
        np.fill_diagonal(dist, 0.0)
        dur = dist / self.avg_speed_ms
        np.fill_diagonal(dur, 0.0)

        return dist, dur

    def compute_row_col(
        self, existing: list[Location], new_location: Location
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        lats = np.array([loc.lat for loc in existing])
        lons = np.array([loc.lon for loc in existing])
        new_lats = np.full_like(lats, new_location.lat)
        new_lons = np.full_like(lons, new_location.lon)

        dist_row = self._haversine_vectorized(new_lats, new_lons, lats, lons)
        dur_row = dist_row / self.avg_speed_ms

        return dist_row, dist_row.copy(), dur_row, dur_row.copy()


class OSRMProvider(MatrixProvider):
    """Real road distance/duration via OSRM /table endpoint."""

    def __init__(self, base_url: str = "https://router.project-osrm.org"):
        self.base_url = base_url.rstrip("/")

    def _table_request(
        self, locations: list[Location], sources: Optional[list[int]] = None,
        destinations: Optional[list[int]] = None,
    ) -> dict:
        coords = ";".join(f"{loc.lon},{loc.lat}" for loc in locations)
        url = f"{self.base_url}/table/v1/driving/{coords}"
        params = {"annotations": "duration,distance"}
        if sources is not None:
            params["sources"] = ";".join(str(s) for s in sources)
        if destinations is not None:
            params["destinations"] = ";".join(str(d) for d in destinations)

        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") != "Ok":
            raise RuntimeError(f"OSRM error: {data}")
        return data

    def compute_matrix(
        self, locations: list[Location]
    ) -> tuple[np.ndarray, np.ndarray]:
        data = self._table_request(locations)
        dist = np.array(data["distances"])
        dur = np.array(data["durations"])
        return dist, dur

    def compute_row_col(
        self, existing: list[Location], new_location: Location
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        all_locs = existing + [new_location]
        n = len(existing)
        new_idx = n

        data_row = self._table_request(
            all_locs, sources=[new_idx], destinations=list(range(n))
        )
        data_col = self._table_request(
            all_locs, sources=list(range(n)), destinations=[new_idx]
        )

        dist_row = np.array(data_row["distances"][0])
        dur_row = np.array(data_row["durations"][0])
        dist_col = np.array([row[0] for row in data_col["distances"]])
        dur_col = np.array([row[0] for row in data_col["durations"]])

        return dist_row, dist_col, dur_row, dur_col


class CachedMatrixManager:
    """
    Manages cost matrices with incremental updates.
    Adding a new location computes only the new row/col (2N ops, not N^2).
    """

    def __init__(self, provider: MatrixProvider):
        self.provider = provider
        self.locations: list[Location] = []
        self.dist_matrix: Optional[np.ndarray] = None
        self.dur_matrix: Optional[np.ndarray] = None

    def set_locations(self, locations: list[Location]):
        self.locations = list(locations)
        self.dist_matrix, self.dur_matrix = self.provider.compute_matrix(locations)

    def add_location(self, location: Location) -> int:
        if not self.locations:
            self.locations = [location]
            self.dist_matrix = np.zeros((1, 1))
            self.dur_matrix = np.zeros((1, 1))
            return 0

        dist_row, dist_col, dur_row, dur_col = self.provider.compute_row_col(
            self.locations, location
        )

        n = len(self.locations)
        new_idx = n

        new_dist = np.zeros((n + 1, n + 1))
        new_dist[:n, :n] = self.dist_matrix
        new_dist[new_idx, :n] = dist_row
        new_dist[:n, new_idx] = dist_col
        self.dist_matrix = new_dist

        new_dur = np.zeros((n + 1, n + 1))
        new_dur[:n, :n] = self.dur_matrix
        new_dur[new_idx, :n] = dur_row
        new_dur[:n, new_idx] = dur_col
        self.dur_matrix = new_dur

        self.locations.append(location)
        return new_idx

    def get_matrix(self, metric_type: str = "duration") -> np.ndarray:
        if metric_type == "distance":
            return self.dist_matrix
        return self.dur_matrix
