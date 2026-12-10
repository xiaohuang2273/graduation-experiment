from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from .domain import IlluminationMode, RequestClass, TerrainClass

EARTH_RADIUS_KM = 6371.0
MU_EARTH_KM3_S2 = 398600.4418
SPEED_OF_LIGHT_KM_S = 299792.458
EARTH_OMEGA_RAD_S = 7.2921159e-5
J2_EARTH = 1.08262668e-3
ATMOSPHERE_LIMB_KM = 80.0

REQUEST_CLASS_ORDER: tuple[RequestClass, ...] = tuple(
    RequestClass(light, terrain) for light in IlluminationMode for terrain in TerrainClass
)
REQUEST_CLASS_KEYS: tuple[str, ...] = tuple(item.key for item in REQUEST_CLASS_ORDER)

_POINT_RE = re.compile(r"POINT\s*\(\s*([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s*\)")


@dataclass(frozen=True, slots=True)
class OrbitalElements:
    node_id: str
    altitude_km: float
    inclination_deg: float
    raan_deg: float
    mean_anomaly_deg: float
    plane_index: int = 0
    slot_in_plane: int = 0
    solar_peak_power_w: float = 45.0


@dataclass(frozen=True, slots=True)
class LinkBudgetModel:
    """Distance-dependent ISL capacity (ACM tiers) with optional asymmetry."""

    max_isl_range_km: float = 3400.0
    reference_range_km: float = 1200.0
    peak_bandwidth_mbps: float = 320.0
    min_bandwidth_mbps: float = 40.0
    asymmetry_fraction: float = 0.08
    use_acm_tiers: bool = True
    acm_tiers_mbps: tuple[float, ...] = (40.0, 80.0, 120.0, 180.0, 240.0, 320.0)

    def bandwidth_mbps(self, distance_km: float, *, direction_bias: float = 0.0) -> float:
        if distance_km <= 0.0:
            return self.peak_bandwidth_mbps
        if distance_km > self.max_isl_range_km:
            return 0.0
        # Free-space path loss scales with d^2; Shannon capacity scales logarithmically with SNR.
        snr_ref = 31.6227766  # 15 dB at reference range
        snr = snr_ref * (self.reference_range_km / max(distance_km, 200.0)) ** 2
        capacity_ratio = math.log2(1.0 + snr) / math.log2(1.0 + snr_ref)
        raw = self.peak_bandwidth_mbps * capacity_ratio
        raw *= 1.0 + direction_bias * self.asymmetry_fraction
        raw = max(self.min_bandwidth_mbps, min(self.peak_bandwidth_mbps, raw))
        if not self.use_acm_tiers:
            return float(raw)
        eligible = [tier for tier in self.acm_tiers_mbps if tier <= raw + 1e-9]
        return float(max(eligible) if eligible else self.acm_tiers_mbps[0])


@dataclass(frozen=True, slots=True)
class OutageWindow:
    source: str
    target: str
    start_s: float
    end_s: float
    bidirectional: bool = True


@dataclass(frozen=True, slots=True)
class DirectedLinkState:
    source: str
    target: str
    available: bool
    distance_km: float
    bandwidth_mbps: float
    propagation_ms: float


@dataclass(frozen=True, slots=True)
class NetworkSnapshot:
    slot_index: int
    time_s: float
    slot_duration_s: float
    nodes: tuple[str, ...]
    positions_eci_km: dict[str, tuple[float, float, float]]
    subsatellite_lat_lon: dict[str, tuple[float, float]]
    in_eclipse: dict[str, bool]
    solar_power_w: dict[str, float]
    links: dict[tuple[str, str], DirectedLinkState]
    routes: dict[tuple[str, str], tuple[str, ...]]
    reachability: dict[tuple[str, str], bool]
    source_class_probabilities: dict[str, tuple[float, ...]]
    source_rates_rps: dict[str, float] = field(default_factory=dict)

    def path_edges(self, source: str, target: str) -> tuple[tuple[str, str], ...]:
        if source == target:
            return ()
        route = self.routes.get((source, target), ())
        if len(route) < 2:
            return ()
        return tuple((route[idx], route[idx + 1]) for idx in range(len(route) - 1))

    def path_propagation_ms(self, source: str, target: str) -> float:
        edges = self.path_edges(source, target)
        return float(sum(self.links[edge].propagation_ms for edge in edges))

    def path_bottleneck_mbps(self, source: str, target: str) -> float:
        if source == target:
            return float("inf")
        edges = self.path_edges(source, target)
        if not edges:
            return 0.0
        return float(min(self.links[edge].bandwidth_mbps for edge in edges))

    def to_summary_dict(self) -> dict[str, Any]:
        active_edges = sum(1 for link in self.links.values() if link.available)
        mean_bw = (
            float(np.mean([link.bandwidth_mbps for link in self.links.values() if link.available]))
            if active_edges
            else 0.0
        )
        mean_prop = (
            float(np.mean([link.propagation_ms for link in self.links.values() if link.available]))
            if active_edges
            else 0.0
        )
        return {
            "slot_index": self.slot_index,
            "time_s": self.time_s,
            "active_directed_links": active_edges,
            "mean_bandwidth_mbps": mean_bw,
            "mean_propagation_ms": mean_prop,
            "eclipse_nodes": [node for node, flag in self.in_eclipse.items() if flag],
            "solar_power_w": dict(self.solar_power_w),
        }


def _sun_unit_vector_eci(time_s: float, day_of_year: int = 80) -> np.ndarray:
    """Approximate geocentric unit vector toward the Sun in ECI frame."""
    # Day 80 ~ vernal equinox; declination varies +/- 23.44 deg over the year.
    gamma = 2.0 * math.pi * ((day_of_year - 80) + time_s / 86400.0) / 365.2422
    obliquity = math.radians(23.439291)
    x = math.cos(gamma)
    y = math.sin(gamma) * math.cos(obliquity)
    z = math.sin(gamma) * math.sin(obliquity)
    vec = np.asarray([x, y, z], dtype=float)
    return vec / np.linalg.norm(vec)


def _eci_position_km(elem: OrbitalElements, time_s: float) -> np.ndarray:
    """Propagate a circular LEO orbit with secular J2 RAAN precession."""
    radius = EARTH_RADIUS_KM + elem.altitude_km
    mean_motion = math.sqrt(MU_EARTH_KM3_S2 / (radius**3))
    inc = math.radians(elem.inclination_deg)
    # Secular J2 nodal regression rate (rad/s)
    raan_dot = (
        -1.5
        * J2_EARTH
        * mean_motion
        * ((EARTH_RADIUS_KM / radius) ** 2)
        * math.cos(inc)
    )
    raan = math.radians(elem.raan_deg) + raan_dot * time_s
    arg_lat = math.radians(elem.mean_anomaly_deg) + mean_motion * time_s

    cos_raan, sin_raan = math.cos(raan), math.sin(raan)
    cos_u, sin_u = math.cos(arg_lat), math.sin(arg_lat)
    cos_i, sin_i = math.cos(inc), math.sin(inc)

    x = radius * (cos_raan * cos_u - sin_raan * sin_u * cos_i)
    y = radius * (sin_raan * cos_u + cos_raan * sin_u * cos_i)
    z = radius * (sin_u * sin_i)
    return np.asarray([x, y, z], dtype=float)


def _eci_to_lat_lon_deg(pos_eci: np.ndarray, time_s: float, gmst0_rad: float = 0.0) -> tuple[float, float]:
    theta = gmst0_rad + EARTH_OMEGA_RAD_S * time_s
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    x_ecef = cos_t * pos_eci[0] + sin_t * pos_eci[1]
    y_ecef = -sin_t * pos_eci[0] + cos_t * pos_eci[1]
    z_ecef = pos_eci[2]
    r = float(np.linalg.norm(pos_eci))
    lat = math.degrees(math.asin(max(-1.0, min(1.0, z_ecef / max(r, 1e-9)))))
    lon = math.degrees(math.atan2(y_ecef, x_ecef))
    return lat, lon


def _has_line_of_sight(pos_a: np.ndarray, pos_b: np.ndarray) -> bool:
    """Check whether segment AB clears Earth + atmosphere limb."""
    limb_r = EARTH_RADIUS_KM + ATMOSPHERE_LIMB_KM
    ab = pos_b - pos_a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-12:
        return True
    t = max(0.0, min(1.0, -float(np.dot(pos_a, ab)) / denom))
    closest = pos_a + t * ab
    return float(np.linalg.norm(closest)) >= limb_r


def _is_in_earth_eclipse(pos_eci: np.ndarray, sun_dir: np.ndarray) -> bool:
    """Cylindrical Earth shadow test."""
    proj = float(np.dot(pos_eci, sun_dir))
    if proj >= 0.0:
        return False
    perp = pos_eci - proj * sun_dir
    return float(np.linalg.norm(perp)) < EARTH_RADIUS_KM


def _subsatellite_solar_elevation_deg(pos_eci: np.ndarray, sun_dir: np.ndarray) -> float:
    normal = pos_eci / max(float(np.linalg.norm(pos_eci)), 1e-9)
    sin_el = max(-1.0, min(1.0, float(np.dot(normal, sun_dir))))
    return math.degrees(math.asin(sin_el))


def _worldcover_to_terrain_index(land_cover: int) -> int:
    # ESA WorldCover classes:
    # 80=water, 90/95=wetland/mangroves (coastal proxy), 60=bare/sparse (desert), others=other_land
    if land_cover == 80:
        return 0  # water
    if land_cover in (90, 95):
        return 1  # coast
    if land_cover == 60:
        return 2  # desert
    return 3  # other_land


class CloudSEN12SpatialCatalog:
    """Maps satellite sub-satellite tracks to 8-class joint probabilities using CloudSEN12 ROIs."""

    def __init__(
        self,
        coords_rad: np.ndarray,
        terrain_indices: np.ndarray,
        sun_elevations_deg: np.ndarray,
        illumination_threshold_deg: float = 40.0,
    ) -> None:
        self.coords_rad = coords_rad  # shape (M, 2): [lat_rad, lon_rad]
        self.terrain_indices = terrain_indices  # shape (M,): 0..3
        self.sun_elevations_deg = sun_elevations_deg  # shape (M,)
        self.illumination_threshold_deg = illumination_threshold_deg
        # Precompute unit 3D vectors on unit sphere for fast cosine-distance lookup
        lat = coords_rad[:, 0]
        lon = coords_rad[:, 1]
        self.unit_xyz = np.column_stack(
            (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
        )

    @classmethod
    def from_metadata_dir(
        cls,
        metadata_dir: Path,
        *,
        illumination_threshold_deg: float = 40.0,
    ) -> CloudSEN12SpatialCatalog:
        coords: list[tuple[float, float]] = []
        terrains: list[int] = []
        elevations: list[float] = []
        for split_file in ("train.csv", "val.csv", "test.csv"):
            path = metadata_dir / split_file
            if not path.exists():
                continue
            with path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    match = _POINT_RE.search(row.get("proj_centroid", ""))
                    if not match:
                        continue
                    lon_deg = float(match.group(1))
                    lat_deg = float(match.group(2))
                    try:
                        sun_el = float(row["s2_view_sun_elevation"])
                        lc = int(float(row["land_cover"]))
                    except (KeyError, ValueError):
                        continue
                    coords.append((math.radians(lat_deg), math.radians(lon_deg)))
                    terrains.append(_worldcover_to_terrain_index(lc))
                    elevations.append(sun_el)
        if not coords:
            return cls.fallback(illumination_threshold_deg=illumination_threshold_deg)
        return cls(
            coords_rad=np.asarray(coords, dtype=float),
            terrain_indices=np.asarray(terrains, dtype=int),
            sun_elevations_deg=np.asarray(elevations, dtype=float),
            illumination_threshold_deg=illumination_threshold_deg,
        )

    @classmethod
    def fallback(cls, *, illumination_threshold_deg: float = 40.0) -> CloudSEN12SpatialCatalog:
        # Lightweight deterministic global anchor set used only in unit tests without data/
        anchors = [
            (25.0, 15.0, 2, 58.0),    # Sahara desert
            (24.0, 45.0, 2, 60.0),    # Arabian desert
            (-25.0, 130.0, 2, 55.0),  # Australian outback
            (48.0, 10.0, 3, 35.0),    # Central Europe (low sun)
            (60.0, 25.0, 3, 28.0),    # Northern Europe (low sun)
            (35.0, 110.0, 3, 52.0),   # East Asia inland
            (-10.0, -60.0, 3, 64.0),  # Amazon
            (35.0, 139.0, 1, 48.0),   # Japan coast
            (22.0, 114.0, 1, 56.0),   # South China coast
            (40.0, -74.0, 1, 44.0),   # US East coast
            (0.0, -140.0, 0, 62.0),   # Pacific ocean
            (-30.0, -20.0, 0, 46.0),  # Atlantic ocean
            (-45.0, 80.0, 0, 31.0),   # Southern Indian ocean
        ]
        coords = np.asarray([(math.radians(a[0]), math.radians(a[1])) for a in anchors], dtype=float)
        terrains = np.asarray([a[2] for a in anchors], dtype=int)
        elevations = np.asarray([a[3] for a in anchors], dtype=float)
        return cls(coords, terrains, elevations, illumination_threshold_deg)

    def joint_probabilities(
        self,
        lat_deg: float,
        lon_deg: float,
        *,
        local_solar_elevation_deg: float | None = None,
        kernel_sigma_km: float = 950.0,
        smoothing: float = 0.02,
    ) -> tuple[float, ...]:
        """Estimate 8-class joint probabilities for a satellite ground-track location."""
        lat_r, lon_r = math.radians(lat_deg), math.radians(lon_deg)
        query = np.asarray(
            [math.cos(lat_r) * math.cos(lon_r), math.cos(lat_r) * math.sin(lon_r), math.sin(lat_r)],
            dtype=float,
        )
        dots = np.clip(self.unit_xyz @ query, -1.0, 1.0)
        angles = np.arccos(dots)
        dist_km = angles * EARTH_RADIUS_KM
        min_dist = float(dist_km.min())

        weights = np.exp(-0.5 * (dist_km / max(kernel_sigma_km, 100.0)) ** 2)
        total_w = float(weights.sum())
        terrain_probs = np.zeros(4, dtype=float)
        if total_w > 1e-12:
            for idx in range(4):
                terrain_probs[idx] = float(weights[self.terrain_indices == idx].sum()) / total_w
        else:
            terrain_probs[:] = (0.35, 0.15, 0.15, 0.35)

        # Open-ocean adjustment: CloudSEN12 ROIs concentrate over land/coast.
        # Far from any land ROI -> predominantly water; intermediate boundary -> coast boost.
        if min_dist > 1400.0:
            ocean_weight = min(0.85, (min_dist - 1400.0) / 1800.0)
            terrain_probs = (1.0 - ocean_weight) * terrain_probs + ocean_weight * np.asarray(
                [0.86, 0.10, 0.01, 0.03]
            )
        elif 450.0 <= min_dist <= 1400.0:
            coast_boost = 0.22 * math.sin(math.pi * (min_dist - 450.0) / 950.0)
            terrain_probs = (1.0 - coast_boost) * terrain_probs + coast_boost * np.asarray(
                [0.35, 0.50, 0.05, 0.10]
            )

        # Illumination distribution combines empirical nearby solar elevation and orbital geometry.
        if total_w > 1e-12:
            emp_low_sun = float(
                weights[self.sun_elevations_deg < self.illumination_threshold_deg].sum() / total_w
            )
        else:
            emp_low_sun = 0.35

        if local_solar_elevation_deg is not None:
            # Smooth logistic transition around illumination_threshold_deg (40 deg)
            # Even if satellite passes through dusk/high-lat, keep realistic non-zero support.
            effective_el = max(5.0, abs(local_solar_elevation_deg))
            geom_low_sun = 1.0 / (
                1.0 + math.exp((effective_el - self.illumination_threshold_deg) / 7.5)
            )
            p_low_sun = 0.55 * geom_low_sun + 0.45 * emp_low_sun
        else:
            p_low_sun = emp_low_sun
        p_low_sun = max(0.08, min(0.92, p_low_sun))
        p_regular = 1.0 - p_low_sun

        # Introduce realistic illumination-terrain coupling (high-lat low sun -> more water/land, less desert)
        reg_terrain = terrain_probs.copy()
        low_terrain = terrain_probs.copy()
        low_terrain[2] *= 0.65  # fewer deserts at high-latitude low solar angles
        low_terrain[0] *= 1.15
        low_terrain /= max(float(low_terrain.sum()), 1e-12)
        reg_terrain /= max(float(reg_terrain.sum()), 1e-12)

        joint = np.concatenate((p_regular * reg_terrain, p_low_sun * low_terrain))
        # Dirichlet-like Laplace smoothing so every class retains valid non-negative probability
        joint = (1.0 - smoothing) * joint + smoothing / 8.0
        joint /= float(joint.sum())
        return tuple(float(value) for value in joint)


def default_walker_elements(
    num_nodes: int = 4,
    *,
    altitude_km: float = 550.0,
    inclination_deg: float = 97.6,
    plane_spacing_deg: float = 16.0,
    intra_plane_spacing_deg: float = 14.0,
    phasing_deg: float = 7.0,
) -> tuple[OrbitalElements, ...]:
    """Build a realistic multi-plane LEO Earth-observation formation (4, 8, 12, or 16 nodes)."""
    if num_nodes < 2:
        raise ValueError("constellation must contain at least 2 satellites")
    if num_nodes == 4:
        planes, per_plane = 2, 2
    elif num_nodes % 4 == 0:
        planes, per_plane = 4, num_nodes // 4
    elif num_nodes % 2 == 0:
        planes, per_plane = 2, num_nodes // 2
    else:
        planes, per_plane = 1, num_nodes

    solar_peaks = (22.0, 58.0, 38.0, 125.0)  # Aligned with S1-S4 power envelopes
    elements: list[OrbitalElements] = []
    idx = 0
    for plane in range(planes):
        for slot in range(per_plane):
            idx += 1
            node_id = f"S{idx}"
            elements.append(
                OrbitalElements(
                    node_id=node_id,
                    altitude_km=altitude_km,
                    inclination_deg=inclination_deg,
                    raan_deg=(plane * plane_spacing_deg) % 360.0,
                    mean_anomaly_deg=(slot * intra_plane_spacing_deg + plane * phasing_deg) % 360.0,
                    plane_index=plane,
                    slot_in_plane=slot,
                    solar_peak_power_w=solar_peaks[(idx - 1) % len(solar_peaks)],
                )
            )
    return tuple(elements)


def _compute_shortest_routes(
    nodes: tuple[str, ...],
    links: dict[tuple[str, str], DirectedLinkState],
    *,
    reference_payload_mib: float = 13.0,
) -> tuple[dict[tuple[str, str], tuple[str, ...]], dict[tuple[str, str], bool]]:
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    for (src, dst), state in links.items():
        if state.available and state.bandwidth_mbps > 0.0:
            # Physical network-layer routing metric: transfer + propagation latency
            weight_ms = reference_payload_mib * 8_000.0 / state.bandwidth_mbps + state.propagation_ms
            graph.add_edge(src, dst, weight=weight_ms)
    routes: dict[tuple[str, str], tuple[str, ...]] = {}
    reachability: dict[tuple[str, str], bool] = {}
    for src in nodes:
        for dst in nodes:
            if src == dst:
                routes[(src, dst)] = (src,)
                reachability[(src, dst)] = True
                continue
            try:
                path = nx.shortest_path(graph, src, dst, weight="weight")
                routes[(src, dst)] = tuple(path)
                reachability[(src, dst)] = True
            except nx.NetworkXNoPath:
                routes[(src, dst)] = ()
                reachability[(src, dst)] = False
    return routes, reachability


def generate_orbit_trajectory(
    *,
    num_nodes: int = 4,
    num_slots: int = 120,
    slot_duration_s: float = 10.0,
    start_time_s: float = 0.0,
    day_of_year: int = 80,
    elements: tuple[OrbitalElements, ...] | None = None,
    link_budget: LinkBudgetModel | None = None,
    outages: tuple[OutageWindow, ...] = (),
    metadata_dir: Path | None = Path("data/raw/cloudsen12_v1/metadata"),
    base_source_rate_rps: float = 1.0,
    orbit_rate_modulation: float = 0.25,
) -> list[NetworkSnapshot]:
    """Generate a time-varying directed topology, energy, and CloudSEN12-grounded demand trace."""
    elems = elements or default_walker_elements(num_nodes=num_nodes)
    budget = link_budget or LinkBudgetModel()
    nodes = tuple(item.node_id for item in elems)
    if metadata_dir is not None and metadata_dir.exists():
        catalog = CloudSEN12SpatialCatalog.from_metadata_dir(metadata_dir)
    else:
        catalog = CloudSEN12SpatialCatalog.fallback()

    snapshots: list[NetworkSnapshot] = []
    for slot_index in range(num_slots):
        time_s = start_time_s + slot_index * slot_duration_s
        sun_dir = _sun_unit_vector_eci(time_s, day_of_year=day_of_year)

        positions: dict[str, np.ndarray] = {}
        positions_tuple: dict[str, tuple[float, float, float]] = {}
        lat_lon: dict[str, tuple[float, float]] = {}
        eclipse_map: dict[str, bool] = {}
        solar_power: dict[str, float] = {}
        class_probs: dict[str, tuple[float, ...]] = {}
        source_rates: dict[str, float] = {}

        for elem in elems:
            pos = _eci_position_km(elem, time_s)
            positions[elem.node_id] = pos
            positions_tuple[elem.node_id] = (float(pos[0]), float(pos[1]), float(pos[2]))
            lat, lon = _eci_to_lat_lon_deg(pos, time_s)
            lat_lon[elem.node_id] = (lat, lon)
            eclipsed = _is_in_earth_eclipse(pos, sun_dir)
            eclipse_map[elem.node_id] = eclipsed
            sub_sun_el = _subsatellite_solar_elevation_deg(pos, sun_dir)
            if eclipsed:
                solar_power[elem.node_id] = 0.0
            else:
                # Smooth solar array incidence efficiency in sunlight (0.65..1.0)
                incidence = 0.65 + 0.35 * max(0.0, math.sin(math.radians(max(0.0, sub_sun_el))))
                solar_power[elem.node_id] = float(elem.solar_peak_power_w * incidence)

            class_probs[elem.node_id] = catalog.joint_probabilities(
                lat, lon, local_solar_elevation_deg=sub_sun_el
            )
            # Modulate imaging rate smoothly by sunlit latitude (optical EO active over sunlit targets)
            lat_factor = 1.0 + orbit_rate_modulation * math.cos(math.radians(lat))
            source_rates[elem.node_id] = float(max(0.05, base_source_rate_rps * lat_factor))

        links: dict[tuple[str, str], DirectedLinkState] = {}
        for i, src_elem in enumerate(elems):
            for j, dst_elem in enumerate(elems):
                if i == j:
                    continue
                src, dst = src_elem.node_id, dst_elem.node_id
                dist = float(np.linalg.norm(positions[dst] - positions[src]))
                los = _has_line_of_sight(positions[src], positions[dst])
                in_range = dist <= budget.max_isl_range_km
                blocked = any(
                    (
                        (outage.source == src and outage.target == dst)
                        or (outage.bidirectional and outage.source == dst and outage.target == src)
                    )
                    and outage.start_s <= time_s < outage.end_s
                    for outage in outages
                )
                available = los and in_range and not blocked
                # Deterministic mild directional asymmetry between forward/reverse ISL transceivers
                direction_bias = 1.0 if i < j else -1.0
                bw = budget.bandwidth_mbps(dist, direction_bias=direction_bias) if available else 0.0
                prop_ms = (dist / SPEED_OF_LIGHT_KM_S) * 1000.0 if available else float("inf")
                links[(src, dst)] = DirectedLinkState(
                    source=src,
                    target=dst,
                    available=available,
                    distance_km=dist,
                    bandwidth_mbps=bw,
                    propagation_ms=prop_ms,
                )

        routes, reachability = _compute_shortest_routes(nodes, links)
        snapshots.append(
            NetworkSnapshot(
                slot_index=slot_index,
                time_s=time_s,
                slot_duration_s=slot_duration_s,
                nodes=nodes,
                positions_eci_km=positions_tuple,
                subsatellite_lat_lon=lat_lon,
                in_eclipse=eclipse_map,
                solar_power_w=solar_power,
                links=links,
                routes=routes,
                reachability=reachability,
                source_class_probabilities=class_probs,
                source_rates_rps=source_rates,
            )
        )
    return snapshots


def make_static_snapshot(
    nodes: tuple[str, ...] = ("S1", "S2", "S3", "S4"),
    *,
    bandwidth_mbps: float = 150.0,
    propagation_ms: float = 15.0,
    topology: str = "full",
    asymmetry_fraction: float = 0.0,
    class_probabilities: dict[str, tuple[float, ...]] | None = None,
    source_rates_rps: dict[str, float] | None = None,
    slot_duration_s: float = 10.0,
    custom_edges: dict[tuple[str, str], tuple[float, float]] | None = None,
) -> NetworkSnapshot:
    """Create a controlled fixed directed topology snapshot (full, ring, sparse_mesh, or custom)."""
    n = len(nodes)
    allowed_edges: set[tuple[str, str]] = set()
    if custom_edges is not None:
        allowed_edges = set(custom_edges.keys())
    elif topology == "full":
        for i in range(n):
            for j in range(n):
                if i != j:
                    allowed_edges.add((nodes[i], nodes[j]))
    elif topology == "ring":
        for i in range(n):
            allowed_edges.add((nodes[i], nodes[(i + 1) % n]))
            allowed_edges.add((nodes[(i + 1) % n], nodes[i]))
    elif topology == "sparse_mesh":
        # Ring + one cross-link so some pairs require 2-hop forwarding
        for i in range(n):
            allowed_edges.add((nodes[i], nodes[(i + 1) % n]))
            allowed_edges.add((nodes[(i + 1) % n], nodes[i]))
        if n >= 4:
            allowed_edges.add((nodes[0], nodes[2]))
            allowed_edges.add((nodes[2], nodes[0]))
    elif topology == "directed_ring":
        # Strictly directional ring (forward != reverse hop count, tests asymmetric return-to-source!)
        for i in range(n):
            allowed_edges.add((nodes[i], nodes[(i + 1) % n]))
    else:
        raise ValueError(f"unknown topology kind: {topology}")

    links: dict[tuple[str, str], DirectedLinkState] = {}
    for i, src in enumerate(nodes):
        for j, dst in enumerate(nodes):
            if i == j:
                continue
            if (src, dst) in allowed_edges:
                if custom_edges is not None and (src, dst) in custom_edges:
                    bw, prop = custom_edges[(src, dst)]
                else:
                    bias = 1.0 if i < j else -1.0
                    bw = max(1.0, bandwidth_mbps * (1.0 + bias * asymmetry_fraction))
                    prop = propagation_ms
                links[(src, dst)] = DirectedLinkState(
                    source=src,
                    target=dst,
                    available=True,
                    distance_km=prop * SPEED_OF_LIGHT_KM_S / 1000.0,
                    bandwidth_mbps=bw,
                    propagation_ms=prop,
                )
            else:
                links[(src, dst)] = DirectedLinkState(
                    source=src,
                    target=dst,
                    available=False,
                    distance_km=float("inf"),
                    bandwidth_mbps=0.0,
                    propagation_ms=float("inf"),
                )

    routes, reachability = _compute_shortest_routes(nodes, links)
    default_prob = (0.18, 0.12, 0.10, 0.20, 0.08, 0.08, 0.09, 0.15)
    probs = class_probabilities or {node: default_prob for node in nodes}
    rates = source_rates_rps or {node: 1.0 for node in nodes}
    return NetworkSnapshot(
        slot_index=0,
        time_s=0.0,
        slot_duration_s=slot_duration_s,
        nodes=nodes,
        positions_eci_km={node: (EARTH_RADIUS_KM + 550.0, 0.0, 0.0) for node in nodes},
        subsatellite_lat_lon={node: (0.0, float(i * 15)) for i, node in enumerate(nodes)},
        in_eclipse={node: False for node in nodes},
        solar_power_w={node: 45.0 for node in nodes},
        links=links,
        routes=routes,
        reachability=reachability,
        source_class_probabilities=probs,
        source_rates_rps=rates,
    )
