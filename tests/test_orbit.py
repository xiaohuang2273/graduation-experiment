from pathlib import Path

import math

from exp_sim.orbit import (
    LinkBudgetModel,
    OutageWindow,
    generate_orbit_trajectory,
    make_static_snapshot,
)

ROOT = Path(__file__).resolve().parents[1]


def test_walker_orbit_trajectory_produces_valid_directed_topology_and_probabilities() -> None:
    snaps = generate_orbit_trajectory(
        num_nodes=4,
        num_slots=12,
        slot_duration_s=30.0,
        metadata_dir=ROOT / "data/raw/cloudsen12_v1/metadata",
    )
    assert len(snaps) == 12
    for snap in snaps:
        assert snap.nodes == ("S1", "S2", "S3", "S4")
        for node in snap.nodes:
            probs = snap.source_class_probabilities[node]
            assert len(probs) == 8
            assert math.isclose(sum(probs), 1.0, abs_tol=1e-6)
            assert all(p > 0.0 for p in probs)
            assert snap.solar_power_w[node] >= 0.0
            if snap.in_eclipse[node]:
                assert snap.solar_power_w[node] == 0.0
        for (src, dst), link in snap.links.items():
            if link.available:
                assert link.bandwidth_mbps > 0.0
                assert link.propagation_ms > 0.0


def test_outage_window_disables_directed_edge_and_reroutes() -> None:
    snaps = generate_orbit_trajectory(
        num_nodes=4,
        num_slots=4,
        slot_duration_s=10.0,
        outages=(OutageWindow("S1", "S4", start_s=10.0, end_s=30.0, bidirectional=True),),
        metadata_dir=None,
    )
    assert snaps[1].links[("S1", "S4")].available is False
    assert snaps[1].links[("S4", "S1")].available is False
    # Multi-hop route should still exist via S2/S3 if within range
    if snaps[1].reachability[("S1", "S4")]:
        assert len(snaps[1].routes[("S1", "S4")]) >= 3


def test_directed_ring_and_scaling_constellations() -> None:
    ring = make_static_snapshot(topology="directed_ring", bandwidth_mbps=120.0, propagation_ms=10.0)
    # Forward S1->S2 is 1 hop; reverse S2->S1 is 3 hops!
    assert len(ring.path_edges("S1", "S2")) == 1
    assert len(ring.path_edges("S2", "S1")) == 3

    snaps_12 = generate_orbit_trajectory(
        num_nodes=12,
        num_slots=2,
        slot_duration_s=10.0,
        link_budget=LinkBudgetModel(max_isl_range_km=4000.0),
        metadata_dir=None,
    )
    assert len(snaps_12[0].nodes) == 12
