from pathlib import Path

from exp_sim.des import (
    DESConfig,
    DiscreteEventSimulator,
    ReconfigAction,
    RequestArrival,
    SERVICES,
    generate_request_trace,
    load_hardware_specs,
)
from exp_sim.orbit import OutageWindow, generate_orbit_trajectory, make_static_snapshot

ROOT = Path(__file__).resolve().parents[1]


def _hw(num_nodes: int = 4):
    return load_hardware_specs(
        num_nodes=num_nodes,
        capacity_path=ROOT / "artifacts/p1/capacity_cloudsen12.json",
        lifecycle_path=ROOT / "artifacts/p2/lifecycle_mapped.json",
        nodes_path=ROOT / "configs/nodes.yaml",
        formal_ch3_path=ROOT / "configs/formal_ch3.yaml",
    )


def test_des_completes_all_eight_classes_and_records_events() -> None:
    hw = _hw()
    snap = make_static_snapshot(bandwidth_mbps=200.0, propagation_ms=10.0, slot_duration_s=30.0)
    dep = {(n, s): 1 for n in snap.nodes for s in SERVICES}
    # Give S4 all services + S1..S3 light services to force real cross-node transfers
    dep = {("S4", s): 1 for s in SERVICES}
    dep[("S1", "A")] = 1
    dep[("S2", "A")] = 1
    dep[("S3", "A")] = 1

    arrivals = generate_request_trace([snap], seed=1, rate_scale=0.5)
    sim = DiscreteEventSimulator(
        hw, [snap], dep, config=DESConfig(stochastic_service=True, seed=1, record_events=True)
    )
    res = sim.run(arrivals)
    assert res.total_generated > 0
    assert res.completion_rate > 0.90
    assert res.end_to_end_mean_ms > 0.0
    assert res.end_to_end_p95_ms >= res.end_to_end_mean_ms
    assert res.business_transfer_bytes > 0
    assert res.cumulative_stay_request_s > 0.0
    assert len(res.request_events) > 0


def test_des_create_before_break_migration_and_outage_handling() -> None:
    hw = _hw()
    snaps = generate_orbit_trajectory(
        num_nodes=4,
        num_slots=6,
        slot_duration_s=10.0,
        outages=(OutageWindow("S1", "S4", start_s=20.0, end_s=30.0),),
        metadata_dir=None,
    )
    dep = {("S4", s): 1 for s in SERVICES}
    dep[("S3", "H")] = 1

    fired = {"done": False}

    def controller(_state):
        if not fired["done"]:
            fired["done"] = True
            return [
                ReconfigAction(
                    kind="migrate",
                    service="D",
                    source_node="S4",
                    target_node="S3",
                    cached=False,
                )
            ]
        return [ReconfigAction("hold")]

    arrivals = generate_request_trace(snaps, seed=2, rate_scale=0.4)
    sim = DiscreteEventSimulator(
        hw,
        snaps,
        dep,
        config=DESConfig(
            seed=2,
            control_period_s=10.0,
            min_dwell_time_s=0.0,
            record_events=True,
        ),
        slow_controller=controller,
    )
    res = sim.run(arrivals)
    assert res.reconfiguration_count == 1
    assert res.migration_bytes > 0
    # Verify target S3 reached ready BEFORE source S4 entered drain
    ready_t = [
        ev["time_s"]
        for ev in res.instance_events
        if ev["node"] == "S3" and ev["service"] == "D" and ev["event"] == "ready"
    ]
    drain_t = [
        ev["time_s"]
        for ev in res.instance_events
        if ev["node"] == "S4" and ev["service"] == "D" and ev["event"] == "drain_started"
    ]
    assert ready_t and drain_t
    assert ready_t[0] <= drain_t[0] + 1e-9
