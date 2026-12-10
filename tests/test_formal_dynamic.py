from pathlib import Path

from exp_sim.des import (
    DESConfig,
    DiscreteEventSimulator,
    SERVICES,
    generate_request_trace,
    load_hardware_specs,
)
from exp_sim.formal_dynamic import (
    DualTimescaleMPCController,
    DynaQPMMController,
    HoldController,
    MPCConfig,
    OrbitBusinessPredictor,
    PredictorConfig,
    ReactiveThresholdController,
    SADPChainController,
    SCLGController,
)
from exp_sim.orbit import generate_orbit_trajectory

ROOT = Path(__file__).resolve().parents[1]


def test_all_chapter4_controllers_run_cleanly_on_orbit_des() -> None:
    hw = load_hardware_specs(
        capacity_path=ROOT / "artifacts/p1/capacity_cloudsen12.json",
        lifecycle_path=ROOT / "artifacts/p2/lifecycle_mapped.json",
        nodes_path=ROOT / "configs/nodes.yaml",
        formal_ch3_path=ROOT / "configs/formal_ch3.yaml",
    )
    snaps = generate_orbit_trajectory(
        num_nodes=4,
        num_slots=8,
        slot_duration_s=10.0,
        metadata_dir=ROOT / "data/raw/cloudsen12_v1/metadata",
        base_source_rate_rps=0.6,
    )
    arrivals = generate_request_trace(
        snaps,
        seed=5,
        burst_windows=((30.0, 60.0, 2.5, "S1"),),
    )
    init_dep = {("S4", s): 1 for s in SERVICES}
    init_dep[("S3", "D")] = 1
    init_dep[("S3", "H")] = 1

    predictor = OrbitBusinessPredictor(
        snaps, config=PredictorConfig(horizon_slots=3, seed=5), planned_rate_scale=1.0
    )
    controllers = {
        "Full-Two-Scale": DualTimescaleMPCController(
            predictor, config=MPCConfig(horizon_slots=3, beam_width=3, seed=5)
        ),
        "SC-LG": SCLGController(seed=5),
        "Dyna-Q-PMM": DynaQPMMController(seed=5),
        "SADP-Chain": SADPChainController(),
        "Hold": HoldController(),
        "Reactive": ReactiveThresholdController(),
    }
    for name, ctrl in controllers.items():
        sim = DiscreteEventSimulator(
            hw,
            snaps,
            init_dep,
            config=DESConfig(seed=5, control_period_s=10.0, min_dwell_time_s=10.0),
            slow_controller=ctrl,
        )
        res = sim.run(arrivals)
        assert res.total_generated > 0, name
        assert res.completion_rate > 0.5, name
        assert res.resource_violations == 0, name
        assert res.power_violations == 0, name
