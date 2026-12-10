from pathlib import Path

import numpy as np

from exp_sim.des import RequestArrival, load_hardware_specs
from exp_sim.domain import IlluminationMode, RequestClass, TerrainClass
from exp_sim.execution import ModelSpec
from exp_sim.prototype import (
    PrototypeLinkProfile,
    run_socket_prototype_trace,
    validate_prototype_against_des,
)
from exp_sim.services import ServiceContext

ROOT = Path(__file__).resolve().parents[1]


def test_real_tcp_four_process_prototype_and_des_alignment() -> None:
    rng = np.random.default_rng(123)
    raw = rng.integers(0, 10_000, size=(13, 32, 32), dtype=np.uint16)
    req_class = RequestClass(IlluminationMode.LOW_SUN, TerrainClass.COAST)

    trace = []
    for idx in range(3):
        arr = RequestArrival(
            request_id=f"proto_{idx}",
            source_node="S1",
            class_key=req_class.key,
            arrival_time_s=idx * 0.08,
        )
        ctx = ServiceContext(sample_id=f"sample_{idx}", request_class=req_class, image=raw.copy())
        trace.append((arr, ctx, ("S1", "S2", "S4", "S1")))

    proto_run = run_socket_prototype_trace(
        trace,
        model_specs={n: ModelSpec(kind="deterministic", device="cpu") for n in ("S1", "S2", "S3", "S4")},
        link_profile=PrototypeLinkProfile(bandwidth_mbps=200.0, propagation_ms=5.0),
    )
    assert len(proto_run["per_request"]) == 3
    hashes = {r["mask_sha256"] for r in proto_run["per_request"]}
    assert len(hashes) == 1  # Identical inputs produce identical mask SHA-256 across TCP processes!

    hw = load_hardware_specs(
        capacity_path=ROOT / "artifacts/p1/capacity_cloudsen12.json",
        lifecycle_path=ROOT / "artifacts/p2/lifecycle_mapped.json",
        nodes_path=ROOT / "configs/nodes.yaml",
        formal_ch3_path=ROOT / "configs/formal_ch3.yaml",
    )
    summary = validate_prototype_against_des(proto_run, hardware=hw)
    assert summary["request_count"] == 3
    assert summary["all_masks_valid"] is True
    assert summary["prototype_mean_e2e_ms"] > 0.0
    assert summary["des_mean_e2e_ms"] > 0.0
