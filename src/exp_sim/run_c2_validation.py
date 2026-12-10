from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .cloudsen_data import CloudSEN12Memmap
from .des import (
    DESConfig,
    DiscreteEventSimulator,
    RequestArrival,
    SERVICES,
    generate_request_trace,
    load_hardware_specs,
)
from .domain import IlluminationMode, RequestClass, TerrainClass
from .execution import ModelSpec
from .formal_dynamic import (
    DualTimescaleMPCController,
    HoldController,
    MPCConfig,
    OrbitBusinessPredictor,
    PredictorConfig,
    SCLGController,
)
from .formal_static.baselines import solve_lp_relax_round, solve_modpg
from .formal_static.model import FormalProfile, FormalScenario, FormalStaticConfig
from .formal_static.solver import SearchParameters, solve_pa_mip
from .orbit import LinkBudgetModel, OutageWindow, generate_orbit_trajectory
from .prototype import (
    PrototypeLinkProfile,
    run_socket_prototype_trace,
    validate_prototype_against_des,
)
from .services import ServiceContext

ROOT = Path(__file__).resolve().parents[2]


def _class_from_key(key: str) -> RequestClass:
    light_s, terr_s = key.split("__", maxsplit=1)
    return RequestClass(IlluminationMode(light_s), TerrainClass(terr_s))


def run_c2_real_tcp_prototype(
    *,
    output_dir: Path,
    samples_per_class: int = 2,
    bandwidth_mbps: float = 200.0,
    propagation_ms: float = 15.0,
    arrival_interval_s: float = 0.65,
) -> dict[str, Any]:
    """Run real CloudSEN12 512x512 tensors + official UNetMobV2_V1 across 4 TCP worker processes."""
    dataset = CloudSEN12Memmap(ROOT / "data/raw/cloudsen12_v1/pixels", "val")
    manifest_rows = list(
        csv.DictReader((ROOT / "data/processed/cloudsen12_val_manifest.csv").open(encoding="utf-8"))
    )
    by_class: dict[str, list[dict[str, str]]] = {}
    for row in manifest_rows:
        by_class.setdefault(row["request_class"], []).append(row)

    # Pick real CloudSEN12 samples across all 8 classes, rotating source nodes S1..S4
    selected: list[tuple[RequestArrival, ServiceContext, tuple[str, str, str, str]]] = []
    sources = ("S1", "S2", "S3", "S4")
    idx = 0
    for ckey in sorted(by_class):
        req_cls = _class_from_key(ckey)
        for sample_row in by_class[ckey][:samples_per_class]:
            src = sources[idx % 4]
            # Realistic cross-satellite 4-stage execution path:
            # A on source, B/C on S2/S3, D-G on S4 (A6000 GPU), H on S4 (colocated with D-G!) -> return mask to src
            bc_node = "S2" if req_cls.illumination is IlluminationMode.REGULAR else "S3"
            path = (src, bc_node, "S4", "S4")
            raw_img = dataset.image(int(sample_row["row_index"]))
            arr = RequestArrival(
                request_id=f"c2_req_{idx:03d}",
                source_node=src,
                class_key=ckey,
                arrival_time_s=idx * arrival_interval_s,
                sample_id=sample_row["sample_id"],
            )
            ctx = ServiceContext(
                sample_id=sample_row["sample_id"],
                request_class=req_cls,
                image=raw_img,
            )
            selected.append((arr, ctx, path))
            idx += 1

    model_specs = {
        "S1": ModelSpec(kind="official", device="cpu", weights_folder=str(ROOT / "weights/cloudsen12_models")),
        "S2": ModelSpec(kind="official", device="cpu", weights_folder=str(ROOT / "weights/cloudsen12_models")),
        "S3": ModelSpec(kind="official", device="cuda", weights_folder=str(ROOT / "weights/cloudsen12_models")),
        "S4": ModelSpec(kind="official", device="cuda", weights_folder=str(ROOT / "weights/cloudsen12_models")),
    }
    proto_run = run_socket_prototype_trace(
        selected,
        model_specs=model_specs,
        cpu_threads_by_node={"S1": 2, "S2": 4, "S3": 4, "S4": 6},
        link_profile=PrototypeLinkProfile(
            bandwidth_mbps=bandwidth_mbps, propagation_ms=propagation_ms
        ),
    )

    hw = load_hardware_specs(
        capacity_path=ROOT / "artifacts/p1/capacity_cloudsen12.json",
        lifecycle_path=ROOT / "artifacts/p2/lifecycle_mapped.json",
        nodes_path=ROOT / "configs/nodes.yaml",
        formal_ch3_path=ROOT / "configs/formal_ch3.yaml",
    )
    alignment = validate_prototype_against_des(
        proto_run,
        hardware=hw,
        output=output_dir / "c2_prototype_vs_des.json",
    )

    # Also save per-request trace CSV (without bulky raw events) for thesis plotting
    csv_path = output_dir / "c2_per_request.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "request_id",
                "source_node",
                "class_key",
                "arrival_rel_s",
                "completed_rel_s",
                "proto_e2e_ms",
                "mask_sha256",
            ],
        )
        writer.writeheader()
        for row in proto_run["per_request"]:
            writer.writerow(
                {
                    "request_id": row["request_id"],
                    "source_node": row["source_node"],
                    "class_key": row["class_key"],
                    "arrival_rel_s": row["arrival_rel_s"],
                    "completed_rel_s": row["completed_rel_s"],
                    "proto_e2e_ms": row["end_to_end_ms"],
                    "mask_sha256": row["mask_sha256"],
                }
            )
    return alignment


def run_c2_mapped_sensitivity(output_dir: Path, repetitions: int = 5) -> list[dict[str, Any]]:
    """C2 Part 2: Low / Nominal / High S1-S3 mapped-node rate-multiplier sensitivity."""
    tiers = {
        "low": {"S1": 0.25 / 0.35, "S2": 0.75 / 1.00, "S3": 0.15 / 0.25, "S4": 1.0},
        "nominal": {"S1": 1.0, "S2": 1.0, "S3": 1.0, "S4": 1.0},
        "high": {"S1": 0.50 / 0.35, "S2": 1.25 / 1.00, "S3": 0.35 / 0.25, "S4": 1.0},
    }
    profile = FormalProfile.load(
        ROOT / "artifacts/p1/capacity_cloudsen12.json",
        ROOT / "configs/nodes.yaml",
        ROOT / "configs/formal_ch3.yaml",
    )
    snaps = generate_orbit_trajectory(
        num_nodes=4,
        num_slots=16,
        slot_duration_s=10.0,
        link_budget=LinkBudgetModel(
            peak_bandwidth_mbps=140.0,
            min_bandwidth_mbps=40.0,
            acm_tiers_mbps=(40.0, 60.0, 80.0, 100.0, 120.0, 140.0),
        ),
        outages=(OutageWindow("S1", "S4", start_s=40.0, end_s=120.0),),
        metadata_dir=ROOT / "data/raw/cloudsen12_v1/metadata",
        base_source_rate_rps=2.2,
    )
    snap0 = snaps[3]
    rows: list[dict[str, Any]] = []
    params = SearchParameters(iterations=25, evaluation_budget=150, chunks_per_demand=2, maximum_paths=16)

    for tier_name, mults in tiers.items():
        cap_tuple = (mults["S1"], mults["S2"], mults["S3"], mults["S4"])
        sc = FormalScenario(
            f"c2_sens_{tier_name}",
            "mapped_tier",
            {"low": 0.0, "nominal": 1.0, "high": 2.0}[tier_name],
            (1.5,) * 4,
            tuple(snap0.source_class_probabilities[n] for n in snap0.nodes),
            capacity_multiplier=cap_tuple,
            network_snapshot=snap0,
        )
        pa = solve_pa_mip(sc, profile, FormalStaticConfig(), seed=0, parameters=params)
        modpg = solve_modpg(sc, profile, parameters=params)
        lp = solve_lp_relax_round(sc, profile, seed=0, rounding_trials=20, parameters=params)

        hw = load_hardware_specs(rate_multiplier_override=mults, battery_scale=0.15)
        init_dep = {("S4", s): 1 for s in SERVICES}
        mpc_stays, sclg_stays, hold_stays = [], [], []
        for seed in range(repetitions):
            arrivals = generate_request_trace(
                snaps,
                seed=seed,
                burst_windows=((30.0, 130.0, 2.4, "S1"), (60.0, 140.0, 2.0, "S2")),
            )
            pred = OrbitBusinessPredictor(snaps, config=PredictorConfig(horizon_slots=4, seed=seed))
            mpc_ctrl = DualTimescaleMPCController(
                pred, config=MPCConfig(horizon_slots=4, beam_width=4, max_actions_per_period=4, seed=seed)
            )
            r_mpc = DiscreteEventSimulator(
                hw, snaps, init_dep, config=DESConfig(seed=seed, control_period_s=10.0, max_actions_per_period=4), slow_controller=mpc_ctrl
            ).run(arrivals)
            r_sclg = DiscreteEventSimulator(
                hw, snaps, init_dep, config=DESConfig(seed=seed, control_period_s=10.0, max_actions_per_period=4), slow_controller=SCLGController(seed=seed)
            ).run(arrivals)
            r_hold = DiscreteEventSimulator(
                hw, snaps, init_dep, config=DESConfig(seed=seed, control_period_s=10.0, max_actions_per_period=4), slow_controller=HoldController()
            ).run(arrivals)
            mpc_stays.append(r_mpc.cumulative_stay_request_s)
            sclg_stays.append(r_sclg.cumulative_stay_request_s)
            hold_stays.append(r_hold.cumulative_stay_request_s)

        rows.append(
            {
                "tier": tier_name,
                "static_pa_mip_ms": pa.mean_latency_ms,
                "static_pa_mip_inst": pa.instance_count,
                "static_modpg_ms": modpg.mean_latency_ms,
                "static_lp_round_ms": lp.mean_latency_ms,
                "static_lp_round_inst": lp.instance_count,
                "dyn_mpc_stay_mean": float(np.mean(mpc_stays)),
                "dyn_sclg_stay_mean": float(np.mean(sclg_stays)),
                "dyn_hold_stay_mean": float(np.mean(hold_stays)),
            }
        )

    csv_path = output_dir / "c2_mapped_sensitivity.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    out = ROOT / "artifacts/formal/chapter5_c2"
    out.mkdir(parents=True, exist_ok=True)
    alignment = run_c2_real_tcp_prototype(output_dir=out, samples_per_class=2)
    print("C2 Real A6000 4-Process TCP Prototype vs DES:")
    print(json.dumps(alignment, indent=2, ensure_ascii=False))
    sens = run_c2_mapped_sensitivity(output_dir=out, repetitions=5)
    print("C2 Mapped-Node Sensitivity (Low / Nominal / High):")
    for row in sens:
        print(row)


if __name__ == "__main__":
    main()
