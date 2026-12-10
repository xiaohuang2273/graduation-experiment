from __future__ import annotations

import argparse
import json
from pathlib import Path

from .acceptance import validate_calibration_gate
from .benchmark import benchmark_official_pipeline
from .calibration import calibrate_executor_proxy
from .classification import choose_solar_elevation_threshold, stratified_sample
from .data_sources import fetch_cloudsen12_v1_metadata
from .envcheck import write_environment_report
from .execution import ModelSpec, p0_validation
from .io import read_metadata_csv, write_classified_csv
from .lifecycle import build_mapped_lifecycle_table, profile_lifecycle
from .link_validation import validate_links
from .metadata_analysis import write_metadata_summary
from .profiling import (
    build_mapped_capacity_table,
    profile_cloudsen12_steady_state,
    profile_steady_state,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="exp-sim")
    subparsers = parser.add_subparsers(dest="command", required=True)

    env_parser = subparsers.add_parser("env-check", help="inspect the experiment host")
    env_parser.add_argument("--output", type=Path)

    fetch_parser = subparsers.add_parser(
        "fetch-metadata", help="download pinned CloudSEN12 v1 metadata only"
    )
    fetch_parser.add_argument(
        "--destination", type=Path, default=Path("data/raw/cloudsen12_v1/metadata")
    )

    summary_parser = subparsers.add_parser(
        "summarize-metadata", help="summarize illumination and land-cover metadata"
    )
    summary_parser.add_argument(
        "--metadata", type=Path, default=Path("data/raw/cloudsen12_v1/metadata")
    )
    summary_parser.add_argument(
        "--output", type=Path, default=Path("artifacts/metadata_summary.json")
    )

    benchmark_parser = subparsers.add_parser(
        "benchmark-smoke", help="benchmark the official model on a synthetic tensor"
    )
    benchmark_parser.add_argument("--device", default="cuda")
    benchmark_parser.add_argument("--size", type=int, default=512)
    benchmark_parser.add_argument("--warmups", type=int, default=3)
    benchmark_parser.add_argument("--runs", type=int, default=10)
    benchmark_parser.add_argument(
        "--output", type=Path, default=Path("artifacts/benchmarks/a6000_smoke.json")
    )

    p0_parser = subparsers.add_parser(
        "validate-p0", help="validate all request paths and a cross-process reference chain"
    )
    p0_parser.add_argument("--output", type=Path, default=Path("artifacts/p0/deterministic"))
    p0_parser.add_argument("--size", type=int, default=32)
    p0_parser.add_argument(
        "--model", choices=("deterministic", "official"), default="deterministic"
    )
    p0_parser.add_argument("--device", default="cpu")

    p1_parser = subparsers.add_parser(
        "profile-p1", help="measure persistent-model stage latency and saturated throughput"
    )
    p1_parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p1_parser.add_argument("--size", type=int, default=512)
    p1_parser.add_argument("--warmups", type=int, default=5)
    p1_parser.add_argument("--runs", type=int, default=30)
    p1_parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    p1_parser.add_argument("--instances", type=int, nargs="+", default=[1, 2])
    p1_parser.add_argument("--requests-per-case", type=int, default=40)
    p1_parser.add_argument("--output", type=Path, required=True)

    p1_cloudsen = subparsers.add_parser(
        "profile-p1-cloudsen", help="measure persistent services on a pinned CloudSEN12 manifest"
    )
    p1_cloudsen.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p1_cloudsen.add_argument(
        "--dataset-root", type=Path, default=Path("data/raw/cloudsen12_v1/pixels")
    )
    p1_cloudsen.add_argument(
        "--manifest", type=Path, default=Path("data/processed/cloudsen12_val_manifest.csv")
    )
    p1_cloudsen.add_argument("--warmups", type=int, default=10)
    p1_cloudsen.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    p1_cloudsen.add_argument("--instances", type=int, nargs="+", default=[1, 2, 4])
    p1_cloudsen.add_argument("--requests-per-case", type=int, default=40)
    p1_cloudsen.add_argument("--output", type=Path, required=True)

    capacity_parser = subparsers.add_parser(
        "build-capacity-table", help="map measured host profiles to the four node types"
    )
    capacity_parser.add_argument("--gpu-profile", type=Path, required=True)
    capacity_parser.add_argument("--cpu-profile", type=Path, required=True)
    capacity_parser.add_argument("--nodes", type=Path, default=Path("configs/nodes.yaml"))
    capacity_parser.add_argument("--safety", type=float, default=0.70)
    capacity_parser.add_argument("--output", type=Path, required=True)

    lifecycle_parser = subparsers.add_parser(
        "profile-p2", help="measure model readiness, queue drain, migration bytes and GPU power"
    )
    lifecycle_parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    lifecycle_parser.add_argument(
        "--dataset-root", type=Path, default=Path("data/raw/cloudsen12_v1/pixels")
    )
    lifecycle_parser.add_argument(
        "--manifest", type=Path, default=Path("data/processed/cloudsen12_val_manifest.csv")
    )
    lifecycle_parser.add_argument("--weights", type=Path, default=Path("weights/cloudsen12_models"))
    lifecycle_parser.add_argument("--repeats", type=int, default=5)
    lifecycle_parser.add_argument("--backlogs", type=int, nargs="+", default=[0, 5, 20, 50])
    lifecycle_parser.add_argument("--power-seconds", type=float, default=3.0)
    lifecycle_parser.add_argument("--output", type=Path, required=True)

    lifecycle_map = subparsers.add_parser(
        "build-p2-table", help="map measured lifecycle profiles to the four simulated nodes"
    )
    lifecycle_map.add_argument("--gpu-profile", type=Path, required=True)
    lifecycle_map.add_argument("--cpu-profile", type=Path, required=True)
    lifecycle_map.add_argument("--nodes", type=Path, default=Path("configs/nodes.yaml"))
    lifecycle_map.add_argument("--output", type=Path, required=True)

    p3_parser = subparsers.add_parser(
        "validate-p3", help="calibrate controlled links and emit replayable transfer events"
    )
    p3_parser.add_argument("--repeats", type=int, default=3)
    p3_parser.add_argument("--calibration-bytes", type=int, default=256 * 1024)
    p3_parser.add_argument("--output", type=Path, default=Path("artifacts/p3/summary.json"))
    p3_parser.add_argument(
        "--events", type=Path, default=Path("artifacts/p3/transfer_events.jsonl")
    )

    p4_parser = subparsers.add_parser(
        "calibrate-p4", help="calibrate the S4 executor proxy on an independent sample split"
    )
    p4_parser.add_argument(
        "--profile", type=Path, default=Path("artifacts/p1/s4_gpu_cloudsen12.json")
    )
    p4_parser.add_argument("--arrival-interval-ms", type=float, default=25.0)
    p4_parser.add_argument("--output", type=Path, default=Path("artifacts/p4/calibration.json"))

    gate = subparsers.add_parser(
        "validate-calibration", help="validate and freeze P1-P4 inputs before formal experiments"
    )
    gate.add_argument(
        "--manifest-summary",
        type=Path,
        default=Path("data/processed/cloudsen12_val_manifest.json"),
    )
    gate.add_argument(
        "--gpu-profile", type=Path, default=Path("artifacts/p1/s4_gpu_cloudsen12.json")
    )
    gate.add_argument(
        "--cpu-profile", type=Path, default=Path("artifacts/p1/host_cpu_cloudsen12.json")
    )
    gate.add_argument(
        "--capacity", type=Path, default=Path("artifacts/p1/capacity_cloudsen12.json")
    )
    gate.add_argument("--lifecycle", type=Path, default=Path("artifacts/p2/lifecycle_mapped.json"))
    gate.add_argument("--links", type=Path, default=Path("artifacts/p3/summary.json"))
    gate.add_argument("--proxy", type=Path, default=Path("artifacts/p4/calibration.json"))
    gate.add_argument("--output", type=Path, default=Path("artifacts/calibration_acceptance.json"))

    classify = subparsers.add_parser("classify-metadata", help="classify CloudSEN12 metadata")
    classify.add_argument("input", type=Path)
    classify.add_argument("output", type=Path)
    classify.add_argument("--threshold", type=float)

    sample = subparsers.add_parser("sample-manifest", help="create a stratified manifest")
    sample.add_argument("input", type=Path)
    sample.add_argument("output", type=Path)
    sample.add_argument("--threshold", type=float)
    sample.add_argument("--per-class", type=int, default=80)
    sample.add_argument("--seed", type=int, default=20261208)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "env-check":
        print(json.dumps(write_environment_report(args.output), ensure_ascii=False, indent=2))
        return
    if args.command == "fetch-metadata":
        print(
            json.dumps(fetch_cloudsen12_v1_metadata(args.destination), ensure_ascii=False, indent=2)
        )
        return
    if args.command == "summarize-metadata":
        print(
            json.dumps(
                write_metadata_summary(args.metadata, args.output), ensure_ascii=False, indent=2
            )
        )
        return
    if args.command == "benchmark-smoke":
        print(
            json.dumps(
                benchmark_official_pipeline(
                    device=args.device,
                    image_size=args.size,
                    warmup_runs=args.warmups,
                    measured_runs=args.runs,
                    output=args.output,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.command == "validate-p0":
        print(
            json.dumps(
                p0_validation(
                    output_directory=args.output,
                    image_size=args.size,
                    model_spec=ModelSpec(kind=args.model, device=args.device),
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.command == "profile-p1":
        print(
            json.dumps(
                profile_steady_state(
                    device=args.device,
                    image_size=args.size,
                    warmup_runs=args.warmups,
                    measured_runs=args.runs,
                    concurrency_levels=args.concurrency,
                    instance_counts=args.instances,
                    requests_per_case=args.requests_per_case,
                    output=args.output,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.command == "profile-p1-cloudsen":
        print(
            json.dumps(
                profile_cloudsen12_steady_state(
                    device=args.device,
                    dataset_root=args.dataset_root,
                    manifest_path=args.manifest,
                    warmup_runs=args.warmups,
                    concurrency_levels=args.concurrency,
                    instance_counts=args.instances,
                    requests_per_case=args.requests_per_case,
                    output=args.output,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.command == "build-capacity-table":
        print(
            json.dumps(
                build_mapped_capacity_table(
                    gpu_profile_path=args.gpu_profile,
                    cpu_profile_path=args.cpu_profile,
                    nodes_path=args.nodes,
                    output=args.output,
                    safety_utilization=args.safety,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.command == "profile-p2":
        print(
            json.dumps(
                profile_lifecycle(
                    device=args.device,
                    dataset_root=args.dataset_root,
                    manifest_path=args.manifest,
                    weights_folder=args.weights,
                    repeats=args.repeats,
                    backlogs=tuple(args.backlogs),
                    power_duration_s=args.power_seconds,
                    output=args.output,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.command == "build-p2-table":
        print(
            json.dumps(
                build_mapped_lifecycle_table(
                    gpu_path=args.gpu_profile,
                    cpu_path=args.cpu_profile,
                    nodes_path=args.nodes,
                    output=args.output,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.command == "validate-p3":
        print(
            json.dumps(
                validate_links(
                    calibration_payload_bytes=args.calibration_bytes,
                    repeats=args.repeats,
                    output=args.output,
                    events_output=args.events,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.command == "calibrate-p4":
        print(
            json.dumps(
                calibrate_executor_proxy(
                    profile_path=args.profile,
                    arrival_interval_ms=args.arrival_interval_ms,
                    output=args.output,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.command == "validate-calibration":
        print(
            json.dumps(
                validate_calibration_gate(
                    manifest_summary=args.manifest_summary,
                    gpu_profile=args.gpu_profile,
                    cpu_profile=args.cpu_profile,
                    capacity_table=args.capacity,
                    lifecycle_table=args.lifecycle,
                    link_summary=args.links,
                    proxy_calibration=args.proxy,
                    output=args.output,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    records = read_metadata_csv(args.input)
    threshold = args.threshold
    if threshold is None:
        threshold = choose_solar_elevation_threshold(records)
    if args.command == "sample-manifest":
        records = stratified_sample(
            records,
            threshold_deg=threshold,
            target_per_class=args.per_class,
            seed=args.seed,
        )
    write_classified_csv(args.output, records, threshold)
    print(json.dumps({"records": len(records), "threshold_deg": threshold}, ensure_ascii=False))


if __name__ == "__main__":
    main()
