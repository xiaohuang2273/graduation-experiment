import json

import numpy as np

from exp_sim.domain import IlluminationMode, RequestClass, ServiceType, TerrainClass
from exp_sim.execution import execute_cross_process, execute_single_process, p0_validation
from exp_sim.services import ServiceContext


def make_context(light: IlluminationMode, terrain: TerrainClass) -> ServiceContext:
    image = np.arange(13 * 8 * 8, dtype=np.uint16).reshape(13, 8, 8) * 10
    return ServiceContext(
        sample_id=f"{light.value}-{terrain.value}",
        request_class=RequestClass(light, terrain),
        image=image,
    )


def test_single_process_covers_all_eight_paths_and_returns_to_source() -> None:
    chains = set()
    for light in IlluminationMode:
        for terrain in TerrainClass:
            result = execute_single_process(make_context(light, terrain), request_id="fixed")
            chains.add(result.service_chain)
            assert result.events[0].event == "request_created"
            assert result.events[-1].event == "returned_to_source"
            assert result.events[-1].output_sha256 == result.mask_sha256
    assert len(chains) == 8


def test_cross_process_reference_matches_single_process() -> None:
    nodes = {
        ServiceType.A: "S1",
        ServiceType.C: "S2",
        ServiceType.E: "S4",
        ServiceType.H: "S1",
    }
    single = execute_single_process(
        make_context(IlluminationMode.LOW_SUN, TerrainClass.COAST),
        stage_nodes=nodes,
        request_id="single",
    )
    cross = execute_cross_process(
        make_context(IlluminationMode.LOW_SUN, TerrainClass.COAST),
        stage_nodes=nodes,
        request_id="cross",
    )
    assert single.mask_sha256 == cross.mask_sha256
    assert cross.service_chain == ("A", "C", "E", "H")
    assert {event.process_id for event in cross.events if event.event == "stage_started"}.__len__() == 4


def test_p0_validation_writes_replayable_jsonl(tmp_path) -> None:
    summary = p0_validation(output_directory=tmp_path, image_size=8)
    assert summary["all_eight_paths_passed"] is True
    assert summary["reference_mask_equal"] is True
    assert summary["reference_handoff_hashes_match"] is True
    events = [json.loads(line) for line in (tmp_path / "reference_cross_events.jsonl").read_text().splitlines()]
    assert [event["service"] for event in events if event["event"] == "stage_finished"] == [
        "A",
        "C",
        "E",
        "H",
    ]
