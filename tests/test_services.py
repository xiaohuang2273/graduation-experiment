import numpy as np

from exp_sim.domain import IlluminationMode, RequestClass, TerrainClass
from exp_sim.pipeline import MicroservicePipeline
from exp_sim.services import (
    ServiceA,
    ServiceB,
    ServiceC,
    ServiceContext,
    ServiceH,
    TerrainInferenceService,
)


class FakeModel:
    def predict(self, image: np.ndarray) -> np.ndarray:
        assert image.dtype == np.float32
        return np.zeros(image.shape[1:], dtype=np.uint8)


def context(light: IlluminationMode, terrain: TerrainClass) -> ServiceContext:
    return ServiceContext(
        sample_id="sample",
        request_class=RequestClass(light, terrain),
        image=np.full((13, 8, 8), 2_000, dtype=np.uint16),
    )


def test_regular_pipeline_preserves_official_normalization() -> None:
    value = context(IlluminationMode.REGULAR, TerrainClass.WATER)
    value = ServiceA().run(value)
    value = ServiceB().run(value)
    assert np.allclose(value.image, 0.2)
    value = TerrainInferenceService(TerrainClass.WATER, FakeModel()).run(value)
    output = ServiceH().run(value)
    assert output["mask"].shape == (8, 8)
    assert output["request_class"] == "regular__water"


def test_low_sun_pipeline_adds_quality_without_changing_normalization() -> None:
    value = context(IlluminationMode.LOW_SUN, TerrainClass.DESERT)
    value = ServiceC().run(ServiceA().run(value))
    assert np.allclose(value.image, 0.2)
    assert np.isclose(value.quality["mean_reflectance"], 0.2)


def test_pipeline_reports_the_executed_service_chain() -> None:
    value = context(IlluminationMode.LOW_SUN, TerrainClass.DESERT)
    output = MicroservicePipeline(FakeModel()).run(value)
    assert output["service_chain"] == ["A", "C", "F", "H"]
