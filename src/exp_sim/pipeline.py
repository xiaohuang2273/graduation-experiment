from __future__ import annotations

from .domain import TERRAIN_SERVICE, IlluminationMode, ServiceType, TerrainClass
from .services import (
    CloudModel,
    ServiceA,
    ServiceB,
    ServiceC,
    ServiceContext,
    ServiceH,
    TerrainInferenceService,
)


class MicroservicePipeline:
    """Execute one request while keeping each A-H service independently addressable."""

    def __init__(self, model: CloudModel) -> None:
        self.a = ServiceA()
        self.light_services = {
            IlluminationMode.REGULAR: ServiceB(),
            IlluminationMode.LOW_SUN: ServiceC(),
        }
        self.terrain_services = {
            terrain: TerrainInferenceService(terrain, model) for terrain in TerrainClass
        }
        self.h = ServiceH()

    def run(self, context: ServiceContext) -> dict[str, object]:
        expected_chain = context.request_class.service_chain
        context = self.a.run(context)
        context = self.light_services[context.request_class.illumination].run(context)
        context = self.terrain_services[context.request_class.terrain].run(context)
        result = self.h.run(context)
        result["service_chain"] = [service.value for service in expected_chain]
        return result

    @staticmethod
    def terrain_service_type(terrain: TerrainClass) -> ServiceType:
        return TERRAIN_SERVICE[terrain]

