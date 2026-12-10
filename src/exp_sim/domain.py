from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class IlluminationMode(StrEnum):
    REGULAR = "regular"
    LOW_SUN = "low_sun"


class TerrainClass(StrEnum):
    WATER = "water"
    COAST = "coast"
    DESERT = "desert"
    OTHER_LAND = "other_land"


class ServiceType(StrEnum):
    A = "A"
    B = "B"
    C = "C"
    D = "D"
    E = "E"
    F = "F"
    G = "G"
    H = "H"


TERRAIN_SERVICE = {
    TerrainClass.WATER: ServiceType.D,
    TerrainClass.COAST: ServiceType.E,
    TerrainClass.DESERT: ServiceType.F,
    TerrainClass.OTHER_LAND: ServiceType.G,
}


@dataclass(frozen=True, slots=True)
class RequestClass:
    illumination: IlluminationMode
    terrain: TerrainClass

    @property
    def key(self) -> str:
        return f"{self.illumination.value}__{self.terrain.value}"

    @property
    def service_chain(self) -> tuple[ServiceType, ...]:
        light_service = (
            ServiceType.B
            if self.illumination is IlluminationMode.REGULAR
            else ServiceType.C
        )
        return (ServiceType.A, light_service, TERRAIN_SERVICE[self.terrain], ServiceType.H)


@dataclass(frozen=True, slots=True)
class SampleRecord:
    sample_id: str
    solar_zenith_deg: float
    water_fraction: float
    bare_fraction: float
    source_uri: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def solar_elevation_deg(self) -> float:
        return 90.0 - self.solar_zenith_deg


@dataclass(slots=True)
class Request:
    request_id: str
    source_node: str
    request_class: RequestClass
    created_at_s: float
    sample_id: str
    current_stage: int = 0
    current_node: str | None = None
    completed_at_s: float | None = None

