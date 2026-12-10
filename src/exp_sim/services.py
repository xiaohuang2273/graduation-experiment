from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from .domain import RequestClass, TerrainClass

FloatArray = npt.NDArray[np.float32]
MaskArray = npt.NDArray[np.integer[Any]]


class CloudModel(Protocol):
    def predict(self, image: FloatArray) -> MaskArray: ...


@dataclass(slots=True)
class ServiceContext:
    sample_id: str
    request_class: RequestClass
    image: npt.NDArray[Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    quality: dict[str, float] = field(default_factory=dict)
    mask: MaskArray | None = None


class ServiceA:
    """Validate and standardize the raw 13-band L1C tensor."""

    def run(self, context: ServiceContext) -> ServiceContext:
        image = np.asarray(context.image)
        if image.ndim != 3 or image.shape[0] != 13:
            raise ValueError(f"expected image shape (13, H, W), got {image.shape}")
        if not np.isfinite(image).all():
            raise ValueError("input contains NaN or infinite values")
        context.image = np.ascontiguousarray(image)
        return context


class ServiceB:
    """Regular-illumination official reflectance normalization."""

    def run(self, context: ServiceContext) -> ServiceContext:
        if context.request_class.illumination.value != "regular":
            raise ValueError("service B only accepts regular-illumination requests")
        context.image = np.clip(context.image.astype(np.float32) / 10_000.0, 0.0, 1.0)
        return context


class ServiceC:
    """Low-sun normalization plus non-invasive quality assessment."""

    def run(self, context: ServiceContext) -> ServiceContext:
        if context.request_class.illumination.value != "low_sun":
            raise ValueError("service C only accepts low-sun requests")
        image = np.clip(context.image.astype(np.float32) / 10_000.0, 0.0, 1.0)
        context.image = image
        context.quality.update(
            dark_fraction=float(np.mean(image < 0.02)),
            saturated_fraction=float(np.mean(image >= 1.0)),
            mean_reflectance=float(np.mean(image)),
        )
        return context


class TerrainInferenceService:
    """One independently deployable terrain service using the shared official model."""

    def __init__(self, terrain: TerrainClass, model: CloudModel) -> None:
        self.terrain = terrain
        self.model = model

    def run(self, context: ServiceContext) -> ServiceContext:
        if context.request_class.terrain is not self.terrain:
            raise ValueError(
                f"service for {self.terrain.value} cannot process "
                f"{context.request_class.terrain.value}"
            )
        context.mask = np.asarray(self.model.predict(np.asarray(context.image, dtype=np.float32)))
        return context


class ServiceH:
    """Validate and package the final four-class cloud mask."""

    def run(self, context: ServiceContext) -> dict[str, Any]:
        if context.mask is None:
            raise ValueError("cloud mask is missing")
        mask = np.asarray(context.mask)
        if mask.ndim != 2:
            raise ValueError(f"expected a 2-D mask, got {mask.shape}")
        classes = set(np.unique(mask).tolist())
        if not classes.issubset({0, 1, 2, 3}):
            raise ValueError(f"unexpected mask classes: {sorted(classes)}")
        return {
            "sample_id": context.sample_id,
            "request_class": context.request_class.key,
            "mask": mask.astype(np.uint8, copy=False),
            "quality": dict(context.quality),
        }

