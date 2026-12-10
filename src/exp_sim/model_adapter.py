from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt


class OfficialUNetMobV2:
    """Lazy adapter around the official CloudSEN12 model package.

    Importing this module does not require PyTorch. The optional model dependencies are
    loaded only when this class is instantiated.
    """

    def __init__(
        self,
        *,
        device: str = "cpu",
        weights_folder: Path = Path("weights/cloudsen12_models"),
        model_name: str = "UNetMobV2_V1",
    ) -> None:
        try:
            import torch
            from cloudsen12_models import cloudsen12
        except ImportError as error:
            raise RuntimeError(
                "official model dependencies are missing; run "
                "`uv sync --extra model --extra dev`"
            ) from error
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        self.device = torch.device(device)
        self.model_name = model_name
        self._torch = torch
        self._model: Any = cloudsen12.load_model_by_name(
            name=model_name,
            weights_folder=str(weights_folder),
            device=self.device,
        )

    def predict(self, image: npt.NDArray[np.float32]) -> npt.NDArray[np.uint8]:
        if image.shape[0] != 13:
            raise ValueError(f"UNetMobV2_V1 expects 13 bands, got {image.shape}")
        if image.dtype != np.float32:
            image = image.astype(np.float32)
        if image.min() < 0.0 or image.max() > 1.0:
            raise ValueError("official model input must be normalized to [0, 1]")
        with self._torch.inference_mode():
            result = self._model.predict(image)
            if self.device.type == "cuda":
                self._torch.cuda.synchronize(self.device)
        return np.asarray(result, dtype=np.uint8)

