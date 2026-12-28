"""Choice of device and precision, and the settings that make PyTorch reproducible."""

import os
from dataclasses import dataclass

# Read by CUDA when it is initialised, so this has to be set before the first GPU operation.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import psutil  # noqa: E402
import torch  # noqa: E402

PRECISIONS = {"single": torch.float32, "double": torch.float64}


@dataclass(frozen=True)
class Backend:
    """Where to compute (``device``) and with how many digits (``dtype``)."""

    device: torch.device
    dtype: torch.dtype

    @classmethod
    def create(cls, device: str = "auto", precision: str = "single") -> "Backend":
        """``device`` is "auto" (CUDA if available), "cpu", "cuda", "cuda:1", ..."""
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return cls(torch.device(device), PRECISIONS[precision])

    @property
    def description(self) -> str:
        if self.device.type == "cuda":
            return torch.cuda.get_device_name(self.device)
        return f"CPU ({torch.get_num_threads()} threads)"

    @property
    def free_memory(self) -> int:
        """Bytes that can still be allocated on the device."""
        if self.device.type == "cuda":
            unused = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
            return torch.cuda.mem_get_info(self.device)[0] + unused
        return psutil.virtual_memory().available

    def tensor(self, array, dtype: torch.dtype | None = None) -> torch.Tensor:
        return torch.as_tensor(array, dtype=dtype or self.dtype, device=self.device)
