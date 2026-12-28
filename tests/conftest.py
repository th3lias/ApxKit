import pytest
import torch

from apxkit.backend import Backend

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


@pytest.fixture(params=DEVICES)
def device(request) -> str:
    return request.param


@pytest.fixture(params=[(d, p) for d in DEVICES for p in ("single", "double")], ids="-".join)
def backend(request) -> Backend:
    """All combinations of the available devices with both precisions."""
    return Backend.create(*request.param)
