import gc
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def isolate_cli_backend_flags(monkeypatch):
    # train.py / validate.py enable TF32 and cudnn.benchmark globally when CUDA is available. Give them
    # stand-ins so in-process CLI runs don't leak into other tests (or trip disable_global_flags).
    monkeypatch.setattr(torch.backends.cuda, 'matmul', SimpleNamespace(allow_tf32=False))
    monkeypatch.setattr(torch.backends, 'cudnn', SimpleNamespace(benchmark=False))


@pytest.fixture
def collect_dali_pipelines():
    # A called DALI Compose leaves its pipeline in a reference cycle. Free it while its threads exist: the garbage
    # collector of a forked DataLoader worker, of a later test too, would run its __del__, which hangs in the child.
    yield
    gc.collect()
