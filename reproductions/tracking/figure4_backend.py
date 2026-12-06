"""Select the integrator while running the released Fig. 4 classification unchanged."""
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
import sys
from unittest.mock import patch


@contextmanager
def figure4_backend(backend):
    if backend == "numpy":
        yield
    elif backend == "canns":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
        from elife_canns import Figure4Ring
        module = import_module("CANN_mod.CANN_1D.CANN_1D")
        with patch.object(module, "CANN_1D", Figure4Ring):
            yield
    else:
        raise ValueError(f"Unknown backend: {backend}")
