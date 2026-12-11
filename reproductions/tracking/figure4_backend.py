"""Run the released Fig. 4 analysis with its original or native ring and cue."""
from importlib import import_module
from pathlib import Path
import sys
from unittest.mock import patch


# Only the trajectory loop header changes in the in-memory CANNs version.
# Match the zero start explicitly: the released script uses z=-π at t=0.
_RELEASED_LOOP = """start = 0

for t in range(int(T/dt)):
    z = start + v*t*dt
    z = z%(2*np.pi) - np.pi + start"""
_AGENT_LOOP = """start = 0
_figure4_cue = _figure4_positions(v, dt)

for t in range(int(T/dt)):
    z = next(_figure4_cue)"""


def run_figure4(script, source, backend):
    namespace = {"__name__": "__main__", "__file__": str(script)}
    if backend == "numpy":
        exec(compile(source, str(script), "exec"), namespace)
    elif backend == "canns":
        if _RELEASED_LOOP not in source:
            raise ValueError("Expected the released Figure 4 trajectory loop")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
        from elife_canns import Figure4Ring
        from linear_task import figure4_positions

        namespace["_figure4_positions"] = figure4_positions
        source = source.replace(_RELEASED_LOOP, _AGENT_LOOP)
        module = import_module("CANN_mod.CANN_1D.CANN_1D")
        with patch.object(module, "CANN_1D", Figure4Ring):
            exec(compile(source, str(script), "exec"), namespace)
    else:
        raise ValueError(f"Unknown backend: {backend}")
    return namespace
