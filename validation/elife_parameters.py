"""Read the five eLife protocol configurations from their production entry points."""

import argparse
import json
import sys
from inspect import signature
from pathlib import Path
from unittest.mock import patch

TABLE = Path(__file__).resolve().with_name("parameters.json")
REPRO = TABLE.parents[1] / "reproductions"
sys.path[:0] = [str(REPRO / part) for part in ("tracking", "tmaze", "core")]

import alpha_slice
import alternation
import elife_canns
import elife_linear
import figure4_backend as f4
import phase_spike_counts


class ConfigurationCaptured(Exception):
    """End a figure call at its integration boundary, before simulation or file I/O."""


def call_arguments(module, name, invoke):
    sig = signature(getattr(module, name))

    def capture(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        raise ConfigurationCaptured(bound.arguments)

    with patch.object(module, name, capture):
        try:
            invoke()
        except ConfigurationCaptured as captured:
            return captured.args[0]
    raise RuntimeError(f"Entry point did not call {module.__name__}.{name}")


def linear_parameters(figure):
    args = call_arguments(elife_linear, "integrate", lambda: figure(None, "canns"))
    model = call_arguments(
        elife_canns, "TrackingRing", lambda: elife_linear.integrate(**args)
    )
    return {
        "tau_ms": model["tau"],
        "tau_v_ms": model["tau_v"],
        "dt_ms": model["dt"],
        "n": len(model["kernel"]),
        "a_rad": model["width"],
        "alpha": elife_linear.INPUT_AMPLITUDE,
        "mbar": args["mbar"],
        "relative_speed": elife_linear.RELATIVE_CUE_SPEED,
        "firing_gain": model["gain"],
    }


def parameters():
    with patch.object(sys, "argv", ["alternation.py"]):
        maze = call_arguments(alternation, "simulate", alternation.main)
    defaults = signature(alpha_slice.simulate).parameters
    return {
        "fig2f": linear_parameters(elife_linear.figure2),
        "fig3cde": linear_parameters(elife_linear.figure3),
        "fig2g_interactive": {
            "m": defaults["adaptation"].default,
            "alpha": list(defaults["alphas"].default),
            "speed_rad_ms": alpha_slice.SPEED,
        },
        "fig4gh": {
            "mbar": [f4.CONDITIONS[group] for group in ("bi", "uni")],
            "relative_speed": f4.SPEED / (f4.WIDTH / f4.TAU_V),
            "poisson_seed": phase_spike_counts.SEED,
            "laps": f4.LAPS,
            "phase_plot_shift_deg": f4.PHASE_SHIFT_BINS * f4.BIN_DEG,
        },
        "fig5": {
            "n_axis": alternation.N,
            "reference_grid": alternation.REF_GRID,
            "tau_s": alternation.TAU_SEC,
            "tau_v_model": alternation.TAU_V,
            "dt_model": alternation.DT,
            "m": maze["adaptation_strength"],
            "cue_y_rad": maze["cue_y"],
            "noise_sd": maze["noise_sd"],
            "seed": maze["seed"],
            "stem_speed_rad_per_model_unit": alternation.STEM_SPEED,
        },
    }


def differences(live, saved, path=""):
    if isinstance(live, dict) and isinstance(saved, dict):
        for key in sorted(live.keys() | saved.keys()):
            field = f"{path}.{key}" if path else key
            if key not in saved:
                yield f"{field}: missing from table"
            elif key not in live:
                yield f"{field}: unexpected in table"
            else:
                yield from differences(live[key], saved[key], field)
    elif isinstance(live, list) and isinstance(saved, list) and len(live) == len(saved):
        for index, (left, right) in enumerate(zip(live, saved, strict=True)):
            yield from differences(left, right, f"{path}[{index}]")
    elif live != saved or isinstance(live, bool) != isinstance(saved, bool):
        yield f"{path}: source={live!r}, table={saved!r}"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument(
        "--check",
        type=Path,
        default=TABLE,
        metavar="TABLE",
        help="Table to verify (default: sibling parameters.json)",
    )
    modes.add_argument(
        "--export",
        type=Path,
        metavar="NEW_FILE",
        help="Create a new JSON snapshot at this path",
    )
    args = cli.parse_args()
    live = parameters()
    if args.export is not None:
        payload = json.dumps(live, indent=2, allow_nan=False) + "\n"
        with args.export.open("x", encoding="utf-8") as stream:
            stream.write(payload)
        return 0
    saved = json.loads(args.check.read_text(encoding="utf-8"))
    errors = list(differences(live, saved))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(
        f"Verified {sum(map(len, live.values()))} fields across {len(live)} figure protocols."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
