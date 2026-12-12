"""Check the saved protocol table and demonstrate live, figure-specific readouts."""

import json

import elife_parameters as audit


def test_saved_figure_parameters():
    assert not list(
        audit.differences(audit.parameters(), json.loads(audit.TABLE.read_text()))
    )


def test_caller_and_derived_display_values_follow_runtime(monkeypatch):
    def altered_figure(out, backend):
        return audit.elife_linear.integrate(123, 2, backend=backend)

    monkeypatch.setattr(audit.elife_linear, "figure2", altered_figure)
    monkeypatch.setattr(audit.f4, "PHASE_SHIFT_BINS", audit.f4.PHASE_SHIFT_BINS + 2)
    values = audit.parameters()
    assert values["fig2f"]["mbar"] == 123
    assert values["fig2f"]["firing_gain"] == 2
    assert values["fig3cde"]["mbar"] != 123
    assert (
        values["fig4gh"]["phase_plot_shift_deg"]
        == audit.f4.PHASE_SHIFT_BINS * audit.f4.BIN_DEG
    )


def test_reports_drift_in_alpha_order(tmp_path, monkeypatch, capsys):
    saved = audit.parameters()
    saved["fig2g_interactive"]["alpha"].reverse()
    path = tmp_path / "altered.json"
    path.write_text(json.dumps(saved))
    monkeypatch.setattr(
        audit.sys, "argv", ["elife_parameters.py", "--check", str(path)]
    )
    assert audit.main() == 1
    assert "fig2g_interactive.alpha[0]" in capsys.readouterr().err
