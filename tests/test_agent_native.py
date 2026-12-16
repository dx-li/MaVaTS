"""Tests for agent-native discovery, result serialization, and CLI."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import mavats
from mavats import (
    MatrixFactorMonitor,
    MaVaTSResult,
    bootstrap_mar_forecast,
    conformal_forecast_intervals,
    describe_method,
    fit_envelope_mar,
    fit_mar,
    fit_matrix_garch,
    fit_projected_pca,
    list_methods,
    result_to_dict,
    result_to_json,
    select_mar_order,
    summarize_result,
)
from mavats.cli import main as cli_main
from mavats.simulation import simulate_factor, simulate_mar

ROOT = Path(__file__).resolve().parents[1]


def test_list_methods_filtering_and_json_serializability():
    all_methods = list_methods()
    assert len(all_methods) >= 40
    # Strictly RFC-8259 JSON serializable
    json.dumps(all_methods, allow_nan=False)

    ar = list_methods(task="autoregression")
    assert ar and all(m["task"] == "autoregression" for m in ar)
    assert any(m["name"] == "fit_mar" for m in ar)

    robust = list_methods(robust=True)
    assert robust and all(m["robust"] is True for m in robust)
    assert {"fit_huber_factor", "fit_ihr_factor", "fit_matrix_kendall"} <= {
        m["name"] for m in robust
    }

    tensor = list_methods(data_kind="tensor")
    assert tensor and all(
        m["data_kind"] in ("tensor", "matrix_or_tensor") for m in tensor
    )
    assert {"fit_tensor_ar", "fit_tensor_factor", "conformal_forecast_intervals"} <= {
        m["name"] for m in tensor
    }

    both = list_methods(data_kind="matrix_or_tensor")
    assert both and all(m["data_kind"] == "matrix_or_tensor" for m in both)

    with pytest.raises(ValueError, match="data_kind"):
        list_methods(data_kind="scalar")


def test_describe_method_matches_live_signatures_for_every_registered_method():
    for entry in list_methods():
        schema = describe_method(entry["name"])
        json.dumps(schema, allow_nan=False)
        assert schema["name"] == entry["name"]
        assert schema["equation"]
        assert schema["summary"]
        assert schema["citation_keys"]
        assert schema["signature"].startswith(entry["name"] + "(")
        param_names = {p["name"] for p in schema["parameters"]}
        for key_param in schema["key_parameters"]:
            assert key_param in param_names, (entry["name"], key_param)

    with pytest.raises(KeyError, match="Unknown MaVaTS method"):
        describe_method("does_not_exist")


def test_result_serialization_summaries_and_compact_repr():
    X_mar = simulate_mar(
        90, np.diag([0.5, 0.4]), np.diag([0.4, 0.3, 0.5]), random_state=11
    )
    mar_res = fit_mar(X_mar, method="als", max_iter=100)
    assert isinstance(mar_res, MaVaTSResult)

    compact = mar_res.to_dict(include_arrays=False)
    assert compact == result_to_dict(mar_res, include_arrays=False)
    assert compact["result_type"] == "MARResult"
    assert compact["converged"] is True
    assert isinstance(compact["spectral_radius"], float)
    assert compact["order"] == 1
    assert isinstance(compact["residuals"], dict)
    assert compact["residuals"]["shape"] == list(mar_res.residuals.shape)
    assert "frobenius_norm" in compact["residuals"]
    assert "min" in compact["residuals"] and "max" in compact["residuals"]

    full = mar_res.to_dict(include_arrays=True)
    assert isinstance(full["residuals"], list)
    assert len(full["residuals"]) == len(mar_res.residuals)

    # Strict JSON round-trip
    j_compact = mar_res.to_json(include_arrays=False)
    j_full = result_to_json(mar_res, include_arrays=True)
    assert json.loads(j_compact)["result_type"] == "MARResult"
    assert isinstance(json.loads(j_full)["residuals"], list)

    # Concise repr and summary do not dump raw matrices
    r_text = repr(mar_res)
    assert r_text.startswith("MARResult(")
    assert "\n" not in r_text
    assert len(r_text) < 400
    assert "ndarray(" in r_text

    s_text = mar_res.summary()
    assert s_text == summarize_result(mar_res)
    assert "MARResult" in s_text
    assert "spectral_radius" in s_text

    # Test several other result families
    fac_data = simulate_factor(60, shape=(6, 5), ranks=(2, 2), random_state=3)
    fac_res = fit_projected_pca(fac_data.observations, ranks=(2, 2))
    order_res = select_mar_order(X_mar, max_order=2, criterion="bic", max_iter=50)
    env_res = fit_envelope_mar(X_mar, envelope_dims=(1, 1), max_iter=30)
    conf_res = conformal_forecast_intervals(
        X_mar,
        fit_fn=lambda tr: fit_mar(tr, method="projection"),
        horizon=1,
        alpha=0.1,
        calibration_size=15,
        adaptive=True,
    )
    boot_res = bootstrap_mar_forecast(
        mar_res, X_mar, horizon=2, n_boot=20, random_state=5
    )
    garch_res = fit_matrix_garch(
        X_mar - X_mar.mean(axis=0), dynamics="diagonal", n_starts=1, max_iter=40
    )
    mon = MatrixFactorMonitor(
        fac_data.observations[:40],
        rank=2,
        projection_rank=2,
        horizon=10,
        random_state=0,
    )
    step_res = mon.update(fac_data.observations[40])

    for obj in (fac_res, order_res, env_res, conf_res, boot_res, garch_res, step_res):
        assert isinstance(obj, MaVaTSResult)
        d = obj.to_dict(include_arrays=False)
        parsed = json.loads(obj.to_json(include_arrays=False))
        assert parsed["result_type"] == type(obj).__name__
        assert d["result_type"] == type(obj).__name__
        assert len(repr(obj)) < 400
        assert "\n" not in repr(obj)
        assert type(obj).__name__ in obj.summary()

    # Nested summary includes selected_fit for selection wrappers
    assert "selected_fit:" in order_res.summary()


def test_cli_methods_describe_doctor(capsys):
    assert cli_main(["methods", "--task", "factor", "--robust", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out and all(m["task"] == "factor" and m["robust"] for m in out)

    assert cli_main(["methods", "--task", "volatility"]) == 0
    table = capsys.readouterr().out
    assert "fit_matrix_garch" in table

    assert cli_main(["describe", "fit_mar", "--json"]) == 0
    desc = json.loads(capsys.readouterr().out)
    assert desc["name"] == "fit_mar"
    assert desc["parameters"]

    assert cli_main(["describe", "fit_mar"]) == 0
    plain_desc = capsys.readouterr().out
    assert "fit_mar (mavats.autoregression.fit_mar)" in plain_desc

    assert cli_main(["describe", "not_a_real_method"]) == 2
    assert "Unknown MaVaTS method" in capsys.readouterr().err

    assert cli_main(["doctor", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["mavats_version"] == mavats.__version__
    assert doc["registered_methods"] == len(list_methods())
    assert doc["formal_modules"] == 4
    assert doc["formal_theorems"] == 51

    assert cli_main(["doctor"]) == 0
    assert f"MaVaTS {mavats.__version__}" in capsys.readouterr().out


def test_cli_fit_npy_npz_json_and_outputs(tmp_path, capsys):
    X = simulate_mar(80, np.diag([0.5, 0.4]), np.diag([0.4, 0.3, 0.5]), random_state=7)
    npy_path = tmp_path / "series.npy"
    np.save(npy_path, X)
    out_json = tmp_path / "fit.json"

    rc = cli_main(
        [
            "fit",
            "fit_mar",
            str(npy_path),
            "--params",
            '{"method": "als", "order": 1}',
            "--horizon",
            "3",
            "--output",
            str(out_json),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["method"] == "fit_mar"
    assert payload["input_shape"] == [80, 2, 3]
    assert payload["result"]["result_type"] == "MARResult"
    assert payload["result"]["converged"] is True
    assert payload["forecast"]["shape"] == [3, 2, 3]
    assert len(payload["forecast"]["values"]) == 3
    assert json.loads(out_json.read_text(encoding="utf-8")) == payload

    # .npz input with --key and .npz output
    fac_data = simulate_factor(50, shape=(5, 4), ranks=(2, 2), random_state=9)
    npz_path = tmp_path / "panel.npz"
    np.savez(npz_path, obs=fac_data.observations)
    out_npz = tmp_path / "fac_out.npz"
    rc = cli_main(
        [
            "fit",
            "fit_projected_pca",
            str(npz_path),
            "--key",
            "obs",
            "--params",
            '{"ranks": [2, 2]}',
            "--output",
            str(out_npz),
        ]
    )
    assert rc == 0
    text_out = capsys.readouterr().out
    assert "FactorResult" in text_out
    with np.load(out_npz, allow_pickle=False) as saved:
        assert "signal" in saved.files and "factors" in saved.files

    # .json input
    json_path = tmp_path / "series.json"
    json_path.write_text(
        json.dumps({"observations": X[:40].tolist()}), encoding="utf-8"
    )
    rc = cli_main(["fit", "fit_mar", str(json_path), "--json"])
    assert rc == 0
    j_payload = json.loads(capsys.readouterr().out)
    assert j_payload["input_shape"] == [40, 2, 3]


def test_cli_console_entrypoint_and_agent_docs():
    # Verify python -m mavats works end-to-end as a subprocess
    proc = subprocess.run(
        [sys.executable, "-m", "mavats", "doctor", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["mavats_version"] == mavats.__version__
    assert data["registered_methods"] == len(list_methods())

    # Verify installed console script alongside python executable
    cli_bin = Path(sys.executable).parent / "mavats"
    if cli_bin.exists():
        proc2 = subprocess.run(
            [str(cli_bin), "methods", "--task", "uncertainty", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        items = json.loads(proc2.stdout)
        assert any(i["name"] == "conformal_forecast_intervals" for i in items)

    for rel in ("AGENTS.md", "llms.txt", "docs/choosing-a-method.md"):
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 200, rel
