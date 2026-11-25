"""Training loop, run_id and runs.csv (CLAUDE.md section 6, decisions D1, E1, E2).

`monkeypatch` is a pytest fixture that replaces a function for the duration
of one test only; here it forces a validation curve or a diverging loss.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from volforecast import train
from volforecast.config import Config, RunSpec, load_base_config
from volforecast.dataset import PanelDataset
from volforecast.models import build_model
from volforecast.train import (
    RUNS_COLUMNS,
    RUNS_FILE,
    DivergenceError,
    RunContext,
    append_run,
    fit,
    make_run_id,
    predict_saved,
    read_runs,
    run_one,
    save_weights,
    score_run,
    train_model,
)
from volforecast.utils import CODE_HASH_EXCLUDED, code_hash, data_hash, hashed_modules, set_seed


@pytest.fixture(scope="module")
def small_ds(synthetic_dataset: PanelDataset) -> PanelDataset:
    """The synthetic dataset with 1 train example in 8 and 1 validation example in 4: fast."""
    s = synthetic_dataset.splits
    splits = {"train": s["train"][::8], "val": s["val"][::4], "test": s["test"]}
    return dataclasses.replace(synthetic_dataset, splits=splits)


def _cfg(max_epochs: int = 1, **model: object) -> Config:
    cfg = load_base_config()
    cfg["model"].update(model)
    cfg["train"]["max_epochs"] = max_epochs
    return cfg


def _ctx(ds: PanelDataset, tmp_path: Path) -> RunContext:
    return RunContext(ds, "data0", "code0", "commit0", tmp_path / "results", tmp_path / "models")


def _spec(cfg: Config) -> RunSpec:
    return RunSpec(hp="reference", value="reference", config=cfg)


def _fit_rows(ds: PanelDataset) -> dict[str, np.ndarray]:
    return {s: ds.splits[s] for s in ("train", "val")}


# ------------------------------------------------------------ early stopping, divergence


def test_fit_restores_the_weights_of_the_best_epoch(small_ds: PanelDataset,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    real = train.evaluate_loss

    def epoch_2_is_best(model: torch.nn.Module, *args: object) -> float:
        seen.append(copy.deepcopy(model.state_dict()))
        return real(model, *args) - (100.0 if len(seen) == 2 else 0.0)

    monkeypatch.setattr(train, "evaluate_loss", epoch_2_is_best)
    set_seed(0)
    model = build_model(_cfg()["model"])
    result = fit(model, small_ds, _cfg(max_epochs=4), 0, _fit_rows(small_ds))
    assert result.best_epoch == 2 and len(result.curve) == 4
    for name, value in model.state_dict().items():
        assert torch.equal(value, seen[1][name])


def test_early_stopping_waits_patience_epochs_after_the_best(small_ds: PanelDataset,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    losses = iter([5.0, 4.0, 4.0, 4.2, 4.1, *[9.0] * 50])  # 4.0 again is not an improvement
    monkeypatch.setattr(train, "evaluate_loss", lambda *args: next(losses))
    cfg = _cfg(max_epochs=50)
    cfg["train"]["patience"] = 3
    result = fit(build_model(cfg["model"]), small_ds, cfg, 0, _fit_rows(small_ds))
    assert result.best_epoch == 2 and len(result.curve) == 5


def test_a_diverged_run_is_logged_failed_and_never_retried(small_ds: PanelDataset, tmp_path: Path,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "get_loss", lambda name, c: lambda yhat, y: (yhat - y).mean() * np.nan)
    cfg = _cfg()
    with pytest.raises(DivergenceError):
        fit(build_model(cfg["model"]), small_ds, cfg, 0, _fit_rows(small_ds))
    ctx = _ctx(small_ds, tmp_path)
    run_id, row = run_one(ctx, _spec(cfg), 0)
    assert row["status"] == "failed" and "non-finite train loss at epoch 1" in row["error"]
    assert not (ctx.models / f"{run_id}.pt").exists()  # no weights of a diverged model
    assert (ctx.results / "curves" / f"{run_id}.json").exists()
    runs = read_runs(ctx.results / RUNS_FILE)
    assert runs["status"].tolist() == ["failed"] and runs["val_mse_log"].isna().all()
    monkeypatch.undo()  # a working loss again: the failed run_id is still skipped (decision E1)
    assert run_one(ctx, _spec(cfg), 0) == (run_id, None)


# ------------------------------------------------------------ runs.csv and resume


def test_runs_columns_are_those_of_section_6() -> None:
    assert RUNS_COLUMNS == [
        "run_id", "hp", "value", "seed", "arch", "info", "loss", "scheme", "window", "dropout",
        "weight_decay", "n_params", "best_epoch", "epochs_run", "seconds", "train_mse_log",
        "val_mse_log", "val_qlike", "val_mae_vol", "sigma2_val", "status", "error",
        "git_commit", "data_hash", "timestamp",
    ]
    assert not any("test" in c for c in RUNS_COLUMNS)


def test_run_one_logs_one_line_and_resume_skips_it(small_ds: PanelDataset, tmp_path: Path) -> None:
    ctx, spec = _ctx(small_ds, tmp_path), _spec(_cfg())
    run_id, row = run_one(ctx, spec, 0)
    assert row["status"] == "ok" and np.isfinite(row["val_mse_log"])
    assert (ctx.models / f"{run_id}.pt").exists()
    assert (ctx.results / "curves" / f"{run_id}.json").exists()
    assert run_one(ctx, spec, 0) == (run_id, None)  # resume: already done
    runs = read_runs(ctx.results / RUNS_FILE)
    assert runs["run_id"].tolist() == [run_id] and runs.loc[0, "n_params"] == 3777
    assert run_one(ctx, spec, 1)[1] is not None  # another seed is another run
    assert len(read_runs(ctx.results / RUNS_FILE)) == 2


def test_runs_csv_refuses_unknown_columns(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        append_run({"run_id": "x", "test_mse_log": 0.1}, tmp_path / RUNS_FILE)
    pd.DataFrame({"run_id": ["x"]}).to_csv(tmp_path / "old.csv", index=False)
    with pytest.raises(ValueError):
        read_runs(tmp_path / "old.csv")


# ------------------------------------------------------------ run_id (decision D1)


def test_run_id_changes_with_what_changes_a_run_and_only_with_it() -> None:
    cfg = load_base_config()
    base = make_run_id(cfg, 0, "d", "c", 132)
    assert make_run_id(copy.deepcopy(cfg), 0, "d", "c", 132) == base
    changed = [make_run_id(cfg, 1, "d", "c", 132), make_run_id(cfg, 0, "d2", "c", 132),
               make_run_id(cfg, 0, "d", "c2", 132), make_run_id(cfg, 0, "d", "c", 66)]
    edits = [("model", "window", 66), ("train", "train_stride", 5), ("train", "lr", 3.0e-3),
             ("dates", "val_end", dt.date(2019, 6, 28))]
    neutral = [("strategy", "periods_per_year", 4), ("evaluation", "dm_lags", 21),
               ("paths", "results", "elsewhere"), ("train", "seeds", [0, 1, 2, 3])]
    for edit_list, target in ((edits, changed), (neutral, None)):
        for section, key, value in edit_list:
            other = copy.deepcopy(cfg)
            other[section][key] = value
            if target is None:
                assert make_run_id(other, 0, "d", "c", 132) == base, (section, key)
            else:
                target.append(make_run_id(other, 0, "d", "c", 132))
    assert base not in changed and len(set(changed)) == len(changed)


def test_code_hash_skips_excluded_modules_and_line_endings(tmp_path: Path) -> None:
    (tmp_path / "train.py").write_bytes(b"x = 1\n")
    (tmp_path / "strategy.py").write_bytes(b"y = 1\n")
    h = code_hash(tmp_path)
    (tmp_path / "strategy.py").write_bytes(b"y = 2\n")  # excluded: cannot change a run
    (tmp_path / "train.py").write_bytes(b"x = 1\r\n")  # Windows line ending
    assert code_hash(tmp_path) == h
    (tmp_path / "train.py").write_bytes(b"x = 2\n")
    assert code_hash(tmp_path) != h
    (tmp_path / "train.py").write_bytes(b"x = 1\n")
    (tmp_path / "helpers.py").write_bytes(b"z = 1\n")  # a new module is hashed by default
    assert code_hash(tmp_path) != h


def test_code_hash_covers_features_and_sub_folders_but_not_post_training_modules(tmp_path: Path) -> None:
    """Decision E5: selection, evaluation and figures never train; features does reach the runs."""
    (tmp_path / "train.py").write_bytes(b"x = 1\n")
    h = code_hash(tmp_path)
    for name in ("selection.py", "evaluation.py", "figures.py"):
        (tmp_path / name).write_bytes(b"w = 1\n")
    assert code_hash(tmp_path) == h
    (tmp_path / "features.py").write_bytes(b"INFO_SETS = {}\n")  # its constants build the windows
    with_features = code_hash(tmp_path)
    assert with_features != h
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "helpers.py").write_bytes(b"z = 1\n")  # a module in a sub-folder is hashed
    assert code_hash(tmp_path) != with_features


def _imported_volforecast_modules(path: Path) -> set[str]:
    """Package modules a source file imports, read with ast (the file is parsed, never run)."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module == "volforecast":
            names.update(f"volforecast.{a.name}" for a in node.names)  # from volforecast import train
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
        elif isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
    return {n.split(".")[1] for n in names if n.startswith("volforecast.")}


def test_no_hashed_module_imports_an_excluded_one() -> None:
    """The exclusion is safe only if the training code never reaches an excluded module."""
    excluded = {name.removesuffix(".py") for name in CODE_HASH_EXCLUDED}
    modules = hashed_modules()
    assert {"train.py", "dataset.py", "features.py", "models.py"} <= set(modules)
    for name, path in modules.items():
        assert not _imported_volforecast_modules(path) & excluded, name


def test_data_hash_reads_values_not_storage(synthetic_panel: pd.DataFrame) -> None:
    panel = synthetic_panel.iloc[:500].copy()
    h = data_hash(panel)
    other = panel.copy()
    for col in ("date", "target_end"):
        other[col] = other[col].astype("datetime64[us]")  # same dates, other storage
    assert data_hash(other) == h
    other.loc[other.index[10], "close"] += 1e-9
    assert data_hash(other) != h


# ------------------------------------------------------------ seeds, per_asset, scores


def test_same_seed_same_weights(small_ds: PanelDataset) -> None:
    cfg = _cfg()
    a, b, c = (train_model(small_ds, cfg, seed) for seed in (0, 0, 1))
    wa, wb, wc = (r.weights["pooled"] for r in (a, b, c))
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    assert not all(torch.equal(wa[k], wc[k]) for k in wa)
    assert np.array_equal(a.preds["val"], b.preds["val"])


def test_per_asset_trains_one_network_per_asset(small_ds: PanelDataset, tmp_path: Path) -> None:
    cfg = _cfg(scheme="per_asset")
    run = train_model(small_ds, cfg, 0)
    tickers = small_ds.meta["ticker"].to_numpy()
    assert sorted(run.weights) == sorted(np.unique(tickers[small_ds.splits["train"]]))
    assert not np.isnan(run.preds["val"]).any()
    save_weights(tmp_path, "pa", cfg, 0, run)
    assert np.allclose(predict_saved(small_ds, tmp_path / "pa.pt", "val"), run.preds["val"])
    alone = {s: r[tickers[r] == "SYN3"] for s, r in small_ds.splits.items()}  # one asset only
    single = train_model(dataclasses.replace(small_ds, splits=alone), cfg, 0)
    assert all(torch.equal(single.weights["SYN3"][k], run.weights["SYN3"][k]) for k in single.weights["SYN3"])


def test_saved_weights_give_the_same_forecasts(small_ds: PanelDataset, tmp_path: Path) -> None:
    cfg = _cfg()
    run = train_model(small_ds, cfg, 0)
    save_weights(tmp_path, "abc", cfg, 0, run)
    assert np.allclose(predict_saved(small_ds, tmp_path / "abc.pt", "val"), run.preds["val"])


def test_scores_use_the_scale_of_the_training_loss(small_ds: PanelDataset) -> None:
    """mse_log model: y_hat is the median scale; qlike model: y_hat - sigma2/2 is (section 8)."""
    y = {s: small_ds.meta["y"].to_numpy()[small_ds.splits[s]] for s in ("train", "val")}
    rng = np.random.default_rng(0)
    preds = {s: y[s] + rng.normal(0.3, 0.5, len(y[s])) for s in y}
    s2 = np.var(y["val"] - preds["val"])
    log = score_run(small_ds, {"loss": "mse_log"}, preds, 21)
    assert log["val_mse_log"] == pytest.approx(np.mean((y["val"] - preds["val"]) ** 2))
    q = score_run(small_ds, {"loss": "qlike"}, preds, 21)
    assert q["sigma2_val"] == pytest.approx(s2)
    assert q["val_mse_log"] == pytest.approx(np.mean((y["val"] - preds["val"] + s2 / 2) ** 2))
    assert q["train_mse_log"] == pytest.approx(np.mean((y["train"] - preds["train"] + s2 / 2) ** 2))
    e = y["val"] - preds["val"]
    assert q["val_qlike"] == pytest.approx(np.mean(np.exp(e) - e - 1))
