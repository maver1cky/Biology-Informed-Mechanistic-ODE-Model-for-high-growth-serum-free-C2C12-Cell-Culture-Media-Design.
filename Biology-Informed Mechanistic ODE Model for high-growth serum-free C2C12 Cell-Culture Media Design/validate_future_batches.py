# -*- coding: utf-8 -*-
"""Prospective-like validation for the C2C12 formulation recommender.

The ordinary grouped cross-validation used elsewhere asks whether a model can
predict an unseen formulation after learning from a random collection of the
other formulations.  That is useful, but it does not reproduce the actual use
case: learn from experiments available today and rank the formulations tested
in the next Bayesian-optimisation batch.

The source files preserve that chronology.  Cosenza et al. (2022) recorded
eight DBO blocks of IS0, IS1, IS2 and IS3 measurements, followed by one final
high-fidelity optimum.  Cosenza et al. (2023) recorded twelve analogous MOBO
blocks.  This script reconstructs those blocks from the contiguous information-
source runs instead of assigning a chronology by hand.

For each future batch, all target scaling, assay weights, hyperparameter tuning
and model-family selection use earlier formulations only.  The model is then
scored only on future IS0/IS1 cell-count formulations.  Besides R2 and rank
correlation, the script reports decision metrics that match the project goal:

* how often the predicted top formula is the observed top formula;
* how often it is above the observed batch median;
* its observed percentile and regret from the best formula in that batch;
* whether the future formula extends beyond the per-axis range seen so far.
* whether it lies beyond the historical 90th-percentile nearest-neighbour
  radius in the joint raw-coordinate space.

This is still retrospective validation: the future measurements already exist,
but are hidden from the model.  It can support a claim about ranking genuinely
new combinations inside the campaigns' declared design ranges.  It cannot
replace a prospective wet-lab test of the newly generated candidates.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats

import build_formula_champion as BC
from core import data_mouse as DM, fitting as F, formula_data as RMF, media_db as MDB


ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "validation_outputs")
_OUTPUT_TAG = os.environ.get("TEMPORAL_OUTPUT_TAG", "").strip()
_OUTPUT_SUFFIX = ("_" + _OUTPUT_TAG) if _OUTPUT_TAG else ""
OUT_JSON = os.path.join(OUT_DIR, "future_batch_validation%s.json" % _OUTPUT_SUFFIX)
OUT_CSV = os.path.join(OUT_DIR, "future_batch_predictions%s.csv" % _OUTPUT_SUFFIX)
OUT_PARTIAL = OUT_JSON + ".partial"
SEED = 20260824

# Temporal validation fits hundreds of small forests serially. Running every
# one with ``n_jobs=-1`` oversubscribes the desktop and has caused the Windows
# process to terminate without a Python traceback. Worker count does not change
# the estimator definition or seed, so this script records one worker for the
# two parallel tree families while the pooled benchmark may still use all CPUs.
for _grid in BC.GRIDS.values():
    for _params in _grid:
        if "n_jobs" in _params:
            _params["n_jobs"] = 1


def _atomic_json(obj: dict, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=float)
    os.replace(tmp, path)


def _run_isolated_scenarios() -> None:
    """Run each temporal scenario in a fresh process, then merge atomically.

    Repeatedly constructing hundreds of 600-tree ensembles in one Windows
    process retains enough native allocator state to terminate the process
    between scenarios without a Python exception. Isolating scenarios changes
    no data, seed, split or estimator; it only releases all native memory at a
    scientifically neutral boundary.
    """
    names = [
        "DBO_future_batches",
        "MOBO_future_batches_campaign_only",
        "MOBO_future_batches_with_earlier_DBO",
    ]
    parts = []
    frames = []
    expected_hashes = None
    for i, name in enumerate(names, 1):
        tag = "part%d" % i
        env = os.environ.copy()
        env["TEMPORAL_ONLY"] = name
        env["TEMPORAL_OUTPUT_TAG"] = tag
        subprocess.run(
            [sys.executable, "-X", "faulthandler", os.path.abspath(__file__)],
            cwd=ROOT, env=env, check=True,
        )
        json_path = os.path.join(
            OUT_DIR, "future_batch_validation_%s.json" % tag
        )
        csv_path = os.path.join(
            OUT_DIR, "future_batch_predictions_%s.csv" % tag
        )
        with open(json_path, encoding="utf-8") as fh:
            rec = json.load(fh)
        hashes = rec["meta"]["source_sha256"]
        if expected_hashes is None:
            expected_hashes = hashes
        elif hashes != expected_hashes:
            raise RuntimeError("Source files changed between temporal scenarios")
        if set(rec["scenarios"]) != {name}:
            raise RuntimeError("Unexpected scenario content in %s" % json_path)
        parts.append((json_path, csv_path, rec))
        frames.append(pd.read_csv(csv_path))

    combined = {
        "meta": dict(parts[0][2]["meta"], completed=True,
                     execution="one fresh child process per scenario"),
        "chronology_audit": parts[0][2]["chronology_audit"],
        "scenarios": {},
    }
    for _json_path, _csv_path, rec in parts:
        combined["scenarios"].update(rec["scenarios"])
    pd.concat(frames, ignore_index=True).to_csv(
        OUT_CSV, index=False, encoding="utf-8-sig"
    )
    combined["output_sha256"] = {
        os.path.relpath(OUT_CSV, ROOT).replace("\\", "/"): BC.sha256_file(OUT_CSV)
    }
    _atomic_json(combined, OUT_JSON)
    for json_path, csv_path, _rec in parts:
        for path in (json_path, csv_path, json_path + ".partial"):
            if os.path.exists(path):
                os.remove(path)
    print("Completed isolated scenarios -> %s" % OUT_JSON, flush=True)


def _contiguous_is_blocks(is_values: np.ndarray) -> list[tuple[int, int, int]]:
    """Return ``(start, stop, IS)`` blocks, with ``stop`` exclusive."""
    z = np.asarray(is_values, int)
    if len(z) == 0:
        return []
    blocks: list[tuple[int, int, int]] = []
    start = 0
    for stop in range(1, len(z) + 1):
        if stop == len(z) or z[stop] != z[start]:
            blocks.append((start, stop, int(z[start])))
            start = stop
    return blocks


def _batch_row_ranges(is_values: np.ndarray, dataset: str) -> list[tuple[int, int]]:
    """Recover complete IS0/1/2/3 source batches plus the DBO final optimum."""
    blocks = _contiguous_is_blocks(is_values)
    out: list[tuple[int, int]] = []
    i = 0
    while i < len(blocks):
        remaining = blocks[i:]
        if len(remaining) >= 4 and [b[2] for b in remaining[:4]] == [0, 1, 2, 3]:
            out.append((remaining[0][0], remaining[3][1]))
            i += 4
            continue
        # The DBO study ended with one separately tested theoretical optimum.
        if dataset == "DBO" and i == len(blocks) - 1 and blocks[i][2] == 0:
            out.append((blocks[i][0], blocks[i][1]))
            i += 1
            continue
        raise ValueError(
            f"Unexpected {dataset} information-source order near block {i}: "
            f"{[b[2] for b in remaining[:4]]}"
        )
    return out


def source_chronology() -> tuple[dict[str, dict[str, int]], dict[str, dict[str, np.ndarray]], dict]:
    """Return form-to-batch maps, raw-axis maps and an auditable batch summary."""
    specs = {
        "DBO": (os.path.join(DM.GRAD, "DBO_Data", "BO_data.txt"), MDB.DBO_COLS),
        "MOBO": (os.path.join(DM.GRAD, "MOBO_Data", "X.txt"), MDB.MOBO_COLS),
    }
    batch_maps: dict[str, dict[str, int]] = {}
    axis_maps: dict[str, dict[str, np.ndarray]] = {}
    audit: dict[str, dict] = {}
    for dataset, (path, columns) in specs.items():
        matrix = np.loadtxt(path)
        x = matrix[:, :-1]
        is_values = matrix[:, -1].astype(int)
        form_ids = DM._formulation_key(x, dataset)
        ranges = _batch_row_ranges(is_values, dataset)
        batch_map: dict[str, int] = {}
        axis_map: dict[str, np.ndarray] = {}
        batches = []
        for batch, (start, stop) in enumerate(ranges):
            ids = list(dict.fromkeys(map(str, form_ids[start:stop])))
            for row in range(start, stop):
                key = str(form_ids[row])
                if key in batch_map and batch_map[key] != batch:
                    raise ValueError(f"{dataset} formulation occurs in multiple batches: {key}")
                batch_map[key] = batch
                axis_map[key] = np.asarray(x[row], float)
            batches.append({
                "batch": batch,
                "source_rows_start": start,
                "source_rows_stop_exclusive": stop,
                "rows": stop - start,
                "unique_formulations": len(ids),
                "information_source_counts": {
                    str(k): int(v) for k, v in
                    Counter(map(int, is_values[start:stop])).items()
                },
            })
        batch_maps[dataset] = batch_map
        axis_maps[dataset] = axis_map
        audit[dataset] = {
            "raw_axis_columns": list(columns),
            "n_batches": len(ranges),
            "n_formulations": len(batch_map),
            "batches": batches,
        }
    return batch_maps, axis_maps, audit


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    out = {
        "n": int(len(y)),
        "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
        "MAE": float(np.mean(np.abs(y - p))),
    }
    out["R2"] = float(F.r2_score(y, p)) if len(y) >= 2 else None
    out["rho"] = float(stats.spearmanr(p, y).statistic) if len(y) >= 3 else None
    return out


def _axis_extension(test_ids: list[str], train_ids_same_dataset: set[str],
                    axis_map: dict[str, np.ndarray]) -> dict[str, bool]:
    """Flag formulas outside at least one min/max learned from earlier batches."""
    train = np.vstack([axis_map[k] for k in sorted(train_ids_same_dataset)])
    lo, hi = np.min(train, axis=0), np.max(train, axis=0)
    tol = 1e-12
    return {
        key: bool(np.any(axis_map[key] < lo - tol) or np.any(axis_map[key] > hi + tol))
        for key in test_ids
    }


def _joint_composition_novelty(test_ids: list[str],
                               train_ids_same_dataset: set[str],
                               axis_map: dict[str, np.ndarray]) -> dict[str, dict[str, float | bool]]:
    """Measure multivariate novelty using history-only nearest-neighbour radii.

    This deliberately does not call a point ``out of domain``. A formulation
    can be outside the dense historical neighbourhood while remaining inside
    every per-axis range, and in high dimension it may also lie outside the
    historical convex hull for trivial geometric reasons. The p90 historical
    self-neighbour radius is therefore a transparent empirical novelty flag,
    matching the distance family used by the final candidate guard.
    """
    train_keys = sorted(train_ids_same_dataset)
    train = np.vstack([axis_map[k] for k in train_keys])
    if len(train) < 2:
        raise ValueError("Joint-composition novelty needs at least two historical formulations")
    scale = np.std(train, axis=0, ddof=0)
    scale[scale < 1e-9] = 1.0
    z_train = train / scale
    pair = np.sqrt(np.mean((z_train[:, None, :] - z_train[None, :, :]) ** 2,
                           axis=2))
    np.fill_diagonal(pair, np.inf)
    historical_nn = np.min(pair, axis=1)
    threshold = float(np.quantile(historical_nn, 0.90))
    out: dict[str, dict[str, float | bool]] = {}
    for key in test_ids:
        z = axis_map[key] / scale
        distance = float(np.min(np.sqrt(np.mean((z_train - z) ** 2, axis=1))))
        out[key] = {
            "nearest_historical_distance": distance,
            "historical_nn_p90_threshold": threshold,
            "beyond_historical_nn_p90": bool(distance > threshold),
        }
    return out


def _fit_selected_tree(raw_scope: pd.DataFrame, train_ids: set[str]) -> tuple[pd.DataFrame, object, str, dict]:
    """Select family and hyperparameters using historical formulations only."""
    raw_train = raw_scope[raw_scope.form_id.astype(str).isin(train_ids)].copy()
    weights = F.derive_is_weights(raw_train, verbose=False)
    d = RMF.build_variant_dataset(raw_scope, weights, "A_with_lowfid", train_ids)
    form = d.form_id.astype(str).to_numpy()
    train_idx = np.flatnonzero(np.isin(form, list(train_ids)))
    if len(set(form[train_idx])) < 6:
        raise ValueError("Too few historical formulations for three-fold tuning")

    tuned = {}
    for family in BC.GRIDS:
        params, losses = BC.tune(family, d, train_idx, form, raw_scope, weights)
        tuned[family] = {
            "params": params,
            "inner_weighted_mse": list(map(float, losses)),
            "selection_loss": float(min(losses)),
        }
    selected = min(tuned, key=lambda name: tuned[name]["selection_loss"])
    model = BC.prototype(selected, tuned[selected]["params"])
    x = BC.make_x(d)
    BC.fit_estimator(model, x[train_idx], d.y_c.to_numpy(float)[train_idx],
                     d.w.to_numpy(float)[train_idx])
    return d, model, selected, tuned


def _one_scenario(name: str, dataset: str, first_test_batch: int,
                  include_all_dbo_for_mobo: bool,
                  raw: pd.DataFrame, batch_maps, axis_maps) -> tuple[dict, list[dict]]:
    target_batches = sorted(set(batch_maps[dataset].values()))
    batch_records = []
    prediction_records: list[dict] = []

    for batch in [b for b in target_batches if b >= first_test_batch]:
        past_target = {k for k, b in batch_maps[dataset].items() if b < batch}
        test_ids = {k for k, b in batch_maps[dataset].items() if b == batch}
        train_ids = set(past_target)
        if dataset == "MOBO" and include_all_dbo_for_mobo:
            train_ids |= set(batch_maps["DBO"])
        scope_ids = train_ids | test_ids
        raw_scope = raw[raw.form_id.astype(str).isin(scope_ids)].copy()

        with contextlib.redirect_stdout(io.StringIO()):
            d, model, selected, tuned = _fit_selected_tree(raw_scope, train_ids)
        form = d.form_id.astype(str).to_numpy()
        #  ★ 2026-09-09 — จัดอันดับทุกสูตรของรอบ ไม่ใช่เฉพาะสูตรที่นับเซลล์
        #    (รอบจริงมี 14-16 สูตร นับเซลล์ 3-4 สูตร)  ค่าต่อสูตรคือค่าเฉลี่ยของ
        #    แถวทุก assay ซึ่งเท่ากับค่ารวมถ่วงน้ำหนักเท่ากัน เพราะ y_c ถูก z
        #    ต่อ (dataset, IS) มาแล้ว  ใช้กติกาเดียวกับ run_ode_future_batch.py
        test_mask = np.isin(form, list(test_ids))
        test_rows = np.flatnonzero(test_mask)
        if not len(test_rows):
            continue
        ids = list(dict.fromkeys(form[test_rows].tolist()))
        row_groups = [np.flatnonzero(form == fid) for fid in ids]
        _y = d.y_c.to_numpy(float)
        _p = model.predict(BC.make_x(d))
        observed = np.array([float(_y[g].mean()) for g in row_groups], float)
        predicted = np.array([float(_p[g].mean()) for g in row_groups], float)
        ids = np.asarray(ids, dtype=object)
        extended = _axis_extension(list(ids), past_target, axis_maps[dataset])
        novelty = _joint_composition_novelty(
            list(ids), past_target, axis_maps[dataset]
        )

        order = np.argsort(predicted)[::-1]
        chosen = int(order[0])
        observed_order = np.argsort(observed)[::-1]
        chosen_rank = int(np.flatnonzero(observed_order == chosen)[0]) + 1
        percentile = 1.0 if len(observed) == 1 else 1.0 - (chosen_rank - 1) / (len(observed) - 1)
        batch_record = {
            "batch": batch,
            "n_historical_formulations": len(train_ids),
            "n_historical_target_campaign_formulations": len(past_target),
            "n_future_formulations_all_assays": len(test_ids),
            "n_future_scored_formulations": int(len(observed)),
            "selected_model": selected,
            "selected_params": tuned[selected]["params"],
            "inner_selection_loss_by_family": {
                family: rec["selection_loss"] for family, rec in tuned.items()
            },
            "metrics": _metrics(observed, predicted),
            "predicted_top_form_id": str(ids[chosen]),
            "predicted_top_observed_rank": chosen_rank,
            "predicted_top_observed_percentile": float(percentile),
            "predicted_top_is_observed_top": bool(chosen_rank == 1),
            "predicted_top_is_at_or_above_median": bool(observed[chosen] >= np.median(observed)),
            "predicted_top_gain_over_batch_mean": float(observed[chosen] - np.mean(observed)),
            "regret_from_observed_best": float(np.max(observed) - observed[chosen]),
            "axis_extended_test_formulations": int(sum(extended.values())),
            "joint_novel_test_formulations": int(sum(
                bool(v["beyond_historical_nn_p90"]) for v in novelty.values()
            )),
            "predicted_top_is_joint_novel": bool(
                novelty[str(ids[chosen])]["beyond_historical_nn_p90"]
            ),
        }
        batch_records.append(batch_record)
        for key, y, p in zip(ids, observed, predicted):
            prediction_records.append({
                "scenario": name,
                "dataset": dataset,
                "batch": batch,
                "form_id": str(key),
                "observed_train_standardized_growth": float(y),
                "predicted_train_standardized_growth": float(p),
                "extends_past_observed_axis_range": bool(extended[str(key)]),
                "nearest_historical_raw_axis_distance": float(
                    novelty[str(key)]["nearest_historical_distance"]
                ),
                "historical_nn_p90_threshold": float(
                    novelty[str(key)]["historical_nn_p90_threshold"]
                ),
                "beyond_historical_nn_p90": bool(
                    novelty[str(key)]["beyond_historical_nn_p90"]
                ),
                "selected_model": selected,
            })

    pred = pd.DataFrame(prediction_records)
    if pred.empty:
        raise RuntimeError(f"Scenario {name} produced no future predictions")

    # Pairwise correctness stays within a batch, so changing train-standardised
    # locations/scales between time points cannot distort it.
    pair_correct = pair_total = 0
    for _batch, q in pred.groupby("batch"):
        y = q.observed_train_standardized_growth.to_numpy(float)
        p = q.predicted_train_standardized_growth.to_numpy(float)
        for i in range(len(q)):
            for j in range(i + 1, len(q)):
                if y[i] == y[j] or p[i] == p[j]:
                    continue
                pair_total += 1
                pair_correct += int(np.sign(y[i] - y[j]) == np.sign(p[i] - p[j]))

    usable = [r for r in batch_records if r["n_future_scored_formulations"] >= 2]
    chosen_values = []
    batch_values = []
    for rec in usable:
        q = pred[pred.batch == rec["batch"]]
        chosen_id = rec["predicted_top_form_id"]
        chosen_values.append(float(q.loc[q.form_id == chosen_id,
                                         "observed_train_standardized_growth"].iloc[0]))
        batch_values.append(q.observed_train_standardized_growth.to_numpy(float))

    rng = np.random.default_rng(SEED)
    observed_mean = float(np.mean(chosen_values))
    null = np.array([
        np.mean([values[rng.integers(len(values))] for values in batch_values])
        for _ in range(10000)
    ])
    result = {
        "name": name,
        "dataset": dataset,
        "definition": (
            "At each source-data batch, fit/tune/select on earlier formulations only; "
            "score every formulation in the next recorded batch, each one summarised by the equal-weighted mean of its four assays."
        ),
        "includes_earlier_dbo_campaign": bool(include_all_dbo_for_mobo),
        "first_test_batch": first_test_batch,
        "n_test_batches": len(batch_records),
        "n_scored_future_formulations": int(len(pred)),
        "pooled_metrics": _metrics(
            pred.observed_train_standardized_growth,
            pred.predicted_train_standardized_growth,
        ),
        "pairwise_ranking_accuracy_within_batch": (
            float(pair_correct / pair_total) if pair_total else None
        ),
        "pairwise_comparisons": pair_total,
        "top1_exact_rate": float(np.mean([r["predicted_top_is_observed_top"] for r in usable])),
        "top1_at_or_above_median_rate": float(np.mean([
            r["predicted_top_is_at_or_above_median"] for r in usable
        ])),
        "mean_top1_observed_percentile": float(np.mean([
            r["predicted_top_observed_percentile"] for r in usable
        ])),
        "mean_regret_from_batch_best": float(np.mean([
            r["regret_from_observed_best"] for r in usable
        ])),
        "mean_top1_gain_over_batch_mean": float(np.mean([
            r["predicted_top_gain_over_batch_mean"] for r in usable
        ])),
        "random_choice_test": {
            "draws": int(len(null)),
            "observed_mean_chosen_growth": observed_mean,
            "null_mean": float(np.mean(null)),
            "p_greater_or_equal": float((1 + np.sum(null >= observed_mean)) / (1 + len(null))),
        },
        "axis_extension": {
            "definition": "future formula exceeds the previous observed min/max on at least one raw campaign axis",
            "n": int(pred.extends_past_observed_axis_range.sum()),
            "metrics": _metrics(
                pred.loc[pred.extends_past_observed_axis_range,
                         "observed_train_standardized_growth"],
                pred.loc[pred.extends_past_observed_axis_range,
                         "predicted_train_standardized_growth"],
            ) if pred.extends_past_observed_axis_range.any() else None,
        },
        "joint_composition_novelty": {
            "definition": (
                "future formula's nearest historical distance in raw campaign "
                "coordinates exceeds the history-only p90 nearest-neighbour radius; "
                "this denotes a novel multivariate combination, not out-of-range "
                "extrapolation"
            ),
            "n": int(pred.beyond_historical_nn_p90.sum()),
            "fraction": float(pred.beyond_historical_nn_p90.mean()),
            "metrics": _metrics(
                pred.loc[pred.beyond_historical_nn_p90,
                         "observed_train_standardized_growth"],
                pred.loc[pred.beyond_historical_nn_p90,
                         "predicted_train_standardized_growth"],
            ) if pred.beyond_historical_nn_p90.any() else None,
            "selected_top_count": int(sum(
                r["predicted_top_is_joint_novel"] for r in usable
            )),
            "usable_decision_batches": int(len(usable)),
        },
        "batches": batch_records,
    }
    return result, prediction_records


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    if not os.environ.get("TEMPORAL_ONLY", "").strip() and not _OUTPUT_TAG:
        _run_isolated_scenarios()
        return
    batch_maps, axis_maps, audit = source_chronology()
    with contextlib.redirect_stdout(io.StringIO()):
        raw = RMF.build_dataset(drop_failed_zeros=False)

    scenarios = [
        # Two completed blocks are the earliest point with six independent
        # high-fidelity formulations, the minimum that permits three-fold
        # historical-only tuning.  Starting at batch 2 still includes the
        # difficult early rounds that may extend beyond the per-axis range of
        # the small initial design without pretending that three observations
        # can support model selection.
        ("DBO_future_batches", "DBO", 2, False),
        ("MOBO_future_batches_campaign_only", "MOBO", 2, False),
        ("MOBO_future_batches_with_earlier_DBO", "MOBO", 2, True),
    ]
    only = os.environ.get("TEMPORAL_ONLY", "").strip()
    if only:
        wanted = {x.strip() for x in only.split(",") if x.strip()}
        scenarios = [rec for rec in scenarios if rec[0] in wanted]
        missing = wanted - {rec[0] for rec in scenarios}
        if missing:
            raise ValueError("Unknown TEMPORAL_ONLY scenario(s): %s" % sorted(missing))
    result = {
        "meta": {
            "analysis": "future_batch_formulation_validation",
            "seed": SEED,
            "runtime_versions": BC.runtime_versions(),
            "source_sha256": BC.provenance_hashes(),
            "claim_boundary": (
                "Retrospective temporal validation of new combinations inside the source "
                "campaigns; not prospective wet-lab validation of generated candidates."
            ),
        },
        "chronology_audit": audit,
        "scenarios": {},
    }
    predictions = []
    for name, dataset, first_batch, use_dbo in scenarios:
        print(f"Validating {name} ...", flush=True)
        rec, rows = _one_scenario(
            name, dataset, first_batch, use_dbo, raw, batch_maps, axis_maps
        )
        result["scenarios"][name] = rec
        predictions.extend(rows)
        checkpoint = dict(result)
        checkpoint["meta"] = dict(result["meta"], completed=False)
        checkpoint["prediction_rows_completed"] = len(predictions)
        _atomic_json(checkpoint, OUT_PARTIAL)
        print(
            "  n=%d | rho=%+.3f | pairwise=%.3f | top>=median=%.3f | top exact=%.3f"
            % (
                rec["n_scored_future_formulations"],
                rec["pooled_metrics"]["rho"],
                rec["pairwise_ranking_accuracy_within_batch"],
                rec["top1_at_or_above_median_rate"],
                rec["top1_exact_rate"],
            ),
            flush=True,
        )

    pd.DataFrame(predictions).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    result["output_sha256"] = {
        os.path.relpath(OUT_CSV, ROOT).replace("\\", "/"): BC.sha256_file(OUT_CSV)
    }
    result["meta"]["completed"] = True
    _atomic_json(result, OUT_JSON)
    if os.path.exists(OUT_PARTIAL):
        os.remove(OUT_PARTIAL)
    print(f"Completed -> {OUT_JSON}")


if __name__ == "__main__":
    main()
