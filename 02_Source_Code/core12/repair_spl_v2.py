"""Audit-and-repair pass v2 for HAILI-Core12 SPL archive.

No retraining, no fresh data generation. Repairs archive completeness:
- candidate_id/fitter in prediction files
- baseline per-candidate scores
- TRAIN-derived hard-normal-looking threshold statistics
- score_version labels
- protocol revision, data/model hashes
- sync lite archive and regenerate lite ZIP
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as cfg
from .data import DataArchive
from .evaluation import metrics, pairwise_winrate, paired_case_bootstrap_winrate_delta
from .features import attach_all
from .olivares import OlivaresFLS, olivares_indicators


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=None)
    p.add_argument("--dataset", default=None)
    p.add_argument("--bootstrap-reps", type=int, default=200)
    return p


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data_inventory_hash(dataset: Path) -> dict:
    files = sorted(p for p in dataset.rglob("*") if p.is_file())
    h = hashlib.sha256()
    total = 0
    for p in files:
        rel = p.relative_to(dataset).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(str(p.stat().st_size).encode("utf-8"))
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        total += p.stat().st_size
    return {"file_count": len(files), "total_bytes": total, "aggregate_sha256": h.hexdigest()}


def olivares_table(archive, subset, df, log=None):
    rows = []
    pairs = df[["case_id", "case_index"]].drop_duplicates("case_id")
    for i, (cid, idx) in enumerate(pairs.itertuples(index=False, name=None)):
        ind = olivares_indicators(archive.case_x(subset, int(idx)))
        rows.append({"case_id": cid, **{f"olivares_{k}": v for k, v in ind.items()}})
        if log and (i + 1) % 2000 == 0:
            log(f"  Olivares {subset}: {i+1}/{len(pairs)}")
    return pd.DataFrame(rows)


def direction_from_train(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, int)
    ok = np.isfinite(x)
    if ok.sum() < 10 or np.unique(y[ok]).size < 2:
        return 1.0
    return 1.0 if roc_auc_score(y[ok], x[ok]) >= 0.5 else -1.0


def fit_logit(train_df, col, y, seed):
    m = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
    ])
    m.fit(train_df[[col]].to_numpy(float), y)
    return m


def custom_mask(kind, df, pos, neg, thr=None):
    full = np.ones((len(pos), len(neg)), bool)
    if kind == "all":
        return full
    rp = df["res_rmse"].to_numpy(float)[pos]
    rn = df["res_rmse"].to_numpy(float)[neg]
    sp = df["sampson_rmse"].to_numpy(float)[pos]
    sn = df["sampson_rmse"].to_numpy(float)[neg]
    if kind == "residual_matched":
        scale = np.maximum(np.abs(rp[:, None]), np.abs(rn[None, :])) + 1e-12
        return np.abs(rp[:, None] - rn[None, :]) / scale <= 0.10
    if kind == "sampson_close":
        scale = np.maximum(np.abs(sp[:, None]), np.abs(sn[None, :])) + 1e-12
        return np.abs(sp[:, None] - sn[None, :]) / scale <= 0.10
    if kind == "hard_normal_looking":
        if thr is None:
            thr = float(np.nanmedian(np.r_[rp, rn]))
        return np.broadcast_to((rn <= thr)[None, :], full.shape).copy()
    raise ValueError(kind)


def custom_winrate(y, p, groups, df, kind, thr=None):
    per_case, n_pairs = [], []
    for cid in np.unique(groups):
        idx = np.flatnonzero(groups == cid)
        pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
        if not len(pos) or not len(neg):
            continue
        mask = custom_mask(kind, df, pos, neg, thr)
        if not mask.any():
            continue
        diff = p[pos][:, None] - p[neg][None, :]
        s = np.where(diff > 0, 1.0, np.where(diff < 0, 0.0, 0.5))
        per_case.append(float(s[mask].mean()))
        n_pairs.append(int(mask.sum()))
    if len(per_case) < 2:
        return {"win_rate": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
                "n_cases": len(per_case), "n_pairs": int(sum(n_pairs))}
    a = np.asarray(per_case)
    rng = np.random.default_rng(0)
    boots = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(200)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"win_rate": float(a.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "n_cases": len(a), "n_pairs": int(sum(n_pairs))}


def custom_delta(y, pa, pb, groups, df, kind, thr=None):
    aa, bb = [], []
    for cid in np.unique(groups):
        idx = np.flatnonzero(groups == cid)
        pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
        if not len(pos) or not len(neg):
            continue
        mask = custom_mask(kind, df, pos, neg, thr)
        if not mask.any():
            continue
        da = pa[pos][:, None] - pa[neg][None, :]
        db = pb[pos][:, None] - pb[neg][None, :]
        sa = np.where(da > 0, 1.0, np.where(da < 0, 0.0, 0.5))
        sb = np.where(db > 0, 1.0, np.where(db < 0, 0.0, 0.5))
        aa.append(float(sa[mask].mean())); bb.append(float(sb[mask].mean()))
    if len(aa) < 2:
        return {"delta": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "n_cases": len(aa)}
    d = np.asarray(aa) - np.asarray(bb)
    rng = np.random.default_rng(0)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(200)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "n_cases": len(d)}


def main(argv=None):
    args = build_parser().parse_args(argv)
    base = Path(__file__).resolve().parents[1] / "results" / "HAILI_Core12_SPL"
    run_dir = Path(args.run_dir) if args.run_dir else Path(
        json.loads((base / "latest.json").read_text(encoding="utf-8"))["dir"])
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from paths import resolve_dataset
    dataset = resolve_dataset(args.dataset)
    archive = DataArchive(dataset)
    print(f"[v2] run_dir={run_dir} dataset={dataset}")

    id_all = archive.candidates("ID")
    ood_all = archive.candidates("OOD")
    sel = pd.read_csv(run_dir / "splits/selected_case_ids.csv")
    split_ids = {s: set(g.case_id) for s, g in sel.groupby("split")}

    # 1) prediction files: add candidate_id / fitter / case_index
    for split in ("validation", "test", "reserve", "ood"):
        key = "reserve_unused" if split == "reserve" else split
        src = ood_all if key == "ood" else id_all
        frame = src[src.case_id.isin(split_ids[key])].reset_index(drop=True)
        pf = run_dir / f"predictions/{split}_predictions.csv.gz"
        pred = pd.read_csv(pf)
        if len(pred) != len(frame):
            print(f"[v2] WARN length mismatch {split}: pred={len(pred)} frame={len(frame)}")
            continue
        pred.insert(1, "candidate_id", frame.case_id.astype(str) + "__" + frame.fitter.astype(str))
        pred.insert(2, "fitter", frame.fitter.to_numpy())
        if "case_index" in frame.columns:
            pred.insert(3, "case_index", frame.case_index.to_numpy())
        pred["score_version"] = "raw+sigmoid+isotonic"
        pred.to_csv(pf, index=False)
    print("[v2] prediction files enriched with candidate_id/fitter")

    # 2) build split frames with Core12 + Olivares for baseline statistics
    frames = {}
    for split in ("train", "validation", "test", "reserve_unused", "ood"):
        src = ood_all if split == "ood" else id_all
        f = src[src.case_id.isin(split_ids[split])].reset_index(drop=True)
        f = attach_all(archive, "OOD" if split == "ood" else "ID", f, print)
        f = f.merge(olivares_table(archive, "OOD" if split == "ood" else "ID", f, print),
                    on="case_id", how="left")
        frames[split] = f
    train = frames["train"]
    ytr = train[cfg.LABEL_COLUMN].to_numpy(int)

    # 3) baseline direction/logit training on TRAIN; save per-candidate baseline scores
    base_cols = ["sampson_rmse", "res_rmse", "res_median_abs", "odr_rmse", "radial_rmse",
                 "alg_rmse", "olivares_A", "olivares_B", "olivares_C", "olivares_D"]
    dirs, logits = {}, {}
    for col in base_cols:
        dirs[col] = direction_from_train(train[col], ytr)
        if col in train.columns:
            logits[col] = fit_logit(train, col, ytr, 20261126)
    # FLS on TRAIN C+D
    case_dev = train.groupby("case_id", as_index=False).agg(
        {"olivares_C": "first", "olivares_D": "first", cfg.LABEL_COLUMN: "mean"})
    fls = OlivaresFLS(epochs=60, seed=20261126).fit(case_dev)

    for split, f in frames.items():
        if split == "train":
            continue
        out = pd.DataFrame({
            "case_id": f.case_id,
            "candidate_id": f.case_id.astype(str) + "__" + f.fitter.astype(str),
            "fitter": f.fitter,
            cfg.LABEL_COLUMN: f[cfg.LABEL_COLUMN].to_numpy(int),
        })
        for col in base_cols:
            raw = dirs[col] * f[col].to_numpy(float)
            out[f"score_{col}_raw"] = raw
            if col in logits:
                p = np.clip(logits[col].predict_proba(f[[col]].to_numpy(float))[:, 1], 0, 1)
                out[f"score_{col}_logit"] = p
        out["score_Olivares_C_D_FLS"] = fls.predict_proba(f[["case_id", "olivares_C", "olivares_D"]])
        name = "reserve" if split == "reserve_unused" else split
        out.to_csv(run_dir / f"predictions/baselines_{name}.csv.gz", index=False)
    pd.DataFrame([{"metric": k, "direction": v} for k, v in dirs.items()]).to_csv(
        run_dir / "metrics/baseline_directions.csv", index=False)
    print("[v2] baseline per-candidate scores saved")

    # 4) protocol revision (do not modify original protocol)
    revision = {
        "revision_id": "protocol_revision_v2_no_fresh",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "decision": "Do not generate Fresh-ID/Fresh-Patchy/Fresh-Unseen in this pass.",
        "T5_redefinition": "Existing ID Partition Consistency and Patchy Shift Analysis",
        "history": "TEST/RESERVE/Patchy were inspected previously and remain exploratory.",
        "hard_normal_looking_rule": "TRAIN reliable-candidate res_rmse median; fixed before evaluation",
        "train_threshold": float(np.nanmedian(train.loc[train[cfg.LABEL_COLUMN].eq(1), "res_rmse"])),
        "old_protocol_unchanged": True,
    }
    run_dir.joinpath("docs/protocol_revision_v2.json").write_text(
        json.dumps(revision, ensure_ascii=False, indent=2), encoding="utf-8")
    run_dir.joinpath("docs/protocol_revision_v2.md").write_text(
        "# Protocol Revision v2\n\n"
        "- No new data are generated in this repair pass.\n"
        "- T5 is renamed: Existing ID Partition Consistency and Patchy Shift Analysis.\n"
        "- TEST/RESERVE/Patchy remain historical exploratory comparisons.\n"
        f"- hard_normal_looking threshold fixed from TRAIN reliable res_rmse median: {revision['train_threshold']:.6g}.\n"
        "- Original experiment_protocol.json is preserved unchanged.\n",
        encoding="utf-8")

    # 5) T3 recomputation with TRAIN threshold and score_version labels
    rows, drows = [], []
    pred_file = run_dir / "predictions/validation_predictions.csv.gz"
    vp = pd.read_csv(pred_file)
    val = frames["validation"].reset_index(drop=True)
    if len(vp) == len(val):
        y = val[cfg.LABEL_COLUMN].to_numpy(int); g = val.case_id.to_numpy()
        ph = vp["score_isotonic"].to_numpy(float)
        ps = -val["sampson_rmse"].to_numpy(float)
        thr = revision["train_threshold"]
        for kind in ("all", "sampson_close", "residual_matched", "hard_normal_looking"):
            r = custom_winrate(y, ph, g, val, kind, thr)
            r.update({"subset": kind, "method": "HAILI-Core12", "score_version": "isotonic",
                      "threshold_source": "TRAIN" if kind == "hard_normal_looking" else "fixed_1.10"})
            rows.append(r)
            rb = custom_winrate(y, ps, g, val, kind, thr)
            rb.update({"subset": kind, "method": "Sampson", "score_version": "raw_direction",
                       "threshold_source": "TRAIN" if kind == "hard_normal_looking" else "fixed_1.10"})
            rows.append(rb)
            d = custom_delta(y, ph, ps, g, val, kind, thr)
            d.update({"subset": kind, "comparison": "HAILI-Core12 - Sampson",
                      "score_version": "HAILI=isotonic, Sampson=raw_direction",
                      "threshold_source": "TRAIN" if kind == "hard_normal_looking" else "fixed_1.10"})
            drows.append(d)
    pd.DataFrame(rows).to_csv(run_dir / "metrics/T3_same_case_train_threshold.csv", index=False)
    pd.DataFrame(drows).to_csv(run_dir / "metrics/T3_paired_winrate_delta_train_threshold.csv", index=False)
    print("[v2] T3 TRAIN-threshold statistics saved")

    # 6) hashes: full data inventory + model hashes + source snapshot
    inv = data_inventory_hash(dataset)
    run_dir.joinpath("metrics/data_inventory_sha256.json").write_text(
        json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8")
    model_hashes = {}
    for p in (run_dir / "models").rglob("*.joblib"):
        model_hashes[p.relative_to(run_dir).as_posix()] = sha256_file(p)
    run_dir.joinpath("metrics/model_sha256.json").write_text(
        json.dumps(model_hashes, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[v2] data/model hashes saved")

    # 7) sync lite and add source snapshot
    lite = run_dir.parent / f"{run_dir.name}_lite"
    if lite.exists():
        shutil.rmtree(lite)
    lite.mkdir()
    n = 0
    for p in run_dir.rglob("*"):
        if p.is_file() and p.suffix not in (".joblib", ".db"):
            t = lite / p.relative_to(run_dir)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, t)
            n += 1
    src_dir = lite / "source" / "core12"
    src_dir.mkdir(parents=True, exist_ok=True)
    for p in (Path(__file__).resolve().parent).glob("*.py"):
        shutil.copy2(p, src_dir / p.name)
    lite.joinpath("models/README.txt").write_text(
        "Model weights are intentionally omitted from the lite archive. "
        "They remain in the full run directory; see metrics/model_sha256.json for hashes.\n",
        encoding="utf-8")
    n += len(list(src_dir.glob("*.py")))
    print(f"[v2] lite synced: {n} files")

    # 8) regenerate lite zip
    zip_path = run_dir.parent / f"{lite.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in lite.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(lite.parent))
    print(f"[v2] zip created: {zip_path}")


if __name__ == "__main__":
    main()
