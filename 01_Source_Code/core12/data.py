"""同时兼容 ZIP 归档与解压目录的数据加载器。

绝不修改原始数据；只读取。case 分组信息直接来自表内 split 列。
"""
from __future__ import annotations

import gzip
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import LABEL_COLUMN


class DataArchive:
    """只读归档访问器，支持目录与 ZIP。"""

    def __init__(self, root):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"dataset not found: {self.root}")
        self.is_zip = self.root.suffix.lower() == ".zip"
        self._zf = zipfile.ZipFile(self.root) if self.is_zip else None
        self._names = self._zf.namelist() if self.is_zip else None

    def _member(self, rel: str) -> str | Path:
        rel = rel.replace("\\", "/").lstrip("/")
        if not self.is_zip:
            p = self.root / rel
            if not p.exists():
                raise FileNotFoundError(p)
            return p
        matches = [n for n in self._names if n.replace("\\", "/").endswith(rel)]
        if not matches:
            raise FileNotFoundError(f"{rel} not found in {self.root}")
        # 选择路径最短者，避免同名深层副本
        return sorted(matches, key=len)[0]

    def _open_binary(self, rel: str):
        m = self._member(rel)
        if self.is_zip:
            return io.BytesIO(self._zf.read(m))
        return open(m, "rb")

    def read_table(self, rel: str, **kwargs) -> pd.DataFrame:
        m = self._member(rel)
        if self.is_zip:
            raw = io.BytesIO(self._zf.read(m))
            if str(m).lower().endswith(".gz"):
                raw = io.BytesIO(gzip.decompress(raw.getvalue()))
            return pd.read_csv(raw, **kwargs)
        # 传路径让 pandas 自动识别 .gz 压缩
        return pd.read_csv(m, **kwargs)

    def table(self, subset: str, name: str = "eligible_candidates") -> pd.DataFrame:
        return self.read_table(f"{subset}/tables/{name}.csv.gz")

    def candidates(self, subset: str = "ID", eligible_only: bool = True) -> pd.DataFrame:
        """读取候选表；默认仅保留 rf_eligible=1 且 label_valid=1。"""
        df = self.table(subset, "eligible_candidates")
        if eligible_only:
            mask = df["rf_eligible"].eq(1) & df["label_valid"].eq(1)
            df = df.loc[mask].copy()
        return df.reset_index(drop=True)

    def case_plan(self, subset: str = "ID") -> pd.DataFrame:
        return self.table(subset, "case_plan")

    def case_x(self, subset: str, case_index: int) -> np.ndarray:
        rel = f"{subset}/cases/{int(case_index):06d}.npz"
        with self._open_binary(rel) as f:
            with np.load(f, allow_pickle=True) as z:
                return np.asarray(z["X"], dtype=float)

    def iter_case_x(self, subset: str, case_indices):
        for idx in case_indices:
            yield int(idx), self.case_x(subset, int(idx))

    @staticmethod
    def check_case_groups(df: pd.DataFrame) -> None:
        """同一 case 的所有候选必须属于唯一分区。"""
        bad = df.groupby("case_id")["split"].nunique()
        bad = bad[bad > 1]
        if len(bad):
            raise ValueError(f"case cross-split leakage detected: {list(bad.index[:5])}")

    @staticmethod
    def filtered(df: pd.DataFrame, split: str) -> pd.DataFrame:
        return df.loc[df["split"].eq(split)].copy()


def split_case_ids(df: pd.DataFrame, split: str) -> np.ndarray:
    return np.sort(df.loc[df["split"].eq(split), "case_id"].unique())


def assert_label_binary(df: pd.DataFrame) -> None:
    vals = set(pd.to_numeric(df[LABEL_COLUMN], errors="coerce").dropna().unique().tolist())
    if not vals.issubset({0.0, 1.0}) or len(vals) != 2:
        raise ValueError(f"label column must be binary {0,1}, got {vals}")
