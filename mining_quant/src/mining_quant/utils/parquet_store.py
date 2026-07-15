"""
Versioned Parquet persistence layer.

All writes are time-stamped so the full history of computations is
preserved. Reads default to the latest version but support point-in-time
lookups for backtesting.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


class ParquetStore:
    """Versioned Parquet file store for intermediate computation results.

    Parameters
    ----------
    base_dir : Path
        Root directory for Parquet outputs. Subdirectories are created
        automatically per ``key``.

    Notes
    -----
    File naming convention::

        {base_dir}/{key}/{key}_{YYYYMMDD_HHMMSS}.parquet

    The ``{YYYYMMDD_HHMMSS}`` suffix is the UTC write time, which makes
    lexicographic ordering equivalent to chronological ordering.
    """

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = Path(base_dir)
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def write(
        self,
        df: pd.DataFrame,
        key: str,
        partition_cols: list[str] | None = None,
    ) -> Path:
        """Write a DataFrame to a versioned Parquet file.

        Parameters
        ----------
        df : pd.DataFrame
            Data to persist.
        key : str
            Logical name for this dataset (e.g. ``"prices"``,
            ``"composite_scores"``).
        partition_cols : list of str or None
            Columns to use for Hive-style partitioning. If None, a single
            flat file is written.

        Returns
        -------
        Path
            Absolute path of the written file (or partition root directory).
        """
        out_dir = self._base_dir / key
        out_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"{key}_{ts}.parquet"

        table = pa.Table.from_pandas(df, preserve_index=True)

        if partition_cols:
            pq.write_to_dataset(
                table,
                root_path=str(out_dir / f"{key}_{ts}"),
                partition_cols=partition_cols,
            )
            return out_dir / f"{key}_{ts}"

        pq.write_table(table, str(out_path))
        return out_path

    def read(
        self,
        key: str,
        as_of_date: pd.Timestamp | None = None,
        columns: list[str] | None = None,
    ) -> pd.DataFrame:
        """Read the latest (or as-of) version of a dataset.

        Parameters
        ----------
        key : str
            Logical dataset name.
        as_of_date : pd.Timestamp or None
            If provided, reads the latest version written on or before
            this date. If None, reads the absolute latest version.
        columns : list of str or None
            Column pruning for performance. If None, all columns are read.

        Returns
        -------
        pd.DataFrame
            Loaded data.

        Raises
        ------
        FileNotFoundError
            If no files exist for the given ``key`` (and optional date).
        """
        key_dir = self._base_dir / key
        if not key_dir.exists():
            raise FileNotFoundError(
                f"No data found for key '{key}' in {self._base_dir}"
            )

        candidates = sorted(key_dir.glob(f"{key}_*.parquet"))
        if not candidates:
            # Check for partitioned datasets.
            candidates = sorted(
                [p for p in key_dir.iterdir() if p.is_dir()],
                key=lambda p: p.name,
            )

        if not candidates:
            raise FileNotFoundError(
                f"No Parquet files found for key '{key}' in {key_dir}"
            )

        if as_of_date is not None:
            cutoff_str = as_of_date.strftime("%Y%m%d_%H%M%S")
            eligible = [
                p for p in candidates
                if self._extract_timestamp(p.name, key) <= cutoff_str
            ]
            if not eligible:
                raise FileNotFoundError(
                    f"No data for key '{key}' on or before {as_of_date.date()}"
                )
            target = eligible[-1]
        else:
            target = candidates[-1]

        if target.is_dir():
            table = pq.read_table(str(target), columns=columns)
        else:
            table = pq.read_table(str(target), columns=columns)

        return table.to_pandas()

    def latest_path(self, key: str) -> "Path | None":
        """Return the path of the most recently written file for ``key``.

        Parameters
        ----------
        key : str
            Logical dataset name.

        Returns
        -------
        Path or None
            Absolute path of the latest Parquet file (or partition dir),
            or ``None`` if no data exists for ``key``.
        """
        key_dir = self._base_dir / key
        if not key_dir.exists():
            return None
        candidates = sorted(key_dir.glob(f"{key}_*.parquet"))
        if not candidates:
            candidates = sorted(
                [p for p in key_dir.iterdir() if p.is_dir()],
                key=lambda p: p.name,
            )
        if not candidates:
            return None
        return candidates[-1]

    def last_modified(self, key: str) -> "datetime | None":
        """Return the UTC write-time of the most recent snapshot for ``key``.

        The timestamp is derived from the filename suffix (``YYYYMMDD_HHMMSS``)
        rather than the filesystem mtime so it survives copies / migrations.

        Parameters
        ----------
        key : str
            Logical dataset name.

        Returns
        -------
        datetime or None
            Naive UTC datetime, or ``None`` if no data exists.
        """
        path = self.latest_path(key)
        if path is None:
            return None
        ts_str = self._extract_timestamp(path.name, key)
        try:
            return datetime.strptime(ts_str, "%Y%m%d_%H%M%S")
        except ValueError:
            # Fall back to filesystem mtime if filename pattern doesn't match.
            return datetime.utcfromtimestamp(path.stat().st_mtime)

    def list_versions(self, key: str) -> list[str]:
        """List all available versions for a key.

        Parameters
        ----------
        key : str
            Logical dataset name.

        Returns
        -------
        list of str
            Sorted list of timestamp suffixes (``YYYYMMDD_HHMMSS``).
        """
        key_dir = self._base_dir / key
        if not key_dir.exists():
            return []
        files = sorted(key_dir.glob(f"{key}_*.parquet"))
        return [self._extract_timestamp(f.name, key) for f in files]

    @staticmethod
    def _extract_timestamp(filename: str, key: str) -> str:
        """Extract the ``YYYYMMDD_HHMMSS`` timestamp from a filename.

        Parameters
        ----------
        filename : str
            File name (not full path).
        key : str
            Dataset key used as prefix.

        Returns
        -------
        str
            Timestamp portion of the filename.
        """
        # Pattern: {key}_{YYYYMMDD_HHMMSS}.parquet
        stem = filename.replace(".parquet", "")
        prefix = f"{key}_"
        if stem.startswith(prefix):
            return stem[len(prefix):]
        return stem
