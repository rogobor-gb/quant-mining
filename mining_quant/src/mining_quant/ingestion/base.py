"""
Abstract base class for all data ingestors.

Ingestors are responsible for fetching raw data, normalising column names
and dtypes, validating the schema, persisting the result, and recording
an audit entry. They must NOT perform business logic (no factor computation,
no scoring, no portfolio construction).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.parquet_store import ParquetStore


class BaseIngestor(ABC):
    """Abstract base for all data ingestors.

    Parameters
    ----------
    store : ParquetStore
        Persistence layer for Parquet outputs.
    audit_log : AuditLog
        Audit trail for recording data pulls.

    Notes
    -----
    Concrete subclasses must implement:

    * ``fetch(**kwargs) -> pd.DataFrame`` — pull raw data from source.
    * ``validate(df) -> pd.DataFrame`` — enforce schema; raise on violation.
    * ``_persist(df) -> None`` — write to Parquet store via ``self._store``.

    The ``run(**kwargs)`` method orchestrates these steps and should not
    normally be overridden.
    """

    def __init__(self, store: ParquetStore, audit_log: AuditLog) -> None:
        self._store = store
        self._audit_log = audit_log

    @abstractmethod
    def fetch(self, **kwargs: object) -> pd.DataFrame:
        """Fetch raw data from the data source.

        Returns
        -------
        pd.DataFrame
            Raw data; column names and dtypes may not yet be normalised.
        """
        ...

    @abstractmethod
    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and normalise the DataFrame schema.

        Parameters
        ----------
        df : pd.DataFrame
            Raw data returned by ``fetch``.

        Returns
        -------
        pd.DataFrame
            Validated data with normalised column names and dtypes.

        Raises
        ------
        ValueError
            On any schema violation (missing columns, bad dtypes, etc.).
        """
        ...

    @abstractmethod
    def _persist(self, df: pd.DataFrame) -> Path:
        """Write the validated DataFrame to the Parquet store.

        Parameters
        ----------
        df : pd.DataFrame
            Validated data ready for persistence.

        Returns
        -------
        Path
            Path of the written Parquet file.
        """
        ...

    def run(self, **kwargs: object) -> pd.DataFrame:
        """Execute the full ingest lifecycle: fetch → validate → persist → audit.

        Parameters
        ----------
        **kwargs
            Forwarded to ``fetch``.

        Returns
        -------
        pd.DataFrame
            Validated data (same object written to store).
        """
        module = self.__class__.__module__
        class_name = self.__class__.__name__

        df = self.fetch(**kwargs)
        df = self.validate(df)
        self._persist(df)

        self._audit_log.record(
            module=module,
            function=f"{class_name}.run",
            as_of_date=None,
            inputs={"kwargs": str(kwargs)},
            output=df,
            params={"rows": len(df), "columns": list(df.columns)},
        )

        return df
