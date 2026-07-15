"""
Append-only audit trail for all scoring and portfolio computations.

Every function that produces a score or portfolio weight should call
``AuditLog.record()`` so that any output can be traced back to its
exact input data and parameters.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from mining_quant.utils.db import create_schema, get_engine


class AuditLog:
    """Append-only audit trail stored in SQLite.

    Parameters
    ----------
    engine : Engine
        Connected SQLAlchemy engine. Use ``AuditLog.from_path`` for
        convenience construction from a file path.

    Notes
    -----
    Schema (``audit_log`` table):

    * ``id`` — auto-increment primary key
    * ``timestamp`` — UTC datetime of the record
    * ``module`` — Python module name
    * ``function`` — function or method name
    * ``as_of_date`` — ISO-8601 date string for the computation date
    * ``input_hash`` — SHA-256 of the serialised input data
    * ``output_hash`` — SHA-256 of the serialised output
    * ``params_json`` — JSON-serialised parameters
    * ``row_count`` — number of rows in the output
    * ``notes`` — free-text annotation
    """

    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        create_schema(engine)

    @classmethod
    def from_path(cls, db_path: Path) -> "AuditLog":
        """Construct an AuditLog connected to a SQLite file.

        Parameters
        ----------
        db_path : Path
            Path to the SQLite ``.db`` file.

        Returns
        -------
        AuditLog
            Ready-to-use audit log instance.
        """
        engine = get_engine(db_path)
        return cls(engine)

    def record(
        self,
        module: str,
        function: str,
        as_of_date: pd.Timestamp | None,
        inputs: dict[str, Any],
        output: pd.DataFrame | pd.Series | None,
        params: dict[str, Any] | None = None,
        notes: str | None = None,
    ) -> None:
        """Append an audit record.

        Parameters
        ----------
        module : str
            Python module name (e.g. ``"mining_quant.factors.quality_factor"``).
        function : str
            Function or method name.
        as_of_date : pd.Timestamp or None
            Computation date.
        inputs : dict
            Input data descriptor. Values are hashed, not stored raw, so
            passing DataFrames is acceptable (they are serialised to bytes
            for hashing only).
        output : pd.DataFrame, pd.Series, or None
            Computation output (hashed; not stored raw).
        params : dict or None
            Parameters used in the computation. Must be JSON-serialisable.
        notes : str or None
            Optional free-text annotation.
        """
        input_hash = self._hash_object(inputs)
        output_hash = self._hash_object(output) if output is not None else None
        row_count = (
            len(output) if output is not None else None
        )
        as_of_str = (
            as_of_date.strftime("%Y-%m-%d")
            if as_of_date is not None
            else None
        )

        try:
            params_json = json.dumps(params, default=str)
        except (TypeError, ValueError):
            params_json = str(params)

        stmt = text(
            """
            INSERT INTO audit_log
                (timestamp, module, function, as_of_date,
                 input_hash, output_hash, params_json, row_count, notes)
            VALUES
                (:ts, :module, :function, :as_of_date,
                 :input_hash, :output_hash, :params_json, :row_count, :notes)
            """
        )

        with self._engine.connect() as conn:
            conn.execute(
                stmt,
                {
                    "ts": datetime.now(tz=timezone.utc).replace(tzinfo=None),
                    "module": module,
                    "function": function,
                    "as_of_date": as_of_str,
                    "input_hash": input_hash,
                    "output_hash": output_hash,
                    "params_json": params_json,
                    "row_count": row_count,
                    "notes": notes,
                },
            )
            conn.commit()

    def query_lineage(self, output_hash: str) -> list[dict[str, Any]]:
        """Find the audit record(s) that produced a given output hash.

        Parameters
        ----------
        output_hash : str
            SHA-256 hex string of the output to trace.

        Returns
        -------
        list of dict
            Matching audit records as dictionaries.
        """
        stmt = text(
            "SELECT * FROM audit_log WHERE output_hash = :h ORDER BY id DESC"
        )
        with self._engine.connect() as conn:
            rows = conn.execute(stmt, {"h": output_hash}).mappings().all()
        return [dict(r) for r in rows]

    def recent(self, n: int = 20) -> list[dict[str, Any]]:
        """Return the ``n`` most recent audit records.

        Parameters
        ----------
        n : int
            Number of records to return.

        Returns
        -------
        list of dict
        """
        stmt = text(
            "SELECT * FROM audit_log ORDER BY id DESC LIMIT :n"
        )
        with self._engine.connect() as conn:
            rows = conn.execute(stmt, {"n": n}).mappings().all()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    @staticmethod
    def _hash_object(obj: Any) -> str:
        """Return a SHA-256 hex digest of a Python object.

        DataFrames and Series are serialised to their byte representation
        before hashing. Other objects use ``str()`` as a fallback.

        Parameters
        ----------
        obj : any
            Object to hash.

        Returns
        -------
        str
            64-character hex digest.
        """
        if isinstance(obj, (pd.DataFrame, pd.Series)):
            raw = pd.util.hash_pandas_object(obj, index=True).values.tobytes()
        elif isinstance(obj, dict):
            try:
                raw = json.dumps(obj, sort_keys=True, default=str).encode()
            except (TypeError, ValueError):
                raw = str(obj).encode()
        elif isinstance(obj, bytes):
            raw = obj
        else:
            raw = str(obj).encode()

        return hashlib.sha256(raw).hexdigest()
