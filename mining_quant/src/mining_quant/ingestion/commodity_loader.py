"""
Commodity price ingestor — spot and futures from yfinance; LME from CSV.

Commodities tracked:
    Cu  — Copper     (HG=F on COMEX)
    Au  — Gold       (GC=F on COMEX)
    Ag  — Silver     (SI=F on COMEX)
    Zn  — Zinc       (via ETF proxy ZW=F or manual)
    Ni  — Nickel     (via ETF proxy or manual)
    Fe  — Iron Ore   (SGX TIO futures not on yfinance; use ETF proxy)
    Li  — Lithium    (LIT ETF as proxy)

Outputs:
    processed/commodity_prices.parquet   — daily spot prices
    processed/futures_curves.parquet     — front-6 contract levels
    processed/lme_inventories.parquet    — LME on-warrant stocks (CSV)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.parquet_store import ParquetStore
from mining_quant.utils.validators import validate_columns_present

from .base import BaseIngestor


# Mapping: internal commodity name → yfinance continuous futures symbol.
SPOT_SYMBOL_MAP: dict[str, str] = {
    "copper": "HG=F",
    "gold": "GC=F",
    "silver": "SI=F",
    "crude_oil": "CL=F",    # macro proxy
    "natural_gas": "NG=F",  # macro proxy
    "aluminium": "ALI=F",
    "lithium_etf": "LIT",   # ETF proxy for lithium price
    "iron_ore_etf": "VALE",  # ETF proxy (no direct iron ore futures on yfinance)
}

# Front-N contracts for curve shape (approximate symbol patterns).
# Note: yfinance does not expose a clean futures curve API, so we use
# the nearest available symbols and document the limitation.
FUTURES_CURVE_MAP: dict[str, list[str]] = {
    "copper": ["HG=F"],       # Only continuous contract freely available
    "gold":   ["GC=F"],
    "silver": ["SI=F"],
}

_PARQUET_KEY_PRICES = "commodity_prices"
_PARQUET_KEY_CURVES = "futures_curves"
_PARQUET_KEY_LME = "lme_inventories"


class CommodityLoader(BaseIngestor):
    """Fetch commodity spot prices, futures curve proxies, and LME inventories.

    Parameters
    ----------
    store : ParquetStore
    audit_log : AuditLog
    raw_dir : Path
        Directory containing manually maintained LME inventory CSV files.
    symbol_map : dict or None
        Override the default ``SPOT_SYMBOL_MAP``.
    """

    def __init__(
        self,
        store: ParquetStore,
        audit_log: AuditLog,
        raw_dir: Path,
        symbol_map: dict[str, str] | None = None,
    ) -> None:
        super().__init__(store, audit_log)
        self._raw_dir = Path(raw_dir)
        self._symbol_map = symbol_map or SPOT_SYMBOL_MAP

    def fetch(
        self,
        start_date: str = "2015-01-01",
        end_date: str | None = None,
        **kwargs: object,
    ) -> pd.DataFrame:
        """Download spot price series for all commodities.

        Parameters
        ----------
        start_date : str
        end_date : str or None

        Returns
        -------
        pd.DataFrame
            Wide DataFrame indexed by date; one column per commodity.
        """
        symbols = list(self._symbol_map.values())
        raw = yf.download(
            tickers=symbols,
            start=start_date,
            end=end_date or pd.Timestamp.today().strftime("%Y-%m-%d"),
            auto_adjust=True,
            progress=False,
        )

        if raw.empty:
            return pd.DataFrame()

        # Extract closing prices.
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw.xs("Close", axis=1, level=0)
        else:
            close = raw[["Close"]].rename(columns={"Close": symbols[0]})

        # Rename columns from yfinance symbols back to commodity names.
        inv_map = {v: k for k, v in self._symbol_map.items()}
        close = close.rename(columns=inv_map)
        close.index.name = "date"
        return close

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate commodity prices DataFrame.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """
        if df.empty:
            return df
        # At minimum, copper and gold should be present.
        for commodity in ["copper", "gold"]:
            if commodity not in df.columns:
                import warnings
                warnings.warn(
                    f"Commodity '{commodity}' not found in fetched data.",
                    UserWarning,
                    stacklevel=2,
                )
        return df.dropna(how="all")

    def _persist(self, df: pd.DataFrame) -> Path:
        return self._store.write(df, key=_PARQUET_KEY_PRICES)

    # ------------------------------------------------------------------ extra

    def compute_curve_shape(
        self,
        futures_df: pd.DataFrame,
        front_col: str,
        back_col: str,
    ) -> pd.DataFrame:
        """Compute futures curve shape (backwardation vs. contango).

        Parameters
        ----------
        futures_df : pd.DataFrame
            DataFrame with date index; columns are front and back contract
            price series.
        front_col : str
            Column name for the front (nearest) contract.
        back_col : str
            Column name for the deferred (back) contract.

        Returns
        -------
        pd.DataFrame
            Columns: ``slope_annualised``, ``is_backwardated`` (bool).

        Notes
        -----
        Slope is computed as::

            slope = (back_price / front_price - 1)

        Negative slope → front > back → backwardation (bullish).
        Positive slope → front < back → contango (bearish).
        """
        validate_columns_present(
            futures_df, [front_col, back_col], label="futures_df"
        )
        slope = futures_df[back_col] / futures_df[front_col] - 1.0
        # Annualise assuming ~6 months between contracts.
        slope_ann = slope * 2.0
        return pd.DataFrame(
            {
                "slope_annualised": slope_ann,
                "is_backwardated": slope < 0,
            },
            index=futures_df.index,
        )

    def load_lme_inventories(self, filepath: Path | None = None) -> pd.DataFrame:
        """Load LME on-warrant inventory levels from CSV.

        The canonical schema for the ``lme_inventories`` store key is
        ``(date, metal, stocks_tonnes)`` — matching ``LMEScraper`` output and
        the weekly corroboration consumer.

        Parameters
        ----------
        filepath : Path or None
            Path to inventory CSV. Defaults to
            ``raw_dir/lme_inventories/lme_inventories.csv``.

        Returns
        -------
        pd.DataFrame
            Columns: date, metal, stocks_tonnes.

        Notes
        -----
        Expected CSV columns: ``date``, ``metal``, ``stocks_tonnes``.
        Legacy CSVs with ``commodity``/``inventory_tonnes`` columns are
        automatically renamed for backwards compatibility.
        """
        if filepath is None:
            filepath = self._raw_dir / "lme_inventories" / "lme_inventories.csv"

        if not filepath.exists():
            import warnings
            warnings.warn(
                f"LME inventory file not found: {filepath}. "
                "Returning empty DataFrame.",
                UserWarning,
                stacklevel=2,
            )
            return pd.DataFrame(columns=["date", "metal", "stocks_tonnes"])

        df = pd.read_csv(filepath)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

        # Backwards-compat: rename legacy column names to canonical schema.
        df = df.rename(columns={
            "commodity": "metal",
            "inventory_tonnes": "stocks_tonnes",
        })

        validate_columns_present(
            df, ["date", "metal", "stocks_tonnes"],
            label="lme_inventories.csv",
        )
        df["date"] = pd.to_datetime(df["date"])
        df["stocks_tonnes"] = pd.to_numeric(df["stocks_tonnes"], errors="coerce")
        self._store.write(df, key=_PARQUET_KEY_LME)
        return df
