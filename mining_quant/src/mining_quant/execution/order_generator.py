"""
Order generator — converts weight deltas into a tradeable order list.

Outputs are written to both Parquet (for programmatic consumption) and
CSV (for manual review and broker upload).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def generate_orders(
    current_weights: pd.Series,
    target_weights: pd.Series,
    portfolio_nav: float,
    as_of_date: pd.Timestamp,
    price_series: pd.Series | None = None,
    output_dir: Path | None = None,
) -> pd.DataFrame:
    """Generate a trade order list from current to target weights.

    Parameters
    ----------
    current_weights : pd.Series
        Current portfolio weights indexed by ticker.
    target_weights : pd.Series
        Target portfolio weights indexed by ticker.
    portfolio_nav : float
        Total portfolio NAV in USD.
    as_of_date : pd.Timestamp
        Date for which orders are being generated.
    price_series : pd.Series or None
        Latest prices indexed by ticker. Used to compute approximate
        share counts. If None, share counts are omitted.
    output_dir : Path or None
        If provided, orders are written to ``{output_dir}/orders_{date}.parquet``
        and ``{output_dir}/orders_{date}.csv``.

    Returns
    -------
    pd.DataFrame
        Columns: ticker, side, weight_delta, notional_usd, shares_approx
        (if price_series provided), as_of_date.
    """
    all_tickers = current_weights.index.union(target_weights.index)
    curr = current_weights.reindex(all_tickers, fill_value=0.0)
    tgt = target_weights.reindex(all_tickers, fill_value=0.0)

    delta = tgt - curr
    # Only generate orders for meaningful changes (> 1 bp).
    delta = delta[delta.abs() > 1e-4]

    if delta.empty:
        return pd.DataFrame(
            columns=["side", "weight_delta", "notional_usd", "shares_approx",
                     "as_of_date"]
        )

    notional = delta * portfolio_nav
    side = delta.apply(lambda x: "BUY" if x > 0 else "SELL")

    shares_approx = pd.Series(float("nan"), index=delta.index)
    if price_series is not None:
        prices = price_series.reindex(delta.index)
        shares_approx = (notional.abs() / prices).round(0)

    orders = pd.DataFrame(
        {
            "side": side,
            "weight_delta": delta,
            "notional_usd": notional,
            "shares_approx": shares_approx,
            "as_of_date": as_of_date,
        }
    )
    orders.index.name = "ticker"

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        date_str = as_of_date.strftime("%Y%m%d")
        orders.to_parquet(output_dir / f"orders_{date_str}.parquet")
        orders.to_csv(output_dir / f"orders_{date_str}.csv")

    return orders
