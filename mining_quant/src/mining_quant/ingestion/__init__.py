"""
Data ingestion layer — all loaders available from this package.

Quick reference
---------------

+----------------------------+----------------------------------+-----------+
| Class                      | Data                             | Cadence   |
+============================+==================================+===========+
| MarketDataIngestor         | OHLCV + ADV (yfinance)           | Daily     |
| CommodityLoader            | Commodity spot + curve (yfinance)| Daily     |
| MacroLoader                | FRED macro series                | Daily     |
| WorldBankLoader            | Pink Sheet + mid-cycle prices    | Monthly   |
| FMPLoader                  | Fundamentals (FMP free tier)     | Monthly   |
| FundamentalLoader          | Manual CSV fundamentals          | On-demand |
| ETFHoldingsLoader          | ETF constituent weights (CSVs)   | Monthly   |
+----------------------------+----------------------------------+-----------+

All loaders inherit from ``BaseIngestor`` and follow the lifecycle:
    fetch() → validate() → _persist()  (orchestrated by run())
"""

from mining_quant.ingestion.base import BaseIngestor
from mining_quant.ingestion.commodity_loader import CommodityLoader
from mining_quant.ingestion.etf_holdings_loader import ETFHoldingsLoader
from mining_quant.ingestion.fmp_loader import FMPLoader
from mining_quant.ingestion.fundamental_loader import FundamentalLoader
from mining_quant.ingestion.macro_loader import MacroLoader
from mining_quant.ingestion.market_data import MarketDataIngestor
from mining_quant.ingestion.world_bank_loader import WorldBankLoader

__all__ = [
    "BaseIngestor",
    "CommodityLoader",
    "ETFHoldingsLoader",
    "FMPLoader",
    "FundamentalLoader",
    "MacroLoader",
    "MarketDataIngestor",
    "WorldBankLoader",
]
