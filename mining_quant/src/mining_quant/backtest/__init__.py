"""
Walk-forward backtester for mining_quant.backtest.

Build order (each must pass before proceeding):
  B1  config.py            – BacktestConfig + make_date_grid
  B2  pit_harness.py       – PITHarness (the integrity layer)
  B3  factor_eval.py       – IC / breadth / fundamental-law  ★ GATE
  B4  engine.py            – PIT replay loop driving RebalanceEngine
  B5  returns.py           – drift-correct, net-of-cost returns
  B6  walk_forward.py      – out-of-sample parameter resolution
  B7  audit.py             – survivorship + robustness disclosure
  B8  report.py            – full backtest report

Design principle: replay, don't re-implement.  Call the real
RebalanceEngine; never duplicate strategy logic here.
"""

from mining_quant.backtest.config import BacktestConfig, make_date_grid
from mining_quant.backtest.pit_harness import LookAheadError, PITHarness

__all__ = [
    "BacktestConfig",
    "make_date_grid",
    "LookAheadError",
    "PITHarness",
]
