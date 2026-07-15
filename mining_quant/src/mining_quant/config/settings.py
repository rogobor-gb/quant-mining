"""
Central application settings.

All runtime constants and configuration live here. Business-logic modules
must not hardcode values — they import from this module instead.
"""

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# src/mining_quant/config/settings.py → project root is 4 levels up
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent


class Settings(BaseSettings):
    """Application settings, loaded from environment variables / .env file.

    Parameters
    ----------
    fred_api_key : str
        API key for FRED (Federal Reserve Economic Data).
    quandl_api_key : str
        API key for Quandl/Nasdaq Data Link (optional).
    data_raw_dir : Path
        Directory for raw input files (CSV drops, ETF holdings, etc.).
    data_processed_dir : Path
        Directory for processed Parquet outputs.
    db_path : Path
        Path to the SQLite audit-log database.
    universe_file : Path
        Path to ``universe.yaml``.
    cycle_params_file : Path
        Path to ``cycle_params.yaml``.
    portfolio_limits_file : Path
        Path to ``portfolio_limits.yaml``.

    Notes
    -----
    Hard portfolio limits match the spec (Section 7.3):

    * ``max_single_name_weight`` = 0.09 (9 % of NAV)
    * ``max_single_commodity_weight`` = 0.35
    * ``max_leverage`` = 1.2× gross exposure
    * ``min_position_weight`` = 0.005 (0.5 %)
    * ``transaction_cost_bps`` = 15 bp round-trip
    * ``adv_participation_cap`` = 0.20 (20 % of 20-day ADV)
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------ API keys
    fred_api_key: str = Field(default="", description="FRED API key")
    quandl_api_key: str = Field(default="", description="Quandl API key (optional)")
    fmp_api_key: str = Field(
        default="",
        description="Financial Modeling Prep API key (free tier: 250 calls/day)",
    )
    fmp_daily_call_budget: int = Field(
        default=240,
        ge=1,
        description="Soft cap on FMP calls per job (leaves a buffer under the 250/day hard cap)",
    )
    alpha_vantage_api_key: str = Field(
        default="",
        description=(
            "Alpha Vantage API key (free tier: 25 calls/day). "
            "Register at https://www.alphavantage.co/support/#api-key"
        ),
    )
    alpha_vantage_daily_limit: int = Field(
        default=25,
        ge=1,
        description="Max Alpha Vantage OVERVIEW calls per daily run (free tier = 25).",
    )
    anthropic_api_key: str = Field(
        default="",
        description=(
            "Anthropic API key for Phase 2 (LLM extraction) and Phase 3 "
            "(soft-signal analysis). Set ANTHROPIC_API_KEY env var or in .env."
        ),
    )
    newsapi_key: str = Field(
        default="",
        description="NewsAPI.org key (optional, free 100 requests/day).",
    )
    twitter_bearer_token: str = Field(
        default="",
        description=(
            "X/Twitter API v2 Bearer token (optional, Basic tier $100/month). "
            "Set TWITTER_BEARER_TOKEN env var."
        ),
    )
    reddit_client_id: str = Field(
        default="",
        description="Reddit OAuth app client ID (optional, free).",
    )
    reddit_client_secret: str = Field(
        default="",
        description="Reddit OAuth app client secret (optional, free).",
    )

    # ------------------------------------------------------------------ Paths
    data_raw_dir: Path = Field(
        default=_PROJECT_ROOT / "data" / "raw",
        description="Root directory for raw data files",
    )
    data_processed_dir: Path = Field(
        default=_PROJECT_ROOT / "data" / "processed",
        description="Root directory for processed Parquet files",
    )
    db_path: Path = Field(
        default=_PROJECT_ROOT / "data" / "db" / "mining_quant.db",
        description="SQLite database path",
    )
    universe_file: Path = Field(
        default=_PROJECT_ROOT / "config" / "universe.yaml",
    )
    cycle_params_file: Path = Field(
        default=_PROJECT_ROOT / "config" / "cycle_params.yaml",
    )
    portfolio_limits_file: Path = Field(
        default=_PROJECT_ROOT / "config" / "portfolio_limits.yaml",
    )
    mine_output_dir: Path = Field(
        default=_PROJECT_ROOT / "ib_targets",
        description=(
            "Root directory for IB tracking-platform output files "
            "(targets/, benchmark/, diag/). Override via MINE_OUTPUT_DIR env var."
        ),
    )

    # ------------------------------------------------------------------ Cycle
    cycle_lookback_days: int = Field(default=252, ge=21)
    cycle_score_min: float = Field(default=0.0)
    cycle_score_max: float = Field(default=10.0)

    # ------------------------------------------------------------------ Portfolio hard limits
    max_single_name_weight: float = Field(default=0.09, gt=0.0, le=1.0)
    max_single_commodity_weight: float = Field(default=0.35, gt=0.0, le=1.0)
    max_leverage: float = Field(default=1.2, ge=1.0)
    min_position_weight: float = Field(default=0.005, ge=0.0)
    transaction_cost_bps: float = Field(default=15.0, ge=0.0)
    adv_participation_cap: float = Field(default=0.20, gt=0.0, le=1.0)
    rebalance_buffer_bps: float = Field(
        default=20.0,
        ge=0.0,
        description=(
            "Daily/weekly tactical-sleeve rebalance buffer in basis points. "
            "Core sleeve uses a hardcoded 150 bp buffer. Default 20 bp."
        ),
    )

    # ------------------------------------------------------------------ Sleeve ranges
    core_sleeve_min: float = Field(default=0.50)
    core_sleeve_max: float = Field(default=0.60)
    tactical_sleeve_min: float = Field(default=0.30)
    tactical_sleeve_max: float = Field(default=0.40)
    hedge_sleeve_min: float = Field(default=0.10)
    hedge_sleeve_max: float = Field(default=0.20)

    # ------------------------------------------------------------------ Factor defaults
    default_alpha: float = Field(default=0.40, description="Quality weight fallback")
    default_beta: float = Field(default=0.35, description="Value weight fallback")
    default_gamma: float = Field(default=0.25, description="Momentum weight fallback")
    factor_winsor_threshold: float = Field(default=3.0, ge=1.0)
    factor_min_coverage: float = Field(default=0.70, gt=0.0, le=1.0)

    # ------------------------------------------------------------------ Risk / reporting
    var_confidence: float = Field(default=0.95, gt=0.0, lt=1.0)
    tracking_error_budget: float = Field(default=0.08, description="Annualised TE target")
    active_share_target_min: float = Field(default=0.60)
    active_share_target_max: float = Field(default=0.75)
    stale_data_days: int = Field(default=90, ge=1)

    # ------------------------------------------------------------------ ETF shadow blend weights
    etf_blend_pick: float = Field(default=0.50)
    etf_blend_xme: float = Field(default=0.30)
    etf_blend_mnrs: float = Field(default=0.20)

    @field_validator("default_alpha", "default_beta", "default_gamma")
    @classmethod
    def _validate_weights_positive(cls, v: float) -> float:
        if v < 0:
            raise ValueError("Factor weight must be non-negative")
        return v


def get_settings() -> Settings:
    """Return a singleton Settings instance.

    Returns
    -------
    Settings
        Application settings loaded from environment / .env file.
    """
    return Settings()
