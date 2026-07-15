"""
Phase 3 soft-information collector.

Collects news and social content about mining companies and commodities
from multiple free and optional paid sources, then persists raw items to
``data/raw/news/{YYYYMMDD}_news.json``.

Source hierarchy (by cost)
--------------------------
1. **Google News RSS** (free, no key) — primary source.
2. **Company IR RSS feeds** (free, no key) — press releases.
3. **NewsAPI.org** (optional, free 100 requests/day) — structured articles.
4. **Reddit** (optional, free) — r/wallstreetbets, r/investing, metal-specific subs.
5. **X / Twitter API v2** (optional, $100/month Basic tier) — company mentions.

Each item in the output list has::

    {
      "source": "google_news" | "ir_rss" | "newsapi" | "reddit" | "twitter",
      "ticker":    str | null,
      "headline":  str,
      "url":       str,
      "published": str,           # ISO-8601
      "snippet":   str | null,
      "raw":       dict | null,   # source-specific payload
    }

Dependencies
------------
All optional: ``pip install feedparser requests``
For Reddit:   ``pip install praw``
For Twitter:  ``pip install tweepy``
For NewsAPI:  ``pip install newsapi-python``

Spec reference: Phase 3, ``docs/strategy_manual.md`` §12.
"""

from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ── Query templates ───────────────────────────────────────────────────────────

_METAL_QUERIES: list[str] = [
    "copper mining", "gold mining", "iron ore", "nickel mining",
    "lithium mining", "silver mining", "platinum palladium mining",
    "LME copper", "metal prices", "mining sector",
    "commodity cycle metals", "China manufacturing PMI metals",
]

_GOOGLE_NEWS_URL = (
    "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
)

# Subreddits relevant to mining / commodities.
_REDDIT_SUBS: list[str] = [
    "mining", "Commodities", "investing", "stocks",
    "Silverbugs", "Gold", "CopperMining",
]


class NewsCollector:
    """Collect news items from multiple sources for the mining universe.

    Parameters
    ----------
    raw_dir : Path
        ``data/raw/`` directory; output written to ``raw_dir/news/``.
    tickers : list[str]
        Universe tickers (used to build per-company search queries).
    company_names : dict[str, str]
        Mapping ticker → full company name.
    newsapi_key : str
        NewsAPI.org API key (optional).
    twitter_bearer_token : str
        Twitter/X Bearer token (optional, Basic $100/month).
    reddit_client_id : str
        Reddit OAuth client ID (optional).
    reddit_client_secret : str
        Reddit OAuth client secret (optional).
    max_items_per_source : int
        Cap on items collected per source per run.
    """

    def __init__(
        self,
        raw_dir: Path,
        tickers: list[str],
        company_names: dict[str, str] | None = None,
        newsapi_key: str = "",
        twitter_bearer_token: str = "",
        reddit_client_id: str = "",
        reddit_client_secret: str = "",
        max_items_per_source: int = 200,
    ) -> None:
        self._raw_dir      = Path(raw_dir)
        self._news_dir     = self._raw_dir / "news"
        self._news_dir.mkdir(parents=True, exist_ok=True)
        self._tickers      = tickers
        self._names        = company_names or {}
        self._newsapi_key  = newsapi_key
        self._tw_token     = twitter_bearer_token
        self._reddit_id    = reddit_client_id
        self._reddit_sec   = reddit_client_secret
        self._max_items    = max_items_per_source

    # ================================================================= public

    def run(self) -> list[dict]:
        """Collect from all configured sources and write daily JSON file.

        Returns
        -------
        list[dict]
            All collected news items.
        """
        all_items: list[dict] = []

        all_items.extend(self._collect_google_news())
        all_items.extend(self._collect_ir_rss())

        if self._newsapi_key:
            all_items.extend(self._collect_newsapi())

        if self._reddit_id and self._reddit_sec:
            all_items.extend(self._collect_reddit())

        if self._tw_token:
            all_items.extend(self._collect_twitter())

        # Deduplicate by URL.
        seen_urls: set[str] = set()
        unique: list[dict] = []
        for item in all_items:
            url = item.get("url", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                unique.append(item)
            elif not url:
                unique.append(item)

        self._persist(unique)
        print(
            f"[news_collector] {len(unique)} items collected "
            f"({len(all_items) - len(unique)} deduplicated)."
        )
        return unique

    # ================================================================ private

    def _now_iso(self) -> str:
        return datetime.now(tz=timezone.utc).isoformat()

    def _make_item(
        self,
        source: str,
        headline: str,
        url: str,
        published: str,
        ticker: str | None = None,
        snippet: str | None = None,
        raw: Any = None,
    ) -> dict:
        return {
            "source":    source,
            "ticker":    ticker,
            "headline":  headline,
            "url":       url,
            "published": published,
            "snippet":   snippet,
            "raw":       raw,
        }

    # ── Google News RSS ───────────────────────────────────────────────────────

    def _collect_google_news(self) -> list[dict]:
        """Fetch Google News RSS for commodity and company queries."""
        try:
            import feedparser
        except ImportError:
            warnings.warn(
                "feedparser not installed — Google News RSS skipped. "
                "Install: pip install feedparser",
                UserWarning, stacklevel=2,
            )
            return []

        items: list[dict] = []
        queries: list[tuple[str | None, str]] = []

        # Commodity/macro queries.
        for q in _METAL_QUERIES:
            queries.append((None, q))

        # Per-company queries (use short name or ticker).
        for ticker in self._tickers:
            name = self._names.get(ticker, ticker)
            short = name.split()[0] if name else ticker
            queries.append((ticker, f'"{short}" mining annual'))

        for ticker, query in queries:
            if len(items) >= self._max_items:
                break
            try:
                url = _GOOGLE_NEWS_URL.format(query=query.replace(" ", "+"))
                feed = feedparser.parse(url)
                for entry in feed.entries[:15]:
                    pub = entry.get("published", self._now_iso())
                    items.append(self._make_item(
                        source="google_news",
                        headline=entry.get("title", ""),
                        url=entry.get("link", ""),
                        published=pub,
                        ticker=ticker,
                        snippet=entry.get("summary", "")[:300],
                    ))
                time.sleep(0.5)
            except Exception as exc:
                warnings.warn(
                    f"[news_collector] Google News RSS failed for '{query}': {exc}",
                    UserWarning, stacklevel=2,
                )

        return items[:self._max_items]

    # ── IR RSS feeds ──────────────────────────────────────────────────────────

    def _collect_ir_rss(self) -> list[dict]:
        """Fetch company press-release RSS feeds from well-known IR pages."""
        try:
            import feedparser
        except ImportError:
            return []

        # Known IR RSS endpoints for universe companies.
        ir_feeds: list[tuple[str, str]] = [
            ("NEM",     "https://www.newmont.com/en/news/rss/"),
            ("GOLD",    "https://www.barrick.com/English/news/rss/default.aspx"),
            ("AEM",     "https://www.agnicoeagle.com/English/news-and-events/rss/default.aspx"),
            ("FCX",     "https://www.fcx.com/investors/press-releases/rss"),
            ("WPM",     "https://www.wheatonpreciousmetals.com/investors/news/rss"),
            ("KGC",     "https://www.kinross.com/investors/news/rss"),
        ]

        items: list[dict] = []
        for ticker, feed_url in ir_feeds:
            try:
                feed = feedparser.parse(feed_url)
                for entry in feed.entries[:10]:
                    pub = entry.get("published", self._now_iso())
                    items.append(self._make_item(
                        source="ir_rss",
                        headline=entry.get("title", ""),
                        url=entry.get("link", ""),
                        published=pub,
                        ticker=ticker,
                        snippet=entry.get("summary", "")[:300],
                    ))
                time.sleep(0.3)
            except Exception as exc:
                warnings.warn(
                    f"[news_collector] IR RSS failed for {ticker}: {exc}",
                    UserWarning, stacklevel=2,
                )

        return items

    # ── NewsAPI.org ───────────────────────────────────────────────────────────

    def _collect_newsapi(self) -> list[dict]:
        """Fetch from NewsAPI.org (free tier: 100 requests/day)."""
        try:
            from newsapi import NewsApiClient
        except ImportError:
            try:
                import requests as _r
            except ImportError:
                return []
            return self._collect_newsapi_raw()

        items: list[dict] = []
        client = NewsApiClient(api_key=self._newsapi_key)
        queries = ["mining copper gold", "iron ore nickel lithium", "commodity prices metals"]

        for query in queries:
            if len(items) >= self._max_items:
                break
            try:
                resp = client.get_everything(
                    q=query,
                    language="en",
                    sort_by="publishedAt",
                    page_size=20,
                )
                for article in (resp.get("articles") or []):
                    items.append(self._make_item(
                        source="newsapi",
                        headline=article.get("title", ""),
                        url=article.get("url", ""),
                        published=article.get("publishedAt", self._now_iso()),
                        snippet=article.get("description", "")[:300],
                        raw=None,
                    ))
            except Exception as exc:
                warnings.warn(
                    f"[news_collector] NewsAPI failed: {exc}",
                    UserWarning, stacklevel=2,
                )
            time.sleep(1.0)

        return items[:self._max_items]

    def _collect_newsapi_raw(self) -> list[dict]:
        """Raw requests fallback for NewsAPI.org."""
        import requests

        items: list[dict] = []
        base = "https://newsapi.org/v2/everything"
        for query in ["mining metals copper gold", "commodity metals prices"]:
            try:
                resp = requests.get(
                    base,
                    params={"q": query, "language": "en", "sortBy": "publishedAt",
                            "pageSize": 20, "apiKey": self._newsapi_key},
                    timeout=15,
                )
                resp.raise_for_status()
                for article in resp.json().get("articles", []):
                    items.append(self._make_item(
                        source="newsapi",
                        headline=article.get("title", ""),
                        url=article.get("url", ""),
                        published=article.get("publishedAt", self._now_iso()),
                        snippet=article.get("description", "")[:300],
                    ))
            except Exception as exc:
                warnings.warn(f"[news_collector] NewsAPI raw failed: {exc}", UserWarning, stacklevel=2)
            time.sleep(1.0)
        return items

    # ── Reddit ────────────────────────────────────────────────────────────────

    def _collect_reddit(self) -> list[dict]:
        """Fetch Reddit posts from relevant subreddits."""
        try:
            import praw
        except ImportError:
            warnings.warn(
                "praw not installed — Reddit collection skipped. "
                "Install: pip install praw",
                UserWarning, stacklevel=2,
            )
            return []

        items: list[dict] = []
        try:
            reddit = praw.Reddit(
                client_id=self._reddit_id,
                client_secret=self._reddit_sec,
                user_agent="mining_quant/1.0 (data collection bot)",
                read_only=True,
            )
            for sub_name in _REDDIT_SUBS:
                sub = reddit.subreddit(sub_name)
                for post in sub.hot(limit=20):
                    title_lower = post.title.lower()
                    # Filter: must mention a metal or mining.
                    relevant_terms = [
                        "copper", "gold", "silver", "nickel", "iron", "lithium",
                        "mining", "miner", "commodity", "metal",
                    ]
                    if not any(t in title_lower for t in relevant_terms):
                        continue
                    pub = datetime.fromtimestamp(post.created_utc, tz=timezone.utc).isoformat()
                    items.append(self._make_item(
                        source="reddit",
                        headline=post.title,
                        url=f"https://reddit.com{post.permalink}",
                        published=pub,
                        snippet=(post.selftext[:300] if post.selftext else None),
                        raw={"score": post.score, "num_comments": post.num_comments,
                             "subreddit": sub_name},
                    ))
                    if len(items) >= self._max_items:
                        break
                time.sleep(0.5)
        except Exception as exc:
            warnings.warn(
                f"[news_collector] Reddit collection failed: {exc}",
                UserWarning, stacklevel=2,
            )
        return items[:self._max_items]

    # ── X / Twitter ───────────────────────────────────────────────────────────

    def _collect_twitter(self) -> list[dict]:
        """Fetch recent tweets about mining/metals (requires Basic $100/month)."""
        try:
            import tweepy
        except ImportError:
            warnings.warn(
                "tweepy not installed — Twitter/X collection skipped. "
                "Install: pip install tweepy",
                UserWarning, stacklevel=2,
            )
            return []

        items: list[dict] = []
        queries = [
            "mining copper gold -is:retweet lang:en",
            "(iron ore OR nickel OR lithium) mining -is:retweet lang:en",
            "AISC \"all-in sustaining\" mining -is:retweet lang:en",
        ]

        try:
            client = tweepy.Client(bearer_token=self._tw_token, wait_on_rate_limit=True)
            for query in queries:
                try:
                    resp = client.search_recent_tweets(
                        query=query,
                        max_results=50,
                        tweet_fields=["created_at", "text", "author_id"],
                    )
                    for tweet in (resp.data or []):
                        items.append(self._make_item(
                            source="twitter",
                            headline=tweet.text[:280],
                            url=f"https://twitter.com/i/web/status/{tweet.id}",
                            published=tweet.created_at.isoformat()
                                      if tweet.created_at else self._now_iso(),
                            snippet=None,
                            raw={"id": str(tweet.id), "author_id": str(tweet.author_id)},
                        ))
                    time.sleep(2.0)
                except Exception as exc:
                    warnings.warn(
                        f"[news_collector] Twitter query failed '{query}': {exc}",
                        UserWarning, stacklevel=3,
                    )
        except Exception as exc:
            warnings.warn(
                f"[news_collector] Twitter client failed: {exc}",
                UserWarning, stacklevel=2,
            )
        return items[:self._max_items]

    # ── Persistence ───────────────────────────────────────────────────────────

    def _persist(self, items: list[dict]) -> Path:
        """Write items to ``data/raw/news/YYYYMMDD_news.json``."""
        today = datetime.now(tz=timezone.utc).strftime("%Y%m%d")
        out_path = self._news_dir / f"{today}_news.json"

        # If a file already exists for today (re-run), merge without duplication.
        if out_path.exists():
            try:
                existing = json.loads(out_path.read_text(encoding="utf-8"))
                existing_urls = {i.get("url") for i in existing}
                new_items = [i for i in items if i.get("url") not in existing_urls]
                items = existing + new_items
            except Exception:
                pass

        out_path.write_text(
            json.dumps(items, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return out_path
