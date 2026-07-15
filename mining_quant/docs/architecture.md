# Soft-Information Architecture — Phase 3

## Overview

Phase 3 adds a soft-signal layer that collects news and social content,
runs LLM-based sentiment analysis, and appends a weekly narrative brief
to the standard Sunday report. It does not alter portfolio weights directly:
signals are **informational**, providing narrative context alongside the
quantitative composite scores.

---

## Pipeline flow

```
NewsCollector.run()
    ├── Google News RSS (free)        → per-ticker + commodity queries
    ├── IR RSS feeds (free)           → company press releases
    ├── NewsAPI.org (optional, free)  → structured articles
    ├── Reddit API (optional, free)   → r/mining, r/investing etc.
    └── X/Twitter API v2 (optional)   → company mentions
           │
           ▼
    data/raw/news/YYYYMMDD_news.json

SoftSignalAnalyzer.run()
    ├── Haiku 4.5  — bulk filter + sentiment tag (50-item batches)
    ├── Haiku 4.5  — signal extraction per company / commodity
    └── Sonnet 4.6 — five-section narrative synthesis
           │
           ▼
    reports/weekly/YYYY-MM-DD/soft_signals.md
           │
           ▼
    weekly.py embeds in email bundle
```

---

## Source setup

### 1. Google News RSS and IR RSS — no setup needed

Both are free and require no API key. `feedparser` must be installed:

```bash
pip install feedparser
```

---

### 2. NewsAPI.org (optional — free 100 req/day)

1. Register at https://newsapi.org (free account, takes 60 seconds).
2. Copy your API key.
3. Add to `.env` at project root:
   ```
   NEWSAPI_KEY=your_key_here
   ```
   Or set as environment variable:
   ```powershell
   [System.Environment]::SetEnvironmentVariable("NEWSAPI_KEY", "your_key_here", "User")
   ```

**Free tier limit:** 100 requests/day, articles from last 30 days only.
`NewsCollector` issues ~3 requests per run — well within the free limit.

---

### 3. Reddit API (optional — free)

1. Log in to Reddit → https://www.reddit.com/prefs/apps
2. Click **"Create another app"** → select **"script"**.
3. Name: `mining_quant` | Redirect URI: `http://localhost:8080`
4. Copy the **client ID** (under app name) and **client secret**.
5. Add to `.env`:
   ```
   REDDIT_CLIENT_ID=your_client_id
   REDDIT_CLIENT_SECRET=your_client_secret
   ```

Install `praw`:
```bash
pip install praw
```

**Rate limits:** Reddit is generous for read-only bots. The collector
reads ~20 posts per subreddit from 7 subreddits — well under any limit.

---

### 4. X / Twitter API v2 (optional — Basic tier $100/month)

This source is optional and the most expensive. Provides access to recent
tweets mentioning mining companies and commodities.

1. Apply for Developer Access at https://developer.x.com
2. Create a project and app, copy the **Bearer Token**.
3. Add to `.env`:
   ```
   TWITTER_BEARER_TOKEN=your_bearer_token_here
   ```

Install `tweepy`:
```bash
pip install tweepy
```

**Note:** Basic tier ($100/month) allows 10,000 tweet reads/month.
The collector issues 3 queries × 50 tweets = 150 tweets/week (~600/month),
comfortably within the basic tier limit.

If you do not want to subscribe, simply leave `TWITTER_BEARER_TOKEN` empty
and the Twitter collection step is silently skipped.

---

### 5. Anthropic API — required for LLM analysis

Set `ANTHROPIC_API_KEY` in `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...
```

Models used:
| Step | Model | Approx. cost/week |
|---|---|---|
| Bulk filter + tag (Haiku) | `claude-haiku-4-5-20251001` | ~$0.02 |
| Narrative synthesis (Sonnet) | `claude-sonnet-4-6` | ~$0.05 |
| Annual report extraction (Opus) | `claude-opus-4-7` | ~$1–3 per batch run |

---

## Signal output structure

The `soft_signals.md` report has five sections:

| Section | Content |
|---|---|
| **Regime Corroboration** | Does news flow confirm or challenge the current cycle phase? |
| **Company Alerts** | ALERT / WATCH signals per ticker with sentiment |
| **Commodity Signals** | 🟢🔴⬜ per metal with item counts |
| **Geopolitical Risk** | Supply chain, sanctions, regulatory events |
| **Market Sentiment Shift** | Narrative drift vs. prior week |

Severity levels:
- **ALERT** — production cut, major accident, sanctions, demand shock
- **WATCH** — guidance revision, regulatory risk, supply concern
- **INFO** — routine updates (not included in Company Alerts table)

---

## Integration with weekly job

`weekly.py` Step 11 runs the full pipeline when `ANTHROPIC_API_KEY` is set.
If not set, the step is silently skipped and the weekly report is unchanged.

The soft-signal brief is appended to the email bundle as an additional
attachment (`soft_signals.md`) and referenced in the summary text.

---

## Limitations and caveats

1. **Google News RSS** may not be available in all regions; results can
   vary by day and are not archivable (items expire after ~7 days).
2. **IR RSS feeds** are only configured for six well-known companies.
   Others can be added in `news_collector.py : _collect_ir_rss()`.
3. **Sentiment tags** from Haiku are heuristic and may misclassify
   contrarian or sarcastic headlines. The narrative section should be
   read as supplementary context, not a trading signal.
4. **X/Twitter** results depend on who is posting; coverage is uneven
   for smaller companies.
5. **No historical back-fill**: Phase 3 is forward-looking only.
   The first useful soft-signal reports appear after 2–3 weeks of
   data accumulation.

---

*Last updated: 2026-05-23*
