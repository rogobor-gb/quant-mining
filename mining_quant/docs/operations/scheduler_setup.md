# Windows Task Scheduler Setup

Operational runbook for registering, inspecting, and removing the four
scheduled jobs that drive the mining-quant system.

All commands assume:

- **Project root**: `%PROJECT_ROOT%` — substitute your own absolute path to
  this project's directory (e.g. `C:\path\to\mining_quant`).
- **Virtualenv**: `.venv` under the project root, with dependencies installed via `pip install -e .[dev]`
- **FRED / FMP keys**: set in `.env` in the project root (copy from `.env.example`)

> **Note:** this runbook documents Windows Task Scheduler as the reference
> setup. The jobs can equally be driven by cron / systemd timers on Linux
> (invoke `python -m mining_quant.jobs.dispatcher` from the project root on
> the same schedule) — adapt the `/TR` command lines accordingly.

## 1. One-time preparation

Open PowerShell in the project root and confirm the environment works:

```powershell
cd %PROJECT_ROOT%
.venv\Scripts\python.exe -m mining_quant.jobs.daily
```

This should create `reports/daily/<today>/summary.md` and exit with code 0.
If it fails, fix the error before scheduling — do **not** schedule a broken job.

Create the log directory:

```powershell
New-Item -ItemType Directory -Force -Path .\logs | Out-Null
```

## 2. Register the four jobs

Open PowerShell **as Administrator** (required for `/RL HIGHEST`). Paste the four blocks below.

### 2.1 Daily — weekdays at 05:30 local

```powershell
schtasks /Create /SC WEEKLY /D MON,TUE,WED,THU,FRI `
  /TN "MiningQuant\Daily" `
  /TR "cmd /c cd /d %PROJECT_ROOT% && .venv\Scripts\python.exe -m mining_quant.jobs.daily > logs\daily_%date:~-4,4%%date:~-10,2%%date:~-7,2%.log 2>&1" `
  /ST 05:30 /RL HIGHEST /F
```

### 2.2 Weekly — Sundays at 06:00 local

```powershell
schtasks /Create /SC WEEKLY /D SUN `
  /TN "MiningQuant\Weekly" `
  /TR "cmd /c cd /d %PROJECT_ROOT% && .venv\Scripts\python.exe -m mining_quant.jobs.weekly > logs\weekly_%date:~-4,4%%date:~-10,2%%date:~-7,2%.log 2>&1" `
  /ST 06:00 /RL HIGHEST /F
```

### 2.3 Monthly — 1st of each month at 06:30 local

The job internally checks `is_first_business_day_of_month()` and exits on holidays.

```powershell
schtasks /Create /SC MONTHLY /D 1 `
  /TN "MiningQuant\Monthly" `
  /TR "cmd /c cd /d %PROJECT_ROOT% && .venv\Scripts\python.exe -m mining_quant.jobs.monthly > logs\monthly_%date:~-4,4%%date:~-10,2%%date:~-7,2%.log 2>&1" `
  /ST 06:30 /RL HIGHEST /F
```

### 2.4 Quarterly — 15th of Jan/Apr/Jul/Oct at 07:00 local

```powershell
schtasks /Create /SC MONTHLY /M JAN,APR,JUL,OCT /D 15 `
  /TN "MiningQuant\Quarterly" `
  /TR "cmd /c cd /d %PROJECT_ROOT% && .venv\Scripts\python.exe -m mining_quant.jobs.quarterly > logs\quarterly_%date:~-4,4%%date:~-10,2%%date:~-7,2%.log 2>&1" `
  /ST 07:00 /RL HIGHEST /F
```

## 3. Verify registration

```powershell
schtasks /Query /TN "MiningQuant\Daily"     /V /FO LIST
schtasks /Query /TN "MiningQuant\Weekly"    /V /FO LIST
schtasks /Query /TN "MiningQuant\Monthly"   /V /FO LIST
schtasks /Query /TN "MiningQuant\Quarterly" /V /FO LIST
```

Alternatively, open Task Scheduler (`taskschd.msc`) → Task Scheduler Library → `MiningQuant` folder.

## 4. Manual runs

Trigger any job immediately (useful for the first end-to-end test):

```powershell
schtasks /Run /TN "MiningQuant\Daily"
schtasks /Run /TN "MiningQuant\Weekly"
schtasks /Run /TN "MiningQuant\Monthly"
schtasks /Run /TN "MiningQuant\Quarterly"
```

Tail the latest log:

```powershell
Get-Content .\logs\daily_*.log -Wait
```

## 5. Output locations

After a run, the Claude-Cowork-ready bundle lives at:

```
mining_quant/
├── data/
│   ├── raw/fmp/<endpoint>/<ticker>_<YYYYMMDD>.json
│   └── processed/*.parquet
├── reports/
│   ├── daily/<YYYY-MM-DD>/
│   │   ├── summary.md       ← open this in Claude Cowork
│   │   ├── payload.json
│   │   └── tables/*.csv
│   ├── weekly/<YYYY-MM-DD>/
│   ├── monthly/<YYYY-MM-DD>/
│   └── quarterly/<YYYY-MM-DD>/
└── logs/<freq>_<YYYYMMDD>.log
```

## 6. Claude Cowork review workflow

1. Open `reports/<freq>/<date>/summary.md` in Cowork.
2. Attach `payload.json` (and any `tables/*.csv` you need to interrogate).
3. Use this prompt template (also saved at `claude_cowork/review_prompt.md` once created):

   > You are reviewing the {freq} mining-quant report for {date}. Compare the regime, top/bottom composite, proposed trades, and staleness flags against the prior period's report at `reports/{freq}/{prev_date}/summary.md`. Flag anything anomalous: regime flips, coverage drops, new-entrant names in top 10, proposed trades with TC > 50 bps, staleness warnings. Output concise markdown with sections: Regime, Signal, Risk, Questions.

## 7. Removing / updating jobs

Remove a single task:

```powershell
schtasks /Delete /TN "MiningQuant\Daily" /F
```

Remove the entire folder:

```powershell
schtasks /Delete /TN "MiningQuant" /F     # deletes the folder and all tasks inside
```

Update a task — delete and re-register with the new command. `schtasks /Change` can retime only; to change the command line, recreate with `/F`.

## 8. Troubleshooting

- **Task runs but no outputs appear**: check `logs\<freq>_*.log`. Most common causes are a missing `.env` (→ FRED/FMP auth failures) and an activation-path mismatch (the `.venv` path moved).
- **`The system cannot find the path specified`**: the `/TR` command-line quoting was mangled by PowerShell. Rebuild it in a plain text editor and paste verbatim.
- **FMP 429 responses**: free-tier cap hit. Split the monthly job across two consecutive days by temporarily registering a second monthly task on day 2.
- **Non-business-day fires**: daily and monthly jobs exit early with a note in `summary.md`; this is expected and not an error.
- **Permission denied when writing under Program Files**: don't put the project there. Keep it under `%USERPROFILE%` as configured.
