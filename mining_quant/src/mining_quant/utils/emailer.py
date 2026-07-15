"""
Email delivery for mining_quant job reports.

Reads SMTP configuration from a shared ``email_config.toml``. Resolution
order:

1. Explicit ``config_path`` argument to :func:`send_report`.
2. ``EMAIL_CONFIG_PATH`` environment variable.
3. Default: five directories above this file (i.e. the grandparent of the
   project root — sibling of the project root's parent directory).

Usage
-----
    from mining_quant.utils.emailer import send_report
    send_report(frequency="daily", summary_md="...", report_dir=Path(...))
"""

from __future__ import annotations

import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ImportError:
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        tomllib = None  # type: ignore[assignment]

# Default location: 5 levels above this file.
# <root>/mining_quant/src/mining_quant/utils/emailer.py → go up 5 levels to <root>
_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[5] / "email_config.toml"


def _load_config(config_path: Path | None = None) -> dict[str, Any]:
    env_override = os.environ.get("EMAIL_CONFIG_PATH")
    path = Path(config_path) if config_path else (
        Path(env_override) if env_override else _DEFAULT_CONFIG_PATH
    )
    if not path.exists():
        raise FileNotFoundError(f"email_config.toml not found at {path}")
    if tomllib is None:
        raise ImportError(
            "tomllib not available. Install tomli (pip install tomli) on Python <3.11."
        )
    with open(path, "rb") as f:
        return tomllib.load(f)


def _md_to_html(md: str) -> str:
    """Convert minimal markdown to HTML (no external dependency)."""
    lines = md.splitlines()
    html_lines: list[str] = ["<html><body style='font-family:monospace;max-width:900px;margin:0 auto'>"]
    in_table = False
    for line in lines:
        if line.startswith("# "):
            if in_table:
                html_lines.append("</table>"); in_table = False
            html_lines.append(f"<h2 style='color:#1565c0'>{line[2:].strip()}</h2>")
        elif line.startswith("## "):
            if in_table:
                html_lines.append("</table>"); in_table = False
            html_lines.append(f"<h3 style='color:#37474f;border-bottom:1px solid #e0e0e0'>{line[3:].strip()}</h3>")
        elif line.startswith("- **") or line.startswith("- "):
            if in_table:
                html_lines.append("</table>"); in_table = False
            text = line[2:].replace("**", "<b>", 1).replace("**", "</b>", 1)
            text = text.replace("`", "<code>").replace("`", "</code>")
            html_lines.append(f"<li style='margin:2px 0'>{text}</li>")
        elif line.startswith("|"):
            cells = [c.strip() for c in line.split("|")[1:-1]]
            if not in_table:
                html_lines.append("<table style='border-collapse:collapse;font-size:0.85em'>")
                in_table = True
            if all(set(c) <= {"-", ":"} for c in cells):
                continue
            tag = "th" if not any(c.startswith("-") for c in cells) else "td"
            row = "".join(
                f"<{tag} style='border:1px solid #ccc;padding:4px 8px'>{c}</{tag}>"
                for c in cells
            )
            html_lines.append(f"<tr>{row}</tr>")
        elif line.strip() == "":
            if in_table:
                html_lines.append("</table>"); in_table = False
            html_lines.append("<br>")
        else:
            if in_table:
                html_lines.append("</table>"); in_table = False
            text = line.replace("**", "<b>", 1).replace("**", "</b>", 1)
            text = text.replace("`", "<code>").replace("`", "</code>")
            html_lines.append(f"<p style='margin:2px 0'>{text}</p>")
    if in_table:
        html_lines.append("</table>")
    html_lines.append("</body></html>")
    return "\n".join(html_lines)


def send_report(
    frequency: str,
    summary_md: str,
    report_dir: Path | None = None,
    config_path: Path | None = None,
) -> None:
    """Send the job summary report as an HTML email.

    Parameters
    ----------
    frequency : str
        Job frequency label (e.g. ``'daily'``, ``'weekly'``).
        Used in the email subject line.
    summary_md : str
        Content of ``summary.md`` produced by the job.
    report_dir : Path or None
        Run directory path (included in the email footer for reference).
    config_path : Path or None
        Override path to ``email_config.toml``. Falls back to the
        ``EMAIL_CONFIG_PATH`` env var, then to the module default
        (see module docstring).

    Raises
    ------
    FileNotFoundError
        If the config file is not found.
    RuntimeError
        If SMTP credentials are missing from the config.
    """
    cfg = _load_config(config_path)
    smtp_cfg = cfg.get("smtp", {})
    recip_cfg = cfg.get("recipient", {})

    smtp_host = smtp_cfg.get("server", "smtp.gmail.com")
    smtp_port = int(smtp_cfg.get("port", 587))
    smtp_user = smtp_cfg.get("username", "")
    smtp_password = smtp_cfg.get("password", "")
    to_addr = recip_cfg.get("to", "")

    if not smtp_user or not smtp_password:
        raise RuntimeError("SMTP credentials missing from email_config.toml")
    if not to_addr:
        raise RuntimeError("recipient.to missing from email_config.toml")

    # Extract date and n_alerts from the first few lines for the subject.
    first_line = next(
        (l for l in summary_md.splitlines() if l.strip()), ""
    )
    n_alerts = summary_md.count("- **")
    subject = f"[mine/{frequency}] {first_line.lstrip('#').strip()} — {n_alerts} alerts"

    html_body = _md_to_html(summary_md)
    if report_dir:
        html_body = html_body.replace(
            "</body>",
            f"<p style='font-size:0.75em;color:#aaa'>Report: {report_dir}</p></body>",
        )

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = smtp_user
    msg["To"] = to_addr
    msg.attach(MIMEText(summary_md, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP(smtp_host, smtp_port) as server:
        server.ehlo()
        server.starttls()
        server.login(smtp_user, smtp_password)
        server.sendmail(smtp_user, [to_addr], msg.as_string())
