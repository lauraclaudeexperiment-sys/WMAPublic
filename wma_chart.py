"""
WMA ETF Pipeline
────────────────
1. Fetches price data for your ETF basket
2. Computes 20-day & 50-day Weighted Moving Averages
3. Generates interactive charts (base64-embedded so the HTML is self-contained)
4. Builds a polished HTML report
5. Pushes the HTML to GitHub Pages
6. Emails the live URL via SMTP (Gmail / Outlook)

Dependencies:
    pip install yfinance matplotlib pandas numpy gitpython

Run:
    python wma_pipeline.py
"""

import os, base64, smtplib, subprocess, shutil
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from io import BytesIO

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import yfinance as yf

# ══════════════════════════════════════════════
#  CONFIGURATION  ←  edit everything here
# ══════════════════════════════════════════════

ETF_BASKET = [
    "SPY",   # S&P 500
    "QQQ",   # Nasdaq 100
    "IWM",   # Russell 2000
    "GLD",   # Gold
    "TLT",   # 20+ Year Treasury
    "XLE",   # Energy
    "XLK",   # Technology
    "EEM",   # Emerging Markets
]

WMA_SHORT     = 20
WMA_LONG      = 50
LOOKBACK_DAYS = 252   # ~1 year of trading sessions

# ── GitHub Pages ──────────────────────────────
GITHUB_REPO_URL  = "https://github.com/lauraclaudeexperiment-sys/WMAPublic.git"
# The branch configured for GitHub Pages (usually 'gh-pages' or 'main')
GITHUB_BRANCH    = "gh-pages"
# Local folder to clone/update the repo into
GITHUB_LOCAL_DIR = "./gh_pages_repo"
# The public URL GitHub Pages serves (used in the email)
GITHUB_PAGES_URL = "https://lauraclaudeexperiment-sys.github.io/WMAPublic"

# ── Email ─────────────────────────────────────
SMTP_HOST     = "smtp.gmail.com"        # or smtp.office365.com for Outlook
SMTP_PORT     = 587
EMAIL_SENDER  = "Laura.claude.experiment@gmail.com"
EMAIL_PASSWORD = "c!iDREke44l="    # Use an App Password for Gmail
EMAIL_RECIPIENTS = [
    "Laura.claude.experiment@gmail.com"
]

# ══════════════════════════════════════════════


# ──────────────────────────────────────────────
#  FINANCE HELPERS
# ──────────────────────────────────────────────

def weighted_moving_average(series: pd.Series, window: int) -> pd.Series:
    weights = np.arange(1, window + 1, dtype=float)
    return series.rolling(window).apply(
        lambda x: np.dot(x, weights) / weights.sum(), raw=True
    )


def fetch_data(ticker: str) -> pd.DataFrame:
    end   = datetime.today()
    start = end - timedelta(days=int(LOOKBACK_DAYS * 1.6))
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data for {ticker}")
    return df.tail(LOOKBACK_DAYS)


# ──────────────────────────────────────────────
#  CHART → base64 PNG
# ──────────────────────────────────────────────

def make_chart_b64(ticker: str, df: pd.DataFrame) -> str:
    close     = df["Close"].squeeze()
    wma_short = weighted_moving_average(close, WMA_SHORT)
    wma_long  = weighted_moving_average(close, WMA_LONG)

    prev_short = wma_short.shift(1)
    prev_long  = wma_long.shift(1)
    golden = (wma_short > wma_long) & (prev_short <= prev_long)
    death  = (wma_short < wma_long) & (prev_short >= prev_long)

    spread = wma_short - wma_long

    with plt.style.context("dark_background"):
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(12, 7),
            gridspec_kw={"height_ratios": [3, 1]},
            sharex=True,
            facecolor="#0d1117"
        )
        for ax in (ax1, ax2):
            ax.set_facecolor("#0d1117")

        fig.suptitle(
            f"{ticker}  ·  WMA {WMA_SHORT} / WMA {WMA_LONG}",
            fontsize=14, fontweight="bold", color="#e6edf3", y=0.98
        )

        # Price line
        ax1.plot(close.index, close, color="#58a6ff", linewidth=1.1,
                 label="Close", alpha=0.85)
        ax1.plot(wma_short.index, wma_short, color="#f0c040",
                 linewidth=2, label=f"WMA {WMA_SHORT}")
        ax1.plot(wma_long.index, wma_long, color="#f85149",
                 linewidth=2, label=f"WMA {WMA_LONG}")

        # Crossover markers
        ax1.scatter(close.index[golden], close[golden],
                    marker="^", color="#3fb950", s=90, zorder=5, label="Golden ▲")
        ax1.scatter(close.index[death], close[death],
                    marker="v", color="#f85149", s=90, zorder=5, label="Death ▼")

        # Fill zone
        ax1.fill_between(wma_short.index, wma_short, wma_long,
                         where=(wma_short >= wma_long),
                         alpha=0.12, color="#3fb950")
        ax1.fill_between(wma_short.index, wma_short, wma_long,
                         where=(wma_short < wma_long),
                         alpha=0.12, color="#f85149")

        ax1.set_ylabel("Price (USD)", color="#8b949e", fontsize=9)
        ax1.tick_params(colors="#8b949e")
        ax1.spines[:].set_color("#30363d")
        ax1.legend(loc="upper left", fontsize=8,
                   facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")
        ax1.grid(alpha=0.12, color="#30363d")

        # Status badge
        is_bull = wma_short.iloc[-1] > wma_long.iloc[-1]
        status_txt = "BULLISH ▲" if is_bull else "BEARISH ▼"
        status_col = "#3fb950" if is_bull else "#f85149"
        ax1.annotate(
            f"  {status_txt}  ${close.iloc[-1]:.2f}  ",
            xy=(1, 1), xycoords="axes fraction",
            ha="right", va="top", fontsize=10,
            color=status_col, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35",
                      facecolor="#161b22", edgecolor=status_col, linewidth=1.2)
        )

        # Spread histogram
        colors = np.where(spread >= 0, "#3fb950", "#f85149")
        ax2.bar(spread.index, spread, color=colors, alpha=0.75, width=1)
        ax2.axhline(0, color="#8b949e", linewidth=0.8, linestyle="--")
        ax2.set_ylabel(f"Spread", color="#8b949e", fontsize=9)
        ax2.tick_params(colors="#8b949e")
        ax2.spines[:].set_color("#30363d")
        ax2.grid(alpha=0.12, color="#30363d")

        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
        plt.xticks(rotation=25, color="#8b949e")
        plt.tight_layout(rect=[0, 0, 1, 0.97])

        buf = BytesIO()
        plt.savefig(buf, format="png", dpi=130,
                    bbox_inches="tight", facecolor="#0d1117")
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode()


# ──────────────────────────────────────────────
#  HTML REPORT BUILDER
# ──────────────────────────────────────────────

def build_html(results: list) -> str:
    date_str  = datetime.today().strftime("%A, %B %-d, %Y")
    time_str  = datetime.today().strftime("%H:%M UTC")

    bull_count = sum(1 for r in results if r["signal"] == "BULLISH")
    bear_count = len(results) - bull_count

    # ── Summary cards ──
    summary_cards = ""
    for r in results:
        is_bull  = r["signal"] == "BULLISH"
        sig_cls  = "bull" if is_bull else "bear"
        sig_icon = "▲" if is_bull else "▼"
        spread_sign = "+" if r["spread"] >= 0 else ""
        summary_cards += f"""
        <div class="card {sig_cls}">
          <div class="card-ticker">{r['ticker']}</div>
          <div class="card-price">${r['close']:.2f}</div>
          <div class="card-signal {sig_cls}">{sig_icon} {r['signal']}</div>
          <div class="card-detail">
            WMA{WMA_SHORT} <span>${r['wma_short']:.2f}</span>
          </div>
          <div class="card-detail">
            WMA{WMA_LONG} <span>${r['wma_long']:.2f}</span>
          </div>
          <div class="card-spread">
            Spread {spread_sign}{r['spread']:.2f}
          </div>
        </div>"""

    # ── Chart sections ──
    chart_sections = ""
    for r in results:
        is_bull  = r["signal"] == "BULLISH"
        sig_cls  = "bull" if is_bull else "bear"
        sig_icon = "▲" if is_bull else "▼"
        chart_sections += f"""
      <section class="chart-section">
        <div class="chart-header">
          <div class="chart-title">{r['ticker']}</div>
          <div class="chart-badge {sig_cls}">{sig_icon} {r['signal']} · ${r['close']:.2f}</div>
        </div>
        <img src="data:image/png;base64,{r['chart_b64']}"
             alt="{r['ticker']} WMA Chart" class="chart-img" />
      </section>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>ETF WMA Report · {date_str}</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Syne:wght@400;700;800&display=swap" rel="stylesheet"/>
<style>
  :root {{
    --bg:        #0d1117;
    --surface:   #161b22;
    --border:    #21262d;
    --text:      #e6edf3;
    --muted:     #8b949e;
    --bull:      #3fb950;
    --bear:      #f85149;
    --accent:    #58a6ff;
    --gold:      #f0c040;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  body {{
    background: var(--bg);
    color: var(--text);
    font-family: 'Syne', sans-serif;
    min-height: 100vh;
  }}

  /* ── header ── */
  header {{
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 28px 40px 24px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 16px;
  }}
  .header-left h1 {{
    font-size: 1.9rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    background: linear-gradient(90deg, var(--accent), var(--gold));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }}
  .header-left p {{
    color: var(--muted);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    margin-top: 5px;
  }}
  .header-stats {{
    display: flex;
    gap: 20px;
  }}
  .stat {{
    text-align: center;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 20px;
  }}
  .stat-num {{ font-size: 1.6rem; font-weight: 700; }}
  .stat-num.bull {{ color: var(--bull); }}
  .stat-num.bear {{ color: var(--bear); }}
  .stat-label {{ font-size: 0.7rem; color: var(--muted); font-family: 'JetBrains Mono', monospace; }}

  /* ── summary grid ── */
  .summary-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(170px, 1fr));
    gap: 14px;
    padding: 32px 40px 24px;
  }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px 16px;
    transition: transform .15s, box-shadow .15s;
    position: relative;
    overflow: hidden;
  }}
  .card::before {{
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
  }}
  .card.bull::before {{ background: var(--bull); }}
  .card.bear::before {{ background: var(--bear); }}
  .card:hover {{ transform: translateY(-3px); box-shadow: 0 8px 24px rgba(0,0,0,0.4); }}
  .card-ticker {{
    font-size: 1.25rem;
    font-weight: 800;
    letter-spacing: 1px;
  }}
  .card-price {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 1rem;
    font-weight: 600;
    color: var(--accent);
    margin: 6px 0 8px;
  }}
  .card-signal {{
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 1px;
    padding: 3px 8px;
    border-radius: 4px;
    margin-bottom: 10px;
  }}
  .card-signal.bull {{ background: rgba(63,185,80,.15); color: var(--bull); }}
  .card-signal.bear {{ background: rgba(248,81,73,.15); color: var(--bear); }}
  .card-detail {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    margin-top: 4px;
  }}
  .card-detail span {{ color: var(--text); }}
  .card-spread {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--gold);
    margin-top: 8px;
  }}

  /* ── divider ── */
  .section-label {{
    padding: 0 40px 12px;
    font-size: 0.72rem;
    letter-spacing: 2px;
    color: var(--muted);
    text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace;
    border-bottom: 1px solid var(--border);
    margin: 0 40px 32px;
  }}

  /* ── charts ── */
  .charts-wrapper {{
    padding: 0 40px 60px;
    display: flex;
    flex-direction: column;
    gap: 36px;
  }}
  .chart-section {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }}
  .chart-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 20px;
    border-bottom: 1px solid var(--border);
  }}
  .chart-title {{
    font-size: 1.1rem;
    font-weight: 800;
    letter-spacing: 1.5px;
  }}
  .chart-badge {{
    font-size: 0.78rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    padding: 4px 12px;
    border-radius: 20px;
  }}
  .chart-badge.bull {{ background: rgba(63,185,80,.15); color: var(--bull); border: 1px solid rgba(63,185,80,.3); }}
  .chart-badge.bear {{ background: rgba(248,81,73,.15); color: var(--bear); border: 1px solid rgba(248,81,73,.3); }}
  .chart-img {{
    width: 100%;
    display: block;
  }}

  /* ── footer ── */
  footer {{
    text-align: center;
    padding: 20px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--muted);
    border-top: 1px solid var(--border);
  }}

  @media (max-width: 600px) {{
    header, .summary-grid, .charts-wrapper {{ padding-left: 16px; padding-right: 16px; }}
    .section-label {{ margin: 0 16px 24px; }}
  }}
</style>
</head>
<body>

<header>
  <div class="header-left">
    <h1>ETF WMA Report</h1>
    <p>WMA {WMA_SHORT} · WMA {WMA_LONG} · Generated {date_str} at {time_str}</p>
  </div>
  <div class="header-stats">
    <div class="stat">
      <div class="stat-num bull">{bull_count}</div>
      <div class="stat-label">Bullish</div>
    </div>
    <div class="stat">
      <div class="stat-num bear">{bear_count}</div>
      <div class="stat-label">Bearish</div>
    </div>
    <div class="stat">
      <div class="stat-num" style="color:var(--accent)">{len(results)}</div>
      <div class="stat-label">Total ETFs</div>
    </div>
  </div>
</header>

<div class="summary-grid">
{summary_cards}
</div>

<div class="section-label">Charts · {LOOKBACK_DAYS}-Session Lookback</div>

<div class="charts-wrapper">
{chart_sections}
</div>

<footer>
  Auto-generated by WMA Pipeline · Data via Yahoo Finance ·
  WMA({WMA_SHORT}) / WMA({WMA_LONG}) · {date_str}
</footer>

</body>
</html>"""


# ──────────────────────────────────────────────
#  GITHUB PAGES PUBLISHER
# ──────────────────────────────────────────────

def publish_to_github(html_content: str) -> str:
    """
    Clones (or pulls) the repo, writes index.html, commits, pushes.
    Returns the public GitHub Pages URL.
    """
    repo_dir = GITHUB_LOCAL_DIR

    if os.path.isdir(repo_dir):
        print("  → Pulling latest from GitHub…")
        subprocess.run(["git", "-C", repo_dir, "pull", "--rebase"], check=True)
    else:
        print("  → Cloning repo…")
        subprocess.run([
            "git", "clone",
            "--branch", GITHUB_BRANCH,
            "--single-branch",
            GITHUB_REPO_URL, repo_dir
        ], check=True)

    html_path = os.path.join(repo_dir, "index.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    date_str = datetime.today().strftime("%Y-%m-%d %H:%M")
    subprocess.run(["git", "-C", repo_dir, "add", "index.html"], check=True)
    subprocess.run([
        "git", "-C", repo_dir, "commit",
        "-m", f"WMA report: {date_str}"
    ], check=True)
    subprocess.run([
        "git", "-C", repo_dir, "push",
        "origin", GITHUB_BRANCH
    ], check=True)

    print(f"  → Published: {GITHUB_PAGES_URL}")
    return GITHUB_PAGES_URL


# ──────────────────────────────────────────────
#  EMAIL SENDER
# ──────────────────────────────────────────────

def send_email(report_url: str, results: list):
    date_str  = datetime.today().strftime("%B %-d, %Y")
    bull_count = sum(1 for r in results if r["signal"] == "BULLISH")
    bear_count = len(results) - bull_count

    rows = "".join(
        f"""<tr>
          <td style="padding:8px 12px;font-weight:700">{r['ticker']}</td>
          <td style="padding:8px 12px;font-family:monospace">${r['close']:.2f}</td>
          <td style="padding:8px 12px;font-family:monospace">${r['wma_short']:.2f}</td>
          <td style="padding:8px 12px;font-family:monospace">${r['wma_long']:.2f}</td>
          <td style="padding:8px 12px;color:{'#3fb950' if r['signal']=='BULLISH' else '#f85149'};font-weight:700">
            {'▲' if r['signal']=='BULLISH' else '▼'} {r['signal']}
          </td>
        </tr>"""
        for r in results
    )

    html_body = f"""
<html><body style="margin:0;padding:0;background:#0d1117;font-family:'Segoe UI',sans-serif">
<table width="100%" cellpadding="0" cellspacing="0" style="max-width:640px;margin:32px auto">
  <tr><td style="background:#161b22;border-radius:12px 12px 0 0;padding:28px 32px;
                  border-bottom:3px solid #58a6ff">
    <h1 style="margin:0;color:#e6edf3;font-size:1.4rem">📊 ETF WMA Report</h1>
    <p style="margin:6px 0 0;color:#8b949e;font-size:0.85rem">{date_str} · WMA{WMA_SHORT} / WMA{WMA_LONG}</p>
  </td></tr>
  <tr><td style="background:#161b22;padding:20px 32px">
    <table width="100%" cellpadding="0" cellspacing="0">
      <tr>
        <td style="text-align:center;padding:16px;background:#0d1117;border-radius:8px;width:33%">
          <div style="font-size:2rem;font-weight:700;color:#3fb950">{bull_count}</div>
          <div style="font-size:0.75rem;color:#8b949e;margin-top:4px">BULLISH</div>
        </td>
        <td width="16"></td>
        <td style="text-align:center;padding:16px;background:#0d1117;border-radius:8px;width:33%">
          <div style="font-size:2rem;font-weight:700;color:#f85149">{bear_count}</div>
          <div style="font-size:0.75rem;color:#8b949e;margin-top:4px">BEARISH</div>
        </td>
        <td width="16"></td>
        <td style="text-align:center;padding:16px;background:#0d1117;border-radius:8px;width:33%">
          <div style="font-size:2rem;font-weight:700;color:#58a6ff">{len(results)}</div>
          <div style="font-size:0.75rem;color:#8b949e;margin-top:4px">TOTAL ETFs</div>
        </td>
      </tr>
    </table>
  </td></tr>
  <tr><td style="background:#161b22;padding:0 32px 24px">
    <table width="100%" style="border-collapse:collapse;border-radius:8px;overflow:hidden">
      <thead>
        <tr style="background:#0d1117;color:#8b949e;font-size:0.75rem;text-transform:uppercase;letter-spacing:1px">
          <th style="padding:10px 12px;text-align:left">Ticker</th>
          <th style="padding:10px 12px;text-align:left">Close</th>
          <th style="padding:10px 12px;text-align:left">WMA{WMA_SHORT}</th>
          <th style="padding:10px 12px;text-align:left">WMA{WMA_LONG}</th>
          <th style="padding:10px 12px;text-align:left">Signal</th>
        </tr>
      </thead>
      <tbody style="color:#e6edf3;font-size:0.9rem">
        {rows}
      </tbody>
    </table>
  </td></tr>
  <tr><td style="background:#161b22;padding:20px 32px 28px;border-radius:0 0 12px 12px;text-align:center">
    <a href="{report_url}"
       style="display:inline-block;background:#58a6ff;color:#0d1117;font-weight:700;
              font-size:0.95rem;padding:12px 32px;border-radius:8px;text-decoration:none">
      View Full Report with Charts →
    </a>
    <p style="margin:14px 0 0;color:#8b949e;font-size:0.75rem">{report_url}</p>
  </td></tr>
</table>
</body></html>"""

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"ETF WMA Report · {date_str} · {bull_count}▲ {bear_count}▼"
    msg["From"]    = EMAIL_SENDER
    msg["To"]      = ", ".join(EMAIL_RECIPIENTS)
    msg.attach(MIMEText(html_body, "html"))

    with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
        server.starttls()
        server.login(EMAIL_SENDER, EMAIL_PASSWORD)
        server.sendmail(EMAIL_SENDER, EMAIL_RECIPIENTS, msg.as_string())

    print(f"  → Email sent to: {', '.join(EMAIL_RECIPIENTS)}")


# ──────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────

def main():
    print(f"\n{'═'*55}")
    print(f"  WMA ETF Pipeline · {datetime.today().strftime('%Y-%m-%d %H:%M')}")
    print(f"  ETFs : {', '.join(ETF_BASKET)}")
    print(f"  WMAs : {WMA_SHORT}-day / {WMA_LONG}-day")
    print(f"{'═'*55}\n")

    results = []

    print("1/4  Fetching data & generating charts…")
    for ticker in ETF_BASKET:
        try:
            print(f"     {ticker}…", end=" ", flush=True)
            df        = fetch_data(ticker)
            close     = df["Close"].squeeze()
            wma_short = weighted_moving_average(close, WMA_SHORT)
            wma_long  = weighted_moving_average(close, WMA_LONG)
            signal    = "BULLISH" if wma_short.iloc[-1] > wma_long.iloc[-1] else "BEARISH"
            chart_b64 = make_chart_b64(ticker, df)

            results.append({
                "ticker":    ticker,
                "close":     close.iloc[-1],
                "wma_short": wma_short.iloc[-1],
                "wma_long":  wma_long.iloc[-1],
                "spread":    wma_short.iloc[-1] - wma_long.iloc[-1],
                "signal":    signal,
                "chart_b64": chart_b64,
            })
            print(f"✓ {signal}")
        except Exception as e:
            print(f"✗ ERROR: {e}")

    if not results:
        print("No data fetched. Aborting.")
        return

    print("\n2/4  Building HTML report…")
    html = build_html(results)
    print(f"     Report size: {len(html)/1024:.1f} KB")

    print("\n3/4  Publishing to GitHub Pages…")
    report_url = publish_to_github(html)

    print("\n4/4  Sending email…")
    send_email(report_url, results)

    print(f"\n{'═'*55}")
    print(f"  ✓  Done! Report live at: {report_url}")
    print(f"{'═'*55}\n")


if __name__ == "__main__":
    main()