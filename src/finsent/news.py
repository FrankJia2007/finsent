"""Phase 6：从 Finnhub 抓新闻标题（gold set 抽样、Phase 7 silver、Phase 8 每日流水线共用）。

用法：
  python -m finsent.news --symbols AAPL --start 2026-10-01 --end 2026-10-03          # 冒烟测试：打印统计
  python -m finsent.news --start 2026-10-01 --end 2026-10-25 --out <path>.parquet    # 整个 watchlist

⚠️ Finnhub 的 company-news 每次请求最多只返回约 250 条「最新」的新闻，超出部分**静默截断**：
请求 AAPL 10-01→10-25 只拿到 10-19 之后的 246 条（2026-11-22 实测）。所以 company_news()
按天切片请求，并在某一天也触顶时报警。
"""
import argparse
import os
import re
import time
from datetime import date, timedelta

import pandas as pd
import requests
from dotenv import load_dotenv

from finsent.data import PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")          # 读取 FINNHUB_API_KEY（不依赖当前工作目录）
BASE_URL = "https://finnhub.io/api/v1"
PAGE_CAP = 240          # 单次返回 ≥ 这个数 → 很可能被截断了
CALL_INTERVAL = 1.1     # 免费档约 60 次/分钟，主动限速

# 起步用的观察列表：一些大市值股票，之后可以自己扩展
WATCHLIST = ("AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "JPM", "V",
             "UNH", "XOM", "JNJ", "WMT", "MA", "PG", "HD", "COST", "NFLX", "AMD",
             "BAC", "KO", "PEP", "CRM", "ORCL", "INTC", "DIS", "BA", "NKE", "PFE")
COLUMNS = ["id", "published_utc", "symbol", "headline", "source", "url"]
TRUNCATED: list[str] = []   # 本进程里触顶（很可能被截断）的 "SYMBOL YYYY-MM-DD"，Phase 8 写进运行日志

# 公司名 / 常见别名（小写，按词边界、不区分大小写匹配）。故意不收容易误伤的词：
# "Chase"（动词 chase）、"Musk"（SpaceX、xAI 的新闻也会提到他）。
SYMBOL_NAMES = {
    "AAPL": ["apple", "iphone", "tim cook"], "MSFT": ["microsoft", "azure"],
    "NVDA": ["nvidia", "jensen huang"], "AMZN": ["amazon", "aws", "andy jassy"],
    "GOOGL": ["alphabet", "google", "youtube"],
    "META": ["meta", "meta platforms", "facebook", "instagram", "whatsapp", "zuckerberg"],
    "TSLA": ["tesla"], "AVGO": ["broadcom"], "JPM": ["jpmorgan", "jp morgan", "j.p. morgan", "dimon"],
    "V": ["visa"], "UNH": ["unitedhealth", "optum"], "XOM": ["exxon", "exxonmobil"],
    "JNJ": ["johnson & johnson", "j&j"], "WMT": ["walmart"], "MA": ["mastercard"],
    "PG": ["procter", "p&g"], "HD": ["home depot"], "COST": ["costco"], "NFLX": ["netflix"],
    "AMD": ["advanced micro devices"], "BAC": ["bank of america", "bofa"],
    "KO": ["coca-cola", "coca cola", "coke"], "PEP": ["pepsico", "pepsi"], "CRM": ["salesforce"],
    "ORCL": ["oracle"], "INTC": ["intel"], "DIS": ["disney", "espn"], "BA": ["boeing"],
    "NKE": ["nike"], "PFE": ["pfizer"],
}


def mentions_symbol(headline: str, symbol: str) -> bool:
    """标题里是否明确提到了这只股票（ticker 或公司名）。确定性规则，Phase 6/7/8 共用同一个定义。

    ticker 区分大小写：≥3 个字母的可以裸出现（"NVDA"、"AMD"）；1–2 个字母的（V、MA、KO、BA、HD、PG）
    只认 "(V)"、"$V"、":V" 这种写法，否则 "HD video"、"BA degree" 之类会误判。
    """
    t = re.escape(symbol)
    ticker = rf"(?:[(\$:]\s?{t}\b)" if len(symbol) <= 2 else rf"(?<![A-Za-z]){t}(?![A-Za-z])"
    if re.search(ticker, headline):
        return True
    names = SYMBOL_NAMES.get(symbol, [])
    return any(re.search(rf"(?<![a-z]){re.escape(n)}(?![a-z-])", headline.lower()) for n in names)


# 「这条标题在报价格变动」：shares/stock(s) + 涨跌动词，或 涨跌动词 + 百分比，或 52-week high/low。
# 2026-12-01 定稿（labeling_guide.md 规则 7 的自动版），之后不再根据模型结果调整。
# 有意做得粗：任何证券或大盘的行情都算（Phase 9 关心的是「收益率的回声」，不只是本股票），
# 代价是也会命中「有明确原因的行情」（"Netflix Shares Tumble Amid … Guidance Cut"）。
MARKET_MOVE_RE = re.compile(
    r"\b(?:shares?|stocks?)\b.*\b(?:jumps?|soars?|surges?|rises?|rising|climbs?|falls?|drops?|slumps?|sinks?"
    r"|tumbles?|plunges?|rall(?:y|ies)|gains?|slides?|edges? (?:higher|lower)|up|down)\b"
    r"|\b(?:jumps?|soars?|surges?|tumbles?|plunges?|sinks?|slumps?)\b.*\d+(?:\.\d+)?%"
    r"|52-week (?:high|low)",
    re.IGNORECASE,
)


def is_market_move(headline: str) -> bool:
    """标题是否在报道价格行情（规则 7 的确定性近似，Phase 6 报分、Phase 8/9 过滤共用）。"""
    return bool(MARKET_MOVE_RE.search(headline))


def _get(path: str, **params):
    """带重试的 GET：429（限速）、5xx 和网络错误都指数退避后重试。"""
    key = os.environ.get("FINNHUB_API_KEY")
    if not key:
        raise SystemExit(f"FINNHUB_API_KEY is missing — add it to {PROJECT_ROOT / '.env'}")
    # token 放在 header 而不是 query string：否则 raise_for_status() 的报错信息里会带着完整 URL
    # （含 key），进到日志 / GitHub Actions 输出里
    headers = {"X-Finnhub-Token": key}
    for attempt in range(5):
        try:
            r = requests.get(f"{BASE_URL}{path}", params=params, headers=headers, timeout=30)
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(2 ** attempt * 2)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt * 2)      # 2+4+8+16+32 ≈ 1 分钟，足够等过一个限速窗口
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Finnhub request failed 5 times: {path} {params}")


def _normalize(items: list, symbol=None) -> pd.DataFrame:
    df = pd.DataFrame(items)
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)  # 列齐全，下游 concat / 取列不会出错
    df["published_utc"] = pd.to_datetime(df["datetime"], unit="s", utc=True)
    df["headline"] = df["headline"].astype(str).str.strip()
    df["symbol"] = symbol
    df = df[df["headline"] != ""]
    return df[COLUMNS].reset_index(drop=True)


def market_news(category: str = "general") -> pd.DataFrame:
    """最新的大盘新闻（不带具体股票）。"""
    return _normalize(_get("/news", category=category), symbol=None)


def _days(start: str, end: str):
    d, last = date.fromisoformat(start), date.fromisoformat(end)
    while d <= last:
        yield d.isoformat()
        d += timedelta(days=1)


def company_news(symbol: str, start: str, end: str) -> pd.DataFrame:
    """某只股票在 [start, end]（含两端，YYYY-MM-DD）内的新闻。按天请求，绕开约 250 条的截断。"""
    frames = []
    for i, day in enumerate(_days(start, end)):
        if i:
            time.sleep(CALL_INTERVAL)
        df = _normalize(_get("/company-news", symbol=symbol, **{"from": day, "to": day}), symbol=symbol)
        if len(df) >= PAGE_CAP:
            print(f"[warn] {symbol} {day}: {len(df)} items — likely truncated by Finnhub's per-request cap")
            TRUNCATED.append(f"{symbol} {day}")
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates("id").sort_values("published_utc").reset_index(drop=True)


def fetch_watchlist(start: str, end: str, symbols=WATCHLIST) -> pd.DataFrame:
    """整个 watchlist 的新闻。同一篇文章挂在多个 symbol 下时每个 symbol 各保留一行
    （视角不同，标签可能不同）；按标题去重留给抽样那一步决定。"""
    frames = []
    for k, sym in enumerate(symbols, 1):
        df = company_news(sym, start, end)
        print(f"[{k}/{len(symbols)}] {sym}: {len(df)} headlines")
        frames.append(df)
        time.sleep(CALL_INTERVAL)
    return pd.concat(frames, ignore_index=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--end", required=True, help="YYYY-MM-DD (inclusive)")
    p.add_argument("--symbols", nargs="+", default=list(WATCHLIST))
    p.add_argument("--out", help="write the raw pull to this parquet path")
    args = p.parse_args()

    n_calls = len(args.symbols) * len(list(_days(args.start, args.end)))
    print(f"{n_calls} requests, ~{n_calls * CALL_INTERVAL / 60:.0f} min")
    df = fetch_watchlist(args.start, args.end, args.symbols)
    print(f"\n{len(df)} rows, {df['headline'].nunique()} unique headlines, "
          f"{df['published_utc'].min()} → {df['published_utc'].max()}")
    print("per day:", df["published_utc"].dt.date.value_counts().sort_index().to_dict())
    print("sources:", df["source"].value_counts().head(8).to_dict())
    if args.out:
        df.to_parquet(args.out, index=False)
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
