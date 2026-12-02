"""Phase 8.5：FinSent 每日情绪看板。只读 data/live/*.parquet（GitHub Actions 每天更新），不需要 torch。

本地：uv run streamlit run app/streamlit_app.py
部署：Streamlit Community Cloud，入口 app/streamlit_app.py，依赖读 app/requirements.txt。

不 import finsent：线上只装 app/requirements.txt（装 finsent 会拖进 torch）。所以路径在这里按文件位置算，
是 CLAUDE.md §5「路径都走 data.py」的唯一例外。
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

LIVE = Path(__file__).resolve().parents[1] / "data" / "live"

# 盲评门槛（CLAUDE.md §6 Phase 7）：93 条 error coding + ~12-08 的 intra-annotator 复标完成之前，
# 逐条视图里不显示 gold 抽样的 300 条标题的模型分数。门槛解除后改成 False。
HIDE_GOLD = True

MEASURES = {
    "sentiment_ex_mm": ("Excluding price-move headlines", "n_ex_mm", "sentiment_ex_mm"),
    "sentiment": ("All on-topic headlines", "n_news", "sentiment"),
    "sentiment_ew": ("Equal-weight across tickers", "n_news", "sentiment"),
}   # key → (说明, 日度条数列, ticker_daily 里对应的列)
ETFS = ["SPY", "QQQ", "DIA"]
SOURCES = ["Yahoo", "Benzinga", "SeekingAlpha", "ChartMill"]      # 其余并入 Other

st.set_page_config(page_title="FinSent · Daily news sentiment", layout="wide")

# ---------- 颜色（dataviz 参考调色板；深色模式用各自的深色台阶） ----------
DARK = (st.context.theme.type == "dark") if st.context.theme else False
POS, NEG = ("#338ced", "#eb6263") if DARK else ("#257de0", "#ec4647")       # 发散两极：蓝 = 正面，红 = 负面
MID = "#383838" if DARK else "#efefef"                                       # 发散中点：灰
MUTED = "#9c9c9c" if DARK else "#666666"
LINE = "#efefef" if DARK else "#191919"
CAT = (["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"] if DARK      # 来源：固定顺序，不循环
       else ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"])
SHADE = "rgba(156,156,156,0.12)"


# ---------- 数据 ----------
@st.cache_data(ttl=1800)
def load():
    daily = pd.read_parquet(LIVE / "daily_market.parquet")
    tick = pd.read_parquet(LIVE / "ticker_daily.parquet")
    prices = pd.read_parquet(LIVE / "prices.parquet")
    vol = pd.read_parquet(LIVE / "source_volume.parquet")
    runs = pd.read_csv(LIVE / "runs.csv")
    return daily, tick, prices, vol, runs


@st.cache_data(ttl=1800)
def load_headlines(trade_date: pd.Timestamp) -> pd.DataFrame:
    """某个交易日的 on-topic 已打分标题。交易日窗口跨两个 UTC 发布日（上一收盘 → 本收盘），周一还要往前到周五。"""
    files = [LIVE / "news" / f"{d:%Y-%m-%d}.parquet"
             for d in pd.date_range(trade_date - pd.Timedelta(days=5), trade_date)]
    cols = ["published_utc", "symbol", "headline", "source", "url", "on_topic", "market_move",
            "in_gold", "trade_date", "label", "score"]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files if f.exists()], ignore_index=True)
    return df[(df["trade_date"] == trade_date) & df["on_topic"] & df["score"].notna()]


daily, tick, prices, vol, runs = load()
trade_days = pd.DatetimeIndex(daily["trade_date"])

# ---------- 侧边栏 ----------
st.sidebar.header("Settings")
measure = st.sidebar.radio("Sentiment measure", list(MEASURES), format_func=lambda k: MEASURES[k][0])
etf = st.sidebar.selectbox("Index ETF", ETFS)
window = st.sidebar.slider("Trading days to show", 20, len(daily), min(60, len(daily)), step=5)
st.sidebar.caption(
    "**Score** per headline = P(positive) − P(negative) from the classifier, in [−1, 1]. "
    "A day's value is the mean over that trading day's on-topic headlines (each headline once). "
    "News after the close counts toward the next trading day.")

label, n_col, tick_col = MEASURES[measure]
# 所选指标相对前 30 个交易日（不含当天）的偏离和 z-score。主图画偏离而不是原始值：学生模型 over-call 情绪，
# 原始值几乎天天为正 —— 按正负上色会把模型的水平偏差画成「市场一直乐观」（与用户确定，2026-12-02）
full = daily[measure]
prev = full.shift(1).rolling(30, min_periods=10)
daily["value"] = full
daily["dev"] = full - prev.mean()
daily["z"] = daily["dev"] / prev.std()
d = daily.tail(window).copy()

# ---------- 标题与 KPI ----------
st.title("Daily financial news sentiment")
st.caption(f"30 large-cap US stocks · {label.lower()} · trading days {d['trade_date'].min():%Y-%m-%d} → "
           f"{d['trade_date'].max():%Y-%m-%d}")

done = d[~d["partial"]]
last, before = done.iloc[-1], done.iloc[-2]
k1, k2, k3, k4 = st.columns(4)
k1.metric(f"Sentiment · {last['trade_date']:%a %b %d}", f"{last['value']:+.3f}",
          f"{last['value'] - before['value']:+.3f} vs previous day", delta_color="off")
k2.metric("Headlines that day", f"{int(last[n_col]):,}")
k3.metric("z-score vs previous 30 days", f"{last['z']:+.2f}" if pd.notna(last["z"]) else "—")
k4.metric("Positive / negative share" + (" (all on-topic)" if measure != "sentiment" else ""),
          f"{last['pos_share']:.0%} / {last['neg_share']:.0%}",
          help="Share of that day's on-topic headlines the model labels positive / negative, "
               "including price-move headlines whichever measure is selected.")
if d["partial"].iloc[-1]:
    st.caption(f"{d['trade_date'].iloc[-1]:%a %b %d} is still in progress (lighter bar) — KPIs use the last complete day.")


# ---------- 主图：情绪柱 + ETF（上下两个面板，共享 x 轴，不用双 y 轴） ----------
def hide_non_trading(fig, x):
    """x 轴只留交易日：周末、节假日不留空隙。"""
    allx = pd.date_range(x.min(), x.max())
    gaps = allx.difference(pd.DatetimeIndex(x))
    fig.update_xaxes(rangebreaks=[dict(values=gaps.strftime("%Y-%m-%d").tolist())])


fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.06,
                    subplot_titles=("Sentiment relative to its previous-30-day average "
                                    "(above = more positive than usual)", f"{etf} adjusted close"))
colors = np.where(d["dev"] >= 0, POS, NEG)
opac = np.where(d["partial"], 0.35, 1.0)
fig.add_bar(x=d["trade_date"], y=d["dev"], marker=dict(color=colors, opacity=opac, cornerradius=4),
            customdata=np.stack([d["value"], d[n_col].fillna(0), d["z"]], axis=1),
            hovertemplate="%{x|%a %b %d}<br>vs 30-day average %{y:+.3f} (z %{customdata[2]:+.2f})"
                          "<br>sentiment %{customdata[0]:+.3f}<br>%{customdata[1]:,.0f} headlines<extra></extra>",
            name="Sentiment", row=1, col=1)
p = prices[prices["symbol"] == etf].set_index("date")["close"]
p = p[(p.index >= d["trade_date"].min()) & (p.index <= d["trade_date"].max())]
fig.add_scatter(x=p.index, y=p.values, mode="lines", line=dict(color=LINE, width=2), name=etf,
                hovertemplate="%{x|%a %b %d}<br>" + etf + " %{y:.2f}<extra></extra>", row=2, col=1)
# 学生模型训练过的时期（Jul–Sep）：分数是 in-sample 的，标出来
ins = d[d["silver_train_share"] > 0.5]["trade_date"]
if len(ins):
    for r in (1, 2):
        fig.add_vrect(x0=ins.min() - pd.Timedelta(hours=12), x1=ins.max() + pd.Timedelta(hours=12),
                      fillcolor=SHADE, line_width=0, layer="below", row=r, col=1)
    fig.add_annotation(x=ins.min(), y=1, yref="y domain", xanchor="left", yanchor="bottom", showarrow=False,
                       text="model training period (in-sample)", font=dict(size=11, color=MUTED), row=1, col=1)
fig.add_hline(y=0, line=dict(color=MUTED, width=1), row=1, col=1)
fig.update_layout(height=520, showlegend=False, bargap=0.25, hovermode="x", margin=dict(t=40, b=10, l=10, r=10))
fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zeroline=False)
fig.update_xaxes(showgrid=False)
hide_non_trading(fig, d["trade_date"])
st.plotly_chart(fig, width="stretch")
st.caption("Bars show deviation from the trailing 30-trading-day mean, not the raw level: the model calls "
           "sentiment more often than a human labeler would, so the raw daily mean is positive almost every day. "
           "Headline sentiment is contemporaneous with returns largely because headlines *describe* price moves; "
           "whether it predicts the next day is a separate question (Phase 9).")

# ---------- 个股热力图 ----------
st.subheader("Ticker sentiment, last 20 trading days")
recent = trade_days[-20:]
t = tick[tick["trade_date"].isin(recent)]
heat = t.pivot(index="symbol", columns="trade_date", values=tick_col).reindex(columns=recent)
nn = t.pivot(index="symbol", columns="trade_date", values="n_news").reindex(index=heat.index, columns=recent)
heat = heat.sort_index()
nn = nn.reindex(heat.index)
lim = float(np.nanquantile(np.abs(heat.to_numpy()), 0.95)) or 0.5
hfig = go.Figure(go.Heatmap(
    z=heat.to_numpy(), x=[f"{c:%b %d}" for c in heat.columns], y=heat.index, zmid=0, zmin=-lim, zmax=lim,
    colorscale=[[0, NEG], [0.5, MID], [1, POS]], xgap=2, ygap=2,
    customdata=nn.fillna(0).to_numpy(),
    hovertemplate="%{y} · %{x}<br>sentiment %{z:+.3f}<br>%{customdata:.0f} headlines<extra></extra>",
    colorbar=dict(title=dict(text="sentiment", side="right"), thickness=12)))
hfig.update_layout(height=max(420, 18 * len(heat)), margin=dict(t=10, b=10, l=10, r=10))
hfig.update_yaxes(autorange="reversed")
st.plotly_chart(hfig, width="stretch")
st.caption("Blank cell = no on-topic headline that day. Cells resting on one or two headlines are noisy — "
           "hover to see the count.")

# ---------- 下钻：某天的驱动标题 ----------
st.subheader("What drove sentiment?")
c1, c2 = st.columns([1, 1])
day = c1.selectbox("Trading day", list(trade_days[::-1]), format_func=lambda x: f"{x:%a %Y-%m-%d}")
sym = c2.selectbox("Ticker", ["All"] + sorted(tick["symbol"].unique()))
h = load_headlines(pd.Timestamp(day))
n_hidden = 0
if HIDE_GOLD:
    n_hidden = int(h.drop_duplicates("headline")["in_gold"].sum())
    h = h[~h["in_gold"]]
if sym != "All":
    h = h[h["symbol"] == sym]
if measure == "sentiment_ex_mm":
    h = h[~h["market_move"]]
h = (h.groupby("headline", as_index=False)
      .agg(score=("score", "first"), tickers=("symbol", lambda s: ", ".join(sorted(set(s)))),
           source=("source", "first"), url=("url", "first"), published=("published_utc", "min")))
cfg = {"score": st.column_config.NumberColumn("score", format="%+.2f"),
       "url": st.column_config.LinkColumn("link", display_text="open"),
       "headline": st.column_config.TextColumn("headline", width="large")}
show = ["headline", "tickers", "source", "score", "url"]
left, right = st.columns(2)
left.markdown("**Most positive**")
left.dataframe(h.nlargest(8, "score")[show], hide_index=True, column_config=cfg, width="stretch")
right.markdown("**Most negative**")
right.dataframe(h.nsmallest(8, "score")[show], hide_index=True, column_config=cfg, width="stretch")
note = f"{len(h):,} headlines that day"
if measure == "sentiment_ex_mm":
    note += " (price-move headlines excluded, matching the selected measure)"
if n_hidden:
    note += f" · {n_hidden} withheld: part of the hand-labeled evaluation set, hidden while its blind review is open"
st.caption(note)

# ---------- 数据健康 ----------
st.subheader("Data health")
v = vol.copy()
v["source"] = v["source"].where(v["source"].isin(SOURCES), "Other")
v = v.groupby(["pub_date", "source"])["n"].sum().unstack(fill_value=0).reindex(columns=SOURCES + ["Other"],
                                                                                 fill_value=0)
vfig = go.Figure()
for i, s in enumerate(v.columns):
    vfig.add_bar(x=v.index, y=v[s], name=s, marker=dict(color=CAT[i], line=dict(width=0)),
                 hovertemplate="%{x|%a %b %d}<br>" + s + " %{y:,}<extra></extra>")
vfig.update_layout(barmode="stack", height=300, bargap=0.15, margin=dict(t=10, b=10, l=10, r=10),
                   legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, traceorder="normal"),
                   hovermode="x unified")
vfig.update_yaxes(title_text="headlines per UTC day (all, incl. off-topic)", gridcolor="rgba(128,128,128,0.15)")
st.plotly_chart(vfig, width="stretch")
r = runs.iloc[-1]
h1, h2, h3 = st.columns(3)
h1.metric("Last update (UTC)", str(r["run_utc"])[:16])
h2.metric("New rows in last run", f"{int(r['n_new']):,}")
h3.metric("Prices", "ok" if str(r["prices_ok"]) == "True" else "stale")
for col, msg in [("low_volume_days", "Low news volume (vs same weekday, previous 4 weeks)"),
                 ("truncated", "Finnhub per-request cap hit (early items lost)")]:
    if isinstance(r.get(col), str) and r[col]:
        st.warning(f"{msg}: {r[col].replace(';', ', ')}")
st.caption("Known gap: Finnhub's Yahoo feed thinned out in mid/late August 2026 (other sources unaffected).")
with st.expander("Run log"):
    st.dataframe(runs.iloc[::-1].head(20), hide_index=True, width="stretch")

# ---------- 页脚 ----------
model = runs["model"].dropna().iloc[-1]
st.divider()
st.caption(
    f"**Model** `{model}` — ModernBERT-base distilled from Claude Haiku labels "
    "([model card](https://huggingface.co/Frankjia2007/finsent-modernbert)). On a hand-labeled, time-disjoint set of "
    "2026 headlines it scores macro-F1 0.62 and, like its teacher, **over-calls sentiment** on neutral headlines "
    "(31% predicted positive vs 20% in the labels) — read levels with care, changes and cross-sections more safely. "
    "Scores before October 2026 are in-sample (the model was trained on those headlines). "
    "Headlines via Finnhub, linked to their original sources. For research and education — not investment advice.")
