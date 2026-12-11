# -*- coding: utf-8 -*-
"""TPS監視ボード(日本株ETF 20銘柄)

ルール(ノートより)
  ① プロキシETFの終値が200日SMAより上(OK)
  ② 銘柄の2期RSIが2営業日連続で25未満 → 10%買い(新規)
  ③〜⑤ 終値が直近の理論買値を下回ったら 20% → 30% → 40% 追加買い
  ⑥ 2期RSIが70以上で売り(サイクル完了)
上場日から日足を順に回し、ルール通りに売買した場合の理論買値を自動で復元する。
"""
from datetime import date, datetime, time as dtime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# (売買コード, 名称, プロキシコード, プロキシ名称, 上場日)
# 売買対象は iシェアーズ 日本株 トップ10 ETF (MSCI) シリーズ。プロキシは業種別ETF(1617〜1633)
PAIRS = [
    ("690A", "半導体メーカー", "1625", "電機・精密", "2026-12-10"),
    ("691A", "半導体製造装置", "1625", "電機・精密", "2026-12-10"),
    ("692A", "電子部品・精密機器", "1625", "電機・精密", "2026-12-10"),
    ("693A", "通信サービス", "1626", "情報通信・サービスその他", "2026-12-17"),
    ("694A", "ゲーム・エンタメ", "1626", "情報通信・サービスその他", "2026-12-17"),
    ("695A", "家電", "1625", "電機・精密", "2026-12-17"),
    ("696A", "産業機械・重工", "1624", "機械", "2026-12-10"),
    ("697A", "電気設備", "1623", "鉄鋼・非鉄", "2026-12-10"),
    ("698A", "自動車・部品", "1622", "自動車・輸送機", "2026-12-17"),
    ("699A", "化学", "1620", "素材・化学", "2026-12-17"),
    ("700A", "金属・鉱業", "1623", "鉄鋼・非鉄", "2026-12-17"),
    ("701A", "都市銀行", "1631", "銀行", "2026-12-10"),
    ("702A", "地方銀行", "1631", "銀行", "2026-12-10"),
    ("703A", "保険会社", "1632", "金融(除く銀行)", "2026-12-10"),
    ("704A", "商社", "1629", "商社・卸売", "2026-12-10"),
    ("705A", "食品・日用品", "1617", "食品", "2026-12-17"),
    ("706A", "医療機器・サービス", "1625", "電機・精密", "2026-12-17"),
    ("707A", "医薬品", "1621", "医薬品", "2026-12-17"),
    ("708A", "電力・ガス", "1627", "電力・ガス", "2026-12-17"),
    ("709A", "エネルギー", "1618", "エネルギー資源", "2026-12-10"),
]

# 確認用: 既に上場している右側のETF(1617〜1633)を、そのまま売買対象にする
TEST_PAIRS, _seen = [], set()
for _p in PAIRS:
    if _p[2] not in _seen:
        _seen.add(_p[2])
        TEST_PAIRS.append((_p[2], _p[3], _p[2], _p[3]))

CUM = {1: 10, 2: 30, 3: 60, 4: 100}  # 累計の買い比率(%)
ADD = {2: 20, 3: 30, 4: 40}          # 追加買いの段階ごとの比率(%)
ORDER = {"sell": 0, "add": 1, "new": 2, "reach": 3, "wait": 4, "young": 5, "skip": 6, "nodata": 7}
ICON = {"sell": "🔴", "add": "🟢", "new": "🟢", "reach": "🟡",
        "wait": "⚪", "young": "⏳", "skip": "⬜", "nodata": "⬜"}
BAR = {"sell": "#e53935", "add": "#43a047", "new": "#43a047", "reach": "#fbc02d",
       "wait": "#b0bec5", "young": "#64b5f6", "skip": "#757575", "nodata": "#757575"}
JST = ZoneInfo("Asia/Tokyo")


# ---------------------------------------------------------------- 計算
def rsi2(close: pd.Series, mode: str = "ispeed") -> pd.Series:
    """2期RSI
    mode="ispeed": 直近2日の上げ幅・下げ幅の単純平均(iSpeed型)
    mode="wilder": Wilder平滑化 ewm(alpha=1/2, adjust=False)(TradingView型)
    """
    d = close.diff()
    gain = d.clip(lower=0)
    loss = (-d).clip(lower=0)
    if mode == "wilder":
        ag = gain.ewm(alpha=0.5, adjust=False).mean()
        al = loss.ewm(alpha=0.5, adjust=False).mean()
    else:
        ag = gain.rolling(2).mean()
        al = loss.rolling(2).mean()
    out = 100 - 100 / (1 + ag / al)
    out = out.where(al != 0, 100.0)
    out = out.where(~((ag == 0) & (al == 0)), 50.0)
    out[ag.isna() | al.isna()] = np.nan
    return out


def simulate(close: pd.Series, rsi: pd.Series, ok: pd.Series) -> dict:
    """上場日から順にルールを適用し、最終日の状態を返す"""
    ref, stage, cnt = None, 0, 0
    res = {"kind": "wait", "text": "待機", "ref": None, "cum": 0}
    for i in range(len(close)):
        c, r, o = float(close.iloc[i]), rsi.iloc[i], bool(ok.iloc[i])
        if stage > 0:
            if r >= 70:  # 売却が最優先
                res = {"kind": "sell", "text": "売却 (RSI≥70)", "ref": ref, "cum": CUM[stage]}
                ref, stage, cnt = None, 0, 0
            elif stage < 4 and c < ref:
                stage += 1
                ref = c
                res = {"kind": "add", "text": f"追加買い (+{ADD[stage]}%)", "ref": ref, "cum": CUM[stage]}
            elif stage == 4:
                res = {"kind": "wait", "text": "待機 (満額・売却待ち)", "ref": ref, "cum": CUM[stage]}
            else:
                res = {"kind": "wait", "text": "待機 (基準値より上)", "ref": ref, "cum": CUM[stage]}
        else:
            cnt = cnt + 1 if r < 25 else 0
            if not o:
                res = {"kind": "skip", "text": "見送り (SMA200 NG)", "ref": None, "cum": 0}
            elif cnt >= 2:
                stage, ref = 1, c
                res = {"kind": "new", "text": "新規買い (10%)", "ref": ref, "cum": CUM[1]}
            elif cnt == 1:
                res = {"kind": "reach", "text": "リーチ (1日目25割れ)", "ref": None, "cum": 0}
            else:
                res = {"kind": "wait", "text": "待機", "ref": None, "cum": 0}
    return res


def analyze(pair, data: dict, mode: str = "ispeed") -> dict:
    code, name, pcode, pname = pair[:4]
    listed = date.fromisoformat(pair[4]) if len(pair) > 4 and pair[4] else None
    out = {"code": code, "name": name, "pcode": pcode, "pname": pname,
           "kind": "nodata", "text": "データなし", "prox": "-", "last_date": None,
           "price": None, "ref": None, "dev": None, "cum": 0,
           "rsi_prev": np.nan, "rsi_last": np.nan,
           "prsi_prev": np.nan, "prsi_last": np.nan}
    try:
        p = data.get(f"{pcode}.T")
        if p is not None and len(p) >= 2:
            sma = p.rolling(200).mean()
            okp = (p > sma) & sma.notna()
            if pd.notna(sma.iloc[-1]):
                out["prox"] = "OK" if bool(okp.iloc[-1]) else "NG"
            prsi = rsi2(p, mode)
            out["prsi_prev"], out["prsi_last"] = prsi.iloc[-2], prsi.iloc[-1]

        c = data.get(f"{code}.T")
        n = 0 if c is None else len(c)
        if n == 0:
            if listed and datetime.now(JST).date() < listed:
                out["text"] = f"未上場 ({listed.month}/{listed.day}上場予定)"
            return out

        out["price"] = float(c.iloc[-1])
        out["last_date"] = c.index[-1]
        if n < 3:  # RSI(2)の算出には終値が3日分必要
            out.update({"kind": "young",
                        "text": f"上場直後 (データ{n}日分・あと{3 - n}日でRSI算出)"})
            return out

        rsi = rsi2(c, mode)
        if p is not None and len(p) >= 2:
            ok = okp.reindex(c.index, method="ffill").fillna(False).astype(bool)
        else:
            ok = pd.Series(False, index=c.index)

        res = simulate(c, rsi, ok)
        if res["kind"] == "skip" and out["prox"] == "-":
            res["text"] = "見送り (200日線データなし)"
        price = out["price"]
        dev = None if not res["ref"] else (price / res["ref"] - 1) * 100
        out.update(res)
        out.update({"dev": dev, "rsi_prev": rsi.iloc[-2], "rsi_last": rsi.iloc[-1]})
    except Exception:
        out.update({"kind": "nodata", "text": "データなし"})
    return out


# ---------------------------------------------------------------- データ取得
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_all(symbols: tuple) -> dict:
    """日足の終値(分割調整のみ・配当調整なし)を取得。取れない銘柄は含めない"""
    df = None
    try:
        df = yf.download(list(symbols), period="max", interval="1d",
                         auto_adjust=False, group_by="ticker",
                         threads=True, progress=False)
    except Exception:
        df = None
    out = {}
    for s in symbols:
        ser = None
        try:
            if df is not None and s in df.columns.get_level_values(0):
                ser = df[s]["Close"].dropna()
        except Exception:
            ser = None
        if ser is None or len(ser) == 0:
            try:
                ser = yf.Ticker(s).history(period="max", auto_adjust=False)["Close"].dropna()
            except Exception:
                ser = None
        if ser is not None and len(ser) > 0:
            idx = pd.to_datetime(ser.index)
            if idx.tz is not None:
                idx = idx.tz_localize(None)
            ser = ser.astype(float)
            ser.index = idx.normalize()
            ser = ser[~ser.index.duplicated(keep="last")].sort_index()
            out[s] = ser
    return out


def drop_provisional(data: dict) -> dict:
    """場中は当日の未確定の足を除き、確定した終値だけを使う"""
    now = datetime.now(JST)
    if now.weekday() < 5 and now.time() < dtime(15, 35):
        today = pd.Timestamp(now.date())
        return {k: v[v.index < today] for k, v in data.items()}
    return data


# ---------------------------------------------------------------- 表示
def fmt_price(x) -> str:
    if x is None or pd.isna(x):
        return "-"
    return f"{x:,.0f}円" if abs(x - round(x)) < 1e-9 else f"{x:,.1f}円"


def rsi_html(prev, last) -> str:
    if pd.isna(prev) or pd.isna(last):
        return "-"
    if last >= 70:
        tail = f'<span style="color:#1e88e5;font-weight:700">🔺 {last:.1f}</span>'
    elif last < 25:
        tail = f'<span style="color:#e53935;font-weight:700">🔻 {last:.1f}</span>'
    else:
        tail = f"{last:.1f}"
    return f"{prev:.1f} → {tail}"


def card_html(r: dict) -> str:
    kind = r["kind"]
    status = f'{ICON[kind]} {r["text"]}'
    if r.get("cum"):
        status += f' 累計{r["cum"]}%'
    price, ref = r.get("price"), r.get("ref")
    if price is None:
        price_txt = "-"
    elif ref:
        price_txt = f'{fmt_price(price)} ({fmt_price(ref)}) {r["dev"]:+.1f}%'
    else:
        price_txt = f'{fmt_price(price)} (-)'
    rows = [("200日線", f'{r["pcode"]} {r["pname"]} ({r["prox"]})'),
            ("銘柄RSI(2)", rsi_html(r["rsi_prev"], r["rsi_last"])),
            ("プロキシRSI(2)", rsi_html(r["prsi_prev"], r["prsi_last"])),
            ("現在値 (理論買値)", price_txt),
            ("判定", status)]
    body = "".join(f'<div class="row"><div class="lab">{k}</div><div class="val">{v}</div></div>'
                   for k, v in rows)
    return (f'<div class="card" style="border-left-color:{BAR[kind]}">'
            f'<div class="name">{r["code"]} {r["name"]}</div>{body}</div>')


CSS = """
<style>
.card{border-left:6px solid #888;border-bottom:1px solid rgba(128,128,128,.35);
      border-radius:4px;background:rgba(128,128,128,.07);padding:10px 12px;margin:12px 0}
.card .name{font-weight:700;font-size:1.15rem;margin-bottom:6px}
.card .row{display:grid;grid-template-columns:9.5em 1fr;gap:8px;padding:4px 0}
.card .lab{opacity:.65}
.card .val{word-break:break-word}
</style>
"""


def main():
    st.set_page_config(page_title="TPS監視ボード", page_icon="📊", layout="centered")
    st.markdown(CSS, unsafe_allow_html=True)
    try:
        test_mode = st.query_params.get("test") == "1"
    except Exception:
        test_mode = False
    pairs = TEST_PAIRS if test_mode else PAIRS
    st.title("TPS監視ボード")
    st.caption("2期RSIが2日連続で25未満で新規買い、70以上で売却。200日線はプロキシETFで判定(確定終値のみ)")
    if test_mode:
        st.warning("確認用モード: 上場済みの既存ETF(1617〜1633)を売買対象にして、動作を確認しています。")

    if st.button("最新データ更新", use_container_width=True):
        fetch_all.clear()
        st.rerun()

    mode_label = st.radio(
        "RSI(2)の計算方式",
        ["iSpeed型(直近2日の単純平均)", "Wilder型(TradingView)"],
        horizontal=True,
    )
    mode = "wilder" if mode_label.startswith("Wilder") else "ispeed"

    symbols = tuple(sorted({f"{p[0]}.T" for p in pairs} | {f"{p[2]}.T" for p in pairs}))
    with st.spinner("データ取得中…"):
        raw = fetch_all(symbols)
    if not raw:
        fetch_all.clear()  # 全滅のときは結果を保持しない
    data = drop_provisional(raw)

    results = [analyze(p, data, mode) for p in pairs]
    dates = [r["last_date"] for r in results if r["last_date"] is not None]
    if dates:
        d = max(dates)
        wd = "月火水木金土日"[d.weekday()]
        st.caption(f"最終データ日: {d.month}/{d.day}({wd}) 終値(確定値のみで判定)")
    else:
        st.caption("データを取得できませんでした。少し待って「最新データ更新」を押してください。")

    st.subheader("今日のアクション")
    acts = sorted([r for r in results if r["kind"] in ("sell", "add", "new")],
                  key=lambda r: ORDER[r["kind"]])
    if acts:
        st.markdown("\n".join(f'- {ICON[r["kind"]]} {r["text"]}: {r["code"]} {r["name"]}'
                              for r in acts))
    else:
        st.markdown("本日のシグナルなし")

    st.subheader(f"全{len(pairs)}銘柄 TPS監視ボード")
    for r in sorted(results, key=lambda r: ORDER[r["kind"]]):  # 同じ状態内は元の順
        st.markdown(card_html(r), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
