"""Overnight agent ("overnight" book): holds stocks only while the market is
closed, the stretch where most stock-market gains have historically come.

  Picks:  once a month, rank the watchlist by how much each stock's
          overnight returns (close -> next open) beat its daytime returns
          (open -> close) over the PREVIOUS year, after trading costs. Take
          the top few with a real edge. Only past data is used, so the
          picks never rely on hindsight.
  Buy:    in the last hour of trading, MARKET-ON-CLOSE orders: filled at
          the official closing price.
  Sell:   MARKET-ON-OPEN orders, filled at the next official opening price.
          If a morning sell order couldn't be placed in time, it sells at
          market on the first run after the open.
  Skips:  a night when news for that stock is clearly bad, market-wide risk
          is high, the account hit its daily loss limit, or the kill switch
          is on.

Whole shares only: Alpaca's opening/closing auction orders don't take
fractions. Runs first in each workflow run so the closing orders make the
3:50 PM ET cutoff."""
from __future__ import annotations

import datetime as dt
import math
import os
import sys
from zoneinfo import ZoneInfo

import books
from common import Alpaca, load_config, now_utc, parse_time, read_json, write_json

BOOK = "overnight"
ET = ZoneInfo("America/New_York")


def phase(clock: dict, now: dt.datetime, o: dict) -> str:
    """'entry' in the window before the closing auction cutoff, 'open' at
    other market hours, otherwise 'closed'. Uses Alpaca's clock, so early
    closes (e.g. the day after Thanksgiving) are handled. (unit-tested)"""
    if not clock.get("is_open"):
        return "closed"
    close = parse_time(clock["next_close"])
    mins = (close - now).total_seconds() / 60
    if o["entry_cutoff_minutes"] < mins <= o["entry_window_minutes"]:
        return "entry"
    return "open"


def pick_symbols(bars: dict[str, list[dict]], o: dict, today: dt.date) -> tuple[list[str], dict]:
    """Rank by overnight-minus-daytime log return over the last `lookback`
    completed sessions, net of the cost of two trades a night. (unit-tested)"""
    n, cost = o["lookback_days"], o["cost_bps_per_trade"] / 10000
    stats = {}
    for sym, bs in bars.items():
        bs = [b for b in bs if parse_time(b["t"]).astimezone(ET).date() < today]
        if len(bs) < n + 1:
            continue
        bs = bs[-(n + 1):]
        night = sum(math.log(bs[i]["o"] / bs[i - 1]["c"]) for i in range(1, len(bs)))
        day = sum(math.log(b["c"] / b["o"]) for b in bs[1:])
        night_net = night - 2 * n * cost
        stats[sym] = {"overnight": round(math.expm1(night), 4), "daytime": round(math.expm1(day), 4),
                      "overnight_net": round(math.expm1(night_net), 4), "edge": round(night - day, 4)}
    ok = [s for s, v in stats.items() if v["overnight_net"] > 0 and v["edge"] >= o["min_edge"]]
    ok.sort(key=lambda s: -stats[s]["edge"])
    return ok[:o["max_positions"]], stats


def plan_entries(picks: list[str], prices: dict[str, float], signals: dict, cfg: dict, blocked: set[str],
                 avail: float) -> list[dict]:
    """Pure: which market-on-close buys to place tonight. (unit-tested)"""
    o, risk = cfg["books"][BOOK], cfg["risk"]
    news = signals.get("tickers", {})
    keep = []
    for s in picks:
        sig = news.get(s, {})
        if s in blocked or s not in prices:
            continue
        if sig.get("ai_articles", 0) >= risk["min_articles"] and sig.get("score", 0) <= risk["news_sell_threshold"]:
            continue
        keep.append(s)
    if not keep:
        return []
    each = avail / len(keep)
    out = []
    for s in keep:
        qty = math.floor(each / prices[s])
        if qty >= 1:
            out.append({"symbol": s, "qty": qty, "notional": round(qty * prices[s], 2)})
    return out


def main() -> int:
    cfg = load_config()
    if os.environ.get("KILL_SWITCH") == "1":
        cfg["kill_switch"] = True
    o, risk = cfg["books"][BOOK], cfg["risk"]
    now = now_utc()
    state = read_json("overnight_state.json", {})
    trades = read_json("trades.json", [])
    halts, alerts, results = [], [], []
    if not o.get("enabled", True):
        write_json("overnight_status.json", {"time": now.isoformat(), "halts": ["Overnight book is turned off"]})
        return 0

    alpaca = Alpaca()
    acct, clock = alpaca.account(), alpaca.clock()
    equity, last_equity = float(acct["equity"]), float(acct["last_equity"])
    state.setdefault("started_at", now.isoformat())
    state.setdefault("capital", round(equity * o["allocation"], 2))
    entries = state.setdefault("entries", {})
    owners = books.load_owners()
    signals = read_json("signals.json", {})
    ph = phase(clock, now, o)
    today = now.astimezone(ET).date()

    def log(rec):
        rec.update(book=BOOK, time=now.isoformat())
        trades.append(rec)
        results.append(rec)
        print(f"[overnight] {rec['side'].upper()} {rec['symbol']}: {rec['status']} - {rec['reason']}")

    try:
        results += books.sync_fills(alpaca, BOOK, state, trades, now, include_buys=True,
                                    describe=lambda od: ("bought at the close" if od["side"] == "buy"
                                                         else "sold at the open" if od.get("time_in_force") == "opg"
                                                         else "sold (fallback after the open)"))
    except Exception as e:
        alerts.append(f"Could not check recent fills: {e}")

    positions = alpaca.positions()
    orders = alpaca.open_orders()
    mine = books.book_positions(BOOK, positions, owners)
    my_orders = [x for x in orders if books.book_of_order(x) == BOOK]
    for p in mine:
        e = entries.setdefault(p["symbol"], {"time": now.isoformat()})
        e["avg"] = float(p["avg_entry_price"])
    for sym in list(entries):
        if sym not in {p["symbol"] for p in mine}:
            entries.pop(sym)

    # ---- monthly picks (only past data) ------------------------------------
    month = today.strftime("%Y-%m")
    if state.get("picks", {}).get("month") != month:
        try:
            watch = [s.upper() for s in cfg["watchlist"]]
            bars = alpaca.bars(watch, "1Day", now - dt.timedelta(days=int(o["lookback_days"] * 1.6) + 10))
            picks, stats = pick_symbols(bars, o, today)
            state["picks"] = {"month": month, "symbols": picks, "chosen_at": now.isoformat(), "stats": stats}
            print(f"[overnight] picks for {month}: {picks}")
        except Exception as e:
            alerts.append(f"Could not refresh picks: {str(e)[:150]}")
    picks = state.get("picks", {}).get("symbols", [])

    # ---- exits ------------------------------------------------------------
    sells_pending = {x["symbol"] for x in my_orders if x["side"] == "sell"}
    for p in mine:
        sym, qty = p["symbol"], int(float(p["qty"]))
        if sym in sells_pending or qty < 1:
            continue
        rec = {"symbol": sym, "side": "sell", "qty": qty, "notional": round(float(p["market_value"]), 2)}
        try:
            if ph == "closed":
                od = alpaca.submit_order(symbol=sym, qty=str(qty), side="sell", type="market",
                                         time_in_force="opg", client_order_id=books.cid(BOOK))
                print(f"[overnight] MARKET-ON-OPEN SELL {sym} x{qty} placed")
            else:   # market already open: the morning order was missed
                od = alpaca.sell_shares(sym, qty, books.cid(BOOK))
                print(f"[overnight] FALLBACK SELL {sym} x{qty} at market")
            state.setdefault("order_reasons", {})[od["id"]] = (
                "sold at the open" if ph == "closed" else "sold at market after the open (morning order missed)")
            results.append({**rec, "status": "order placed", "order_id": od["id"], "book": BOOK,
                            "time": now.isoformat(), "reason": "exit"})
        except Exception as e:
            msg = str(e)[:160]
            if ph == "closed":   # too early for opening orders; the next run retries
                print(f"[overnight] {sym}: opening order not accepted yet ({msg}); will retry")
            else:
                alerts.append(f"Could not sell {sym}: {msg}")

    # ---- entries ----------------------------------------------------------
    if cfg.get("kill_switch"):
        halts.append("Kill switch is on")
    if ph == "entry" and not halts:
        if (equity - last_equity) / last_equity <= -risk["daily_loss_limit_pct"]:
            halts.append("Daily loss limit hit")
        if signals.get("market_risk", 0) > risk["max_market_risk"]:
            halts.append("High market risk")
        buying = [x for x in my_orders if x["side"] == "buy"]
        if mine or buying:
            print("[overnight] already holding or buying tonight")
        elif not halts and picks:
            pos_syms = {p["symbol"] for p in positions}
            blocked = {s for s in pos_syms | set(owners) if books.owner_of(owners, s, pos_syms) not in (None, BOOK)}
            avail = books.budget(BOOK, cfg, equity, positions, owners, orders)
            prices = {}
            try:
                for s, bs in alpaca.bars(picks, "15Min", now - dt.timedelta(days=4), feed="iex").items():
                    if bs:
                        prices[s] = bs[-1]["c"]
            except Exception as e:
                alerts.append(f"Could not get prices: {str(e)[:120]}")
            for b in plan_entries(picks, prices, signals, cfg, blocked, avail):
                st = state["picks"]["stats"].get(b["symbol"], {})
                reason = (f"overnight hold: past year overnight {st.get('overnight', 0):+.0%} vs daytime "
                          f"{st.get('daytime', 0):+.0%}")
                try:
                    owners[b["symbol"]] = BOOK
                    od = alpaca.submit_order(symbol=b["symbol"], qty=str(b["qty"]), side="buy", type="market",
                                             time_in_force="cls", client_order_id=books.cid(BOOK))
                    state.setdefault("order_reasons", {})[od["id"]] = reason
                    results.append({**b, "side": "buy", "status": "order placed", "order_id": od["id"],
                                    "book": BOOK, "time": now.isoformat(), "reason": reason})
                    print(f"[overnight] MARKET-ON-CLOSE BUY {b['symbol']} x{b['qty']}: {reason}")
                except Exception as e:
                    owners.pop(b["symbol"], None)
                    log({**b, "side": "buy", "status": "error", "error": str(e)[:300], "reason": reason})
    elif ph == "open":
        halts.append("Waiting for the last hour of trading")
    else:
        halts.append("Market closed")

    books.release_unused(owners, BOOK, alpaca.positions(), alpaca.open_orders())
    books.save_owners(owners)
    state["logged_orders"] = state.get("logged_orders", [])[-2000:]
    write_json("trades.json", trades[-3000:])
    write_json("overnight_state.json", state)
    write_json("overnight_status.json", {"time": now.isoformat(), "phase": ph, "halts": halts, "alerts": alerts,
                                         "last_actions": results, "picks": state.get("picks")})
    for m in halts + alerts:
        print("[overnight] Note:", m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
