"""One-off read-only study: overnight (close->open) vs daytime (open->close)
returns for the watchlist over the last 3 years, with and without costs."""
import datetime as dt, math, yaml
from common import Alpaca
a = Alpaca(); wl = yaml.safe_load(open("../config.yaml"))["watchlist"]
end = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=20)
bars = a.bars(wl, "1Day", end - dt.timedelta(days=3*365+5), end)
print(f"{'sym':5} {'days':>4} {'buy&hold':>9} {'overnight':>9} {'daytime':>8} {'night-cost':>10} {'yr1':>7} {'yr2':>7} {'yr3':>7}  (overnight minus daytime, per year)")
for s in wl:
    b = bars.get(s, [])
    if len(b) < 300: continue
    on = [b[i]["o"] / b[i-1]["c"] for i in range(1, len(b))]
    day = [x["c"] / x["o"] for x in b[1:]]
    prod = lambda xs: math.prod(xs) - 1
    cost = 0.0002  # ~1bp per trade (spread + slippage), 2 trades a day
    oncost = prod([x * (1 - cost) ** 2 for x in on])
    n = len(on); thirds = [slice(0, n//3), slice(n//3, 2*n//3), slice(2*n//3, n)]
    yrs = [prod(on[t]) - prod(day[t]) for t in thirds]
    print(f"{s:5} {n:4d} {b[-1]['c']/b[0]['c']-1:+9.0%} {prod(on):+9.0%} {prod(day):+8.0%} {oncost:+10.0%} " + " ".join(f"{y:+7.0%}" for y in yrs))
