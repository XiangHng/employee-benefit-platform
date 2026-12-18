"""Actuarial engines. All claim data generated here is SYNTHETIC.

Conventions
-----------
* Claim arrays are shaped (simulations, members) and stored as float32 to halve memory.
  Every aggregation over members uses float64 accumulators.
* The same random numbers are reused across plan designs and funding options
  (common random numbers), so differences between scenarios are not Monte Carlo noise.
"""
import warnings
import numpy as np, pandas as pd

F64 = np.float64
OPTIONS = ["Fully insured", "Self-funded", "Level-funded", "Group captive"]


# --------------------------------------------------------------------------- claims
def _check_claim_args(employees, sims, dep_ratio, p_claim, sigma, p_large, large_min, alpha, trend, cap):
    if employees < 1 or sims < 2:
        raise ValueError("employees must be >= 1 and sims >= 2")
    if dep_ratio <= 0:
        raise ValueError("dep_ratio must be positive")
    if not (0 <= p_claim <= 1 and 0 <= p_large <= 1):
        raise ValueError("p_claim and p_large must be probabilities")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if alpha <= 1:
        raise ValueError("alpha must exceed 1 so the claim mean exists")
    if trend <= -1:
        raise ValueError("trend must exceed -100%")
    if cap <= large_min * (1 + trend):
        raise ValueError("cap must exceed the trended large-claim threshold")


def simulate_claims(employees=500, sims=2000, seed=1, dep_ratio=2.2, p_claim=.8,
                    mu=7.4, sigma=1.5, p_large=.004, large_min=75_000, alpha=1.8,
                    trend=.07, cap=3_000_000):
    """(sims, members) allowed cost per member: lognormal body plus Pareto large claims."""
    _check_claim_args(employees, sims, dep_ratio, p_claim, sigma, p_large, large_min, alpha, trend, cap)
    rng = np.random.default_rng(seed)
    shape = (sims, int(employees * dep_ratio))
    x = np.exp(mu + sigma * rng.standard_normal(shape, dtype=np.float32))
    x *= rng.random(shape, dtype=np.float32) < p_claim
    big = rng.random(shape, dtype=np.float32) < p_large
    x[big] = large_min * (1 + rng.pareto(alpha, int(big.sum())))
    x *= 1 + trend
    return np.minimum(x, cap, out=x)


def mean_allowed(mu=7.4, sigma=1.5, p_claim=.8, p_large=.004, large_min=75_000,
                 alpha=1.8, trend=.07, cap=3_000_000):
    """Closed-form expected allowed cost per member implied by simulate_claims' parameters.

    The cap applies to the trended claim, so the Pareto part is capped at cap / (1 + trend).
    The (negligible) cap on the lognormal body is ignored.
    """
    c = cap / (1 + trend)
    pareto = large_min * (1 + (1 - (large_min / c) ** (alpha - 1)) / (alpha - 1))
    body = (1 - p_large) * p_claim * np.exp(mu + sigma ** 2 / 2)
    return (1 + trend) * (body + p_large * pareto)


def mu_for_mean(target, sigma=1.5, p_claim=.8, p_large=.004, large_min=75_000,
                alpha=1.8, trend=.07, cap=3_000_000):
    """Lognormal mu so the trended mean allowed cost per member equals `target` dollars."""
    c = cap / (1 + trend)
    pareto = large_min * (1 + (1 - (large_min / c) ** (alpha - 1)) / (alpha - 1))
    body = target / (1 + trend) - p_large * pareto
    if body <= 0:
        raise ValueError("target mean is too low for the large-claim assumptions")
    return float(np.log(body / ((1 - p_large) * p_claim)) - sigma ** 2 / 2)


def calibrate_paid_per_member(target, deductible=1500, coins=.2, oop_max=6000, copay=25,
                              trend=.07, sigma=1.5, **kw):
    """Allowed mean per member such that the given plan pays `target` dollars per member on average.

    Uses a fixed pilot simulation and bisection on the allowed mean (plan-paid is monotone in it).
    Returns (allowed_mean, mu).
    """
    def paid_for(allowed_mean):
        mu = mu_for_mean(allowed_mean, sigma=sigma, trend=trend, **kw)
        a = simulate_claims(300, 400, seed=11, mu=mu, sigma=sigma, trend=trend, **kw)
        return float(plan_paid(a, deductible, coins, oop_max, copay).mean(dtype=F64)), mu
    lo, hi = target, target * 4
    for _ in range(30):
        mid = (lo + hi) / 2
        if paid_for(mid)[0] < target:
            lo = mid
        else:
            hi = mid
    mean = (lo + hi) / 2
    return mean, paid_for(mean)[1]


# --------------------------------------------------------------------------- plan and stop-loss
def plan_paid(allowed, deductible, coins, oop_max, copay=0, visits=4):
    """Plan-paid cost per member. coins = member share. Copays apply first, then the deductible."""
    if not (0 <= coins <= 1):
        raise ValueError("coins must be between 0 and 1")
    if min(deductible, oop_max, copay, visits) < 0:
        raise ValueError("deductible, oop_max, copay and visits must be non-negative")
    cp = np.minimum(allowed, copay * visits)
    rest = allowed - cp
    member = cp + np.minimum(rest, deductible) + coins * np.maximum(rest - deductible, 0)
    return allowed - np.minimum(member, oop_max)


def actuarial_value(allowed, paid):
    """Share of allowed cost paid by the plan across the simulated population."""
    return float(paid.sum(dtype=F64) / allowed.sum(dtype=F64))


def metal_tier(av):
    """Nearest ACA metal tier. Indicative only: the official AV calculator is not used."""
    tiers = {"Bronze": .60, "Silver": .70, "Gold": .80, "Platinum": .90}
    return min(tiers, key=lambda k: abs(tiers[k] - av))


def stop_loss(paid, specific, corridor):
    """Specific recoveries, net claims, aggregate attachment and aggregate recoveries per simulation."""
    spec = np.maximum(paid - specific, 0).sum(1, dtype=F64)
    net = paid.sum(1, dtype=F64) - spec
    attach = corridor * net.mean()
    return spec, net, attach, np.maximum(net - attach, 0)


# --------------------------------------------------------------------------- funding
def funding(paid, specific=150_000, corridor=1.25, loss_ratio=.85, admin_pepm=45,
            sl_load=1.35, refund_share=.5, captive_limit=500_000,
            captive_load=1.20, dividend_share=.5, employees=500, seed=2,
            pool_size=10, captive_fee_pepm=5, fi_premium=None):
    """Annual employer cost per simulation for the four funding options (before employee contributions).

    Fully insured: fixed premium = expected claims / loss_ratio, or `fi_premium` if a quote is supplied.
    Self-funded:   admin + stop-loss premium + claims retained below the specific attachment and the corridor.
    Level-funded:  admin + stop-loss premium + a fixed claim fund at the aggregate attachment;
                   `refund_share` of any unused fund returns to the employer.
    Group captive: like self-funded, but the layer between `specific` and `captive_limit` is ceded to a
                   captive at `captive_load` x expected layer losses plus a fee. The employer receives a share
                   of favourable pool experience (the pool = this employer plus pool_size - 1 resampled peers).
                   Excess above `captive_limit` still costs the commercial `sl_load`.
    """
    if captive_limit <= specific:
        raise ValueError("captive_limit must exceed the specific attachment")
    if pool_size < 2:
        raise ValueError("pool_size must be at least 2")
    total = paid.sum(1, dtype=F64)
    spec, net, att, agg = stop_loss(paid, specific, corridor)
    admin = admin_pepm * 12 * employees
    sl_prem = sl_load * (spec.mean() + agg.mean())
    fixed = admin + sl_prem
    retained = total - spec - agg

    layer = np.clip(paid - specific, 0, captive_limit - specific).sum(1, dtype=F64)
    above = spec - layer
    layer_prem = captive_load * layer.mean()
    captive_fixed = admin + sl_load * (above.mean() + agg.mean()) + layer_prem + captive_fee_pepm * 12 * employees
    others = np.random.default_rng(seed).choice(layer, (len(layer), pool_size - 1))
    pool_ratio = (layer + others.sum(1)) / (pool_size * max(layer.mean(), 1))
    dividend = dividend_share * layer_prem * np.maximum(1 - pool_ratio / captive_load, 0)

    fi = fi_premium if fi_premium is not None else total.mean() / loss_ratio
    return pd.DataFrame({
        "Fully insured": np.full(len(total), float(fi)),
        "Self-funded": fixed + retained,
        "Level-funded": fixed + att - refund_share * np.maximum(att - net, 0),
        "Group captive": captive_fixed + retained - dividend})


def contributions_net(costs, share):
    """Employer net cost. Contributions are fixed up front at `share` of each option's expected cost."""
    return costs - share * costs.mean()


def summarize(costs, risk_weight=.5):
    """Expected, spread and tail cost per option, sorted by risk-adjusted cost."""
    q95 = costs.quantile(.95)
    t = pd.DataFrame({"Expected": costs.mean(), "95th percentile": q95})
    t["Tail average (worst 5%)"] = [costs[c][costs[c] >= q95[c]].mean() for c in costs]
    t["Std dev"] = costs.std()
    t["MC std error"] = costs.std() / np.sqrt(len(costs))
    t["Cheapest in % of years"] = 100 * win_probability(costs).reindex(costs.columns).fillna(0)
    t["Risk-adjusted"] = t.Expected + risk_weight * (t["95th percentile"] - t.Expected).clip(lower=0)
    return t.sort_values("Risk-adjusted")


def win_probability(costs):
    """Share of simulated years in which each option is the cheapest (ties go to the first column)."""
    return costs.idxmin(axis=1).value_counts(normalize=True).reindex(costs.columns).fillna(0)


def sweep_specific(paid, levels, **funding_kw):
    """Self-funded cost for a range of specific stop-loss attachments."""
    rows = {}
    for lvl in levels:
        kw = {**funding_kw, "specific": lvl}
        spec, net, att, agg = stop_loss(paid, lvl, kw.get("corridor", 1.25))
        c = funding(paid, **kw)["Self-funded"]
        rows[lvl] = {"Mean specific recovery": spec.mean(), "Expected cost": c.mean(),
                     "95th percentile": c.quantile(.95), "Std dev": c.std()}
    return pd.DataFrame(rows).T.rename_axis("Specific attachment")


# --------------------------------------------------------------------------- IBNR
LAG = np.array([.35, .35, .15, .07, .04, .02, .01, .01])


def synthetic_triangle(months=24, monthly=300_000, noise=.1, seed=3):
    """Cumulative paid triangle (incurred month x lag) and the true ultimates."""
    rng = np.random.default_rng(seed)
    inc = monthly * LAG * rng.lognormal(0, noise, (months, len(LAG)))
    cum = inc.cumsum(1)
    truth = cum[:, -1].copy()
    for i in range(months):
        cum[i, months - i:] = np.nan
    return cum, truth


def development_factors(cum):
    """Volume-weighted age-to-age factors."""
    f = []
    for j in range(cum.shape[1] - 1):
        ok = ~np.isnan(cum[:, j + 1])
        f.append(cum[ok, j + 1].sum() / cum[ok, j].sum())
    return np.array(f)


def ibnr(cum, apriori, truth=None):
    """Chain ladder and Bornhuetter-Ferguson IBNR by incurred month; adds the true IBNR if `truth` is given."""
    f = development_factors(cum)
    cdf = np.append(np.cumprod(f[::-1])[::-1], 1.0)
    last = (~np.isnan(cum)).sum(1) - 1
    paid = cum[np.arange(len(cum)), last]
    out = pd.DataFrame({"Paid": paid, "Chain ladder IBNR": paid * (cdf[last] - 1),
                        "BF IBNR": np.asarray(apriori) * (1 - 1 / cdf[last])})
    if truth is not None:
        out["True IBNR"] = np.asarray(truth) - paid
    return out


def annualized_growth(s, months=60):
    """Compound annual growth of a monthly index over its last `months` months."""
    s = pd.Series(s).dropna()
    if months < 12 or len(s) <= months:
        raise ValueError("Need more history than the growth window, and a window of at least 12 months")
    return float((s.iloc[-1] / s.iloc[-1 - months]) ** (12 / months) - 1)


# --------------------------------------------------------------------------- trend backtest
def backtest(y, horizon=12, origins=5, window=None):
    """Rolling-origin MAPE (%) on a monthly series. `window` keeps only the latest N months."""
    def ets(s):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing as ES
        return ES(s, trend="add", damped_trend=True).fit().forecast(horizon)
    models = {
        "Naive": lambda s: np.repeat(s[-1], horizon),
        "Drift": lambda s: s[-1] + np.arange(1, horizon + 1) * (s[-1] - s[-61:][0]) / (len(s[-61:]) - 1),
        "Damped ETS": ets}
    y = np.asarray(y, float)
    if window:
        y = y[-window:]
    if len(y) < 60 + horizon + origins * 6:
        raise ValueError("Need at least 102 monthly values.")
    if np.isnan(y).any() or (y <= 0).any():
        raise ValueError("Series must be positive with no gaps.")
    try:
        import statsmodels.tsa.holtwinters  # noqa: F401
    except ImportError:
        warnings.warn("statsmodels unavailable; Damped ETS skipped", stacklevel=2)
        models.pop("Damped ETS")
    err = {k: [] for k in models}
    for i in range(origins):
        end = len(y) - horizon - 6 * i
        for k, m in models.items():
            err[k].append(np.mean(np.abs(m(y[:end]) / y[end:end + horizon] - 1)) * 100)
    scores = pd.Series({k: np.mean(v) for k, v in err.items()}).sort_values()
    return scores, models[scores.index[0]](y)

