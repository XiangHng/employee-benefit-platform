"""Streamlit-free orchestration: scenario definition, ranking text, reports and derived views.

app.py only renders what this module returns, so every number shown can be tested without a browser.
"""
from dataclasses import dataclass, asdict
import json
import numpy as np, pandas as pd
import engine as e

BASE_DESIGN = dict(deductible=1500, coins=.2, oop_max=6000, copay=25)
CALIBRATION_LOSS_RATIO = .85
SEED = 1
SPECIFIC_LEVELS = [50_000, 75_000, 100_000, 150_000, 250_000]


@dataclass(frozen=True)
class Scenario:
    employees: int = 500
    sims: int = 2000
    trend: float = .07
    mu: float = 7.4
    deductible: float = 1500
    coins: float = .2
    copay: float = 25
    oop_max: float = 6000
    share: float = .2
    specific: int = 150_000
    corridor: float = 1.25
    weight: float = .5
    admin_pepm: float = 45
    sl_load: float = 1.35
    loss_ratio: float = .85
    quote: float = 0
    refund_share: float = .5
    captive_limit: float = 500_000
    captive_load: float = 1.20
    captive_fee_pepm: float = 5
    pool_size: int = 10
    calibrated_state: str | None = None

    def funding_kwargs(self):
        return dict(specific=self.specific, corridor=self.corridor, loss_ratio=self.loss_ratio,
                    admin_pepm=self.admin_pepm, sl_load=self.sl_load, refund_share=self.refund_share,
                    captive_limit=self.captive_limit, captive_load=self.captive_load,
                    captive_fee_pepm=self.captive_fee_pepm, pool_size=int(self.pool_size),
                    employees=self.employees, fi_premium=self.quote or None)

    def to_dict(self):
        d = asdict(self)
        d.update(seed=SEED, mu=round(self.mu, 4))
        return d


@dataclass
class Result:
    scenario: Scenario
    gross: pd.DataFrame      # employer cost before contributions, per simulated year
    costs: pd.DataFrame      # after contributions
    table: pd.DataFrame      # ranking after contributions
    gross_table: pd.DataFrame


def run(paid, sc: Scenario) -> Result:
    gross = e.funding(paid, **sc.funding_kwargs())
    costs = e.contributions_net(gross, sc.share)
    return Result(sc, gross, costs, e.summarize(costs, sc.weight), e.summarize(gross, sc.weight))


def state_premium(bench, state):
    """Mean single-coverage premium for a state in a benchmark frame, or None."""
    if bench is None or state is None:
        return None
    row = bench[(bench["view"] == "state") & (bench["group"] == state)]
    return float(row.single_premium.iloc[0]) if len(row) else None


def calibration_target(premium):
    """Plan-paid dollars per member that the base plan should deliver for a given benchmark premium."""
    return premium * CALIBRATION_LOSS_RATIO


def is_close(table):
    """True when the top two options cannot be separated by more than ~2 MC standard errors or 1%."""
    gap = float(table["Risk-adjusted"].iloc[1] - table["Risk-adjusted"].iloc[0])
    noise = 2 * float(np.hypot(table["MC std error"].iloc[0], table["MC std error"].iloc[1]))
    return gap < max(noise, .01 * float(table["Risk-adjusted"].iloc[0])), gap


def recommendation_text(name, table, share):
    close, gap = is_close(table)
    best, second = table.index[0], table.index[1]
    return (f"For {name}, the model ranks **{best}** first: expected annual employer cost "
            f"${table.Expected.iloc[0]:,.0f}, 95th percentile ${table['95th percentile'].iloc[0]:,.0f}, "
            f"after employee contributions of {share:.0%} of expected cost. "
            + (f"**{second}** is within {gap:,.0f} dollars on the risk-adjusted measure, so the ranking is not decisive. "
               if close else "")
            + "This rests on synthetic claims and assumed fees; confirm with real experience and carrier quotes.")


def report(text, table, sc: Scenario):
    """Plain-text download: label, recommendation, ranking table and every parameter."""
    return ("SYNTHETIC DATA\n\n" + text.replace("**", "") + "\n\n" + table.round(1).to_csv()
            + "\nPARAMETERS\n" + json.dumps(sc.to_dict(), indent=2, default=float))


def plan_metrics(allowed, paid, base_paid, share):
    new = float(paid.sum(1, dtype=np.float64).mean())
    base = float(base_paid.sum(1, dtype=np.float64).mean())
    av = e.actuarial_value(allowed, paid)
    return dict(expected_paid=new, vs_base=new / base - 1, av=av, tier=e.metal_tier(av), employer_after=new * (1 - share))


def deductible_sensitivity(allowed, coins, oop, copay, deductibles=(0, 500, 1000, 1500, 2500, 4000, 6000), sims=300):
    sub = allowed[:sims]
    rows = {}
    for d in deductibles:
        p = e.plan_paid(sub, d, coins, oop, copay)
        rows[d] = {"Actuarial value": e.actuarial_value(sub, p),
                   "Plan paid per member": float(p.sum(dtype=np.float64) / p.size)}
    return pd.DataFrame(rows).T.rename_axis("Deductible")


def stop_loss_view(paid, sc: Scenario, sims=500):
    sp, net, att, agg = e.stop_loss(paid, sc.specific, sc.corridor)
    kw = {k: v for k, v in sc.funding_kwargs().items() if k not in ("specific", "captive_limit")}
    sweep = e.sweep_specific(paid[:sims], SPECIFIC_LEVELS, captive_limit=2_000_000, **kw)
    return dict(mean_recovery=float(sp.mean()), attachment=float(att), p_agg=float((agg > 0).mean()), net=net, sweep=sweep)


def ibnr_view(paid):
    monthly = float(paid.sum(1, dtype=np.float64).mean() / 12)
    cum, truth = e.synthetic_triangle(monthly=monthly)
    return e.ibnr(cum, np.full(len(cum), monthly), truth)


def model_premium_per_member(gross, members):
    return float(gross["Fully insured"].mean() / members)


# --------------------------------------------------------------------------- quick estimate
PLAN_PRESETS = {
    "Lean (high deductible)": dict(deductible=4000, coins=.3, oop_max=8000, copay=40),
    "Standard": dict(BASE_DESIGN, deductible=BASE_DESIGN["deductible"]),
    "Rich (low deductible)": dict(deductible=500, coins=.1, oop_max=4000, copay=20),
}
RISK_PROFILES = {
    "Cautious (protect against bad years)": dict(weight=.9, specific=75_000, corridor=1.15),
    "Balanced": dict(weight=.5, specific=150_000, corridor=1.25),
    "Cost-focused (accept more swings)": dict(weight=.2, specific=250_000, corridor=1.35),
}
SMALL_FIRM = "<50 employees"
ALL_FIRMS = "All private-sector employers"


def size_factor(bench, employees):
    """Premium ratio of the employer's firm-size band to all private employers (MEPS-IC 2024), else 1."""
    if bench is None:
        return 1.0
    s = bench[bench["view"] == "size"].set_index("group").single_premium
    band = SMALL_FIRM if employees < 50 else "50+ employees"
    if band not in s.index or ALL_FIRMS not in s.index:
        return 1.0
    return float(s[band] / s[ALL_FIRMS])


def adjusted_premium(bench, state, employees):
    """State single-coverage premium scaled by firm-size band, or None when the state is unknown."""
    p = state_premium(bench, state)
    return None if p is None else p * size_factor(bench, employees)


def quick_scenario(employees, mu, plan, risk, share, trend=.07, sims=500, state=None):
    """Scenario from three plain-language choices: plan richness, risk appetite and contribution share."""
    return Scenario(employees=employees, sims=sims, trend=trend, mu=mu, share=share, calibrated_state=state,
                    **PLAN_PRESETS[plan], **RISK_PROFILES[risk])


def pepm_table(res: Result):
    """Per employee per month view of the ranking, for the quick-estimate page."""
    k = 12 * res.scenario.employees
    t = res.table
    return pd.DataFrame({"Expected $/employee/month": t["Expected"] / k,
                         "Bad year (95th pct) $/employee/month": t["95th percentile"] / k,
                         "Cheapest in % of years": t["Cheapest in % of years"]})


def cost_curve(costs, employees, points=60):
    """Share of simulated years in which cost per employee per month is at or below each amount, per option.

    A fixed premium shows as a vertical step; a volatile option as a slope. Easier to read than a density
    when one option has no variance.
    """
    x = costs / (12 * employees)
    grid = np.linspace(x.to_numpy().min(), x.to_numpy().max(), points)
    out = {c: np.searchsorted(np.sort(x[c].to_numpy()), grid, side="right") / len(x) for c in x}
    return pd.DataFrame(out, index=grid.round(0))
