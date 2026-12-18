import sys
import numpy as np, pandas as pd, streamlit as st
import engine as e
import model as m
import theme
from benchmark import load_benchmark, load_fred, bundled_benchmark, bundled_cpi

MONEY = "${:,.0f}"
BASE_DESIGN = m.BASE_DESIGN


# ------------------------------------------------------------------ cached model pieces
@st.cache_data
def calibrated_mu(target_paid, trend):
    return e.calibrate_paid_per_member(target_paid, trend=trend)[1]


@st.cache_resource(max_entries=2)
def claims(employees, sims, trend, mu):
    a = e.simulate_claims(employees=employees, sims=sims, trend=trend, mu=mu)
    a.flags.writeable = False
    return a


@st.cache_resource(max_entries=2)
def plan_cost(employees, sims, trend, mu, ded, coins, copay, oop):
    p = e.plan_paid(claims(employees, sims, trend, mu), ded, coins, oop, copay)
    p.flags.writeable = False
    return p


@st.cache_data
def bench_default():
    return bundled_benchmark()


@st.cache_data
def cpi_default():
    return bundled_cpi()


def esc(text):
    return text.replace("$", "\\$")


# ------------------------------------------------------------------ page and sidebar
st.set_page_config(page_title="Benefits Decision Platform", layout="wide")
theme.apply()
theme.masthead("Group health funding review", "Employee Benefits Decision Platform",
               "Compares fully insured, self-funded, level-funded and group captive arrangements "
               "by simulating a year of claims thousands of times.")
theme.notice("<b>Synthetic claims.</b> Illustrates method only; not a quote or actuarial opinion.")
bench = bench_default()
cpi = cpi_default()

WEB = sys.platform == "emscripten"   # running in the browser via stlite: keep arrays small
MAX_EMPLOYEES = 1000 if WEB else 2000
SIM_CHOICES = [250, 500, 1000] if WEB else [500, 1000, 2000]
s = st.sidebar
mode = s.radio("Mode", ["Quick estimate", "Full model"],
               help="Quick estimate asks three plain questions. Full model exposes every assumption.")
name = s.text_input("Employer", "Demo Manufacturing (fictional)")
n = s.slider("Employees", 10, MAX_EMPLOYEES, 500, 10)
states = list(bench[bench.view == "state"].group) if bench is not None else []
if WEB:
    s.caption("Browser edition: sizes are capped so the model runs on your device. Nothing is uploaded.")

if mode == "Quick estimate":
    qstate = s.selectbox("State", states, index=states.index("United States") if states else 0) if states else None
    qplan = s.selectbox("Plan richness", list(m.PLAN_PRESETS), 1)
    qrisk = s.selectbox("Risk appetite", list(m.RISK_PROFILES), 1)
    qshare = s.slider("Employee pays (% of cost)", 0, 50, 20) / 100
    qtrend = st.session_state.get("trend_pct", 7.0) / 100
    qprem = m.adjusted_premium(bench, qstate, n)
    qmu = calibrated_mu(m.calibration_target(qprem), qtrend) if qprem else 7.4
    qsims = SIM_CHOICES[1] if WEB else 500
    qsc = m.quick_scenario(n, qmu, qplan, qrisk, qshare, qtrend, qsims, qstate)
    qpaid = plan_cost(n, qsims, qtrend, qmu, qsc.deductible, qsc.coins, qsc.copay, qsc.oop_max)
    qres = m.run(qpaid, qsc)
    pt = m.pepm_table(qres)
    best = pt.index[0]
    a, b, c = st.columns(3)
    a.metric("Lowest risk-adjusted option", best)
    b.metric("Expected cost per employee per month", MONEY.format(pt.iloc[0, 0]))
    c.metric("Bad year (95th pct), same option", MONEY.format(pt.iloc[0, 1]))
    st.markdown(esc(m.recommendation_text(name, qres.table, qshare)))
    st.caption("Employer cost per employee per month after employee contributions. Each curve shows how often cost stays at or "
               "below an amount. A steep curve means steady cost; a curve further right costs more.")
    st.line_chart(m.cost_curve(qres.costs, n), color=theme.option_colors(qres.costs.columns), x_label="$ per employee per month",
                  y_label="share of years at or below this cost")
    st.dataframe(pt.style.format(MONEY, subset=pt.columns[:2]).format("{:.1f}%", subset=pt.columns[2]))
    if qprem:
        st.caption(f"Claims are scaled to the {qstate} MEPS-IC average single premium ({MONEY.format(qprem)}"
                   + (", adjusted for firm size" if n < 50 else "") + "). Switch to Full model to change any assumption.")
    st.download_button("Download summary and parameters", m.report(m.recommendation_text(name, qres.table, qshare), qres.table, qsc),
                       "summary.txt")
    st.stop()
s.header("Claims")
calibrate = s.checkbox("Calibrate claims to MEPS-IC", value=bool(states), disabled=not states,
                       help="Scales synthetic claims so the base plan pays about 85% of the state's average "
                            "single-coverage premium per member.")
state = s.selectbox("State benchmark", states, index=states.index("United States") if states else 0,
                    disabled=not calibrate) if states else None
trend = s.slider("Claim trend assumption (%)", 0.0, 15.0, 7.0, key="trend_pct") / 100
s.header("Plan design")
ded = s.slider("Deductible ($)", 0, 6000, 1500, 250)
coins = s.slider("Member coinsurance (%)", 0, 50, 20) / 100
copay = s.slider("Copay per visit ($)", 0, 100, 25, 5)
oop = s.slider("Out-of-pocket max ($)", 2000, 10000, 6000, 500)
share = s.slider("Employee contribution (% of expected cost)", 0, 50, 20) / 100
s.header("Risk")
spec = s.select_slider("Specific stop-loss ($)", [50000, 75000, 100000, 150000, 250000], 150000)
corr = s.slider("Aggregate corridor", 1.10, 1.50, 1.25, 0.05)
weight = s.slider("Weight on bad-year cost", 0.0, 1.0, 0.5)
with s.expander("Fees and funding assumptions"):
    admin = st.number_input("Self-funded admin ($ PEPM)", 0, 200, 45)
    sl_load = st.number_input("Stop-loss load (x expected recoveries)", 1.0, 2.5, 1.35, 0.05)
    loss_ratio = st.number_input("Fully insured loss ratio", 0.5, 0.99, 0.85, 0.01)
    quote = st.number_input("Fully insured quote, annual $ (0 = use loss ratio)", 0, 100_000_000, 0, 10_000)
    refund = st.number_input("Level-funded surplus refund share", 0.0, 1.0, 0.5, 0.05)
    cap_limit = st.number_input("Captive layer upper limit ($)", spec + 25_000, 2_000_000, max(500_000, spec + 25_000), 25_000)
    cap_load = st.number_input("Captive load (x expected layer losses)", 1.0, 2.0, 1.20, 0.05)
    cap_fee = st.number_input("Captive fee ($ PEPM)", 0, 100, 5)
    pool_size = st.number_input("Captive pool size (employers)", 2, 50, 10)
    sims = st.select_slider("Simulated years", SIM_CHOICES, SIM_CHOICES[-1])

# ------------------------------------------------------------------ model run
premium = m.adjusted_premium(bench, state, n) if calibrate else None
mu = calibrated_mu(m.calibration_target(premium), trend) if premium else 7.4
sc = m.Scenario(
    employees=n, sims=sims, trend=trend, mu=mu, deductible=ded, coins=coins, copay=copay, oop_max=oop, share=share,
    specific=spec, corridor=corr, weight=weight, admin_pepm=admin, sl_load=sl_load, loss_ratio=loss_ratio, quote=quote,
    refund_share=refund, captive_limit=cap_limit, captive_load=cap_load, captive_fee_pepm=cap_fee, pool_size=int(pool_size),
    calibrated_state=state if premium else None)
allowed = claims(n, sims, trend, mu)
paid = plan_cost(n, sims, trend, mu, ded, coins, copay, oop)
res = m.run(paid, sc)
table, gross_table, costs = res.table, res.gross_table, res.costs
PCT = "Cheapest in % of years"


def styled(t):
    return t.style.format(MONEY, subset=[c for c in t if c != PCT]).format("{:.1f}%", subset=[PCT])


tabs = st.tabs(["Recommendation", "Plan design", "Stop-loss", "IBNR", "Trend", "Benchmark", "Method"])

# ------------------------------------------------------------------ recommendation
with tabs[0]:
    text = m.recommendation_text(name, table, share)
    st.markdown(esc(text))
    st.caption("Employer cost after contributions")
    st.dataframe(styled(table))
    st.bar_chart(table[["Expected", "95th percentile"]], stack=False, color=[theme.ACCENT, theme.CLAY])
    st.caption("How often annual employer cost stays at or below an amount, per employee per month")
    st.line_chart(m.cost_curve(costs, n), color=theme.option_colors(costs.columns), x_label="$ per employee per month",
                  y_label="share of years at or below this cost")
    with st.expander("Gross cost before contributions, and the cost distribution"):
        st.dataframe(styled(gross_table))
        pct = costs.quantile([.05, .25, .5, .75, .95, .99]).T
        pct.columns = [f"P{int(q * 100)}" for q in pct.columns]
        st.dataframe(pct.style.format(MONEY))
    st.download_button("Download summary and parameters", m.report(text, table, sc), "summary.txt")

# ------------------------------------------------------------------ plan design
with tabs[1]:
    base_paid = plan_cost(n, sims, trend, mu, BASE_DESIGN["deductible"], BASE_DESIGN["coins"],
                          BASE_DESIGN["copay"], BASE_DESIGN["oop_max"])
    pm = m.plan_metrics(allowed, paid, base_paid, share)
    a, b, c = st.columns(3)
    a.metric("Expected plan paid", MONEY.format(pm["expected_paid"]), f"{pm['vs_base']:+.1%} vs base design", delta_color="inverse")
    b.metric("Actuarial value", f"{pm['av']:.1%}", f"closest to {pm['tier']} tier", delta_color="off")
    c.metric("Employer cost after contributions", MONEY.format(pm["employer_after"]))
    st.caption("Base design: $1,500 deductible, 20% coinsurance, $6,000 out-of-pocket max, $25 copay. "
               "Actuarial value is simulated on this synthetic population, not the official AV calculator. "
               "No behavioral response to cost sharing is modelled.")
    st.subheader("Deductible sensitivity")
    st.dataframe(m.deductible_sensitivity(allowed, coins, oop, copay).style.format(
        {"Actuarial value": "{:.1%}", "Plan paid per member": MONEY}))

# ------------------------------------------------------------------ stop-loss
with tabs[2]:
    sl = m.stop_loss_view(paid, sc)
    a, b, c = st.columns(3)
    a.metric("Mean specific recovery", MONEY.format(sl["mean_recovery"]))
    b.metric("Aggregate attachment", MONEY.format(sl["attachment"]))
    c.metric("Chance aggregate is hit", f"{sl['p_agg']:.1%}")
    counts, edges = np.histogram(sl["net"], 30)
    st.bar_chart(pd.Series(counts, index=edges[:-1].round(-3)))
    st.subheader("Self-funded cost by specific attachment")
    st.dataframe(sl["sweep"].style.format(MONEY))
    st.caption("Uses the first 500 simulated years. Lower attachments cost more premium and cut the tail.")

# ------------------------------------------------------------------ IBNR
with tabs[3]:
    r = m.ibnr_view(paid)
    a, b, c = st.columns(3)
    a.metric("IBNR, chain ladder", MONEY.format(r["Chain ladder IBNR"].sum()))
    b.metric("IBNR, Bornhuetter-Ferguson", MONEY.format(r["BF IBNR"].sum()))
    c.metric("True IBNR (synthetic)", MONEY.format(r["True IBNR"].sum()))
    st.dataframe(r.style.format(MONEY))
    st.caption("The triangle is generated independently of the claim simulation apart from its monthly level, "
               "so the true IBNR is known and the methods can be scored.")
# ------------------------------------------------------------------ trend
with tabs[4]:
    st.write("Medical-care CPI is a price index, not an employer's claim trend. "
             "Bundled: FRED CPIMEDSL. Upload another monthly FRED CSV to replace it.")
    up = st.file_uploader("FRED CSV (optional)", type="csv")
    series, label = None, None
    try:
        if up:
            series, label = load_fred(up), up.name
        elif cpi is not None:
            series, label = cpi, "CPIMEDSL (bundled)"
    except ValueError as err:
        st.error(str(err))
    if series is not None:
        try:
            miss = int(series.isna().sum())
            if miss:
                st.info(f"{miss} missing months filled by interpolation.")
            d = series.interpolate()
            win = st.selectbox("History used for the backtest", ["Last 20 years", "Last 10 years", "All"], 0)
            window = {"Last 20 years": 240, "Last 10 years": 120, "All": None}[win]
            scores, fc = e.backtest(d, window=window)
            st.dataframe(scores.rename("Backtest MAPE %").to_frame().style.format("{:.2f}"))
            st.success(f"Lowest error: {scores.index[0]}")
            fidx = pd.date_range(d.index[-1], periods=13, freq="MS")[1:]
            hist = d.iloc[-60:].rename("History")
            st.line_chart(pd.concat([hist, pd.Series(fc, index=fidx, name="Forecast")], axis=1))
            cols = st.columns(3)
            for col, yrs in zip(cols, (3, 5, 10), strict=True):
                try:
                    g = e.annualized_growth(d, yrs * 12)
                except ValueError:
                    continue
                col.metric(f"{yrs}-year annualized growth", f"{g:.1%}")
                col.button("Use as claim trend", key=f"use{yrs}",
                           on_click=lambda g=g: st.session_state.update(trend_pct=float(np.clip(round(g * 100, 1), 0, 15))))
        except (ValueError, ImportError) as err:
            st.error(str(err))

# ------------------------------------------------------------------ benchmark
with tabs[5]:
    st.write("Bundled: MEPS-IC 2025 Table X.C (state) and the 2024 firm-size split (AHRQ Research Findings #54). "
             "Industry is not bundled. Upload a CSV with columns view (industry, size or state), group, "
             "single_premium, source_table to replace it.")
    up = st.file_uploader("Benchmark CSV (optional)", type="csv")
    d = bench
    try:
        if up:
            d = load_benchmark(up)
    except ValueError as err:
        st.error(str(err))
    if d is not None:
        view = st.selectbox("Compare by", d["view"].unique())
        sub = d[d["view"] == view]
        st.bar_chart(sub.set_index("group")["single_premium"])
        st.dataframe(sub)
        model_pm = m.model_premium_per_member(res.gross, allowed.shape[1])
        st.metric("Model fully insured premium per member", MONEY.format(model_pm))
        if premium:
            st.caption(f"{state} MEPS-IC single-coverage average: {MONEY.format(premium)}. "
                       "The model premium moves with the plan design chosen in the sidebar.")

# ------------------------------------------------------------------ method
with tabs[6]:
    st.markdown(esc(f"""
**Claims.** Each member-year is lognormal (mean scaled by calibration) with an 80% chance of any claim, plus a
0.4% chance of a Pareto large claim above $75,000, trended and capped at $3M. Calibrated mu this run: `{mu:.3f}`.

**Funding options.**
fully insured pays expected claims divided by the loss ratio (or your quote);
self-funded pays admin, stop-loss premium and retained claims;
level-funded pays a fixed claim fund at the aggregate attachment and gets part of any surplus back;
group captive cedes the layer between the specific attachment and the captive limit at the captive load plus fee,
keeps commercial cover above the limit, and shares pool dividends.

**Ranking.** Expected cost plus the weight times the gap to the 95th percentile. "Cheapest in % of years" counts
simulated years where each option has the lowest cost. "MC std error" is the Monte Carlo error of the expected cost.

**Reproducibility.** Seed 1 for claims, seed 2 for the captive pool. The download includes every parameter.

**Not modelled.** Lasers, run-out terms, collateral, taxes, ACA fees, behavioral response, family out-of-pocket
aggregation, claim-level correlation between members, SARIMA.
"""))












