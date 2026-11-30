"""
Marketing Campaign Analytics — what drives conversion, and who should we call?
-----------------------------------------------------------------------------
Data: UCI Bank Marketing (41,188 real direct-marketing contacts of a Portuguese bank, 2008-2010).
Goal of the campaign: get customers to open a term deposit (y = "yes").

1. Funnel & conversion drivers (channel, timing, contact frequency, past campaign outcome, segments)
2. Statistical testing (two-proportion z-tests with confidence intervals, chi-square)
3. Lead-scoring model WITHOUT call duration (duration is only known after the call -> data leakage)
4. Budget simulation: how many leads to call to maximise campaign profit

Run:  python src/campaign_analysis.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.proportion import proportion_confint, proportions_ztest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bank-additional-full.csv"
IMG, OUT = ROOT / "images", ROOT / "outputs"
IMG.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
RS = 42

# Campaign economics (assumptions, documented in README)
COST_PER_CALL = 10.0         # EUR: agent time + telephony + overhead per contact
VALUE_PER_CONVERSION = 120.0  # EUR: expected margin from one new term deposit

BLUE, ORANGE, GREY, GREEN = "#2E5EAA", "#E07A1F", "#9AA5B1", "#3C9D5D"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 10})
MONTHS = ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA, sep=";")
    df["converted"] = (df["y"] == "yes").astype(int)
    df["age_group"] = pd.cut(df["age"], [16, 25, 35, 45, 55, 65, 100],
                             labels=["17-25", "26-35", "36-45", "46-55", "56-65", "65+"]).astype(str)
    df["calls_bucket"] = pd.cut(df["campaign"], [0, 1, 2, 3, 5, 10, 100],
                                labels=["1", "2", "3", "4-5", "6-10", "11+"]).astype(str)
    df["previously_contacted"] = np.where(df["pdays"] == 999, "no", "yes")
    return df


def rate_table(df, col, order=None) -> pd.DataFrame:
    t = df.groupby(col)["converted"].agg(contacts="count", conversions="sum").reset_index()
    t["conversion_rate"] = t["conversions"] / t["contacts"]
    lo, hi = proportion_confint(t["conversions"], t["contacts"], method="wilson")
    t["ci_low"], t["ci_high"] = lo, hi
    if order is not None:
        t = t.set_index(col).reindex(order).reset_index()
    return t


def bar(t, col, title, fname, highlight=None, rotate=0):
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    colors = [ORANGE if highlight and str(v) in highlight else BLUE for v in t[col]]
    err = [(t["conversion_rate"] - t["ci_low"]) * 100, (t["ci_high"] - t["conversion_rate"]) * 100]
    bars = ax.bar(t[col].astype(str), t["conversion_rate"] * 100, color=colors, yerr=err, capsize=3,
                  error_kw={"elinewidth": 0.8, "ecolor": "#444"})
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in t["conversion_rate"] * 100], padding=3, fontsize=8)
    ax.axhline(t["conversions"].sum() / t["contacts"].sum() * 100, color=GREY, ls="--", lw=1)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_ylabel("Conversion rate")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=rotate)
    fig.tight_layout()
    fig.savefig(IMG / fname)
    plt.close(fig)


def ztest(df, col, a, b) -> dict:
    ga, gb = df[df[col] == a]["converted"], df[df[col] == b]["converted"]
    z, p = proportions_ztest([ga.sum(), gb.sum()], [len(ga), len(gb)])
    diff = ga.mean() - gb.mean()
    se = np.sqrt(ga.mean() * (1 - ga.mean()) / len(ga) + gb.mean() * (1 - gb.mean()) / len(gb))
    return {"group_a": a, "group_b": b, "rate_a": ga.mean(), "rate_b": gb.mean(),
            "uplift_pp": diff * 100, "ci95_pp": [(diff - 1.96 * se) * 100, (diff + 1.96 * se) * 100],
            "relative_uplift": ga.mean() / gb.mean() - 1, "z": float(z), "p_value": float(p)}


def lead_scoring(df):
    # 'duration' is excluded on purpose: it is only known AFTER the call ends (target leakage).
    cat = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week",
           "poutcome", "previously_contacted"]
    num = ["age", "campaign", "previous", "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m",
           "nr.employed"]
    X, y = df[cat + num], df["converted"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=RS)
    models = {
        "Logistic Regression": Pipeline([("pre", ColumnTransformer([("n", StandardScaler(), num),
                                                                    ("c", OneHotEncoder(handle_unknown="ignore"), cat)])),
                                         ("m", LogisticRegression(max_iter=3000, C=0.5))]),
        "Gradient Boosting": Pipeline([("pre", ColumnTransformer([("n", "passthrough", num),
                                                                  ("c", OneHotEncoder(handle_unknown="ignore"), cat)],
                                                                 sparse_threshold=0)),
                                       ("m", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                                                            max_depth=4, random_state=RS))]),
    }
    res, probs = {}, {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        probs[name] = p
        res[name] = {"roc_auc": float(roc_auc_score(yte, p)), "pr_auc": float(average_precision_score(yte, p))}
    best = max(res, key=lambda k: res[k]["roc_auc"])
    return res, best, yte.to_numpy(), probs[best]


def gains_and_budget(y, p):
    order = np.argsort(-p)
    y_sorted = y[order]
    n, total = len(y), y.sum()
    rows = []
    for pct in range(5, 101, 5):
        k = int(round(n * pct / 100))
        conv = y_sorted[:k].sum()
        rows.append({"call_top_pct": pct, "calls": k, "conversions": int(conv),
                     "share_of_conversions": conv / total, "conversion_rate": conv / k,
                     "lift": (conv / k) / (total / n),
                     "profit": conv * VALUE_PER_CONVERSION - k * COST_PER_CALL})
    return pd.DataFrame(rows)


def sensitivity(y, p) -> dict:
    """Optimal share of leads to call for different costs per call (value per conversion fixed)."""
    global COST_PER_CALL
    base, out = COST_PER_CALL, {}
    for c in [5.0, 10.0, 15.0, 20.0]:
        COST_PER_CALL = c
        g = gains_and_budget(y, p)
        r = g.loc[g["profit"].idxmax()]
        out[f"cost_{int(c)}"] = {"optimal_call_pct": int(r["call_top_pct"]), "profit": float(r["profit"]),
                                 "profit_if_call_all": float(g.iloc[-1]["profit"])}
    COST_PER_CALL = base
    return out


def chart_gains(g, best_pct):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot([0] + g["call_top_pct"].tolist(), [0] + (g["share_of_conversions"] * 100).tolist(),
               color=BLUE, lw=2, label="Model-ranked calls")
    ax[0].plot([0, 100], [0, 100], color=GREY, ls="--", label="Random calls")
    ax[0].set_xlabel("% of leads called (highest score first)")
    ax[0].set_ylabel("% of all conversions captured")
    ax[0].set_title("Cumulative gains")
    ax[0].legend(frameon=False)
    ax[1].plot(g["call_top_pct"], g["profit"] / 1000, color=GREEN, lw=2, marker="o", ms=3)
    ax[1].axvline(best_pct, color=ORANGE, ls="--")
    ax[1].set_xlabel("% of leads called")
    ax[1].set_ylabel("Campaign profit (EUR thousands)")
    ax[1].set_title(f"Profit peaks when calling the top {best_pct}%")
    fig.tight_layout()
    fig.savefig(IMG / "lead_scoring_gains_profit.png")
    plt.close(fig)


def main():
    df = load()
    tables = {
        "contact_channel": rate_table(df, "contact"),
        "month": rate_table(df, "month", MONTHS),
        "calls_in_campaign": rate_table(df, "calls_bucket", ["1", "2", "3", "4-5", "6-10", "11+"]),
        "previous_outcome": rate_table(df, "poutcome", ["nonexistent", "failure", "success"]),
        "age_group": rate_table(df, "age_group", ["17-25", "26-35", "36-45", "46-55", "56-65", "65+"]),
        "job": rate_table(df, "job").sort_values("conversion_rate", ascending=False),
    }
    for k, t in tables.items():
        t.round(4).to_csv(OUT / f"conversion_by_{k}.csv", index=False)

    bar(tables["contact_channel"], "contact", "Conversion by contact channel", "conv_by_channel.png", {"cellular"})
    bar(tables["calls_in_campaign"], "calls_bucket", "Conversion vs. number of calls to the same person",
        "conv_by_calls.png", {"1"})
    bar(tables["previous_outcome"], "poutcome", "Conversion by outcome of previous campaign",
        "conv_by_previous_outcome.png", {"success"})
    bar(tables["month"], "month", "Conversion by month of contact", "conv_by_month.png", {"mar", "sep", "oct", "dec"})
    bar(tables["age_group"], "age_group", "Conversion by age group", "conv_by_age.png", {"17-25", "65+"})

    tests = {
        "cellular_vs_telephone": ztest(df, "contact", "cellular", "telephone"),
        "prev_success_vs_never_contacted": ztest(df, "poutcome", "success", "nonexistent"),
        "one_call_vs_4plus": ztest(df.assign(c=np.where(df.campaign == 1, "1", np.where(df.campaign >= 4, "4+", "2-3"))),
                                   "c", "1", "4+"),
    }
    chi2, p_month, dof, _ = stats.chi2_contingency(pd.crosstab(df["month"], df["converted"]))
    tests["month_chi_square"] = {"chi2": float(chi2), "dof": int(dof), "p_value": float(p_month)}

    res, best, y, p = lead_scoring(df)
    g = gains_and_budget(y, p)
    g.round(4).to_csv(OUT / "lead_scoring_gains_and_profit.csv", index=False)
    best_row = g.loc[g["profit"].idxmax()]
    chart_gains(g, int(best_row["call_top_pct"]))
    call_all = g.iloc[-1]
    top20 = g[g.call_top_pct == 20].iloc[0]

    calls_share_4plus = (df["campaign"] >= 4).mean()
    summary = {
        "contacts": int(len(df)), "conversion_rate": float(df["converted"].mean()),
        "tests": tests, "lead_scoring_models": res, "best_model": best,
        "top20_share_of_conversions": float(top20["share_of_conversions"]), "top20_lift": float(top20["lift"]),
        "profit_assumptions": {"cost_per_call": COST_PER_CALL, "value_per_conversion": VALUE_PER_CONVERSION},
        "optimal_call_pct": int(best_row["call_top_pct"]), "optimal_profit": float(best_row["profit"]),
        "optimal_share_of_conversions": float(best_row["share_of_conversions"]),
        "profit_call_everyone": float(call_all["profit"]),
        "profit_uplift_vs_call_all": float(best_row["profit"] / call_all["profit"] - 1),
        "share_of_contacts_with_4plus_calls": float(calls_share_4plus),
        "test_set_size": int(len(y)),
        "calls_per_conversion_random": float(1 / y.mean()),
        "calls_per_conversion_top20": float(1 / top20["conversion_rate"]),
        "sensitivity_optimal_call_pct_by_cost": sensitivity(y, p),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
    for k in ["month", "job", "age_group", "calls_in_campaign"]:
        print(tables[k][[tables[k].columns[0], "contacts", "conversion_rate"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
