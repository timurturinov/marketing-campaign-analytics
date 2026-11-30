# Marketing Campaign Analytics — what drives conversion, and who should we call?

**Business question:** a bank's call centre ran a direct-marketing campaign (41,188 contacts) to sell term deposits. Only **11.3%** of contacts converted. Which channel, timing and customers convert best, how many follow-up calls are worth it, and how should the next campaign's budget be spent?

**Stack:** Python · pandas · SciPy / statsmodels (hypothesis testing) · scikit-learn (lead scoring) · Matplotlib

**Data:** [Bank Marketing dataset, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing) — real campaign data from a Portuguese bank, May 2008 – Nov 2010 (Moro et al., 2014).

---

## Key findings

| Finding | Evidence |
|---|---|
| **Mobile beats landline almost 3×** | Cellular 14.7% vs. telephone 5.2% conversion: **+9.5 pp** (95% CI 8.9–10.1 pp), z = 29.4, p < 0.001 |
| **Past buyers are gold** | Customers who said yes in a previous campaign convert at **65%** vs. 8.8% for never-contacted (+56 pp, p < 0.001) |
| **Calling the same person again and again doesn't work** | Conversion falls from 13.0% on the 1st call to 6.3% after 6–10 calls and 3.1% after 11+. **19% of all contacts were people called 4+ times** |
| **Timing matters** | March, September, October and December convert at 44–51%, May only 6.4% (May also had 1/3 of all calls). Chi-square p < 0.001 |
| **Students and retirees respond best** | Students 31%, retired 25% vs. blue-collar 6.9%; customers 65+ convert at 47% |
| **A lead-scoring model triples call efficiency** | Calling the top 20% of leads (by model score) captures **66% of all conversions** — **3.3× lift**; 2.7 calls per sale instead of 8.9 |
| **Smarter targeting doubles campaign profit** | At €10 per call and €120 margin per sale, calling only the top 30% earns **€86.8k vs. €43.5k** for calling everyone (+100%) on the 12,357-lead test set |

![Channel](images/conv_by_channel.png)
![Calls](images/conv_by_calls.png)
![Previous outcome](images/conv_by_previous_outcome.png)
![Gains and profit](images/lead_scoring_gains_profit.png)

## Recommendations for the next campaign

1. **Score every lead before calling** and work the list from the top; stop at roughly the top 30% (or wherever the profit curve peaks for the real cost per call — see sensitivity below).
2. **Cap follow-ups at 3 calls per person.** Calls beyond the 3rd convert at less than half the average rate and annoy customers.
3. **Prioritise mobile numbers and previous buyers**; build a separate "past customers" list.
4. **Re-plan the calendar:** May was the busiest month with the worst conversion — move volume to spring and autumn and test it.
5. **Run a proper A/B test** for timing and channel. This data is observational (not randomised), so the differences above are strong associations, not proven causes.

## Lead-scoring model

- Target: did the customer open a term deposit?
- **Excluded `duration` (call length)** on purpose: it is only known after the call has ended, so using it would leak the answer into the model and make it useless for deciding *whom* to call. With `duration` included, the same model scores ROC-AUC 0.95 — impressive on paper, useless in practice.
- Gradient Boosting **ROC-AUC 0.81** (PR-AUC 0.49) vs. Logistic Regression 0.80 on a stratified 30% test set.

**Budget sensitivity** (value per sale fixed at €120):

| Cost per call | Best share of leads to call | Profit (best) | Profit if calling everyone |
|---|---|---|---|
| €5 | top 65% | €109.6k | €105.3k |
| €10 | top 30% | €86.8k | €43.5k |
| €15 | top 20% | €73.6k | –€18.3k |
| €20 | top 15% | €63.1k | –€80.1k |

The more expensive each call is, the more valuable targeting becomes.

## Method

1. **Funnel & segment analysis**: conversion rate per channel, month, number of calls, previous outcome, age and job, with Wilson 95% confidence intervals (error bars on every chart).
2. **Statistical tests**: two-proportion z-tests (with confidence intervals for the uplift) and a chi-square test for month.
3. **Lead scoring**: Logistic Regression vs. Gradient Boosting, stratified train/test split.
4. **Business simulation**: cumulative gains, lift, profit curve for calling the top X% of leads, cost sensitivity.

## Run it

```bash
pip install -r requirements.txt
python src/campaign_analysis.py
```

Outputs: `outputs/summary.json` (all numbers above), `outputs/conversion_by_*.csv`, `outputs/lead_scoring_gains_and_profit.csv`, charts in `images/`.

---
*Data: S. Moro, P. Cortez and P. Rita (2014). A Data-Driven Approach to Predict the Success of Bank Telemarketing. Decision Support Systems. UCI ML Repository, CC BY 4.0.*
