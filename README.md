# Lagged News Propagation in the Saudi Stock Market: A Graph-Based Study of TASI

Markets are supposed to price news instantly. In practice, the firm named in
an announcement reprices in minutes — but its suppliers, customers, and
sector peers can take days (Cohen & Frazzini, *Economic Links and
Predictable Returns*, JF 2008). The Saudi market is a particularly
interesting place to study this: short selling is heavily constrained, so
there is good theoretical reason to expect news — especially bad news — to
be absorbed slowly.

This project studies how news propagates through the Tadawul All-Share Index
(TASI) using machine learning: event studies on a decade of official
announcements, walk-forward models that predict post-news drift, and graph
neural networks that learn which stocks transmit news to which.

**Headline findings (59,394 announcements, 2015–2026):**

- **Tadawul prices good news same-day but digests bad news over two weeks.**
  After a negative day-0 reaction, every announcement category keeps
  drifting down (earnings: −31 bps the next day alone, t = −6.3). After
  positive reactions: almost nothing. Exactly the asymmetry you'd expect
  where short selling is constrained — bad news can't be arbitraged.
- **News ripples to linked firms instantly, not slowly.** Counterparties
  named in contract announcements co-move the same day (+31 bps, t = 3.0)
  but show no exploitable lagged drift — the market sees visible economic
  links immediately. The lag is in the *announcer's own* continued drift.
- **Drift depth is predictable out-of-sample.** A walk-forward model ranks
  which negative events keep falling: Spearman IC ≈ +0.15, positive in all
  9 test years; the predicted-worst quintile realizes −188 bps over 5 days
  vs −19 for the mildest.
- **Graph learning helps, modestly.** A temporal GNN with a *learned*
  cross-stock adjacency significantly beats a no-graph baseline at ranking
  next-day returns (ΔIC +0.008, p = 0.03); fixed sector and correlation
  graphs don't. Firm-level news-propagation graphs on Tadawul are, per a
  systematic literature sweep, unstudied — this is the research novelty.

---

## Pipeline

```mermaid
flowchart LR
    S1["scrape<br/>59k announcements<br/>(Saudi Exchange)"] --> S2["classify<br/>rule-based typing +<br/>counterparty edges"]
    S2 --> S3["event study<br/>drift by category<br/>x reaction sign"]
    S3 --> S4["magnitude model<br/>walk-forward ML<br/>predicts drift depth"]
    S2 --> S5["GNN ablation<br/>learned vs fixed<br/>adjacency"]
    P["price data<br/>223 tickers, 2015-2026"] --> S3
    P --> S4
    P --> S5
```

Strict point-in-time discipline everywhere: every rolling statistic uses
windows ending the day *before*, announcements published after the 15:00
close count for the next trading day, and all models are evaluated
walk-forward (trained only on years before the test year). No label leakage
anywhere.

### 1 — The news archive

Official company announcements from saudiexchange.sa: **59,394
announcements, 2015-01 → 2026-07**, timestamped to the second and
ticker-tagged by the exchange itself, harvested with a resumable
month-by-month scraper.

### 2 — Event typing + the company graph

Announcement titles are formulaic English, so keyword rules type ~90%
cleanly into 11 categories (financial results, dividends, contracts, capital
operations, credit/financing, M&A, …) — no LLM needed. Contract titles name
their counterparties ("… Contract Sign Off with Saudi Aramco"), giving
supply-chain edges for free: 601 announcer→counterparty links matched to
listed tickers (e.g. Arabian Pipes → Aramco ×28). Together with the
exchange's 22-sector classification and rolling return correlations, that
gives three edge types for the graph experiments.

### 3 — Event study: where the anomaly lives

Abnormal returns from a rolling 252-day market model vs the TASI index;
drift measured *conditional on the day-0 reaction sign* (a rule a real
trader could act on — the reaction is observable before the close);
t-stats clustered by event day. 31,127 usable events.

Post-announcement CAR after a **negative** day-0 reaction (bps):

| category | +1d | +5d | +10d | n |
|---|---|---|---|---|
| financial results | **−31 (t −6.3)** | −39 (t −3.7) | −45 (t −3.1) | 4,128 |
| capital operations | −32 (t −2.3) | **−106 (t −3.8)** | −110 (t −2.8) | 572 |
| credit/financing | −11 | −66 (t −3.4) | −76 (t −2.4) | 326 |
| dividends | −9 | −62 (t −3.3) | −54 (t −2.0) | 437 |
| everything else | −15 (t −4.4) | −28 (t −3.3) | −55 (t −4.6) | 6,006 |

After **positive** reactions the only significant cell is dividends
(+38 bps by day 3, t 2.5) — too small to clear the ~27 bps round-trip
trading cost on its own. The confirmed anomaly is one-sided: **bad news
travels slowly where you cannot short.**

![drift by category](results/event_study/drift_forest.png)

The counterparty test (306 sign-aligned pairs): day-0 co-movement +31 bps
(t 3.0), then nothing — visible economic links are priced immediately.

![counterparty response](results/event_study/counterparty.png)

### 4 — Predicting drift depth

4,559 negative events in the worst-drifting categories. Target: realized
5-day continuation. Features observable at the day-0 close (reaction size
and z-score, idiosyncratic volatility, recent returns, event type and
history). Yearly walk-forward 2018–2026 — every number is out-of-sample.

- Spearman IC: **ridge +0.151, gradient boosting +0.138, positive in all 9
  test years**
- Predicted-worst quintile: **−188 bps** realized over 5 days; mildest: −19
- Ridge ≈ GBM, so the relationship is mostly linear — the deployable model
  is a 10-coefficient ridge regression, not a deep net.

![quintiles](results/magnitude_model/quintiles.png)

### 5 — GNN relational ablation

Can cross-stock structure improve *daily return ranking* beyond per-stock
features? Temporal convolution encoder + one spatial mixing layer, four
adjacency variants, rank-correlation (RSR) loss, walk-forward test on
2023/2024/2025-26. Notebooks (Colab) in [`gnn/`](gnn/).

| adjacency | pooled daily IC | vs no-graph |
|---|---|---|
| none (per-stock TCN) | 0.0100 | — |
| sector graph (22 sectors) | 0.0104 | n.s. |
| correlation graph | 0.0144 | p = 0.12 |
| **learned adjacency** | **0.0184** | **p = 0.031** |

The learned graph is the only variant significant over no-graph and the
only one positive in all three test years. Caveats we report ourselves: the
learned adjacency is near-uniform (it may be buying "cross-sectional
context" rather than true firm-pair structure — a uniform-matrix control is
the next experiment), it's a single seed, and a daily-turnover portfolio
built from any of these signals loses money after fees (turnover × 0.137%
per side swamps a ~10 bps/day gross edge). Graph-learned signal exists, but
using it requires longer horizons.

---

## What we checked so we don't fool ourselves

- **Fees everywhere.** Every tradability claim is net of 0.137% per side.
  Several "promising" signals (buy-side contract drift, correlation-neighbor
  spillover, counterparty lag) died at this gate and are reported as dead.
- **Walk-forward only.** No model ever sees its test year.
- **Literature sweep + decay monitoring.** The downside drift was published
  for Saudi Arabia (2018, 2023) yet persisted — limits to arbitrage, not
  obscurity, protect it. Since late 2023 it has roughly halved (−16 → −7
  bps/day), so we monitor it quarterly. Firm-level graphs, economic-link
  predictability, and post-2019 announcement drift are absent from the
  literature (verified gap — the novelty claim).
- **Known limitations:** the universe is today's listing (survivorship
  bias), single-seed GNN runs, and event categories come from keyword rules
  (~90% clean, not perfect).

## Demo: conventional baselines on this infrastructure

To validate the backtesting stack, three strategies everyone knows, run on
the same data, net of fees, 2016–2026:

| strategy | CAGR | Sharpe | maxDD |
|---|---|---|---|
| buy & hold TASI | 5.8% | 0.43 | −36% |
| golden cross 50/200 (index timing) | 2.6% | 0.30 | −23% |
| momentum 12-1, top-20, monthly | 7.5% | 0.46 | −35% |

![baseline curves](results/demo_baselines/equity_curves.png)

Two textbook lessons visible even in the baselines: trend-timing the index
trades away most of the return for its drawdown relief, and classic
cross-sectional momentum beats the market on TASI (consistent with the
published literature on Saudi momentum).

## Repo contents

```
results/event_study/       drift tables + forest plot, counterparty response
results/magnitude_model/   walk-forward IC by year, OOS quintile plot
results/demo_baselines/    conventional-strategy backtests
gnn/                       GNN relational ablation notebooks (Colab) + results
```

## Roadmap

Uniform-adjacency control + multi-seed robustness for the GNN →
earnings-surprise features from announcement detail pages → rumor/veracity
layer using the exchange's clarification/denial announcements as weak
labels → paper draft.
