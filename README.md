# Do Option Markets Know Before? Deep Learning vs. HAR-IV for Realized Volatility Forecasting

*Jean Fontenas & Noé Frégonèse*

With the same information, does a neural network forecast one-month realized variance better than
HAR-IV, the linear benchmark that adds the option-implied variance to past realized variances?
This repository answers with a pre-registered protocol: 56 assets, five network architectures,
six hyperparameters studied one at a time on a validation period, a final configuration frozen
in a commit, then a test period (2020–2026) evaluated once.

**Short answer: no.** With nearly the same information, the network matches HAR-IV without
beating it. The implied volatility carries most of the forecasting power, for the linear model
and for the network alike.

## Key results (test, January 2020 – October 2026, evaluated once)

![Question 1 on the test period: MSE in log of HAR-RV / HAR-IV and of the prices-only / final network](results/figures/two_by_two_test.png)

95,275 forecasts on 56 assets. Each network is the ensemble of its 3 seeds. R² is out-of-sample,
against HAR-IV; DM is the Diebold-Mariano statistic against HAR-IV (> 0: the model is better),
with 42 Newey-West lags.

| Model | MSE in log | R² (MSE in log) | QLIKE | R² (QLIKE) | MAE, vol points | DM (p-value) |
|---|---|---|---|---|---|---|
| HAR-RV | 0.5069 | −27.5 % | 0.3546 | −21.2 % | 7.91 | −7.86 (< 0.001) |
| **HAR-IV** | **0.3977** | — | 0.2926 | — | **6.97** | — |
| Raw IV (no estimation) | 0.3987 | −0.3 % | 0.2901 | +0.9 % | 7.12 | −0.05 (0.96) |
| Reference GRU | 0.4001 | −0.6 % | 0.2896 | +1.0 % | 7.04 | −0.62 (0.54) |
| **Final network** | 0.3983 | −0.15 % | **0.2888** | **+1.3 %** | 7.06 | −0.05 (0.96) |
| Prices-only network | 0.4999 | −25.7 % | 0.3688 | −26.0 % | 7.77 | −5.80 (< 0.001) |

- **Main question.** The final network is a GRU fed with daily returns, the Garman-Klass variance
  and the one-month implied variance: almost the information of HAR-IV. It does not beat HAR-IV:
  −0.15 % in MSE in log, p = 0.96, and no asset out of 56 shows a significant difference after a
  Holm correction. Its small validation gain (+0.4 %, already not significant) did not hold.
- **Do option markets know before?** Yes. Adding the implied volatility cuts the error by 21.5 %
  for HAR and by 20.3 % for the network. Without it, the network gains only 1.4 % over HAR-RV.
- **Economic value.** A monthly variance-selling strategy driven by the final network has the best
  Sharpe ratio (+0.04, against −0.29 for HAR-IV and −0.46 for always selling), but over 82 months
  the standard error of an annualised Sharpe ratio is about 0.4: the gap is noise.
- **Does model selection generalise?** Spearman's rank correlation between the validation and the
  test rankings of the 17 sweep configurations is 0.86 (0.83 without the prices-only one). Large
  gaps hold; differences smaller than the noise between seeds do not.

The 12 figures are in [results/figures/](results/figures/); every number comes from the aggregate
tables of [results/test/](results/test/) and [results/validation/](results/validation/).

## Data

Daily Bloomberg data from 2005 to November 2026, for 64 assets: 60 stocks drawn from the S&P 100
as of 2026 and four indices (SPX, SX5E, DAX, NKY). For each asset: open, high, low and close prices, the
30-day and 3-month at-the-money implied volatilities, and the 30-day implied volatilities at 90 %
and 110 % moneyness. An asset is kept if its four implied volatilities start before 2010: 56 assets
(52 stocks and the four indices).

**The data are not included and cannot be redistributed** (Bloomberg licence). The repository
holds only aggregates: counts, coefficients, metrics, monthly portfolio P&L. To rerun the study,
place your own export at `data/raw/bbg_raw_20261116.xlsx`, sheet `Data`: one block of 10 columns
per asset (ticker in the first row; `date`, `PX_OPEN`, `PX_HIGH`, `PX_LOW`, `PX_LAST`,
`30DAY_IMPVOL_100.0%MNY_DF`, `3MTH_IMPVOL_100.0%MNY_DF`, `30DAY_IMPVOL_90.0%MNY_DF`,
`30DAY_IMPVOL_110.0%MNY_DF`, then an empty column), missing values written `#N/A N/A`.
Without Bloomberg access, the synthetic demo below runs the whole pipeline.

## Method

**Target.** For each asset and day t, the log of the realized variance over the next 21 trading
days, y_t = ln Σ_{k=1..21} r²_{t+k}: the target starts at t + 1.

**Inputs.** A window of the last L days of up to five daily features: the Garman-Klass log variance,
the close-to-close return, the log of the one-month and three-month implied variances, and the
skew (IV at 90 % minus IV at 110 % moneyness).

**Cleaning.** Six rules, each counted per asset in [results/data_qc.csv](results/data_qc.csv): rows
with an impossible price range are dropped, a missing open is filled, implied volatilities outside
[5, 300] are removed, isolated implied-volatility spikes are removed unless the day was turbulent
(a genuine jump), short gaps are filled forward (5 days at most), days with a zero skew are
counted.

**Splits.** Chronological, with a 21-day purge so that no target overlaps the next block:
train (targets ending by 31/12/2015), validation (2016–2019), test (from 01/01/2020). Inputs and
target are standardised per asset with train statistics only. Every model, baseline or network,
is fitted and evaluated on exactly the same examples.

**Models.**
- Baselines: HAR-RV (daily, weekly and monthly realized variance) and HAR-IV (plus the one-month
  implied variance), estimated by OLS asset by asset; raw IV, the market's forecast used as is.
- Networks (3,000 to 9,000 parameters, trained on CPU): MLP, dilated causal CNN, LSTM, GRU (the
  reference configuration) and Transformer encoder. Adam, mini-batches of 256, gradient clipping,
  early stopping on the validation loss; 3 seeds per configuration.

**Protocol.**
1. A sweep of six hyperparameters, one at a time around the reference GRU: architecture,
   information set (prices only / prices and one-month IV / all features), training loss (MSE in
   log, MSE on the variance, QLIKE), one network for all assets or one per asset, window (5, 22, 66
   or 132 days), regularisation. 17 configurations × 3 seeds.
2. A decision rule fixed in advance: a value replaces the reference only if its mean validation
   MSE in log is lower than the reference's by more than the larger of the two standard deviations
   between seeds. The winning values are then combined, and the combination is kept only if it
   beats, by the same rule, both the reference and the best single change.
3. Two more networks for the comparisons: the final configuration with prices only (its window
   chosen on validation), and with the same information as HAR-IV.
4. The final configuration and the evaluation protocol are committed in a commit whose message
   contains `FREEZE`. The test script refuses to run with uncommitted changes, after any change to
   the frozen files, or a second time; it ran once, and its manifest is in
   [results/test/manifest.yaml](results/test/manifest.yaml).

**Metrics.** MSE in log (the selection criterion), QLIKE, mean absolute error on the annualised
volatility, out-of-sample R² against HAR-IV, Diebold-Mariano tests against HAR-IV (Newey-West
variance with 42 lags, 21 and 63 for robustness; per asset with a Holm correction, and on the
cross-asset average), and the Sharpe ratio of a strategy that sells one-month variance when the
implied variance exceeds the forecast. A log-normal correction converts every forecast to the
scale each metric needs (median scale for the MSE in log, mean scale for QLIKE and the strategy).

## Reproducing

**Environment** (Python 3.12; everything runs on the CPU):

```
python -m venv .venv                     # with Python 3.12
.venv\Scripts\activate                   # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt          # pinned versions
pip install -e . --no-deps               # the volforecast package, from src/
```

On Linux, `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu`
installs the CPU build of PyTorch instead of the much larger CUDA one. A run is identified by a hash
of its configuration, its seed, the data, the training code and the PyTorch version: the same
versions on the CPU give the same runs.

**Demo, without Bloomberg data** (about one minute on a laptop):

```
python scripts/run_demo.py
```

It runs scripts 01 to 05 on a synthetic panel (4 assets whose implied volatility carries
information that prices only reveal with noise), with the same protocol and a shortened training
(2 epochs, one training example in 5; [demo/base.yaml](demo/base.yaml)). Every output goes to
`synthetic_out/`. Its numbers mean nothing; it shows that the pipeline runs from end to end.

**Full pipeline, with the Bloomberg file** (each script also accepts `--synthetic`):

```
python scripts/01_build_dataset.py                    # cleaning, universe, features
python scripts/02_run_baselines.py                    # HAR-RV, HAR-IV, raw IV on validation
python scripts/03_run_sweep.py                        # 17 configurations x 3 seeds (a night on a CPU, resumable)
python scripts/03_run_sweep.py --stage combination    # decision rule, combination
python scripts/03_run_sweep.py --stage prices_only    # comparison networks, results/final_config.yaml
python scripts/03_run_sweep.py --stage report         # the 6 metrics on validation
python scripts/04_final_test.py --check               # every guard of the test, no forecast
python scripts/04_final_test.py                       # the test, once
python scripts/05_make_figures.py                     # the 12 figures
```

**Tests:** `python -m pytest -q` (about 240 tests on synthetic data, under a minute), among them
the absence of look-ahead, a linear layer trained by gradient descent that recovers the OLS
coefficients of HAR-IV, and the guards of the test script. Before committing notebooks, run
`nbstripout --install` once: their outputs are then stripped at every commit.

## Repository layout

```
configs/      base.yaml (reference configuration, dates, strategy) and sweep.yaml (the 6 hyperparameters)
demo/         the configuration of the synthetic demo
src/volforecast/
  data.py, features.py, dataset.py     loading, cleaning, features, common sample, splits, windows
  baselines.py, models.py, losses.py   HAR models, the 5 networks, the 3 training losses
  train.py, utils.py                   training loop, early stopping, run identifiers, seeds, hashes
  metrics.py, strategy.py              the 6 metrics, Diebold-Mariano, Newey-West, Holm, the strategy
  selection.py, evaluation.py          decision rule and combination; evaluation of a split
  figures.py, synthetic.py, config.py  figures; synthetic panel; configuration files
scripts/      01 to 05: the pipeline; run_demo.py: the demo
notebooks/    01: data quality control; 02: decisions, validation report and test results
results/      runs.csv (one line per training run), curves/, final_config.yaml, validation/, test/, figures/
tests/        pytest suite, on synthetic data
```

## Limitations

- **Survivorship bias.** The stocks are the members of the S&P 100 in 2026, followed back to 2005.
- **A change in the data.** Bloomberg changed its implied volatility methodology around September
  2024, after the models were estimated. From 2024 on, raw IV beats HAR-IV every year: a lead, not
  a tested result.
- **The strategy is stylised.** The at-the-money implied variance is not the price of a variance
  swap (the skew is ignored); a calendar month is not exactly 21 trading days, so consecutive
  positions overlap or leave a gap of one or two days; transaction costs and margin are ignored.
- **Regimes.** The table of the 10 % most volatile days sorts on the realized outcome: on those
  days every model under-predicts, and a model that over-predicts on average wins mechanically.
  It is complemented by a sort on the implied volatility of the day, known in advance.
- **"Same information" is approximate.** The same-information network sees the daily return in
  addition to HAR-IV's inputs (its sign and the overnight gap, which Garman-Klass ignores).
- **A data-quality threshold set on the data.** The rule that keeps genuine implied-volatility
  jumps (a day is turbulent if its Garman-Klass variance exceeds 4 times its median over the
  previous 22 days) was chosen by inspecting the data, 2020–2025 included. It involves no model and
  was frozen before any evaluation.
- **One estimation window.** Every model is fitted on data up to 2015 and evaluated on 2020–2026
  without re-estimation (no walk-forward), the same for HAR and for the networks.
- **Winner's curse.** The final configuration is the best of 17 on validation; its small validation
  gain over HAR-IV vanished on the test.
- **A limited search.** Hyperparameters move one at a time (interactions only through the
  combination); learning rate, batch size and network widths are fixed; training runs on a CPU.
- **Notes.** Adam's weight decay is an L2 penalty, not AdamW's decoupled decay. The CNN's receptive
  field (31 days) exceeds the reference window of 22 days: the extra days are causal zero padding.

## Acknowledgement

We used Claude, Anthropic's AI assistant, to help us write the code. We reviewed all of it, and we
made every design and modelling decision ourselves.

## Licence

The code is released under the MIT licence ([LICENSE](LICENSE)). The licence does not cover the
Bloomberg data, which are not part of this repository.
