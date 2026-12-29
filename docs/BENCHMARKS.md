# Benchmark

Run it yourself: `pip install 'flaml[automl]' && python benchmarks/run.py --seeds 3 && python benchmarks/summarise.py`

Each table is split 75/25 with 3 seeds. A tool sees only the 75% and does its own validation inside it. The 25% gives the score below (mean ± standard deviation). FLAML gets the wall-clock time that AutoML Agent used on that split, on the same 2-core machine.

| Table | Rows | Measure | AutoML Agent | FLAML | Random forest | Version 1 |
|---|---|---|---|---|---|---|
| Titanic survival | 784 | ROC AUC | 0.881 ± 0.043 | **0.885** ± 0.040 | 0.852 ± 0.053 | 0.872 ± 0.033 |
| Bank marketing (5,000 rows) | 5,000 | ROC AUC | **0.926** ± 0.003 | 0.923 ± 0.002 | 0.912 ± 0.002 | 0.919 ± 0.008 |
| Bank marketing, no call duration | 5,000 | ROC AUC | **0.745** ± 0.007 | 0.737 ± 0.018 | **0.745** ± 0.012 | 0.732 ± 0.029 |
| Breast cancer | 569 | ROC AUC | **0.990** ± 0.004 | 0.987 ± 0.003 | 0.985 ± 0.009 | 0.983 ± 0.010 |
| Wine cultivars | 178 | ROC AUC | **1.000** ± 0.000 | **1.000** ± 0.001 | **1.000** ± 0.000 | **1.000** ± 0.000 |
| Diabetes progression | 442 | R² | **0.384** ± 0.030 | 0.310 ± 0.032 | 0.282 ± 0.039 | 0.296 ± 0.060 |
| Diamond price (4,000 rows) | 4,000 | R² | 0.968 ± 0.005 | **0.973** ± 0.003 | 0.962 ± 0.006 | 0.969 ± 0.003 |
| Car fuel economy | 398 | R² | 0.877 ± 0.023 | 0.874 ± 0.024 | **0.884** ± 0.011 | 0.860 ± 0.027 |
| Restaurant tips | 243 | R² | 0.358 ± 0.117 | 0.443 ± 0.100 | **0.507** ± 0.101 | 0.439 ± 0.113 |
| **Average rank** | | lower is better | 2.22 | 2.20 | 2.78 | 2.80 |

Against FLAML the agent is ahead on 5, level on 1 and behind on 3. These are small tables and 3 splits, so read small gaps as ties. The claim here is similar accuracy with full transparency, not a new record.

Best average rank: FLAML.

## Does the reported score hold up?

AutoML Agent and version 1 both report a score of their own. This compares that claim with the score on the outer 25%.

| System | Average gap (claimed − real) | Average absolute gap |
|---|---|---|
| AutoML Agent | +0.0016 | 0.0305 |
| Version 1 | -0.0148 | 0.0620 |

## Limits

- AutoML Agent holds back 20 to 25% of the training rows for its own final exam and does not refit on them, so it trains on fewer rows than FLAML and the random forest here.
- Version 1 could not score new rows with text columns at all. Shared category codes are used here in its favour.
- No table is larger than 5,000 rows, and most are easy, well-known tables.
- On restaurant tips (243 noisy rows) the agent loses clearly to a plain random forest. Refitting on all rows does not fix that.
- Average rank over few tables is noisy. No significance is claimed.
