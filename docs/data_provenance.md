# Data provenance

The code reads the four benchmarks from `$STC_ROOT/data/`. `input_manifest.json` in
`supplement.zip` lists the SHA-256 of every processed file.

| Dataset | Files under `$STC_ROOT/data/` | Source |
|---|---|---|
| SDWPF | `SDWPF/sdwpf.h5`, `SDWPF/adj_mx_sdwpf.pkl` | Built by `scripts/preprocessing/preprocess_sdwpf.py` from `sdwpf_245days_v1.csv` and `sdwpf_baidukddcup2022_turb_location.csv` |
| METR-LA | `MetrLA/metr-la.h5`, `MetrLA/adj_mx.pkl` | https://github.com/liyaguang/DCRNN, unchanged |
| PEMS-BAY | `PEMS-BAY/pems-bay.h5`, `PEMS-BAY/adj_mx_bay.pkl` | https://github.com/liyaguang/DCRNN, unchanged |
| Solar-AL | `SolarAl/solar_al.h5`, `SolarAl/adj_mx_solar.pkl` | Built by `scripts/preprocessing/preprocess_solar.py` from `solar_AL.txt.gz` |

## SDWPF

The processed file has 134 turbines and 35,016 rows at 10-minute intervals, from 2020-01-01
00:10 to 2020-09-01 23:50. The target is active power (`Patv`), pivoted from the long-format CSV
to one column per turbine. Duplicate records of a timestamp and turbine are averaged, missing
values are set to 0 and negative power is clipped to 0, which leaves 29.71% zeros. These
forecast inputs differ from the scoring masks: `src/validity.py` applies the dataset's own
quality rules when it scores decisions.

The graph uses the turbine coordinates. Edge weights are a Gaussian kernel of the pairwise
Euclidean distance, `w_ij = exp(-d_ij^2 / sigma^2)`, with `sigma` set to the standard deviation of
all pairwise distances. Pairs farther apart than the 20th percentile of the distances get no
edge, and there are no self-loops. The result has 3,566 of the 17,822 possible directed edges
(20.0% density, mean degree 26.6).

## Solar-AL

The public archive has SHA-256
`1ae9329c3e1032acbb8dd080bfc397c44507006812a715d2788f172820489a1c` and holds 52,560 rows for 137
plants. Preprocessing assigns a 10-minute clock starting on 2006-01-01. The graph links two
plants when the Pearson correlation of their output is at least 0.9, computed over the daytime
rows of the full series, test period included. For
that reason the article excludes the learned Solar-AL candidates and keeps only persistence and
seasonal-naive, which use no graph.

## Splits

Rows are zero-based and half-open. Each split holds complete windows of 12 inputs and 12
targets with stride one.

| Dataset | Training | Validation | Test |
|---|---|---|---|
| SDWPF | [0, 24511) | [24511, 28012) | [28012, 35016) |
| METR-LA | [0, 23990) | [23990, 27417) | [27417, 34272) |
| PEMS-BAY | [0, 36481) | [36481, 41692) | [41692, 52116) |
| Solar-AL | [0, 36792) | [36792, 42048) | [42048, 52560) |
