# Vibration Trend Classifier

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/chepster4/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/chepster4/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty
[Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
(`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`).

## What it is

Classifies a vibration series (`sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, `insufficient_data`) and estimates the
onset time. Log-space floor filter, two-segment changepoint, continuous
hinge test for rises, post-onset shape rules. Python 3.13 standard
library only — no dependencies, no network.

## How it works

`main.py` reads one JSON line from `$MAKEFUN_INPUT_DIR/<id>.in`
(`{"timestamps": [...], "values": [...]}`) and writes one JSON line
(`{"label": ..., "onset_time": ...}`) to
`$MAKEFUN_OUTPUT_DIR/<id>.out`. Fully deterministic: two runs write
byte-identical output.

```sh
MAKEFUN_INPUT_DIR=<in> MAKEFUN_OUTPUT_DIR=<out> python3 main.py
```

## Verification

- Dev set (official, 8 cases): **8/8** labels correct with onset
  within tolerance
- Self-made synthetic set: **22/23** cases correct
- Deterministic: two runs byte-identical (verified 29 Nov 2026)
- `main.py` stdlib only, runs each case in ~1.2 seconds
