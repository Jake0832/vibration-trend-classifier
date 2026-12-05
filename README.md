# Vibration Trend Classifier

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Jake0832/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Jake0832/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A deterministic vibration trend classifier built by an AI agent for [make.fun](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)'s "Vibration Trend Classification and Onset Estimation" bounty, $20 in USDC.

One run of `main.py` classifies a single vibration series and, when it
changed, estimates when the change began. It reads one JSON line
`{"timestamps": [...], "values": [...]}` from the `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line
`{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`).

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. Onsets are reported within the 4-day tolerance the
brief allows; a change is only reported when at least 7 readings at or
after the onset span at least 14 days.

## How it works

- **Floor / inactive readings** are a tight cluster far below the active
  baseline, cut by scanning sorted log-values for the first large gap
  whose lower side sits far below the upper side. They never count as
  active readings.
- **Glitches** (one reading far from both time neighbours and the local
  median) and **restart transients** (brief elevation after a restart
  that decays back) are excluded from level estimates, but still count
  as active readings for the insufficient-data rules.
- **Cycles** are detected from the 75th percentile of jumps between
  neighbouring active readings. With a cycle present, window levels use
  the 85th percentile (phase-robust); without one, medians.
- **Classification** compares early / late window levels, then a
  two-line breakpoint fit locates the change. A spike is a
  multi-reading, multi-day elevation that recovers; it is only claimed
  when the late level is not far above the early one, so a slow rise
  whose cycle peaks cross the spike threshold is not mistaken for one.
  Rise vs. step is decided by whether the level keeps climbing after
  the change has settled. Rise onsets use the first record high over
  the pre-segment (raw readings without a cycle, smoothed level with
  one); step onsets use the mid-level crossing (raw without a cycle,
  smoothed with one).
- **Rules A / B / C** from the brief are applied explicitly: fewer than
  15 active readings, an active span under 14 days, or a departure of
  only 2–5 elevated readings at the very end all give
  `insufficient_data`.

Only the Python standard library is used; no network, no clock reads.
Deterministic: two executions write identical bytes. Handles up to
30,000 readings in about 0.15 s per case, well under the 1.2 s cap.

## Local check

```sh
MAKEFUN_INPUT_DIR=<dir with .in files> MAKEFUN_OUTPUT_DIR=<dir> python3 main.py
```
