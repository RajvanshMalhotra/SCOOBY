# gfa — Goodput-aware Fault-recovery Agent

## What we are building (one sentence)
An automatic manager for training an AI model on a few mismatched computers that, when one **crashes** or **slows down**, decides in under a millisecond whether to **wait**, **compensate** or **evict**, so that more useful training gets done per hour and per dollar, and the trained model stays exactly correct.

## The one definitive task (this week)
**Show, in a simulator of 3 mixed laptops, that our agent beats "restart on any problem" on goodput per dollar, without changing the training result.**

| | |
|---|---|
| **Input** | A training job on 3 devices (Mac M2, 2 NVIDIA laptops) + a schedule of injected faults (crashes, slowdowns of varying length) |
| **Agent loop** | detect (per-device baseline) → diagnose (crash / slowdown) → shortlist (≤3 actions) → decide (Jev-style decision model; MPC if unsure) |
| **Actions** | `WAIT` · `COMPENSATE` (faster kernel + rebalance work) · `EVICT` (continue without it) |
| **Output** | One results table + one plot: goodput/hour, goodput/$, work lost, decision time — our agent vs. DoNothing, AlwaysRestart, RebalanceOnly, Oracle |
| **Done when** | The agent beats AlwaysRestart on goodput/$ across ≥5 seeds, lost work stays near 0, and the weighted-gradient test proves the result is unchanged |

## Not this week
Real laptops over Wi-Fi, the 3B fine-tune, the kernel-writing LLM, the new parallelism method. See the roadmap in `docs/superpowers/specs/2026-10-23-milestone1-design.md`.

## Docs
- Design: `docs/superpowers/specs/2026-10-23-milestone1-design.md`
- Literature gaps: `docs/research/2026-10-22-literature-gap-map.md`
- Today's plan: `docs/superpowers/plans/2026-10-23-day1-simulator-foundation.md`
