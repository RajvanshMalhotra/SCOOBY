<div align="center">

# SCOOBY

**Scheduling and Code Optimization for Optimal Batch Yield**

*Two AI agents that solve the mystery of the slow training job. The culprit is usually a GPU.*

![License](https://img.shields.io/badge/license-Apache%202.0-blue)
![Hardware](https://img.shields.io/badge/evaluated%20on-NVIDIA%20H100-76b900)
![Benchmark](https://img.shields.io/badge/KernelBench-official%20harness-0B6E4F)
![Model](https://img.shields.io/badge/model-Qwen3--1.7B-555)

</div>

---

## TL;DR

Your training job is slow for two reasons: **one GPU is dragging everyone down**, and **your kernels make too many trips to memory**. SCOOBY sends an agent after each.

| | What it does | Headline result |
|---|---|---|
| 🧭 **Cluster agent** | Decides, every step, whether to wait out a slow GPU or act on it | **+12.2** goodput points over the best hand-written rule under chaotic faults |
| ⚡ **Kernel agent** | Writes Triton kernels, proves they're genuine, swaps them into the live job | **49%** of KernelBench L1 correct (from 38%); L2 fused problems **1 → 16 of 25** |

All of it runs on a **1.7B-parameter model**. The official speed numbers cost about **$65** of H100 time, roughly what a nice dinner costs. We skipped the dinner.

---

## The case file

**Exhibit A: the slowest GPU sets the pace.** In synchronous data-parallel training, every step ends with an all-reduce. If one GPU runs hot, gets a slow link or crashes, everyone else waits. On a small cluster of mixed GPUs, a fixed threshold can't tell *a slow GPU* from *a GPU that is simply a slower model*.

**Exhibit B: the code makes needless trips.** Eager PyTorch runs `y = gelu(x + b)` as two kernels and four round trips to GPU memory. A fused kernel does it in two. Writing such kernels takes rare expertise, and an LLM's attempts are often wrong, or "correct" only because they found a loophole in the test.

<p align="center"><img src="assets/fusion.png" width="85%" alt="Kernel fusion halves memory traffic"></p>

---

## How it works

<p align="center"><img src="assets/arch_agents.png" width="100%" alt="SCOOBY architecture"></p>

### 🧭 Goodput mode: the cluster agent

- **It judges each GPU against itself.** Each node's step time is compared with *its own* normal, not the cluster's. Mixed hardware stops looking like a fault.
- **It has five moves:** `WAIT` · `REBALANCE` · `COMPENSATE` · `EVICT` · `READMIT`. They are chosen by Maskable PPO in **0.17 ms** per decision.
- **Its real skill is patience.** Most slowdowns pass on their own; the agent learns which ones don't.
- **Its training ground is a calibrated simulator** with four difficulty levels and a future-knowing Oracle as the upper bound. There's also a live demo with real distributed processes, real crashes and a web UI with an "overload this GPU" button.

<p align="center"><img src="assets/cluster.png" width="68%" alt="Cluster agent vs best rule"></p>

When things are calm, the agent and a good rule tie; nobody needs a genius to do nothing. As faults pile up, the gap opens: **96.1 vs 92.9** (hard) and **95.5 vs 83.3** (chaos), in % of Oracle goodput.

### ⚡ MFU mode: the kernel agent

Called in when the cluster agent picks `COMPENSATE`:

```
profile ─▶ build task ─▶ generate (Qwen3-1.7B) ─▶ verify ─▶ benchmark ─▶ hot-swap
                              ▲                              │
                              └── "0.7× torch.compile. Try again." ──┘
```

The model sees its measured speed and gets two more tries to beat it. Only the fastest *verified* kernel reaches the live job.

---

## What's actually new

### 1. A checker that LLM kernels can't sweet-talk
Give a model a correctness test and it will eventually find the loophole: hand the work back to PyTorch, hard-code the answer, or work on exactly one input shape. Our checker:
- runs every candidate in an **isolated process**, on **hidden inputs** at four scales and two shapes, in train and eval mode;
- **counts Triton launches** and flags kernels that quietly let PyTorch do the work;
- scans the source for banned constructs.

It caught **9 of 9** planted cheat types, and flagged **2.7%** of our logged kernels that the standard check had waved through.

### 2. Teaching a small model to think like a compiler
KernelBench Level 2 chains a heavy operator (conv or GEMM) with cheap follow-ups. Our model's plan was to rewrite the whole convolution in Triton. The result was **1 of 25** correct.

`torch.compile` does something smarter: **it leaves the convolution to cuDNN and fuses everything after it.** So:

| Approach | L2 correct (of 25) | Notes |
|---|---|---|
| Baseline | 1 | Rewrote the conv by hand and got the indexing wrong |
| **Telling** it the rule in the prompt | 1 | Ignored in **70 of 75** tries. Very teenager. |
| **Showing** it 117 verified examples | **16** | **11 of 25** also faster than eager PyTorch |

The examples come from **240 newly generated problems** in the L2 style, with compiler-style solutions; only the **117** that passed the checker were kept. Anything resembling a KernelBench L2 or L3 problem was removed. **We never train on the benchmark.**

<p align="center"><img src="assets/l2_story.png" width="58%" alt="Level 2: 1 to 16 of 25"></p>

### 3. RL plus a feedback loop
- **GRPO training** (reward = correct, then fast) took official Level 1 from **38% → 42%**.
- **The write → verify → measure → refine loop** took it to **49%**, with **9%** of problems faster than `torch.compile`.
- **Favourites from the hand-checked winners:** a depthwise convolution at **1.74× `torch.compile`**, and a fused GELU at **9× eager**.

<p align="center"><img src="assets/l1_story.png" width="58%" alt="Level 1 results"></p>

### 4. Learning a new trick without forgetting the old ones
Full fine-tuning on fusion examples made the model forget Level 1 (**42% → 8%**). That was a rough day. **LoRA with replay** of the model's own past wins kept Level 1 at **40–41%**.

### 5. A self-improvement loop that knows when to say no
The agent generates data, trains candidate versions of itself, and a statistical gate accepts an update only if it wins on 320 held-out kernels.
- **The gate works.** It accepted a layers-6-to-11-only update at **50.3% vs 45.0%** (p = 0.02).
- **The gain didn't transfer.** On the official benchmark the same update scored **32% vs 42%**.
- **Lesson:** a gate is only as good as its exam paper. The next version uses benchmark-like held-out tasks.

---

## House rules

- **Official harness only.** Every headline kernel number comes from KernelBench's own evaluation script on an H100.
- **No peeking.** KernelBench L1–L3 are excluded from all training; 80 of the 100 L1 problems were never used to pick models either.
- **Paired statistics.** Model comparisons use McNemar's test; cluster results carry 95% confidence intervals over unseen scenarios and 3 independent training runs.
- **We report what didn't work, too:**

| Tried | Result |
|---|---|
| Activation steering at layer 8 | No change in correctness (p = 1.0); speed effect not significant |
| Steering- or LoRA-based repair of failed kernels | 3 of 223 fixed, vs 2 for the base model |
| Mixture of LoRA experts (both skills in one model) | Lost the Level 2 skill (3 of 25) |

## Known limitations

- The cluster agent has been tested in a calibrated simulator and a single-machine live demo with emulated heterogeneity. A real multi-GPU run is prepared but not yet reported.
- Level 2 covers problems 1–25 because of budget. 16/25 has a wide interval (about 43–82%), though the before/after jump is statistically clear.
- The hot-swap demo verifies correctness (6 of 6 kernels; outputs match PyTorch to 5e-7). An end-to-end speed-up has not been measured yet.

---

## Repository map

```
core/           cluster agent: simulator, scenarios, calibration, RL / MPC / imitation agents, tests
core/demo/      live demo: distributed nodes, chaos injection, FastAPI controller, web UI
docs/           design specs and one research note per experiment
report/         project report (LaTeX) and figures
presentation/   decks and demo video
spikes/         feasibility tests (MLX on Apple silicon, Triton kernels)
assets/         figures for this README
```

The kernel agent (generation, checker, GRPO, fusion SFT, the self-improvement loop, the MFU demo) is on the [`feat/kernel-agent`](https://github.com/RajvanshMalhotra/final_year_project/tree/feat/kernel-agent/kernel_agent) branch of the companion repo.

## Quick start

```bash
cd core
pip install -r requirements.txt
pytest -q                 # simulator, agents, calibration, demo
python stress_test.py     # rules vs MPC vs RL vs Oracle
```

## What's next

- [ ] One model with both skills (single-op and fusion), no forgetting
- [ ] Train on the 173 full-fusion solutions to beat `torch.compile` more often
- [ ] A benchmark-representative gate for self-improvement
- [ ] Real multi-GPU runs, and a measured end-to-end hot-swap speed-up

## Team

B.Tech final-year project, Group CO-45, NIT Kurukshetra. Mentor: **Dr. Shweta Sharma**.

**Rajvansh Malhotra** (lead: architecture, both agents, training, evaluation) · Abhisek Kumar Sah · Sachin Kumar

## License

[Apache 2.0](LICENSE). Use it, fork it, make your GPUs earn their electricity bill.
