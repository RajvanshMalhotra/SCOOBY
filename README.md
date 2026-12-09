<div align="center">

# SCOOBY

### Scheduling and Code Optimization for Optimal Batch Yield

**An autonomous system that keeps GPU training jobs fast, using two AI agents. One manages the cluster; the other writes and verifies GPU kernels.**

![License](https://img.shields.io/badge/license-Apache%202.0-blue)
![Hardware](https://img.shields.io/badge/evaluated%20on-NVIDIA%20H100-76b900)
![Benchmark](https://img.shields.io/badge/KernelBench-official%20harness-0B6E4F)

</div>

---

## Highlights

| | Result | How it was measured |
|---|---|---|
| **Kernel agent, KernelBench Level 1** | **49%** of 100 problems correct (base model: 38%); **9%** faster than `torch.compile` (base: 3%) | Official KernelBench script, H100 |
| **Kernel agent, KernelBench Level 2** | **1 → 16 of 25** fused problems correct; **11 of 25** faster than eager PyTorch | Official KernelBench script, H100, problems 1–25 |
| **Cluster agent under heavy faults** | **+3.3** (hard) and **+12.2** (chaos) goodput points over the best hand-written rule, both 95% CIs above zero | 30 unseen scenarios per level × 3 independently trained agents |
| **Anti-cheat kernel verifier** | Caught **9 of 9** planted cheat classes; flagged **2.7%** of logged kernels that the standard check had accepted | Our cheat suite and kernel logs |
| **Live kernel hot-swap** | 6 of 6 generated kernels verified and swapped into a running training job; outputs match PyTorch to **5e-7** | Live MFU demo |

All of this runs on a **1.7B-parameter model** (Qwen3-1.7B). For the official speed numbers, a rented H100 cost about **$65** in total.

---

## The problem

A GPU is rated at trillions of operations per second, yet real training jobs reach only a fraction of that. Two problems cause most of the loss:

1. **The slowest GPU sets the pace.** Synchronous data-parallel training ends every step with an all-reduce, so one slow, overheating or crashed GPU stalls every other GPU. On small clusters with mixed hardware, a fixed threshold cannot tell a slow machine from one that is simply a slower model.
2. **The code itself is inefficient.** Eager PyTorch runs `y = gelu(x + b)` as two kernels with four trips through GPU memory. A hand-fused kernel needs two. Writing such kernels takes rare expertise, and the code an LLM writes is often silently wrong, or "correct" only because it cheats the test.

<p align="center"><img src="assets/fusion.png" width="85%" alt="Kernel fusion halves memory traffic"></p>

## Architecture

SCOOBY closes both gaps with two cooperating agents:

<p align="center"><img src="assets/arch_agents.png" width="100%" alt="SCOOBY architecture: cluster agent and kernel agent"></p>

### A. Goodput mode: the cluster agent
- **Per-node self-relative detection.** Each GPU is judged against *its own* normal step time, never the cluster mean. This lets the agent work on heterogeneous clusters.
- **A learned recovery policy.** It uses Maskable PPO over five recovery actions: `WAIT`, `REBALANCE`, `COMPENSATE`, `EVICT`, `READMIT`. Each decision takes **0.17 ms**.
- **The core capability is knowing when *not* to act.** The policy learns when a slowdown will pass on its own and when it calls for intervention.
- **A calibrated simulator.** It is built from real device measurements and has four difficulty levels (easy, realistic, hard, chaos). An Oracle that knows the future serves as the upper bound.
- **A live demo.** Real distributed training processes (gloo), with real crashes and chaos injection, a FastAPI controller and a web UI.

<p align="center"><img src="assets/cluster.png" width="70%" alt="Cluster agent vs best rule"></p>

The two are tied under mild faults. Under heavy faults the learned agent opens a clear gap: **96.1 vs 92.9** (hard) and **95.5 vs 83.3** (chaos), in % of Oracle goodput.

### B. MFU mode: the kernel agent
When the cluster agent chooses `COMPENSATE`, the kernel agent takes over:

1. **Profile.** Find the slowest operation in the running job.
2. **Build the task.** Turn that operation into a self-contained PyTorch reference.
3. **Generate.** A fine-tuned Qwen3-1.7B writes Triton kernel candidates.
4. **Verify.** A strict checker accepts only genuine kernels.
5. **Benchmark and refine.** Measured speed against eager PyTorch and `torch.compile` goes back to the model ("this is 0.7× torch.compile, make it faster") for further attempts.
6. **Hot-swap.** The fastest verified kernel is swapped into the live training job.

---

## Technical contributions

### 1. A verifier that LLM-generated kernels cannot game
Standard correctness checks can be passed by kernels that hand the work back to PyTorch, hard-code outputs, or work only on the test shape. SCOOBY's checker:
- runs every candidate in an **isolated process** on **hidden inputs** at four scales and two shapes, in both train and eval mode;
- **counts Triton launches** and flags kernels whose GPU time is spent mostly in PyTorch;
- scans the source for banned constructs.

It caught all **9/9** planted cheat classes and rejected **2.7%** of our logged kernels that the standard check had accepted.

### 2. Teaching a small model the compiler's fusion strategy by example
KernelBench Level 2 chains a heavy operator (convolution or GEMM) with cheap follow-up operations. Our model tried to rewrite the entire convolution in Triton and failed (**1/25**). Reading `torch.compile`'s generated code revealed a better strategy: **leave the heavy operator to cuDNN or cuBLAS and fuse everything after it into one kernel.**

- **Telling did not work.** Stating the rule in the prompt left the score at **1/25**; the model ignored it in **70 of 75** attempts.
- **Showing did.** We generated **240 new problems** of the same kind. For each one we synthesised a solution in the compiler's style and kept the **117** that passed the strict checker. We then fine-tuned on those 117 alone.
- **Result: 1/25 → 16/25 correct and 0 → 11/25 faster than eager.** Median speed of correct kernels rose from 0.03× to 1.02× eager.
- **Contamination control.** Any generated problem whose operator sequence matched a KernelBench Level 2 or 3 problem was removed. KernelBench is never used for training.

<p align="center"><img src="assets/l2_story.png" width="60%" alt="Level 2: 1 to 16 of 25"></p>

### 3. RL-trained kernel generation with a measure-and-refine loop
- **GRPO** fine-tuning with a reward for correctness plus speed took official Level 1 from **38% → 42%**.
- The agentic loop (write → verify → measure → refine with measured speed) raised it further, to **49%** correct and **9%** faster than `torch.compile`.
- Hand-inspected winners include a depthwise convolution at **1.74× `torch.compile`** and a fused GELU at **9× eager PyTorch**.

<p align="center"><img src="assets/l1_story.png" width="60%" alt="Level 1 results"></p>

### 4. Continual learning without forgetting
Full fine-tuning on fusion examples collapsed Level 1 from 42% to 8%. **LoRA with replay** of the model's own past correct answers kept Level 1 at **40–41%** while it learned the new skill.

### 5. A gated self-improvement loop
SCOOBY includes a recursive self-improvement loop. The agent generates data, trains candidate updates (full, pruned, grown, layer-restricted), and a statistical gate accepts an update only if it beats the current model on 320 held-out kernels.
- **Within the loop, the gate works.** It accepted a layer 6–11-only update at **50.3% vs 45.0%** (p = 0.02). A probe-based layer scan also identified layers 6–11 as the most informative.
- **On the official benchmark, the gain did not transfer** (32% vs 42%). The gate's generated tasks did not represent the benchmark distribution.
- **Next step:** a gate built from benchmark-like held-out tasks.

---

## Evaluation discipline

- **Official harness only.** Every headline kernel number comes from KernelBench's own evaluation script on an H100.
- **Never trained on the test.** KernelBench Levels 1–3 are excluded from all training data. 80 of the 100 Level 1 problems were never used for model selection either.
- **Paired statistics.** Model comparisons use McNemar's test. Cluster results report 95% confidence intervals over unseen scenarios and independent seeds.
- **Negative results are reported, not hidden.**
  - Activation steering (contrastive directions added at layer 8) did not change correctness (p = 1.0), and its speed effect was not significant.
  - Steering- or LoRA-based repair of failed kernels fixed 3 of 223, against 2 for the base model.
  - A mixture of LoRA experts did not retain the Level 2 skill.

## Limitations

- The cluster agent is evaluated in a calibrated simulator and a single-machine live demo with emulated heterogeneity. A multi-GPU run on real hardware is prepared but not yet reported.
- Level 2 results cover problems 1–25, because of compute budget. With n = 25 the confidence interval on 16/25 is wide (roughly 43–82%), although the paired before/after improvement is statistically clear.
- The live hot-swap demo verifies correctness. An end-to-end training speed-up from the swap has not been measured yet.

## Repository layout

```
core/           cluster agent: simulator, scenarios, calibration, RL / MPC / imitation agents, tests
core/demo/      live demo: distributed training nodes, chaos injection, FastAPI controller, web UI
docs/           design specs and research notes (one file per experiment)
report/         project report (LaTeX) and figures
presentation/   slide decks and demo video
spikes/         feasibility tests (MLX on Apple silicon, Triton kernels)
assets/         figures used in this README
```

The kernel agent (generation, the strict checker, GRPO, fusion SFT, the self-improvement loop, the MFU demo) is developed on the [`feat/kernel-agent`](https://github.com/RajvanshMalhotra/final_year_project/tree/feat/kernel-agent/kernel_agent) branch of the companion repository.

## Quick start (cluster agent)

```bash
cd core
pip install -r requirements.txt
pytest -q                      # simulator, agents, calibration, demo tests
python stress_test.py          # benchmark: rules vs MPC vs RL vs Oracle
```

## Roadmap

- **One model with both skills.** Single-operator and fusion skills in the same model, without forgetting.
- **Learning from full fusions.** Train on the 173 complete-fusion solutions to beat `torch.compile` more often.
- **A benchmark-representative gate** for the self-improvement loop.
- **Real hardware.** Multi-GPU cluster-agent runs, and an end-to-end measurement of hot-swap speed-ups.

## Team

B.Tech final-year project (Group CO-45), NIT Kurukshetra. Mentor: **Dr. Shweta Sharma**.

- **Rajvansh Malhotra**, lead: architecture, both agents, training and evaluation
- Abhisek Kumar Sah
- Sachin Kumar

## License

[Apache License 2.0](LICENSE)
