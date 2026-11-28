# SCOOBY

**Self-Correcting Orchestrator Optimizing Batch Yield**

A GPU is rated at trillions of calculations a second, but real AI training gets far less. Chips wait for memory, slow
their own clock when they get hot, and every GPU in a group waits for the slowest one. Even identical GPUs don't behave
identically: one sits in a hotter spot, one shares a slower link, one sometimes crashes, and the whole training run stalls.

SCOOBY keeps that training running, using two agents:

- **Recovery agent.** It watches every GPU against its own normal speed. When one slows down or crashes, it decides
  whether to wait, move work away, or take that GPU out and bring it back later. It is trained with reinforcement
  learning in a simulator. Next, we rebuild that simulator from real GPU measurements.
- **Kernel agent (next).** It will find slow, memory-bound GPU code and write faster kernels, and check every change
  against the original so the results stay correct.

Final-year B.Tech project, NIT Kurukshetra.

## Coming soon

Code, results and a demo video are on the way.
