"""Lesson 1: DDP (Distributed Data Parallel) across two laptops, on CPU, over Wi-Fi.

Adapted from the PyTorch DDP tutorial for our setup (one process per laptop, gloo, no GPU):
  https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html

THE IDEA IN ONE PARAGRAPH
  Every laptop keeps a FULL copy of the same model. Each step, each laptop trains on DIFFERENT
  data and computes its own gradients. Before the weights are updated, DDP averages the gradients
  across the laptops over the network ("all-reduce"). Every laptop then applies the same averaged
  gradient, so the copies stay identical. Two laptops = twice the data per step.

RUN (start both within ~2 minutes of each other; the Mac is rank 0):
  Mac:     python ddp_toy.py --rank 0 --master <Mac IP>                 (Mac IP: ipconfig getifaddr en0)
  Friend:  .\\.venv\\Scripts\\python.exe ddp_toy.py --rank 1 --master <Mac IP>
  Try on one laptop first (two terminals): --master 127.0.0.1
  If it hangs at "joining": add --iface en0 on the Mac and --iface Wi-Fi on Windows, check the firewall.

THINGS TO TRY AFTER THE FIRST RUN
  --hidden 4096   a bigger model: more gradient to send, so the network shows up in the timings
  --batch 64 on the Mac and --batch 4 on the i3: give the faster laptop more work (see STEP 6)
"""
from __future__ import annotations

import argparse
import copy
import datetime
import os
import platform
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP

from common import save

LR = 1e-2


# The tutorial's ToyModel. `hidden` is 10 in the tutorial; make it bigger to make the network matter.
class ToyModel(nn.Module):
    def __init__(self, hidden: int = 10):
        super().__init__()
        self.net1 = nn.Linear(10, hidden)
        self.relu = nn.ReLU()
        self.net2 = nn.Linear(hidden, 5)

    def forward(self, x):
        return self.net2(self.relu(self.net1(x)))


def checksum(model: nn.Module) -> float:
    """One number that summarises all the weights. Same weights -> same number."""
    return sum(p.detach().double().sum().item() for p in model.parameters())


def make_batch(gen: torch.Generator, batch: int, w_true: torch.Tensor):
    """Fake data with a pattern to learn: y = x @ w_true. The loss going down proves learning works."""
    x = torch.randn(batch, 10, generator=gen)
    return x, x @ w_true


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, required=True, help="0 on the Mac, 1 on the friend's laptop")
    p.add_argument("--world", type=int, default=2, help="how many laptops in total")
    p.add_argument("--master", required=True, help="IP of the rank-0 laptop (the Mac)")
    p.add_argument("--port", type=int, default=29500)
    p.add_argument("--iface", help="network card for gloo: en0 on Mac, Wi-Fi on Windows")
    p.add_argument("--hidden", type=int, default=10)
    p.add_argument("--batch", type=int, default=20, help="samples per step ON THIS LAPTOP")
    p.add_argument("--steps", type=int, default=50)
    a = p.parse_args()

    # ---- STEP 1: tell this laptop where the group meets -----------------------------------------
    # Same as the tutorial's setup(), but MASTER_ADDR is the Mac's IP instead of 'localhost',
    # because the other laptop has to reach it over Wi-Fi.
    # Docs ("Environment variable initialization"): https://docs.pytorch.org/docs/stable/distributed.html
    os.environ["MASTER_ADDR"] = a.master
    os.environ["MASTER_PORT"] = str(a.port)
    # Since PyTorch 2.4 the rendezvous server uses a library (libuv) that Windows builds lack.
    # "0" = use the older server, on every laptop so they all agree.
    # Docs: https://docs.pytorch.org/tutorials/intermediate/TCPStore_libuv_backend.html
    os.environ["USE_LIBUV"] = "0"
    if a.iface:
        os.environ["GLOO_SOCKET_IFNAME"] = a.iface

    # ---- STEP 2: join the group ------------------------------------------------------------------
    # "gloo" = the backend that moves tensors over the network. The docs' rule of thumb:
    # "Use the Gloo backend for distributed training with CPU." It is also the only one on Windows.
    # This call BLOCKS until all `world` laptops have joined (or the timeout passes).
    print(f"[rank {a.rank}] joining {a.master}:{a.port} (waiting for {a.world} laptops) ...", flush=True)
    dist.init_process_group("gloo", rank=a.rank, world_size=a.world,
                            timeout=datetime.timedelta(seconds=120))
    print(f"[rank {a.rank}] joined. Laptops in group: {dist.get_world_size()}", flush=True)

    # ---- STEP 3: build the model -----------------------------------------------------------------
    # We deliberately give each laptop DIFFERENT starting weights (different seed per rank)...
    torch.manual_seed(100 + a.rank)
    model = ToyModel(a.hidden)                      # stays on CPU: no .to(rank), the i3 has no GPU
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[rank {a.rank}] model: {n_params:,} numbers ({n_params * 4 / 2**20:.2f} MB of gradient per step)")
    print(f"[rank {a.rank}] weights checksum BEFORE DDP: {checksum(model):.6f}  (differs per laptop)")

    # The pattern to learn is the same everywhere (seed 0); each laptop's DATA is different (seed per rank).
    w_true = torch.randn(10, 5, generator=torch.Generator().manual_seed(0))
    data_gen = torch.Generator().manual_seed(1000 + a.rank)
    loss_fn = nn.MSELoss()

    # ---- STEP 4: measure this laptop's speed alone (no network) --------------------------------
    # A throw-away copy trained locally. This is the "compute only" time; anything a DDP step takes
    # beyond this is network + waiting for the slower laptop.
    solo = copy.deepcopy(model)
    solo_opt = optim.Adam(solo.parameters(), lr=LR)
    solo_times = []
    for _ in range(10):
        x, y = make_batch(torch.Generator().manual_seed(7), a.batch, w_true)
        t = time.perf_counter()
        solo_opt.zero_grad()
        loss_fn(solo(x), y).backward()
        solo_opt.step()
        solo_times.append(time.perf_counter() - t)
    compute_s = sorted(solo_times)[len(solo_times) // 2]   # median: ignores one-off hiccups
    del solo, solo_opt

    # ---- STEP 5: wrap the model in DDP ----------------------------------------------------------
    # The constructor copies rank 0's weights to every laptop (docs: it "broadcasts state_dict()
    # from the process with rank 0"), so the checksums below now MATCH on both laptops.
    # device_ids stays empty: the DDP docs say "For ... CPU modules, device_ids must be None."
    # Docs (how DDP works inside): https://docs.pytorch.org/docs/stable/notes/ddp.html
    ddp_model = DDP(model)
    print(f"[rank {a.rank}] weights checksum AFTER DDP:  {checksum(ddp_model):.6f}  (same on every laptop)")
    # Adam rather than the tutorial's SGD: it copes with both --hidden 10 and --hidden 4096 at one lr.
    optimizer = optim.Adam(ddp_model.parameters(), lr=LR)

    # ---- STEP 6: train --------------------------------------------------------------------------
    # Looks exactly like normal training. The magic is inside .backward(): DDP hooks fire as each
    # gradient is ready and all-reduce it over the network, so after backward() every laptop holds
    # the AVERAGED gradient. That makes backward() the place where the faster laptop WAITS for the
    # slower one ("Skewed Processing Speeds" in the tutorial).
    # Note on --batch: DDP averages the laptops' gradients equally, even if one laptop used 64
    # samples and the other 4. Fixing that weighting is a later lesson.
    step_times, losses = [], []
    for step in range(1, a.steps + 1):
        x, y = make_batch(data_gen, a.batch, w_true)
        t = time.perf_counter()
        optimizer.zero_grad()
        loss = loss_fn(ddp_model(x), y)
        loss.backward()            # <- gradients are averaged across laptops here
        optimizer.step()           # <- every laptop applies the same update
        step_times.append(time.perf_counter() - t)
        losses.append(loss.item())
        if step == 1 or step % 10 == 0:
            print(f"[rank {a.rank}] step {step:3d}  loss {loss.item():.4f}  step {step_times[-1] * 1000:7.1f} ms")

    # ---- STEP 7: prove the copies stayed identical ------------------------------------------------
    # all_gather: every laptop sends its checksum and receives everyone's. If DDP did its job they match.
    mine = torch.tensor([checksum(ddp_model)], dtype=torch.float64)
    everyone = [torch.zeros(1, dtype=torch.float64) for _ in range(a.world)]
    dist.all_gather(everyone, mine)
    sums = [round(t.item(), 6) for t in everyone]
    diverged = any(s != s for s in sums)          # NaN != NaN: the loss blew up (lr too high)
    in_sync = not diverged and max(sums) - min(sums) < 1e-6

    # ---- STEP 8: where did the time go? --------------------------------------------------------
    step_s = sorted(step_times[1:])[len(step_times[1:]) // 2]   # median, skipping the first (warm-up)
    overhead_s = max(step_s - compute_s, 0.0)
    print(f"\n[rank {a.rank}] ===== summary ({platform.node()}) =====")
    print(f"  loss: {losses[0]:.4f} -> {losses[-1]:.4f}  (should go down)")
    print(f"  checksums from all laptops: {sums}  -> {'IN SYNC' if in_sync else 'TRAINING DIVERGED (NaN), lower LR' if diverged else 'OUT OF SYNC (bug!)'}")
    print(f"  compute alone : {compute_s * 1000:8.2f} ms per step")
    print(f"  DDP step      : {step_s * 1000:8.2f} ms per step")
    print(f"  network + wait: {overhead_s * 1000:8.2f} ms per step "
          f"({overhead_s / step_s * 100 if step_s else 0:.0f}% of the step)")

    save(f"ddp_toy_rank{a.rank}", {
        "rank": a.rank, "world": a.world, "hidden": a.hidden, "batch": a.batch, "params": n_params,
        "loss_first": losses[0], "loss_last": losses[-1], "in_sync": in_sync, "checksums": sums,
        "compute_ms": round(compute_s * 1000, 3), "ddp_step_ms": round(step_s * 1000, 3),
        "network_and_wait_ms": round(overhead_s * 1000, 3),
        "torch": torch.__version__, "iface": a.iface,
    })

    # ---- STEP 9: leave the group cleanly (the tutorial's cleanup()) ------------------------------
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
