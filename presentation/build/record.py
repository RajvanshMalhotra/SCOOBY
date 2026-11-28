"""Record per-tick traces of a few policies on one scenario (for the video)."""
import json, sys, os
REPO = os.path.expanduser("~/btech_final_year_project/final_year_project")
sys.path.insert(0, REPO); os.chdir(REPO)
from simulator import DoNothingPolicy, OraclePolicy, ReactivePolicy, _unpack
from scenarios import make_scenario
from rl_agent import load_policy

def trace(sc, policy, T=1000):
    c = sc.make_cluster(); out = []
    c.apply_checkpoint(); c.fire_due_faults(sc.schedule)
    if hasattr(policy, "bind"): policy.bind(c, sc.schedule, T)
    for _ in range(T):
        a, tgt = _unpack(policy.decide(c.get_observation()))
        c.apply_action(a, tgt); c.step_forward(sc.schedule)
        out.append({"t": c.sim_time, "p": c.train_step, "a": a.name, "tgt": tgt,
                    "m": {k: [m.alive, m.evicted, round(m.measured_speed / m.normal_speed, 3), round(m.share, 3)]
                          for k, m in c.machines.items()}})
    return out

def gp(tr): return tr[-1]["p"] / tr[-1]["t"] * 3600

if __name__ == "__main__":
    level = sys.argv[1]; seeds = [int(s) for s in sys.argv[2].split(",")]
    rl = load_policy("models/v2_seed1.zip")
    best = None
    for s in seeds:
        sc = make_scenario(s, level)
        o, r, x = trace(sc, OraclePolicy(sc.schedule)), trace(sc, rl(sc)), trace(sc, ReactivePolicy())
        print(s, f"oracle {gp(o):.0f} rl {gp(r):.0f} reactive {gp(x):.0f}  rl%={gp(r)/gp(o)*100:.1f} rule%={gp(x)/gp(o)*100:.1f}", flush=True)
    if len(sys.argv) > 3:
        s = seeds[0]; sc = make_scenario(s, level)
        data = {"seed": s, "level": level, "events": [e.__dict__ for e in sc.events],
                "Oracle": trace(sc, OraclePolicy(sc.schedule)), "RL agent": trace(sc, rl(sc)),
                "Best simple rule": trace(sc, ReactivePolicy()), "Do nothing": trace(sc, DoNothingPolicy())}
        json.dump(data, open(sys.argv[3], "w"))
