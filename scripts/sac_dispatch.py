"""Soft Actor-Critic (discrete-action variant) for battery dispatch.

Standard SAC (Haarnoja et al., 2018) is defined for continuous action spaces.
The battery problem here has three discrete actions (discharge / idle / charge),
so this implements the discrete-action SAC of Christodoulakis et al. (2020):
a categorical (softmax) policy, twin Q-critics with target networks, and
automatic entropy-temperature tuning. The action space, physics, reward and
8-dim state are the shared `battery_env.BatteryEnv`, so results are directly
comparable with DQN and PPO.

Protocol (identical to the other methods):
  * checkpoint selected by VALIDATION cost only (no test leakage)
  * the test set is never touched here; `compare_all.py` evaluates it once
  * `--seed` runs one seed so several seeds can be launched in parallel

Run: python scripts/sac_dispatch.py --seed 0
"""
import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
from battery_env import load_data, BatteryEnv, evaluate_policy, no_battery_cost

# ---------------------------------------------------------------- config
SAC_CONFIG = dict(
    hidden=128,             # 128x128 MLP (same capacity as DQN / PPO)
    gamma=0.99,
    tau=0.005,              # Polyak target update
    lr=3e-4,                # actor / critic learning rate
    alpha_lr=3e-4,          # temperature learning rate
    batch_size=256,
    buffer_size=300_000,
    warmup=2_000,           # random-action steps before learning starts
    update_every=4,         # one gradient step every N env steps
    init_alpha=0.2,
    target_entropy_scale=0.98,
    reward_scale=0.05,      # rewards are Rs-scale; scale for stable Q learning
)
TOTAL_STEPS = 80_000
EVAL_FREQ = 10_000
N_THREADS = 2
LOG_ALPHA_MIN, LOG_ALPHA_MAX = -5.0, 2.0


def set_seed(seed, threads=N_THREADS):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)


# ---------------------------------------------------------------- networks
def mlp(n_in, n_out, hidden):
    return nn.Sequential(
        nn.Linear(n_in, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, n_out),
    )


class Actor(nn.Module):
    """Categorical policy: maps state -> action logits."""

    def __init__(self, n_in, n_out, hidden):
        super().__init__()
        self.net = mlp(n_in, n_out, hidden)

    def forward(self, x):
        return self.net(x)

    def dist(self, x):
        return torch.distributions.Categorical(logits=self.net(x))


class Critic(nn.Module):
    """Twin Q-network: maps state -> Q value for every discrete action."""

    def __init__(self, n_in, n_out, hidden):
        super().__init__()
        self.net = mlp(n_in, n_out, hidden)

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------- replay
class ReplayBuffer:
    def __init__(self, obs_dim, capacity):
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.actions = np.zeros(capacity, np.int64)
        self.rewards = np.zeros(capacity, np.float32)
        self.dones = np.zeros(capacity, np.float32)
        self.capacity = capacity
        self.ptr = 0
        self.size = 0

    def add(self, o, a, r, no, d):
        i = self.ptr
        self.obs[i] = o
        self.actions[i] = a
        self.rewards[i] = r
        self.next_obs[i] = no
        self.dones[i] = d
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, bs, rng, device):
        idx = rng.integers(0, self.size, size=bs)
        to = lambda a, dt: torch.as_tensor(a[idx], dtype=dt, device=device)
        return (to(self.obs, torch.float32), to(self.actions, torch.int64),
                to(self.rewards, torch.float32), to(self.next_obs, torch.float32),
                to(self.dones, torch.float32))


# ---------------------------------------------------------------- agent
class SAC:
    def __init__(self, n_in, n_out, cfg, device):
        self.device = device
        self.cfg = cfg
        self.gamma = cfg["gamma"]
        self.tau = cfg["tau"]
        self.reward_scale = cfg["reward_scale"]
        self.n_out = n_out

        self.actor = Actor(n_in, n_out, cfg["hidden"]).to(device)
        self.q1 = Critic(n_in, n_out, cfg["hidden"]).to(device)
        self.q2 = Critic(n_in, n_out, cfg["hidden"]).to(device)
        self.q1_target = Critic(n_in, n_out, cfg["hidden"]).to(device)
        self.q2_target = Critic(n_in, n_out, cfg["hidden"]).to(device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg["lr"])
        self.critic_opt = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=cfg["lr"])

        self.log_alpha = torch.tensor(np.log(cfg["init_alpha"]), dtype=torch.float32,
                                      requires_grad=True, device=device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg["alpha_lr"])
        # discrete SAC target entropy (Christodoulakis et al.)
        self.target_entropy = cfg["target_entropy_scale"] * (-np.log(1.0 / n_out))

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def act(self, obs, rng, deterministic=False):
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            if o.ndim == 1:
                o = o.unsqueeze(0)
            logits = self.actor(o)
            if deterministic:
                return logits.argmax(1)
            return torch.distributions.Categorical(logits=logits).sample()

    def greedy_decision(self):
        def fn(obs2d, ctx=None):
            return self.act(obs2d, None, deterministic=True).cpu().numpy()
        return fn

    def update(self, batch):
        obs, act, rew, nobs, done = batch

        # ---- critic ----
        q1_obs = self.q1(obs)
        q2_obs = self.q2(obs)
        with torch.no_grad():
            next_logp = F.log_softmax(self.actor(nobs), dim=-1)
            next_p = next_logp.exp()
            q_next = torch.min(self.q1_target(nobs), self.q2_target(nobs))
            v_next = (next_p * (q_next - self.alpha * next_logp)).sum(-1)
            target = rew + self.gamma * (1.0 - done) * v_next

        q1 = q1_obs.gather(1, act.unsqueeze(1)).squeeze(1)
        q2 = q2_obs.gather(1, act.unsqueeze(1)).squeeze(1)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), 5.0)
        self.critic_opt.step()

        # ---- actor (reuse the critics' outputs, detached) ----
        logp = F.log_softmax(self.actor(obs), dim=-1)
        p = logp.exp()
        q = torch.min(q1_obs, q2_obs).detach()
        actor_loss = (p * (self.alpha.detach() * logp - q)).sum(-1).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
        self.actor_opt.step()

        # ---- temperature ----
        entropy = -(p * logp).sum(-1)
        alpha_loss = (self.log_alpha * (entropy - self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            self.log_alpha.clamp_(LOG_ALPHA_MIN, LOG_ALPHA_MAX)

        # ---- target critics (Polyak) ----
        with torch.no_grad():
            for tp, p_ in zip(self.q1_target.parameters(), self.q1.parameters()):
                tp.data.copy_(self.tau * p_.data + (1 - self.tau) * tp.data)
            for tp, p_ in zip(self.q2_target.parameters(), self.q2.parameters()):
                tp.data.copy_(self.tau * p_.data + (1 - self.tau) * tp.data)

        return (float(critic_loss.detach()), float(actor_loss.detach()),
                float(entropy.mean().detach()), float(self.alpha.detach()))


def train_seed(seed, cfg, total_steps=TOTAL_STEPS, threads=N_THREADS):
    set_seed(seed, threads)
    data = load_data()
    price, solar, load = data["price"], data["solar"], data["load"]
    hour, weekend = data["hour"], data["weekend"]
    d_tr, d_va = C.TRAIN_DAYS, C.VAL_DAYS

    nb_val = no_battery_cost(price[d_va[0] * 24:d_va[1] * 24],
                             solar[d_va[0] * 24:d_va[1] * 24],
                             load[d_va[0] * 24:d_va[1] * 24]).sum()

    rng = np.random.default_rng(seed)
    env = BatteryEnv(price, solar, load, hour, weekend, d_tr, random_start=True, seed=seed)
    agent = SAC(C.STATE_DIM, C.N_ACTIONS, cfg, device="cpu")
    buffer = ReplayBuffer(C.STATE_DIM, cfg["buffer_size"])

    obs, _ = env.reset(seed=seed)
    curve = []
    best_val = np.inf
    best_step = -1
    best_state = None
    t0 = time.time()
    last = None

    for step in range(1, total_steps + 1):
        if step <= cfg["warmup"]:
            a = int(rng.integers(0, C.N_ACTIONS))
        else:
            a = int(agent.act(obs, rng).item())
        nobs, reward, terminated, truncated, _ = env.step(a)
        done = terminated or truncated
        buffer.add(obs, a, reward * cfg["reward_scale"], nobs, float(done))
        obs = nobs
        if done:
            obs, _ = env.reset()

        if step > cfg["warmup"] and step % cfg["update_every"] == 0:
            batch = buffer.sample(cfg["batch_size"], rng, "cpu")
            last = agent.update(batch)

        if step % EVAL_FREQ == 0 or step == total_steps:
            dec = agent.greedy_decision()
            tr_cost, _ = evaluate_policy(dec, price, solar, load, hour, weekend, d_tr)
            va_cost, _ = evaluate_policy(dec, price, solar, load, hour, weekend, d_va)
            sav = 100 * (nb_val - va_cost) / nb_val
            curve.append({"timesteps": step, "train_cost": float(tr_cost),
                          "val_cost": float(va_cost), "val_savings_pct": float(sav)})
            if va_cost < best_val:
                best_val = va_cost
                best_step = step
                best_state = {k: v.detach().cpu().clone()
                              for k, v in agent.actor.state_dict().items()}
            print(f"  seed {seed} step {step}/{total_steps}: train {tr_cost:,.0f} "
                  f"val {va_cost:,.0f} ({sav:.1f}%, best {best_val:,.0f} @ {best_step}) "
                  f"[{time.time()-t0:.0f}s]", flush=True)

    elapsed = time.time() - t0
    model_path = C.MODELS / f"sac_seed{seed}.pt"
    torch.save(best_state, model_path)
    if seed == C.SEEDS[0]:
        import shutil
        shutil.copy(model_path, C.ROOT / "sac_policy.pt")

    log = {
        "method": "sac", "seed": seed, "config": cfg,
        "env_steps": int(total_steps),
        "train_time_s": round(elapsed, 1),
        "best_step": best_step,
        "best_val_cost": float(best_val),
        "best_val_savings_pct": float(100 * (nb_val - best_val) / nb_val),
        "nb_val": float(nb_val),
        "curve": curve,
        "model_path": str(model_path),
    }
    (C.TRAINING_LOG / f"sac_seed{seed}.json").write_text(json.dumps(log, indent=2))
    print(f"seed {seed}: best val Rs {best_val:,.0f} @ step {best_step} "
          f"({100*(nb_val-best_val)/nb_val:.1f}%) | saved {model_path} | {elapsed:.0f}s")
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=TOTAL_STEPS)
    ap.add_argument("--threads", type=int, default=N_THREADS)
    args = ap.parse_args()
    log = train_seed(args.seed, SAC_CONFIG, total_steps=args.steps, threads=args.threads)
    print(f"seed {args.seed}: best val Rs {log['best_val_cost']:,.0f} @ {log['best_step']} "
          f"({log['best_val_savings_pct']:.1f}%) | {log['train_time_s']}s")


if __name__ == "__main__":
    main()
