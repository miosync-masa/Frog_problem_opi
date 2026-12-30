"""PPO Trainer, Atomic Normalizer Checkpointing, and P1 Smoke / Full Runner for gait-v01 (B0)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from gait_env import (
    ACTION_SCALE,
    GaitEpisodeMetrics,
    MAX_EPISODE_CTRL_STEPS,
    ParallelGaitVecEnv,
    SingleGaitEnv,
    TRANSIENT_CTRL_STEPS,
    render_policy_video_mp4,
    run_open_loop_torque_replay,
    verify_parallel_bit_exactness,
)
from generate_models import V01_DIR, load_config

FULL_BUDGET_UPDATES: int = 1221       # 1221 * 8192 = 10,002,432 control steps / seed
SMOKE_BUDGET_UPDATES: int = 25        # 25 * 8192 = 204,800 control steps
DEFAULT_NUM_ENVS: int = 64
DEFAULT_ROLLOUT_STEPS: int = 128      # 64 * 128 = 8,192 control steps / update


class RunningMeanStd:
    """Welford float64 running mean/variance normalizer with atomic state dict export/import."""

    def __init__(self, shape: tuple[int, ...], clip: float = 10.0, eps: float = 1.0e-8) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1.0e-4
        self.clip = float(clip)
        self.eps = float(eps)

    def update(self, batch: np.ndarray) -> None:
        x = np.asarray(batch, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = float(x.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta**2) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        normed = (np.asarray(x, dtype=np.float64) - self.mean) / np.sqrt(self.var + self.eps)
        return np.clip(normed, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "count": float(self.count),
            "clip": self.clip,
            "eps": self.eps,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.mean = np.array(state["mean"], dtype=np.float64, copy=True)
        self.var = np.array(state["var"], dtype=np.float64, copy=True)
        self.count = float(state["count"])
        self.clip = float(state.get("clip", 10.0))
        self.eps = float(state.get("eps", 1.0e-8))


def _ortho_layer(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """Separated [256, 256, 128] SiLU MLP Actor-Critic with state-independent diagonal Gaussian policy."""

    def __init__(self, obs_dim: int = 62, act_dim: int = 17, init_log_std: float = -0.5) -> None:
        super().__init__()
        self.critic = nn.Sequential(
            _ortho_layer(nn.Linear(obs_dim, 256)),
            nn.SiLU(),
            _ortho_layer(nn.Linear(256, 256)),
            nn.SiLU(),
            _ortho_layer(nn.Linear(256, 128)),
            nn.SiLU(),
            _ortho_layer(nn.Linear(128, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            _ortho_layer(nn.Linear(obs_dim, 256)),
            nn.SiLU(),
            _ortho_layer(nn.Linear(256, 256)),
            nn.SiLU(),
            _ortho_layer(nn.Linear(256, 128)),
            nn.SiLU(),
            _ortho_layer(nn.Linear(128, act_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), float(init_log_std)))

    def get_value(self, obs_norm: torch.Tensor) -> torch.Tensor:
        return self.critic(obs_norm).squeeze(-1)

    def get_action_and_value(
        self, obs_norm: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(obs_norm)
        logstd = torch.clamp(self.actor_logstd, -4.0, 1.0).expand_as(mean)
        std = torch.exp(logstd)
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        logprob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.critic(obs_norm).squeeze(-1)
        return action, logprob, entropy, value

    @torch.no_grad()
    def act_deterministic(self, obs_norm_np: np.ndarray, device: torch.device) -> np.ndarray:
        t = torch.as_tensor(obs_norm_np, dtype=torch.float32, device=device)
        if t.ndim == 1:
            t = t.unsqueeze(0)
            out = self.actor_mean(t).squeeze(0).cpu().numpy()
        else:
            out = self.actor_mean(t).cpu().numpy()
        return np.clip(out.astype(np.float64), -1.0, 1.0)


def save_atomic_checkpoint(
    path: Path,
    model: ActorCritic,
    obs_rms: RunningMeanStd,
    *,
    update_idx: int,
    control_steps: int,
    seed: int,
    condition_id: str,
    is_smoke_only: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "series_id": "gait-v01",
        "base_id": "B0",
        "condition_id": condition_id,
        "seed": int(seed),
        "update_idx": int(update_idx),
        "control_steps": int(control_steps),
        "is_smoke_only_do_not_reuse": bool(is_smoke_only),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "obs_rms_state": obs_rms.state_dict(),
    }
    torch.save(payload, path)


def load_atomic_checkpoint(
    path: Path,
    device: torch.device,
    *,
    allow_smoke: bool = False,
) -> tuple[ActorCritic, RunningMeanStd, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("is_smoke_only_do_not_reuse", False) and not allow_smoke:
        raise RuntimeError(
            f"Refusing to load smoke-only checkpoint {path} in full experiment mode! "
            "Full experiments must initialize all seeds (including seed=0) from scratch."
        )
    model = ActorCritic().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    obs_rms = RunningMeanStd((62,))
    obs_rms.load_state_dict(ckpt["obs_rms_state"])
    return model, obs_rms, ckpt


def evaluate_frozen_policy(
    model: ActorCritic,
    obs_rms: RunningMeanStd,
    device: torch.device,
    condition_id: str,
    eval_seeds: list[int],
) -> tuple[list[dict[str, Any]], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Evaluate frozen deterministic policy + frozen obs_rms across paired perturbation seeds."""
    model.eval()
    env = SingleGaitEnv(condition_id=condition_id)
    rows: list[dict[str, Any]] = []

    saved_init_qpos24: np.ndarray | None = None
    saved_init_qvel23: np.ndarray | None = None
    saved_ctrl_134: np.ndarray | None = None

    for s_eval in eval_seeds:
        rng = np.random.default_rng(s_eval)
        obs = env.reset(rng=rng)

        if saved_init_qpos24 is None:
            q24 = np.concatenate([env.data.qpos[:7], env.data.qpos[env.hinge_qpos_adrs]])
            qv23 = env.data.qvel[env.iface.qvel_indices].copy()
            saved_init_qpos24 = q24
            saved_init_qvel23 = qv23
            ctrl_buf = np.zeros((TRANSIENT_CTRL_STEPS, env.act_dim), dtype=np.float64)

        ep_metrics: GaitEpisodeMetrics | None = None
        for step_idx in range(MAX_EPISODE_CTRL_STEPS):
            obs_norm = obs_rms.normalize(obs)
            act = model.act_deterministic(obs_norm, device)
            if s_eval == eval_seeds[0] and step_idx < TRANSIENT_CTRL_STEPS:
                ctrl_buf[step_idx] = ACTION_SCALE * act
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                ep_metrics = info["episode_metrics"]
                # If episode terminated before 134 steps, remaining open-loop controls stay 0.0
                break

        if s_eval == eval_seeds[0]:
            saved_ctrl_134 = ctrl_buf

        assert ep_metrics is not None
        row = {"eval_seed": s_eval, **dataclasses.asdict(ep_metrics)}
        rows.append(row)

    assert saved_init_qpos24 is not None and saved_init_qvel23 is not None and saved_ctrl_134 is not None
    return rows, (saved_init_qpos24, saved_init_qvel23, saved_ctrl_134)


def run_ppo(
    *,
    mode: str = "smoke",
    seed: int = 0,
    condition_id: str = "M1",
    num_envs: int = DEFAULT_NUM_ENVS,
    n_steps: int = DEFAULT_ROLLOUT_STEPS,
    n_workers: int | None = None,
    updates_override: int | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    is_smoke = mode == "smoke"
    total_updates = (
        updates_override
        if updates_override is not None
        else (SMOKE_BUDGET_UPDATES if is_smoke else FULL_BUDGET_UPDATES)
    )
    batch_size = num_envs * n_steps
    minibatch_size = 512
    update_epochs = 10
    lr_init = 3.0e-4
    lr_final = 3.0e-5
    gamma = 0.99
    gae_lambda = 0.95
    clip_coef = 0.20
    ent_coef = 0.005
    vf_coef = 0.5
    max_grad_norm = 0.5

    if n_workers is None:
        cpu_cnt = os.cpu_count() or 4
        n_workers = min(16, max(2, cpu_cnt))

    if out_dir is None:
        if is_smoke:
            out_dir = V01_DIR / "results" / f"p1_smoke_seed{seed}"
        else:
            out_dir = V01_DIR / "results" / f"p1_{condition_id}_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Empirical CPU parallel vs serial bit-exactness verification on the execution host
    t_bit0 = time.perf_counter()
    bit_check = verify_parallel_bit_exactness(
        condition_id=condition_id,
        num_envs=min(16, num_envs),
        n_workers=min(4, n_workers),
        n_ctrl_steps=100,
        base_seed=seed,
    )
    t_bit_elapsed = time.perf_counter() - t_bit0
    if not bit_check["bit_exact"]:
        raise RuntimeError(f"Parallel CPU bit-exactness check FAILED: {bit_check}")

    # 2. Spawn/fork CPU MuJoCo worker processes BEFORE initializing PyTorch CUDA context
    vec_env = ParallelGaitVecEnv(
        condition_id=condition_id,
        num_envs=num_envs,
        n_workers=n_workers,
        base_seed=seed * 10000 + 1,
        auto_reset=True,
    )

    # 3. Deterministic seeding (strictly fresh initialization)
    np.random.seed(seed)
    torch.manual_seed(seed)
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if use_cuda else "cpu")
    device_name = (
        torch.cuda.get_device_name(0) if device.type == "cuda" else f"CPU ({platform.processor() or platform.machine()})"
    )

    model = ActorCritic(obs_dim=62, act_dim=17, init_log_std=-0.5).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr_init, eps=1.0e-5)
    obs_rms = RunningMeanStd((62,), clip=10.0)

    # Rollout buffers
    obs_buf = torch.zeros((n_steps, num_envs, 62), dtype=torch.float32, device=device)
    act_buf = torch.zeros((n_steps, num_envs, 17), dtype=torch.float32, device=device)
    logp_buf = torch.zeros((n_steps, num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((n_steps, num_envs), dtype=torch.float32, device=device)
    done_buf = torch.zeros((n_steps, num_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((n_steps, num_envs), dtype=torch.float32, device=device)

    completed_episodes: list[GaitEpisodeMetrics] = []
    train_log_rows: list[dict[str, Any]] = []
    total_anomalies = 0
    total_warnings = 0

    try:
        raw_obs = vec_env.reset()
        obs_rms.update(raw_obs)
        next_obs = torch.as_tensor(obs_rms.normalize(raw_obs), dtype=torch.float32, device=device)
        next_done = torch.zeros(num_envs, dtype=torch.float32, device=device)

        t_train_start = time.perf_counter()

        for update in range(1, total_updates + 1):
            t_up0 = time.perf_counter()
            # Linear LR schedule anchored to FULL_BUDGET_UPDATES (1221)
            frac = max(0.0, 1.0 - (update - 1.0) / float(FULL_BUDGET_UPDATES))
            lr_now = lr_final + (lr_init - lr_final) * frac
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            step_vx_list: list[float] = []
            step_r_vel: list[float] = []
            step_r_alive: list[float] = []
            step_c_ctrl: list[float] = []
            step_c_rate: list[float] = []
            ep_start_idx = len(completed_episodes)

            model.eval()
            for step in range(n_steps):
                obs_buf[step] = next_obs
                done_buf[step] = next_done

                with torch.no_grad():
                    action, logprob, _, value = model.get_action_and_value(next_obs)
                    val_buf[step] = value
                act_buf[step] = action
                logp_buf[step] = logprob

                act_np = action.cpu().numpy().astype(np.float64)
                raw_next_obs, rewards_np, dones_np, truncs_np, infos = vec_env.step(act_np)

                # Bootstrap value at true terminal_obs when episode was time-limit truncated
                adj_rewards = rewards_np.copy()
                for env_i, (is_tr, inf) in enumerate(zip(truncs_np, infos)):
                    step_vx_list.append(float(inf["vx"]))
                    step_r_vel.append(float(inf["rew_vel"]))
                    step_r_alive.append(float(inf["rew_alive"]))
                    step_c_ctrl.append(float(inf["cost_ctrl"]))
                    step_c_rate.append(float(inf["cost_rate"]))
                    if inf["numerical_anomaly"]:
                        total_anomalies += 1
                    total_warnings += int(inf["mujoco_warnings"])

                    if is_tr and "terminal_obs" in inf:
                        t_obs_norm = obs_rms.normalize(inf["terminal_obs"])
                        with torch.no_grad():
                            v_term = float(
                                model.get_value(
                                    torch.as_tensor(t_obs_norm, dtype=torch.float32, device=device).unsqueeze(0)
                                ).item()
                            )
                        adj_rewards[env_i] += gamma * v_term

                    if "episode_metrics" in inf:
                        completed_episodes.append(inf["episode_metrics"])

                rew_buf[step] = torch.as_tensor(adj_rewards, dtype=torch.float32, device=device)
                obs_rms.update(raw_next_obs)
                next_obs = torch.as_tensor(obs_rms.normalize(raw_next_obs), dtype=torch.float32, device=device)
                next_done = torch.as_tensor(dones_np.astype(np.float32), dtype=torch.float32, device=device)

            # GAE calculation
            with torch.no_grad():
                next_value = model.get_value(next_obs)
                advantages = torch.zeros_like(rew_buf)
                lastgaelam = 0.0
                for t in reversed(range(n_steps)):
                    if t == n_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - done_buf[t + 1]
                        nextvalues = val_buf[t + 1]
                    delta = rew_buf[t] + gamma * nextvalues * nextnonterminal - val_buf[t]
                    advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
                returns = advantages + val_buf

            # PPO epoch updates
            b_obs = obs_buf.reshape((-1, 62))
            b_logp = logp_buf.reshape(-1)
            b_act = act_buf.reshape((-1, 17))
            b_adv = advantages.reshape(-1)
            b_ret = returns.reshape(-1)
            b_val = val_buf.reshape(-1)

            model.train()
            b_inds = np.arange(batch_size)
            pg_loss_val, v_loss_val, ent_val, approx_kl_val = 0.0, 0.0, 0.0, 0.0

            for _ in range(update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, minibatch_size):
                    mb_inds = b_inds[start : start + minibatch_size]
                    _, newlogprob, entropy, newvalue = model.get_action_and_value(
                        b_obs[mb_inds], b_act[mb_inds]
                    )
                    logratio = newlogprob - b_logp[mb_inds]
                    ratio = logratio.exp()

                    with torch.no_grad():
                        approx_kl_val = float(((ratio - 1.0) - logratio).mean().item())

                    mb_adv = b_adv[mb_inds]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1.0e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    v_loss_unclipped = (newvalue - b_ret[mb_inds]) ** 2
                    v_clipped = b_val[mb_inds] + torch.clamp(
                        newvalue - b_val[mb_inds], -clip_coef, clip_coef
                    )
                    v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - b_ret[mb_inds]) ** 2).mean()

                    entropy_loss = entropy.mean()
                    loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()

                    pg_loss_val = float(pg_loss.item())
                    v_loss_val = float(v_loss.item())
                    ent_val = float(entropy_loss.item())

            t_up_elapsed = time.perf_counter() - t_up0
            cum_elapsed = time.perf_counter() - t_train_start
            ctrl_steps_done = update * batch_size
            recent_eps = completed_episodes[ep_start_idx:]
            window_eps = completed_episodes[-50:] if completed_episodes else []

            row = {
                "update": update,
                "control_steps": ctrl_steps_done,
                "physics_steps": ctrl_steps_done * 15,
                "wall_elapsed_s": cum_elapsed,
                "update_time_s": t_up_elapsed,
                "update_ctrl_sps": batch_size / max(t_up_elapsed, 1e-9),
                "cumulative_ctrl_sps": ctrl_steps_done / max(cum_elapsed, 1e-9),
                "lr": lr_now,
                "episodes_finished_in_update": len(recent_eps),
                "mean_survival_s": float(np.mean([e.survival_time_s for e in window_eps])) if window_eps else math.nan,
                "mean_ep_vx_mps": float(np.mean([e.mean_vx_all_mps for e in window_eps])) if window_eps else math.nan,
                "step_mean_vx_mps": float(np.mean(step_vx_list)),
                "step_max_vx_mps": float(np.max(step_vx_list)),
                "step_mean_rew_total": float(
                    np.mean(step_r_vel) + np.mean(step_r_alive) - np.mean(step_c_ctrl) - np.mean(step_c_rate)
                ),
                "step_mean_rew_vel": float(np.mean(step_r_vel)),
                "step_mean_rew_alive": float(np.mean(step_r_alive)),
                "step_mean_cost_ctrl": float(np.mean(step_c_ctrl)),
                "step_mean_cost_rate": float(np.mean(step_c_rate)),
                "mean_left_td": float(np.mean([e.left_touchdowns for e in window_eps])) if window_eps else math.nan,
                "mean_right_td": float(np.mean([e.right_touchdowns for e in window_eps])) if window_eps else math.nan,
                "mean_alt_td": float(np.mean([e.alternating_touchdowns for e in window_eps])) if window_eps else math.nan,
                "mean_foot_slip_m": float(np.mean([e.total_foot_slip_m for e in window_eps])) if window_eps else math.nan,
                "mean_stance_s": float(np.mean([e.mean_stance_duration_s for e in window_eps])) if window_eps else math.nan,
                "pg_loss": pg_loss_val,
                "v_loss": v_loss_val,
                "entropy": ent_val,
                "approx_kl": approx_kl_val,
                "numerical_anomalies_cum": total_anomalies,
                "mujoco_warnings_cum": total_warnings,
            }
            train_log_rows.append(row)

            if is_smoke or update == 1 or update % 5 == 0 or update == total_updates:
                print(
                    f"[{mode} u={update:4d}/{total_updates}] steps={ctrl_steps_done:8d} "
                    f"sps={row['cumulative_ctrl_sps']:7.1f} surv={row['mean_survival_s']:.3f}s "
                    f"vx={row['step_mean_vx_mps']:+.3f}m/s r_vel={row['step_mean_rew_vel']:.4f} "
                    f"r_alive={row['step_mean_rew_alive']:.3f} slip={row['mean_foot_slip_m']:.3f}m",
                    flush=True,
                )

            if (not is_smoke) and (update % 60 == 0 or update == total_updates):
                save_atomic_checkpoint(
                    out_dir / f"ckpt_update_{update:04d}.pt",
                    model,
                    obs_rms,
                    update_idx=update,
                    control_steps=ctrl_steps_done,
                    seed=seed,
                    condition_id=condition_id,
                    is_smoke_only=False,
                )

        total_train_wall_s = time.perf_counter() - t_train_start
    finally:
        vec_env.close()

    # 3. Verify atomic checkpoint round-trip (weights + obs_rms) and immediately quarantine/clean smoke weights
    tmp_ckpt = out_dir / "_tmp_smoke_roundtrip.pt" if is_smoke else (out_dir / f"ckpt_update_{total_updates:04d}.pt")
    if is_smoke:
        save_atomic_checkpoint(
            tmp_ckpt,
            model,
            obs_rms,
            update_idx=total_updates,
            control_steps=total_updates * batch_size,
            seed=seed,
            condition_id=condition_id,
            is_smoke_only=True,
        )
    restored_model, restored_rms, _ = load_atomic_checkpoint(tmp_ckpt, device, allow_smoke=is_smoke)
    probe_obs = np.linspace(-0.2, 0.2, 62, dtype=np.float64)
    a_orig = model.act_deterministic(obs_rms.normalize(probe_obs), device)
    a_rest = restored_model.act_deterministic(restored_rms.normalize(probe_obs), device)
    ckpt_roundtrip_max_diff = float(np.max(np.abs(a_orig - a_rest)))

    # Verify full-mode guard blocks loading smoke checkpoint, then delete smoke checkpoint so it can NEVER be reused!
    smoke_guard_verified = False
    if is_smoke:
        try:
            _ = load_atomic_checkpoint(tmp_ckpt, device, allow_smoke=False)
        except RuntimeError:
            smoke_guard_verified = True
        tmp_ckpt.unlink(missing_ok=True)
    else:
        smoke_guard_verified = True

    # 4. Deterministic evaluation across eval seeds 100..109 & 134-step open-loop torque replay
    t_eval0 = time.perf_counter()
    eval_seeds = list(range(100, 110))
    eval_rows_m1, (q24_0, qv23_0, ctrl_134) = evaluate_frozen_policy(
        restored_model, restored_rms, device, condition_id, eval_seeds
    )
    replay_rows = run_open_loop_torque_replay(q24_0, qv23_0, ctrl_134)

    # Render verification MP4 on M1 (seed_eval=100)
    video_path = out_dir / f"{mode}_seed{seed}_{condition_id}_eval100.mp4"
    video_info = render_policy_video_mp4(
        condition_id,
        lambda ob: restored_model.act_deterministic(restored_rms.normalize(ob), device),
        video_path,
        seed_eval=100,
    )
    try:
        video_info["video_path"] = str(video_path.resolve().relative_to(V01_DIR.resolve()))
    except ValueError:
        video_info["video_path"] = video_path.name
    t_eval_elapsed = time.perf_counter() - t_eval0

    # Save structured logs
    df_train = pd.DataFrame(train_log_rows)
    df_eval = pd.DataFrame(eval_rows_m1)
    df_replay = pd.DataFrame(replay_rows)

    df_train.to_csv(out_dir / "training_log.csv", index=False)
    df_eval.to_csv(out_dir / "eval_episodes_M1.csv", index=False)
    df_replay.to_csv(out_dir / "openloop_replay_134steps.csv", index=False)

    total_ctrl_steps = total_updates * batch_size
    sustained_ctrl_sps = total_ctrl_steps / max(total_train_wall_s, 1e-9)

    summary = {
        "series_id": "gait-v01",
        "base_id": "B0",
        "mode": mode,
        "condition_id": condition_id,
        "seed": seed,
        "is_smoke_weights_deleted": is_smoke,
        "smoke_reuse_guard_verified": smoke_guard_verified,
        "checkpoint_roundtrip_max_action_diff": ckpt_roundtrip_max_diff,
        "host_platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "n_workers": n_workers,
        "num_envs": num_envs,
        "n_steps_per_env_per_update": n_steps,
        "device": str(device),
        "device_name": device_name,
        "parallel_bit_exactness": bit_check,
        "parallel_bit_check_time_s": t_bit_elapsed,
        "updates_completed": total_updates,
        "total_control_steps": total_ctrl_steps,
        "total_physics_steps": total_ctrl_steps * 15,
        "train_wall_time_s": total_train_wall_s,
        "eval_and_video_wall_time_s": t_eval_elapsed,
        "measured_ctrl_steps_per_sec": sustained_ctrl_sps,
        "measured_physics_steps_per_sec": sustained_ctrl_sps * 15.0,
        "total_episodes_completed_in_training": len(completed_episodes),
        "numerical_anomalies": total_anomalies,
        "mujoco_warnings": total_warnings,
        "eval_M1_10seeds_summary": {
            "gait_candidate_rate": float(df_eval["is_gait_candidate"].mean()),
            "mean_survival_time_s": float(df_eval["survival_time_s"].mean()),
            "std_survival_time_s": float(df_eval["survival_time_s"].std(ddof=0)),
            "mean_vx_all_mps": float(df_eval["mean_vx_all_mps"].mean()),
            "mean_vx_steady_mps": float(df_eval["mean_vx_steady_mps"].mean()),
            "mean_forward_distance_m": float(df_eval["forward_distance_m"].mean()),
            "mean_rew_total": float(df_eval["rew_total_sum"].mean()),
            "mean_rew_vel": float(df_eval["rew_vel_sum"].mean()),
            "mean_rew_alive": float(df_eval["rew_alive_sum"].mean()),
            "mean_cost_ctrl": float(df_eval["cost_ctrl_sum"].mean()),
            "mean_cost_rate": float(df_eval["cost_rate_sum"].mean()),
            "mean_left_touchdowns": float(df_eval["left_touchdowns"].mean()),
            "mean_right_touchdowns": float(df_eval["right_touchdowns"].mean()),
            "mean_alternating_touchdowns": float(df_eval["alternating_touchdowns"].mean()),
            "mean_left_stance_time_s": float(df_eval["left_stance_time_s"].mean()),
            "mean_right_stance_time_s": float(df_eval["right_stance_time_s"].mean()),
            "mean_total_foot_slip_m": float(df_eval["total_foot_slip_m"].mean()),
            "locomotion_modes": df_eval["locomotion_mode"].value_counts().to_dict(),
        },
        "openloop_replay_max_ctrl_diff": float(df_replay["max_ctrl_diff_vs_M1"].max()),
        "openloop_replay_max_torque_diff_nm": float(df_replay["max_actual_torque_diff_nm_vs_M1"].max()),
        "video": video_info,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="PPO trainer for gait-v01 B0 (smoke & full P1)")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--condition", type=str, default="M1")
    parser.add_argument("--num-envs", type=int, default=DEFAULT_NUM_ENVS)
    parser.add_argument("--n-steps", type=int, default=DEFAULT_ROLLOUT_STEPS)
    parser.add_argument("--n-workers", type=int, default=None)
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    summary = run_ppo(
        mode=args.mode,
        seed=args.seed,
        condition_id=args.condition,
        num_envs=args.num_envs,
        n_steps=args.n_steps,
        n_workers=args.n_workers,
        updates_override=args.updates,
        out_dir=args.out_dir,
    )
    print(
        f"[gait-v01 {summary['mode']}] DONE: {summary['total_control_steps']} ctrl steps "
        f"in {summary['train_wall_time_s']:.2f}s ({summary['measured_ctrl_steps_per_sec']:.1f} ctrl_steps/s) "
        f"on {summary['device_name']} (workers={summary['n_workers']})"
    )


if __name__ == "__main__":
    main()
