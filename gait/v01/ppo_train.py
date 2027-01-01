"""PPO Trainer, Atomic Normalizer Checkpointing, and P1 Smoke / Full Runner for gait-v01 (B0)."""

from __future__ import annotations

import argparse
import copy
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

from body_variants import (
    canonical_body_spec_json,
    normalize_body_spec,
    resolve_body_variant,
)
from foot_variants import (
    canonical_foot_spec_json,
    resolve_foot_variant,
    resolve_reward_config,
)
from gait_env import (
    ACTION_SCALE,
    GaitEpisodeMetrics,
    MAX_EPISODE_CTRL_STEPS,
    ParallelGaitVecEnv,
    SingleGaitEnv,
    TRANSIENT_CTRL_STEPS,
    build_body_condition_xml,
    render_policy_video_mp4,
    run_open_loop_torque_replay_detailed,
    verify_parallel_bit_exactness,
)
from generate_models import V01_DIR, load_config
from observables import ConditionInvariantInterface

FULL_BUDGET_UPDATES: int = 1221       # 1221 * 8192 = 10,002,432 control steps / seed
SMOKE_BUDGET_UPDATES: int = 25        # 25 * 8192 = 204,800 control steps
DEFAULT_NUM_ENVS: int = 64
DEFAULT_ROLLOUT_STEPS: int = 128      # 64 * 128 = 8,192 control steps / update

VALIDATION_SEEDS: tuple[int, ...] = (50, 51, 52, 53, 54)
FINAL_EVAL_SEEDS: tuple[int, ...] = tuple(range(100, 110))
FORBIDDEN_EVAL_SEEDS_IN_SELECTION: frozenset[int] = frozenset(range(100, 210))

STAGNATION_MIN_SURVIVAL_S: float = 6.0
STAGNATION_MAX_VX_MPS: float = 0.15
STAGNATION_MAX_REW_VEL: float = 0.02
STAGNATION_SUSTAINED_UPDATES: int = 200


def _safe_nanmean(values: list[float] | pd.Series | np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(np.mean(finite)) if finite.size > 0 else math.nan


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


DEFAULT_TRAIN_XML_GEN_SETTINGS: dict[str, Any] = {
    "timestep_s": 0.001,
    "chest_arm_contact": False,
    "glute_thigh_contact": False,
}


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
    body_variant_id: str | None = None,
    body_spec: dict[str, Any] | None = None,
    foot_variant_id: str | None = None,
    reward_id: str | None = None,
    flight_penalty_lambda: float | None = None,
    train_xml_sha256: str | None = None,
    train_xml_gen_settings: dict[str, Any] | None = None,
) -> None:
    resolved_vid, norm_spec = resolve_body_variant(body_spec, body_variant_id)
    resolved_fid, resolved_fspec = resolve_foot_variant(foot_variant_id)
    resolved_rid, resolved_lam, resolved_rspec = resolve_reward_config(reward_id, flight_penalty_lambda)
    gen_settings = dict(DEFAULT_TRAIN_XML_GEN_SETTINGS)
    if train_xml_gen_settings is not None:
        gen_settings.update(
            {
                "timestep_s": float(train_xml_gen_settings.get("timestep_s", gen_settings["timestep_s"])),
                "chest_arm_contact": bool(
                    train_xml_gen_settings.get("chest_arm_contact", gen_settings["chest_arm_contact"])
                ),
                "glute_thigh_contact": bool(
                    train_xml_gen_settings.get("glute_thigh_contact", gen_settings["glute_thigh_contact"])
                ),
            }
        )
    xml_str, _, _, computed_sha = build_body_condition_xml(
        condition_id,
        timestep_s=float(gen_settings["timestep_s"]),
        chest_arm_contact=bool(gen_settings["chest_arm_contact"]),
        glute_thigh_contact=bool(gen_settings["glute_thigh_contact"]),
        body_spec=norm_spec,
        body_variant_id=resolved_vid,
        foot_variant_id=resolved_fid,
        run_initial_check=bool(norm_spec) or (resolved_fid != "B0"),
    )
    if train_xml_sha256 is not None and str(train_xml_sha256) != computed_sha:
        raise ValueError(
            f"Provided train_xml_sha256 {train_xml_sha256} does not match generated training XML {computed_sha}"
        )

    import mujoco as _mj

    _m = _mj.MjModel.from_xml_string(xml_str)
    _iface = ConditionInvariantInterface.from_model(_m)
    obs_dim_expected = len(_iface.proprio_with_prev_act_names)
    act_dim_expected = len(_iface.actuator_names)
    state_dict_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    model_obs_dim = int(state_dict_cpu["critic.0.weight"].shape[1])
    model_act_dim = int(state_dict_cpu["actor_logstd"].shape[1])
    if model_obs_dim != obs_dim_expected or model_act_dim != act_dim_expected:
        raise ValueError(
            f"Model dimension ({model_obs_dim}, {model_act_dim}) does not match "
            f"{resolved_fid} interface ({obs_dim_expected}, {act_dim_expected})"
        )
    if tuple(obs_rms.mean.shape) != (obs_dim_expected,):
        raise ValueError(f"obs_rms shape {obs_rms.mean.shape} does not match ({obs_dim_expected},)")

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "series_id": "gait-v01",
        "base_id": resolved_fid,
        "foot_variant_id": resolved_fid,
        "foot_spec": resolved_fspec,
        "reward_id": resolved_rid,
        "flight_penalty_lambda": resolved_lam,
        "reward_spec": resolved_rspec,
        "obs_dim": obs_dim_expected,
        "act_dim": act_dim_expected,
        "obs_names": list(_iface.proprio_with_prev_act_names),
        "actuator_names": list(_iface.actuator_names),
        "condition_id": str(condition_id),
        "train_condition": str(condition_id),
        "body_variant_id": resolved_vid,
        "body_spec": norm_spec,
        "body_provenance": "recorded",
        "train_xml_gen_settings": gen_settings,
        "train_xml_sha256": computed_sha,
        "seed": int(seed),
        "update_idx": int(update_idx),
        "control_steps": int(control_steps),
        "is_smoke_only_do_not_reuse": bool(is_smoke_only),
        "model_state_dict": state_dict_cpu,
        "obs_rms_state": obs_rms.state_dict(),
    }
    torch.save(payload, path)


def _infer_ckpt_obs_act_dims(ckpt_meta: dict[str, Any]) -> tuple[int, int]:
    if "obs_dim" in ckpt_meta and "act_dim" in ckpt_meta:
        return int(ckpt_meta["obs_dim"]), int(ckpt_meta["act_dim"])
    sd = ckpt_meta.get("model_state_dict", {})
    if "critic.0.weight" in sd and "actor_logstd" in sd:
        return int(sd["critic.0.weight"].shape[1]), int(sd["actor_logstd"].shape[1])
    return 62, 17


def extract_checkpoint_body_metadata(
    ckpt_meta: dict[str, Any],
    *,
    cfg: dict[str, Any] | None = None,
    verify_train_xml: bool = True,
) -> dict[str, Any]:
    """Extract immutable training body/foot/reward provenance from a checkpoint without mutating ckpt_meta.

    Legacy checkpoints lacking body keys are explicitly marked 'legacy_unrecorded_assumed_B0'
    and treated as conventional B0 ('baseline', {}, foot_variant_id='B0', reward_id='R0').
    Recorded checkpoints verify train_xml_sha256 strictly against the training M-condition,
    foot_variant_id, and training XML generation settings.
    """
    body_keys = ("body_variant_id", "body_spec", "train_xml_sha256", "body_provenance")
    has_any_body_key = any(k in ckpt_meta for k in body_keys)
    train_cond = str(ckpt_meta.get("train_condition", ckpt_meta.get("condition_id", "M1")))
    obs_dim, act_dim = _infer_ckpt_obs_act_dims(ckpt_meta)

    raw_fid = ckpt_meta.get("foot_variant_id", "B0")
    resolved_fid, resolved_fspec = resolve_foot_variant(raw_fid)
    raw_rid = ckpt_meta.get("reward_id", "R0")
    raw_lam = ckpt_meta.get("flight_penalty_lambda", None)
    resolved_rid, resolved_lam, resolved_rspec = resolve_reward_config(
        raw_rid, raw_lam if raw_rid == "R1" else None
    )

    if not has_any_body_key:
        return {
            "train_body_variant_id": "baseline",
            "train_body_spec": {},
            "train_body_spec_json": "{}",
            "train_body_provenance": "legacy_unrecorded_assumed_B0",
            "train_foot_variant_id": "B0",
            "train_foot_spec": copy.deepcopy(resolved_fspec),
            "train_foot_spec_json": canonical_foot_spec_json("B0"),
            "train_reward_id": "R0",
            "train_flight_penalty_lambda": 0.0,
            "train_reward_spec": resolved_rspec,
            "train_obs_dim": obs_dim,
            "train_act_dim": act_dim,
            "train_condition": train_cond,
            "train_xml_gen_settings": dict(DEFAULT_TRAIN_XML_GEN_SETTINGS),
            "train_xml_sha256": None,
            "train_xml_sha256_verified": False,
        }

    for req_key in ("body_variant_id", "body_spec", "train_xml_sha256"):
        if req_key not in ckpt_meta:
            raise ValueError(f"Incomplete checkpoint body metadata: missing {req_key!r}")

    raw_vid = ckpt_meta["body_variant_id"]
    raw_spec = copy.deepcopy(ckpt_meta["body_spec"])
    resolved_vid, norm_spec = resolve_body_variant(raw_spec, raw_vid)
    recorded_sha = str(ckpt_meta["train_xml_sha256"])

    gen_settings = dict(DEFAULT_TRAIN_XML_GEN_SETTINGS)
    raw_gen = ckpt_meta.get("train_xml_gen_settings")
    if isinstance(raw_gen, dict):
        gen_settings.update(
            {
                "timestep_s": float(raw_gen.get("timestep_s", gen_settings["timestep_s"])),
                "chest_arm_contact": bool(raw_gen.get("chest_arm_contact", gen_settings["chest_arm_contact"])),
                "glute_thigh_contact": bool(raw_gen.get("glute_thigh_contact", gen_settings["glute_thigh_contact"])),
            }
        )

    verified = False
    if verify_train_xml:
        _, _, _, expected_sha = build_body_condition_xml(
            train_cond,
            cfg,
            timestep_s=float(gen_settings["timestep_s"]),
            chest_arm_contact=bool(gen_settings["chest_arm_contact"]),
            glute_thigh_contact=bool(gen_settings["glute_thigh_contact"]),
            body_spec=norm_spec,
            body_variant_id=resolved_vid,
            foot_variant_id=resolved_fid,
            run_initial_check=bool(norm_spec) or (resolved_fid != "B0"),
        )
        if expected_sha != recorded_sha:
            raise ValueError(
                f"Checkpoint train_xml_sha256 mismatch for train_condition={train_cond!r}, "
                f"body_variant_id={resolved_vid!r}, foot_variant_id={resolved_fid!r}: "
                f"recorded={recorded_sha}, recomputed={expected_sha}"
            )
        verified = True

    return {
        "train_body_variant_id": resolved_vid,
        "train_body_spec": norm_spec,
        "train_body_spec_json": canonical_body_spec_json(norm_spec),
        "train_body_provenance": str(ckpt_meta.get("body_provenance", "recorded")),
        "train_foot_variant_id": resolved_fid,
        "train_foot_spec": resolved_fspec,
        "train_foot_spec_json": canonical_foot_spec_json(resolved_fid),
        "train_reward_id": resolved_rid,
        "train_flight_penalty_lambda": resolved_lam,
        "train_reward_spec": resolved_rspec,
        "train_obs_dim": obs_dim,
        "train_act_dim": act_dim,
        "train_condition": train_cond,
        "train_xml_gen_settings": gen_settings,
        "train_xml_sha256": recorded_sha,
        "train_xml_sha256_verified": verified,
    }


def resolve_eval_body_context(
    ckpt_meta: dict[str, Any],
    *,
    requested_body_spec: dict[str, Any] | None = None,
    requested_body_variant_id: str | None = None,
    requested_foot_variant_id: str | None = None,
    allow_body_transfer: bool = False,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve evaluation body and foot variant under Strict (default) or Transfer (explicit opt-in) mode.

    - Strict (allow_body_transfer=False): auto-restores checkpoint body and foot variant when unspecified;
      rejects any mismatch against explicit requested_body_spec, requested_body_variant_id, or requested_foot_variant_id.
    - Transfer (allow_body_transfer=True): allows evaluating on a distinct target body/foot variant ONLY when
      observation and action dimensions match (cross-dimension 17<->21 zero-padding is unconditionally forbidden).
    """
    src = extract_checkpoint_body_metadata(ckpt_meta, cfg=cfg, verify_train_xml=True)
    has_explicit_body = (requested_body_spec is not None) or (requested_body_variant_id is not None)
    has_explicit_foot = requested_foot_variant_id is not None

    if has_explicit_foot:
        eval_fid, eval_fspec = resolve_foot_variant(requested_foot_variant_id)
    else:
        eval_fid = src["train_foot_variant_id"]
        eval_fspec = copy.deepcopy(src["train_foot_spec"])

    # Unconditional dimension guard: never zero-pad or truncate across 62/17 <-> 74/21
    if int(eval_fspec["obs_dim"]) != int(src["train_obs_dim"]) or int(eval_fspec["act_dim"]) != int(
        src["train_act_dim"]
    ):
        raise ValueError(
            f"Cross-dimension policy transfer is forbidden (no silent zero-padding): checkpoint was trained on "
            f"foot_variant_id={src['train_foot_variant_id']!r} (obs={src['train_obs_dim']}, act={src['train_act_dim']}), "
            f"cannot evaluate on foot_variant_id={eval_fid!r} (obs={eval_fspec['obs_dim']}, act={eval_fspec['act_dim']})."
        )

    if not allow_body_transfer:
        if has_explicit_foot and eval_fid != src["train_foot_variant_id"]:
            raise ValueError(
                f"Strict foot_variant_id mismatch: checkpoint has {src['train_foot_variant_id']!r}, "
                f"requested {eval_fid!r}. Enable Transfer mode explicitly for same-dimension foot transfer."
            )
        if not has_explicit_body:
            eval_vid = src["train_body_variant_id"]
            eval_spec = copy.deepcopy(src["train_body_spec"])
            eval_mode = "strict_matched" if has_explicit_foot else "strict_auto_restored"
        else:
            clean_req_id = requested_body_variant_id.strip() if isinstance(requested_body_variant_id, str) else None
            if requested_body_variant_id is not None and not clean_req_id:
                raise ValueError(f"Invalid requested_body_variant_id: {requested_body_variant_id!r}")

            if requested_body_spec is None and clean_req_id == src["train_body_variant_id"]:
                req_vid = src["train_body_variant_id"]
                req_spec = copy.deepcopy(src["train_body_spec"])
            else:
                req_vid, req_spec = resolve_body_variant(requested_body_spec, clean_req_id)

            spec_matches = req_spec == src["train_body_spec"]
            id_matches = (clean_req_id is None) or (req_vid == src["train_body_variant_id"])
            if not (spec_matches and id_matches):
                raise ValueError(
                    f"Strict body mismatch: checkpoint has body_variant_id={src['train_body_variant_id']!r} "
                    f"spec={src['train_body_spec']} (provenance={src['train_body_provenance']}), "
                    f"but requested body_variant_id={req_vid!r} spec={req_spec}. "
                    f"Omit explicit override to auto-restore or enable Transfer mode explicitly."
                )
            eval_vid, eval_spec = req_vid, req_spec
            eval_mode = "strict_matched"
    else:
        if not has_explicit_body:
            eval_vid = src["train_body_variant_id"]
            eval_spec = copy.deepcopy(src["train_body_spec"])
        else:
            eval_vid, eval_spec = resolve_body_variant(requested_body_spec, requested_body_variant_id)
        is_diff = (
            (eval_spec != src["train_body_spec"])
            or (eval_vid != src["train_body_variant_id"])
            or (eval_fid != src["train_foot_variant_id"])
        )
        eval_mode = "explicit_transfer" if is_diff else "explicit_transfer_same_body"

    return {
        **src,
        "eval_body_variant_id": eval_vid,
        "eval_body_spec": eval_spec,
        "eval_body_spec_json": canonical_body_spec_json(eval_spec),
        "eval_foot_variant_id": eval_fid,
        "eval_foot_spec": eval_fspec,
        "eval_foot_spec_json": canonical_foot_spec_json(eval_fid),
        "allow_body_transfer": bool(allow_body_transfer),
        "is_cross_body_transfer": bool(
            (eval_spec != src["train_body_spec"])
            or (eval_vid != src["train_body_variant_id"])
            or (eval_fid != src["train_foot_variant_id"])
        ),
        "body_eval_mode": eval_mode,
    }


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
    obs_dim, act_dim = _infer_ckpt_obs_act_dims(ckpt)
    model = ActorCritic(obs_dim=obs_dim, act_dim=act_dim).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    obs_rms = RunningMeanStd((obs_dim,))
    obs_rms.load_state_dict(ckpt["obs_rms_state"])
    return model, obs_rms, ckpt


def select_representative_checkpoint(
    checkpoint_paths: list[Path],
    device: torch.device,
    *,
    condition_id: str = "M1",
    val_seeds: tuple[int, ...] | list[int] = VALIDATION_SEEDS,
    body_spec: dict[str, Any] | None = None,
    body_variant_id: str | None = None,
    foot_variant_id: str | None = None,
) -> tuple[Path, pd.DataFrame, dict[str, Any]]:
    """Select the single representative checkpoint per training seed strictly on validation seeds 50..54."""
    val_seed_list = [int(s) for s in val_seeds]
    if not val_seed_list:
        raise ValueError("val_seeds must be non-empty.")
    overlap = FORBIDDEN_EVAL_SEEDS_IN_SELECTION.intersection(val_seed_list)
    if overlap:
        raise ValueError(
            f"Forbidden evaluation seeds {sorted(overlap)} passed to checkpoint selection! "
            "Checkpoint selection must use validation-only seeds (50..54)."
        )
    if not checkpoint_paths:
        raise ValueError("checkpoint_paths must contain at least one saved checkpoint.")

    sorted_paths = sorted(checkpoint_paths, key=lambda p: p.name)
    _, _, first_meta = load_atomic_checkpoint(sorted_paths[0], device, allow_smoke=False)
    body_ctx = resolve_eval_body_context(
        first_meta,
        requested_body_spec=body_spec,
        requested_body_variant_id=body_variant_id,
        requested_foot_variant_id=foot_variant_id,
        allow_body_transfer=False,
    )

    env = SingleGaitEnv(
        condition_id=condition_id,
        body_spec=body_ctx["eval_body_spec"],
        body_variant_id=body_ctx["eval_body_variant_id"],
        foot_variant_id=body_ctx["eval_foot_variant_id"],
        reward_id=body_ctx["train_reward_id"],
        flight_penalty_lambda=(
            body_ctx["train_flight_penalty_lambda"] if body_ctx["train_reward_id"] == "R1" else None
        ),
    )
    selection_rows: list[dict[str, Any]] = []
    best_key: tuple[int, float, float, int] | None = None
    best_path: Path | None = None
    best_row: dict[str, Any] | None = None

    for ckpt_path in sorted_paths:
        model, obs_rms, meta = load_atomic_checkpoint(ckpt_path, device, allow_smoke=False)
        ckpt_ctx = resolve_eval_body_context(
            meta,
            requested_body_spec=body_ctx["eval_body_spec"],
            requested_body_variant_id=body_ctx["eval_body_variant_id"],
            requested_foot_variant_id=body_ctx["eval_foot_variant_id"],
            allow_body_transfer=False,
        )
        upd = int(meta["update_idx"])
        c_steps = int(meta["control_steps"])

        ep_list: list[GaitEpisodeMetrics] = []
        for s_val in val_seed_list:
            obs = env.reset(rng=np.random.default_rng(s_val))
            ep_m: GaitEpisodeMetrics | None = None
            for _ in range(MAX_EPISODE_CTRL_STEPS):
                act = model.act_deterministic(obs_rms.normalize(obs), device)
                obs, _, term, trunc, info = env.step(act)
                if term or trunc:
                    ep_m = info["episode_metrics"]
                    break
            assert ep_m is not None
            ep_list.append(ep_m)

        passed = [e for e in ep_list if e.is_gait_candidate and math.isfinite(e.mean_vx_steady_mps)]
        n_pass = len(passed)
        mean_surv = float(np.mean([e.survival_time_s for e in ep_list]))
        pass_vx_err = (
            float(np.mean([abs(e.mean_vx_steady_mps - 1.0) for e in passed]))
            if n_pass > 0
            else math.nan
        )
        key = (
            n_pass,
            (-pass_vx_err) if n_pass > 0 else (-math.inf),
            mean_surv,
            upd,
        )

        row = {
            "checkpoint_file": ckpt_path.name,
            "update_idx": upd,
            "control_steps": c_steps,
            "body_variant_id": ckpt_ctx["eval_body_variant_id"],
            "body_spec_json": ckpt_ctx["eval_body_spec_json"],
            "foot_variant_id": ckpt_ctx["eval_foot_variant_id"],
            "reward_id": ckpt_ctx["train_reward_id"],
            "train_body_provenance": ckpt_ctx["train_body_provenance"],
            "val_seeds": ",".join(str(s) for s in val_seed_list),
            "val_n_episodes": len(ep_list),
            "val_gait_candidates": n_pass,
            "val_gait_pass_rate": n_pass / float(len(ep_list)),
            "val_passed_mean_abs_vx_err_mps": pass_vx_err,
            "val_mean_vx_steady_mps": _safe_nanmean([e.mean_vx_steady_mps for e in ep_list]),
            "val_mean_vx_all_mps": float(np.mean([e.mean_vx_all_mps for e in ep_list])),
            "val_mean_survival_s": mean_surv,
            "val_mean_rew_total": float(np.mean([e.rew_total_sum for e in ep_list])),
            "val_mean_foot_slip_m": float(np.mean([e.total_foot_slip_m for e in ep_list])),
            "val_mean_foot_center_trans_m": float(np.mean([e.total_foot_center_trans_m for e in ep_list])),
            "is_selected": False,
        }
        selection_rows.append(row)

        if best_key is None or key > best_key:
            best_key = key
            best_path = ckpt_path
            best_row = row

    assert best_path is not None and best_row is not None
    best_row["is_selected"] = True
    df_sel = pd.DataFrame(selection_rows)
    return best_path, df_sel, dict(best_row)


def evaluate_frozen_policy_and_extract_openloop(
    model: ActorCritic,
    obs_rms: RunningMeanStd,
    device: torch.device,
    condition_id: str,
    eval_seeds: list[int] | tuple[int, ...],
    *,
    prefer_steady_window: bool = True,
    body_spec: dict[str, Any] | None = None,
    body_variant_id: str | None = None,
    foot_variant_id: str | None = None,
    reward_id: str | None = None,
    flight_penalty_lambda: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate frozen deterministic policy + frozen obs_rms and extract 134-step open-loop torque segment."""
    model.eval()
    env = SingleGaitEnv(
        condition_id=condition_id,
        body_spec=body_spec,
        body_variant_id=body_variant_id,
        foot_variant_id=foot_variant_id,
        reward_id=reward_id,
        flight_penalty_lambda=flight_penalty_lambda,
    )
    rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []

    for s_eval in eval_seeds:
        rng = np.random.default_rng(int(s_eval))
        obs = env.reset(rng=rng)

        init_q24_t0 = np.concatenate([env.data.qpos[:7], env.data.qpos[env.hinge_qpos_adrs]])
        init_qv23_t0 = env.data.qvel[env.iface.qvel_indices].copy()
        ctrl_transient = np.zeros((TRANSIENT_CTRL_STEPS, env.act_dim), dtype=np.float64)

        steady_q24_t2010: np.ndarray | None = None
        steady_qv23_t2010: np.ndarray | None = None
        ctrl_steady = np.zeros((TRANSIENT_CTRL_STEPS, env.act_dim), dtype=np.float64)

        ep_metrics: GaitEpisodeMetrics | None = None
        steps_executed = 0

        for step_idx in range(MAX_EPISODE_CTRL_STEPS):
            if step_idx == TRANSIENT_CTRL_STEPS:
                steady_q24_t2010 = np.concatenate([env.data.qpos[:7], env.data.qpos[env.hinge_qpos_adrs]])
                steady_qv23_t2010 = env.data.qvel[env.iface.qvel_indices].copy()

            obs_norm = obs_rms.normalize(obs)
            act = model.act_deterministic(obs_norm, device)
            u_ctrl = ACTION_SCALE * act

            if step_idx < TRANSIENT_CTRL_STEPS:
                ctrl_transient[step_idx] = u_ctrl
            elif step_idx < 2 * TRANSIENT_CTRL_STEPS:
                ctrl_steady[step_idx - TRANSIENT_CTRL_STEPS] = u_ctrl

            obs, _, term, trunc, info = env.step(act)
            steps_executed = step_idx + 1
            if term or trunc:
                ep_metrics = info["episode_metrics"]
                break

        assert ep_metrics is not None
        rows.append({"eval_seed": int(s_eval), **dataclasses.asdict(ep_metrics)})

        candidates.append(
            {
                "eval_seed": int(s_eval),
                "metrics": ep_metrics,
                "steps_executed": steps_executed,
                "init_q24_t0": init_q24_t0,
                "init_qv23_t0": init_qv23_t0,
                "ctrl_transient": ctrl_transient,
                "steady_q24": steady_q24_t2010,
                "steady_qv23": steady_qv23_t2010,
                "ctrl_steady": ctrl_steady,
            }
        )

    assert candidates, "eval_seeds must not be empty"

    chosen: dict[str, Any] | None = None
    if prefer_steady_window:
        for c in candidates:
            if c["metrics"].is_gait_candidate and c["steady_q24"] is not None and c["steps_executed"] >= 2 * TRANSIENT_CTRL_STEPS:
                chosen = {
                    "base_init_qpos_24": c["steady_q24"],
                    "base_init_qvel_23": c["steady_qv23"],
                    "ctrl_sequence_134x17": c["ctrl_steady"],
                    "source_eval_seed": c["eval_seed"],
                    "source_window_type": "steady_gait_2.010_to_4.020s",
                    "source_t0_s": TRANSIENT_CTRL_STEPS * 0.015,
                    "recorded_nonzero_ctrl_steps": TRANSIENT_CTRL_STEPS,
                    "zero_pad_used": False,
                    "zero_pad_start_rel_s": math.nan,
                    "zero_pad_start_abs_s": math.nan,
                }
                break
        if chosen is None:
            for c in candidates:
                if c["steady_q24"] is not None and c["steps_executed"] >= 2 * TRANSIENT_CTRL_STEPS:
                    chosen = {
                        "base_init_qpos_24": c["steady_q24"],
                        "base_init_qvel_23": c["steady_qv23"],
                        "ctrl_sequence_134x17": c["ctrl_steady"],
                        "source_eval_seed": c["eval_seed"],
                        "source_window_type": "steady_unfallen_2.010_to_4.020s",
                        "source_t0_s": TRANSIENT_CTRL_STEPS * 0.015,
                        "recorded_nonzero_ctrl_steps": TRANSIENT_CTRL_STEPS,
                        "zero_pad_used": False,
                        "zero_pad_start_rel_s": math.nan,
                        "zero_pad_start_abs_s": math.nan,
                    }
                    break
        if chosen is None:
            steady_partial = [c for c in candidates if c["steady_q24"] is not None and c["steps_executed"] > TRANSIENT_CTRL_STEPS]
            if steady_partial:
                best_p = max(steady_partial, key=lambda x: x["steps_executed"])
                rec_steps = int(best_p["steps_executed"] - TRANSIENT_CTRL_STEPS)
                chosen = {
                    "base_init_qpos_24": best_p["steady_q24"],
                    "base_init_qvel_23": best_p["steady_qv23"],
                    "ctrl_sequence_134x17": best_p["ctrl_steady"],
                    "source_eval_seed": best_p["eval_seed"],
                    "source_window_type": "steady_partial_zero_padded",
                    "source_t0_s": TRANSIENT_CTRL_STEPS * 0.015,
                    "recorded_nonzero_ctrl_steps": rec_steps,
                    "zero_pad_used": True,
                    "zero_pad_start_rel_s": rec_steps * 0.015,
                    "zero_pad_start_abs_s": best_p["steps_executed"] * 0.015,
                }

    if chosen is None:
        c0 = candidates[0]
        rec_steps = min(int(c0["steps_executed"]), TRANSIENT_CTRL_STEPS)
        padded = rec_steps < TRANSIENT_CTRL_STEPS
        chosen = {
            "base_init_qpos_24": c0["init_q24_t0"],
            "base_init_qvel_23": c0["init_qv23_t0"],
            "ctrl_sequence_134x17": c0["ctrl_transient"],
            "source_eval_seed": c0["eval_seed"],
            "source_window_type": "transient_fallback_0.000_to_2.010s",
            "source_t0_s": 0.0,
            "recorded_nonzero_ctrl_steps": rec_steps,
            "zero_pad_used": padded,
            "zero_pad_start_rel_s": (rec_steps * 0.015) if padded else math.nan,
            "zero_pad_start_abs_s": (rec_steps * 0.015) if padded else math.nan,
        }

    return rows, chosen


def evaluate_frozen_policy(
    model: ActorCritic,
    obs_rms: RunningMeanStd,
    device: torch.device,
    condition_id: str,
    eval_seeds: list[int],
    *,
    body_spec: dict[str, Any] | None = None,
    body_variant_id: str | None = None,
    foot_variant_id: str | None = None,
    reward_id: str | None = None,
    flight_penalty_lambda: float | None = None,
) -> tuple[list[dict[str, Any]], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Backward-compatible wrapper returning (rows, (q_init, qv_init, ctrl_134))."""
    rows, seg = evaluate_frozen_policy_and_extract_openloop(
        model,
        obs_rms,
        device,
        condition_id,
        eval_seeds,
        prefer_steady_window=True,
        body_spec=body_spec,
        body_variant_id=body_variant_id,
        foot_variant_id=foot_variant_id,
        reward_id=reward_id,
        flight_penalty_lambda=flight_penalty_lambda,
    )
    return rows, (seg["base_init_qpos_24"], seg["base_init_qvel_23"], seg["ctrl_sequence_134x17"])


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
    skip_video: bool = False,
    halt_on_stagnation: bool = True,
    resume_auto: bool = False,
    body_spec: dict[str, Any] | None = None,
    body_variant_id: str | None = None,
    foot_variant_id: str | None = None,
    reward_id: str | None = None,
    flight_penalty_lambda: float | None = None,
) -> dict[str, Any]:
    is_smoke = mode == "smoke"
    resolved_vid, norm_spec = resolve_body_variant(body_spec, body_variant_id)
    resolved_fid, resolved_fspec = resolve_foot_variant(foot_variant_id)
    resolved_rid, resolved_lam, resolved_rspec = resolve_reward_config(reward_id, flight_penalty_lambda)
    obs_dim = int(resolved_fspec["obs_dim"])
    act_dim = int(resolved_fspec["act_dim"])

    _, _, _, train_xml_sha256 = build_body_condition_xml(
        condition_id,
        timestep_s=0.001,
        chest_arm_contact=False,
        glute_thigh_contact=False,
        body_spec=norm_spec,
        body_variant_id=resolved_vid,
        foot_variant_id=resolved_fid,
        run_initial_check=True,
    )

    total_updates = (
        updates_override
        if updates_override is not None
        else (SMOKE_BUDGET_UPDATES if is_smoke else FULL_BUDGET_UPDATES)
    )
    batch_size = num_envs * n_steps
    minibatch_size = min(512, batch_size)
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
        v_tag = "" if resolved_vid == "baseline" else f"_{resolved_vid}"
        f_tag = "" if resolved_fid == "B0" else f"_{resolved_fid}"
        r_tag = "" if resolved_rid == "R0" else f"_{resolved_rid}"
        if is_smoke:
            out_dir = V01_DIR / "results" / f"p1_smoke{v_tag}{f_tag}{r_tag}_seed{seed}"
        else:
            out_dir = V01_DIR / "results" / f"p1_{condition_id}{v_tag}{f_tag}{r_tag}_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Empirical CPU parallel vs serial bit-exactness verification on the execution host
    t_bit0 = time.perf_counter()
    bit_check = verify_parallel_bit_exactness(
        condition_id=condition_id,
        num_envs=min(16, num_envs),
        n_workers=min(4, n_workers),
        n_ctrl_steps=100,
        base_seed=seed,
        body_spec=norm_spec,
        body_variant_id=resolved_vid,
        foot_variant_id=resolved_fid,
        reward_id=resolved_rid,
        flight_penalty_lambda=resolved_lam if resolved_rid == "R1" else None,
    )
    t_bit_elapsed = time.perf_counter() - t_bit0
    if not bit_check["bit_exact"]:
        raise RuntimeError(f"Parallel CPU bit-exactness check FAILED: {bit_check}")

    # 2. Spawn/fork CPU MuJoCo worker processes BEFORE initializing PyTorch CUDA context
    resume_state_path = out_dir / "resume_trainer_state.pt"
    can_resume = (not is_smoke) and resume_auto and resume_state_path.exists()
    resume_data: dict[str, Any] | None = None
    if can_resume:
        resume_data = torch.load(resume_state_path, map_location="cpu", weights_only=False)
        if resume_data.get("is_smoke_only_do_not_reuse", False):
            raise RuntimeError("Refusing to resume from a smoke-marked state!")
        if int(resume_data["seed"]) != int(seed) or str(resume_data["condition_id"]) != str(condition_id):
            raise RuntimeError("Resume state seed/condition mismatch!")
        resolve_eval_body_context(
            resume_data,
            requested_body_spec=norm_spec,
            requested_body_variant_id=resolved_vid,
            requested_foot_variant_id=resolved_fid,
            allow_body_transfer=False,
        )

    env_base_seed = seed * 10000 + 1 + (int(resume_data["update_idx"]) * 100 if resume_data is not None else 0)
    vec_env = ParallelGaitVecEnv(
        condition_id=condition_id,
        num_envs=num_envs,
        n_workers=n_workers,
        base_seed=env_base_seed,
        auto_reset=True,
        body_spec=norm_spec,
        body_variant_id=resolved_vid,
        foot_variant_id=resolved_fid,
        reward_id=resolved_rid,
        flight_penalty_lambda=resolved_lam if resolved_rid == "R1" else None,
    )

    # 3. Deterministic seeding (strictly fresh initialization; NO reuse of smoke weights)
    np.random.seed(seed)
    torch.manual_seed(seed)
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if use_cuda else "cpu")
    device_name = (
        torch.cuda.get_device_name(0) if device.type == "cuda" else f"CPU ({platform.processor() or platform.machine()})"
    )

    model = ActorCritic(obs_dim=obs_dim, act_dim=act_dim, init_log_std=-0.5).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr_init, eps=1.0e-5)
    obs_rms = RunningMeanStd((obs_dim,), clip=10.0)

    # Rollout buffers
    obs_buf = torch.zeros((n_steps, num_envs, obs_dim), dtype=torch.float32, device=device)
    act_buf = torch.zeros((n_steps, num_envs, act_dim), dtype=torch.float32, device=device)
    logp_buf = torch.zeros((n_steps, num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((n_steps, num_envs), dtype=torch.float32, device=device)
    done_buf = torch.zeros((n_steps, num_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((n_steps, num_envs), dtype=torch.float32, device=device)

    completed_episodes: list[GaitEpisodeMetrics] = []
    train_log_rows: list[dict[str, Any]] = []
    saved_ckpt_paths: list[Path] = sorted(out_dir.glob("ckpt_update_*.pt")) if resume_data is not None else []
    total_anomalies = 0
    total_warnings = 0
    stagnation_streak = 0
    stagnation_triggered = False
    stagnation_trigger_update: int | None = None
    start_update = 1
    prior_wall_elapsed_s = 0.0
    prior_episodes_count = 0

    if resume_data is not None:
        model.load_state_dict(resume_data["model_state_dict"])
        optimizer.load_state_dict(resume_data["optimizer_state_dict"])
        obs_rms.load_state_dict(resume_data["obs_rms_state"])
        start_update = int(resume_data["update_idx"]) + 1
        prior_wall_elapsed_s = float(resume_data.get("wall_elapsed_s", 0.0))
        train_log_rows = list(resume_data.get("train_log_rows", []))
        stagnation_streak = int(resume_data.get("stagnation_streak", 0))
        total_anomalies = int(resume_data.get("total_anomalies", 0))
        total_warnings = int(resume_data.get("total_warnings", 0))
        prior_episodes_count = int(resume_data.get("total_episodes_completed", 0))
        if "np_rng_state" in resume_data:
            np.random.set_state(resume_data["np_rng_state"])
        if "torch_rng_state" in resume_data:
            torch.set_rng_state(resume_data["torch_rng_state"])
        print(
            f"[resume seed={seed}] Resuming cleanly from saved update {start_update - 1}/{total_updates} "
            f"(prior_wall={prior_wall_elapsed_s:.1f}s, saved_ckpts={len(saved_ckpt_paths)})",
            flush=True,
        )

    updates_executed = start_update - 1

    try:
        raw_obs = vec_env.reset()
        obs_rms.update(raw_obs)
        next_obs = torch.as_tensor(obs_rms.normalize(raw_obs), dtype=torch.float32, device=device)
        next_done = torch.zeros(num_envs, dtype=torch.float32, device=device)

        t_train_start = time.perf_counter()

        for update in range(start_update, total_updates + 1):
            t_up0 = time.perf_counter()
            frac = max(0.0, 1.0 - (update - 1.0) / float(FULL_BUDGET_UPDATES))
            lr_now = lr_final + (lr_init - lr_final) * frac
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            step_vx_list: list[float] = []
            step_r_vel: list[float] = []
            step_r_alive: list[float] = []
            step_c_ctrl: list[float] = []
            step_c_rate: list[float] = []
            step_c_flight: list[float] = []
            step_phi_low: list[float] = []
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

                adj_rewards = rewards_np.copy()
                for env_i, (is_tr, inf) in enumerate(zip(truncs_np, infos)):
                    step_vx_list.append(float(inf["vx"]))
                    step_r_vel.append(float(inf["rew_vel"]))
                    step_r_alive.append(float(inf["rew_alive"]))
                    step_c_ctrl.append(float(inf["cost_ctrl"]))
                    step_c_rate.append(float(inf["cost_rate"]))
                    step_c_flight.append(float(inf.get("cost_flight", 0.0)))
                    step_phi_low.append(float(inf.get("phi_low_load", 0.0)))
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

            b_obs = obs_buf.reshape((-1, obs_dim))
            b_logp = logp_buf.reshape(-1)
            b_act = act_buf.reshape((-1, act_dim))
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

            updates_executed = update
            t_up_elapsed = time.perf_counter() - t_up0
            cum_elapsed = prior_wall_elapsed_s + (time.perf_counter() - t_train_start)
            ctrl_steps_done = update * batch_size
            recent_eps = completed_episodes[ep_start_idx:]
            window_eps = completed_episodes[-50:] if completed_episodes else []

            mean_surv_now = float(np.mean([e.survival_time_s for e in window_eps])) if window_eps else math.nan
            step_mean_vx_now = float(np.mean(step_vx_list))
            step_mean_rvel_now = float(np.mean(step_r_vel))

            if (
                math.isfinite(mean_surv_now)
                and mean_surv_now > STAGNATION_MIN_SURVIVAL_S
                and step_mean_vx_now < STAGNATION_MAX_VX_MPS
                and step_mean_rvel_now < STAGNATION_MAX_REW_VEL
            ):
                stagnation_streak += 1
            else:
                stagnation_streak = 0

            if stagnation_streak >= STAGNATION_SUSTAINED_UPDATES and not stagnation_triggered:
                stagnation_triggered = True
                stagnation_trigger_update = update
                print(
                    f"[STAGNATION ALERT seed={seed} u={update}] Pre-registered standing local-optimum condition reached "
                    f"({stagnation_streak} consecutive updates with surv={mean_surv_now:.2f}s > 6.0s, "
                    f"vx={step_mean_vx_now:.4f}m/s < 0.15, r_vel={step_mean_rvel_now:.5f} < 0.02).",
                    flush=True,
                )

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
                "mean_survival_s": mean_surv_now,
                "mean_ep_vx_mps": float(np.mean([e.mean_vx_all_mps for e in window_eps])) if window_eps else math.nan,
                "mean_ep_vx_steady_mps": _safe_nanmean([e.mean_vx_steady_mps for e in window_eps]) if window_eps else math.nan,
                "step_mean_vx_mps": step_mean_vx_now,
                "step_max_vx_mps": float(np.max(step_vx_list)),
                "step_mean_rew_total": float(
                    step_mean_rvel_now
                    + np.mean(step_r_alive)
                    - np.mean(step_c_ctrl)
                    - np.mean(step_c_rate)
                    - np.mean(step_c_flight)
                ),
                "step_mean_rew_vel": step_mean_rvel_now,
                "step_mean_rew_alive": float(np.mean(step_r_alive)),
                "step_mean_cost_ctrl": float(np.mean(step_c_ctrl)),
                "step_mean_cost_rate": float(np.mean(step_c_rate)),
                "step_mean_cost_flight": float(np.mean(step_c_flight)),
                "step_mean_phi_low_load": float(np.mean(step_phi_low)),
                "mean_left_td": float(np.mean([e.left_touchdowns for e in window_eps])) if window_eps else math.nan,
                "mean_right_td": float(np.mean([e.right_touchdowns for e in window_eps])) if window_eps else math.nan,
                "mean_alt_td": float(np.mean([e.alternating_touchdowns for e in window_eps])) if window_eps else math.nan,
                "mean_foot_slip_m": float(np.mean([e.total_foot_slip_m for e in window_eps])) if window_eps else math.nan,
                "mean_foot_center_trans_m": float(np.mean([e.total_foot_center_trans_m for e in window_eps])) if window_eps else math.nan,
                "mean_stance_s": _safe_nanmean([e.mean_stance_duration_s for e in window_eps]) if window_eps else math.nan,
                "stagnation_streak_updates": stagnation_streak,
                "pg_loss": pg_loss_val,
                "v_loss": v_loss_val,
                "entropy": ent_val,
                "approx_kl": approx_kl_val,
                "numerical_anomalies_cum": total_anomalies,
                "mujoco_warnings_cum": total_warnings,
            }
            train_log_rows.append(row)

            if is_smoke or update == 1 or update % 5 == 0 or update == total_updates or stagnation_triggered:
                print(
                    f"[{mode} f={resolved_fid} r={resolved_rid} s={seed} u={update:4d}/{total_updates}] steps={ctrl_steps_done:8d} "
                    f"sps={row['cumulative_ctrl_sps']:7.1f} surv={row['mean_survival_s']:.3f}s "
                    f"vx={row['step_mean_vx_mps']:+.3f}m/s r_vel={row['step_mean_rew_vel']:.4f} "
                    f"r_alive={row['step_mean_rew_alive']:.3f} slip={row['mean_foot_slip_m']:.3f}m "
                    f"stag={stagnation_streak}",
                    flush=True,
                )

            if (not is_smoke) and (update % 60 == 0 or update == total_updates or (stagnation_triggered and halt_on_stagnation)):
                ckpt_p = out_dir / f"ckpt_update_{update:04d}.pt"
                save_atomic_checkpoint(
                    ckpt_p,
                    model,
                    obs_rms,
                    update_idx=update,
                    control_steps=ctrl_steps_done,
                    seed=seed,
                    condition_id=condition_id,
                    is_smoke_only=False,
                    body_variant_id=resolved_vid,
                    body_spec=norm_spec,
                    foot_variant_id=resolved_fid,
                    reward_id=resolved_rid,
                    flight_penalty_lambda=resolved_lam if resolved_rid == "R1" else None,
                    train_xml_sha256=train_xml_sha256,
                )
                if ckpt_p not in saved_ckpt_paths:
                    saved_ckpt_paths.append(ckpt_p)
                pd.DataFrame(train_log_rows).to_csv(out_dir / "training_log.csv", index=False)
                tmp_res = resume_state_path.with_suffix(".tmp")
                torch.save(
                    {
                        "series_id": "gait-v01",
                        "base_id": resolved_fid,
                        "foot_variant_id": resolved_fid,
                        "foot_spec": resolved_fspec,
                        "reward_id": resolved_rid,
                        "flight_penalty_lambda": resolved_lam,
                        "reward_spec": resolved_rspec,
                        "obs_dim": obs_dim,
                        "act_dim": act_dim,
                        "condition_id": condition_id,
                        "train_condition": condition_id,
                        "body_variant_id": resolved_vid,
                        "body_spec": norm_spec,
                        "body_provenance": "recorded",
                        "train_xml_gen_settings": dict(DEFAULT_TRAIN_XML_GEN_SETTINGS),
                        "train_xml_sha256": train_xml_sha256,
                        "seed": int(seed),
                        "is_smoke_only_do_not_reuse": False,
                        "update_idx": int(update),
                        "wall_elapsed_s": float(cum_elapsed),
                        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "optimizer_state_dict": optimizer.state_dict(),
                        "obs_rms_state": obs_rms.state_dict(),
                        "train_log_rows": train_log_rows,
                        "stagnation_streak": int(stagnation_streak),
                        "total_anomalies": int(total_anomalies),
                        "total_warnings": int(total_warnings),
                        "total_episodes_completed": int(prior_episodes_count + len(completed_episodes)),
                        "np_rng_state": np.random.get_state(),
                        "torch_rng_state": torch.get_rng_state(),
                    },
                    tmp_res,
                )
                tmp_res.replace(resume_state_path)
                print(f"[ckpt-saved s={seed} u={update:04d}]", flush=True)

            if (not is_smoke) and stagnation_triggered and halt_on_stagnation:
                break

        total_train_wall_s = prior_wall_elapsed_s + (time.perf_counter() - t_train_start)
    finally:
        vec_env.close()

    # 3. Verify atomic checkpoint round-trip (weights + obs_rms) and immediately quarantine/clean smoke weights
    last_ckpt = out_dir / "_tmp_smoke_roundtrip.pt" if is_smoke else saved_ckpt_paths[-1]
    if is_smoke:
        save_atomic_checkpoint(
            last_ckpt,
            model,
            obs_rms,
            update_idx=updates_executed,
            control_steps=updates_executed * batch_size,
            seed=seed,
            condition_id=condition_id,
            is_smoke_only=True,
            body_variant_id=resolved_vid,
            body_spec=norm_spec,
            foot_variant_id=resolved_fid,
            reward_id=resolved_rid,
            flight_penalty_lambda=resolved_lam if resolved_rid == "R1" else None,
            train_xml_sha256=train_xml_sha256,
        )
    restored_last_model, restored_last_rms, _ = load_atomic_checkpoint(last_ckpt, device, allow_smoke=is_smoke)
    probe_obs = np.linspace(-0.2, 0.2, obs_dim, dtype=np.float64)
    a_orig = model.act_deterministic(obs_rms.normalize(probe_obs), device)
    a_rest = restored_last_model.act_deterministic(restored_last_rms.normalize(probe_obs), device)
    ckpt_roundtrip_max_diff = float(np.max(np.abs(a_orig - a_rest)))

    smoke_guard_verified = False
    if is_smoke:
        try:
            _ = load_atomic_checkpoint(last_ckpt, device, allow_smoke=False)
        except RuntimeError:
            smoke_guard_verified = True
        last_ckpt.unlink(missing_ok=True)
    else:
        smoke_guard_verified = True

    # 4. Validation-only checkpoint selection (seed_val = 50..54; strictly NEVER touches 100..109)
    t_eval0 = time.perf_counter()
    selected_ckpt_summary: dict[str, Any]
    if is_smoke:
        eval_model, eval_rms = restored_last_model, restored_last_rms
        selected_ckpt_summary = {
            "selection_mode": "smoke_final_ephemeral",
            "selected_update_idx": updates_executed,
            "selected_control_steps": updates_executed * batch_size,
            "body_variant_id": resolved_vid,
            "body_spec": norm_spec,
            "foot_variant_id": resolved_fid,
            "reward_id": resolved_rid,
        }
    else:
        best_ckpt_path, df_val_sel, best_val_row = select_representative_checkpoint(
            saved_ckpt_paths,
            device,
            condition_id=condition_id,
            val_seeds=VALIDATION_SEEDS,
            body_spec=norm_spec,
            body_variant_id=resolved_vid,
            foot_variant_id=resolved_fid,
        )
        df_val_sel.to_csv(out_dir / "val_checkpoint_selection.csv", index=False)
        import shutil

        selected_canonical = out_dir / "selected_checkpoint.pt"
        if best_ckpt_path.resolve() != selected_canonical.resolve():
            shutil.copy2(best_ckpt_path, selected_canonical)
        eval_model, eval_rms, _ = load_atomic_checkpoint(selected_canonical, device, allow_smoke=False)
        selected_ckpt_summary = {
            "selection_mode": "validation_seeds_50_to_54_lexicographic",
            "selected_checkpoint_file": best_ckpt_path.name,
            "selected_update_idx": int(best_val_row["update_idx"]),
            "selected_control_steps": int(best_val_row["control_steps"]),
            "body_variant_id": resolved_vid,
            "body_spec": norm_spec,
            "foot_variant_id": resolved_fid,
            "reward_id": resolved_rid,
            "val_gait_candidates": int(best_val_row["val_gait_candidates"]),
            "val_gait_pass_rate": float(best_val_row["val_gait_pass_rate"]),
            "val_passed_mean_abs_vx_err_mps": float(best_val_row["val_passed_mean_abs_vx_err_mps"]),
            "val_mean_vx_steady_mps": float(best_val_row["val_mean_vx_steady_mps"]),
            "val_mean_survival_s": float(best_val_row["val_mean_survival_s"]),
        }
        print(
            f"[val-select seed={seed}] Chosen {best_ckpt_path.name} "
            f"(update={best_val_row['update_idx']}, val_pass={best_val_row['val_gait_candidates']}/5, "
            f"val_vx_steady={best_val_row['val_mean_vx_steady_mps']:.3f} m/s, "
            f"val_surv={best_val_row['val_mean_survival_s']:.3f} s)",
            flush=True,
        )

    # 5. Deterministic M1 evaluation across eval seeds 100..109 & steady-window 134-step open-loop replay
    eval_rows_m1, openloop_seg = evaluate_frozen_policy_and_extract_openloop(
        eval_model,
        eval_rms,
        device,
        condition_id,
        FINAL_EVAL_SEEDS,
        prefer_steady_window=(not is_smoke),
        body_spec=norm_spec,
        body_variant_id=resolved_vid,
        foot_variant_id=resolved_fid,
        reward_id=resolved_rid,
        flight_penalty_lambda=resolved_lam if resolved_rid == "R1" else None,
    )
    replay_detail = run_open_loop_torque_replay_detailed(
        openloop_seg["base_init_qpos_24"],
        openloop_seg["base_init_qvel_23"],
        openloop_seg["ctrl_sequence_134x17"],
        source_eval_seed=openloop_seg["source_eval_seed"],
        source_window_type=openloop_seg["source_window_type"],
        source_t0_s=openloop_seg["source_t0_s"],
        recorded_nonzero_ctrl_steps=openloop_seg["recorded_nonzero_ctrl_steps"],
        zero_pad_used=openloop_seg["zero_pad_used"],
        zero_pad_start_rel_s=openloop_seg["zero_pad_start_rel_s"],
        zero_pad_start_abs_s=openloop_seg["zero_pad_start_abs_s"],
        body_spec=norm_spec,
        body_variant_id=resolved_vid,
        foot_variant_id=resolved_fid,
    )

    video_info: dict[str, Any] | None = None
    if not skip_video:
        video_path = out_dir / f"{mode}_seed{seed}_{condition_id}_eval100.mp4"
        video_info = render_policy_video_mp4(
            condition_id,
            lambda ob: eval_model.act_deterministic(eval_rms.normalize(ob), device),
            video_path,
            seed_eval=100,
            body_spec=norm_spec,
            body_variant_id=resolved_vid,
            foot_variant_id=resolved_fid,
        )
        try:
            video_info["video_path"] = str(video_path.resolve().relative_to(V01_DIR.resolve()))
        except ValueError:
            video_info["video_path"] = video_path.name
    t_eval_elapsed = time.perf_counter() - t_eval0

    df_train = pd.DataFrame(train_log_rows)
    df_eval = pd.DataFrame(eval_rows_m1)
    df_replay = pd.DataFrame(replay_detail["condition_rows"])
    df_pelvis_ts = replay_detail["pelvis_timeseries_df"]

    df_train.to_csv(out_dir / "training_log.csv", index=False)
    df_eval.to_csv(out_dir / "eval_episodes_M1.csv", index=False)
    df_replay.to_csv(out_dir / "openloop_replay_134steps.csv", index=False)
    df_pelvis_ts.to_csv(out_dir / "openloop_pelvis_interaction_1ms.csv", index=False)

    total_ctrl_steps = updates_executed * batch_size
    sustained_ctrl_sps = total_ctrl_steps / max(total_train_wall_s, 1e-9)

    summary = {
        "series_id": "gait-v01",
        "base_id": resolved_fid,
        "foot_variant_id": resolved_fid,
        "foot_spec": resolved_fspec,
        "reward_id": resolved_rid,
        "flight_penalty_lambda": resolved_lam,
        "reward_spec": resolved_rspec,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "body_variant_id": resolved_vid,
        "body_spec": norm_spec,
        "train_xml_sha256": train_xml_sha256,
        "mode": mode,
        "condition_id": condition_id,
        "seed": seed,
        "is_smoke_weights_deleted": is_smoke,
        "smoke_reuse_guard_verified": smoke_guard_verified,
        "checkpoint_roundtrip_max_action_diff": ckpt_roundtrip_max_diff,
        "stagnation_monitor": {
            "triggered": stagnation_triggered,
            "trigger_update": stagnation_trigger_update,
            "final_streak_updates": stagnation_streak,
            "threshold_updates": STAGNATION_SUSTAINED_UPDATES,
        },
        "checkpoint_selection": selected_ckpt_summary,
        "host_platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "n_workers": n_workers,
        "num_envs": num_envs,
        "n_steps_per_env_per_update": n_steps,
        "device": str(device),
        "device_name": device_name,
        "parallel_bit_exactness": bit_check,
        "parallel_bit_check_time_s": t_bit_elapsed,
        "updates_completed": updates_executed,
        "target_updates": total_updates,
        "total_control_steps": total_ctrl_steps,
        "total_physics_steps": total_ctrl_steps * 15,
        "train_wall_time_s": total_train_wall_s,
        "eval_and_video_wall_time_s": t_eval_elapsed,
        "measured_ctrl_steps_per_sec": sustained_ctrl_sps,
        "measured_physics_steps_per_sec": sustained_ctrl_sps * 15.0,
        "total_episodes_completed_in_training": int(prior_episodes_count + len(completed_episodes)),
        "numerical_anomalies": total_anomalies,
        "mujoco_warnings": total_warnings,
        "eval_M1_10seeds_summary": {
            "gait_candidate_rate": float(df_eval["is_gait_candidate"].mean()),
            "n_steady_window_reached": int(df_eval["steady_window_reached"].sum()),
            "mean_survival_time_s": float(df_eval["survival_time_s"].mean()),
            "std_survival_time_s": float(df_eval["survival_time_s"].std(ddof=0)),
            "mean_vx_all_mps": float(df_eval["mean_vx_all_mps"].mean()),
            "mean_vx_steady_mps": _safe_nanmean(df_eval["mean_vx_steady_mps"]),
            "mean_forward_distance_m": float(df_eval["forward_distance_m"].mean()),
            "mean_rew_total": float(df_eval["rew_total_sum"].mean()),
            "mean_rew_vel": float(df_eval["rew_vel_sum"].mean()),
            "mean_rew_alive": float(df_eval["rew_alive_sum"].mean()),
            "mean_cost_ctrl": float(df_eval["cost_ctrl_sum"].mean()),
            "mean_cost_rate": float(df_eval["cost_rate_sum"].mean()),
            "mean_cost_flight": float(df_eval["cost_flight_sum"].mean()),
            "mean_phi_low_load": float(df_eval["mean_phi_low_load"].mean()),
            "mean_left_touchdowns": float(df_eval["left_touchdowns"].mean()),
            "mean_right_touchdowns": float(df_eval["right_touchdowns"].mean()),
            "mean_alternating_touchdowns": float(df_eval["alternating_touchdowns"].mean()),
            "mean_left_stance_time_s": float(df_eval["left_stance_time_s"].mean()),
            "mean_right_stance_time_s": float(df_eval["right_stance_time_s"].mean()),
            "mean_total_foot_center_trans_m": float(df_eval["total_foot_center_trans_m"].mean()),
            "mean_total_foot_slip_m": float(df_eval["total_foot_slip_m"].mean()),
            "locomotion_modes": df_eval["locomotion_mode"].value_counts().to_dict(),
        },
        "openloop_replay_max_ctrl_diff": float(df_replay["max_ctrl_diff_vs_M1"].max()),
        "openloop_replay_max_torque_diff_nm": float(df_replay["max_actual_torque_diff_nm_vs_M1"].max()),
        "openloop_interaction_summary": replay_detail["interaction_summary"],
        "video": video_info,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="PPO trainer for gait-v01 (B0/B1-L/S-A/B1, R0/R1)")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--condition", type=str, default="M1")
    parser.add_argument("--num-envs", type=int, default=DEFAULT_NUM_ENVS)
    parser.add_argument("--n-steps", type=int, default=DEFAULT_ROLLOUT_STEPS)
    parser.add_argument("--n-workers", type=int, default=None)
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--no-halt-on-stagnation", action="store_true")
    parser.add_argument("--resume-auto", action="store_true")
    parser.add_argument("--body-variant-id", type=str, default=None)
    parser.add_argument("--body-spec", type=json.loads, default=None)
    parser.add_argument("--foot-variant-id", type=str, default=None)
    parser.add_argument("--reward-id", type=str, default=None)
    parser.add_argument("--flight-penalty-lambda", type=float, default=None)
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
        skip_video=args.skip_video,
        halt_on_stagnation=(not args.no_halt_on_stagnation),
        resume_auto=args.resume_auto,
        body_spec=args.body_spec,
        body_variant_id=args.body_variant_id,
        foot_variant_id=args.foot_variant_id,
        reward_id=args.reward_id,
        flight_penalty_lambda=args.flight_penalty_lambda,
    )
    print(
        f"[gait-v01 {summary['mode']} foot={summary['foot_variant_id']} rew={summary['reward_id']} "
        f"body={summary['body_variant_id']} seed={summary['seed']}] DONE: "
        f"{summary['total_control_steps']} ctrl steps in {summary['train_wall_time_s']:.2f}s "
        f"({summary['measured_ctrl_steps_per_sec']:.1f} ctrl_steps/s) "
        f"on {summary['device_name']} (workers={summary['n_workers']})",
        flush=True,
    )


if __name__ == "__main__":
    main()

