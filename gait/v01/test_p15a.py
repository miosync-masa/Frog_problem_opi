"""Unit Test Suite for P1.5-A Foot Variants (B0, B1-L, S-A, B1), Inertial/FK Controls, and R0/R1 Rewards."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np
import torch

from body_variants import MODELS
from foot_variants import (
    B0_SINGLE_FOOT_INERTIA_KGM2,
    B0_SINGLE_FOOT_MASS_KG,
    FOOT_VARIANT_IDS,
    apply_foot_variant,
    check_foot_variant_xml,
    resolve_foot_variant,
    resolve_reward_config,
)
from gait_env import (
    ACTION_SCALE,
    MAX_EPISODE_CTRL_STEPS,
    SingleGaitEnv,
    build_body_condition_xml,
    verify_parallel_bit_exactness,
)
from observables import (
    PhysicsStepContactRecorder,
    compute_foot_vertical_grf_n,
    compute_torso_tilt_rad,
    compute_whole_body_com_and_locked_inertia,
)
from ppo_train import (
    ActorCritic,
    RunningMeanStd,
    load_atomic_checkpoint,
    resolve_eval_body_context,
    save_atomic_checkpoint,
)


class TestP15AFootAndReward(unittest.TestCase):
    def test_b0_r0_byte_and_trajectory_bit_identity(self) -> None:
        """B0/R0 must produce 0-byte XML diff and 0.0 float64 diff against bare P1 physics & reward."""
        for cid in ("M0", "M1", "M2", "M3", "M4", "M5"):
            raw_xml = (MODELS / f"{cid}.xml").read_text(encoding="utf-8")
            self.assertEqual(apply_foot_variant(raw_xml, "B0"), raw_xml)
            self.assertEqual(apply_foot_variant(raw_xml, None), raw_xml)
            built_xml, vid, spec, _ = build_body_condition_xml(cid, timestep_s=0.001, foot_variant_id="B0")
            self.assertEqual(built_xml, raw_xml)
            self.assertEqual(vid, "baseline")
            self.assertEqual(spec, {})

        for reserved in ("B2", "B1a", "B1b", "B1c", "B1d", "unknown_foot"):
            with self.assertRaises(ValueError):
                resolve_foot_variant(reserved)
        with self.assertRaises(ValueError):
            resolve_reward_config("R2")
        with self.assertRaises(ValueError):
            resolve_reward_config("R0", flight_penalty_lambda=0.5)

        # Bare reference rollout vs SingleGaitEnv("M1", foot_variant_id="B0", reward_id="R0")
        env = SingleGaitEnv("M1", foot_variant_id="B0", reward_id="R0")
        bare = SingleGaitEnv("M1")
        obs_env = env.reset(seed=202701)
        obs_bare = bare.reset(seed=202701)
        self.assertEqual(float(np.max(np.abs(obs_env - obs_bare))), 0.0)

        rng = np.random.default_rng(77)
        prev_act = np.zeros(17, dtype=np.float64)
        steps_bare = 0
        for k in range(60):
            act = rng.uniform(-1.0, 1.0, size=17)
            o1, r1, t1, tr1, _ = env.step(act)

            ac = np.clip(act, -1.0, 1.0)
            bare.data.ctrl[:] = ACTION_SCALE * ac
            c_before = bare.data.subtree_com[1, :2].copy()
            for _ in range(bare.frame_skip):
                mujoco.mj_step(bare.model, bare.data)
                mujoco.mj_kinematics(bare.model, bare.data)
                mujoco.mj_comPos(bare.model, bare.data)
            steps_bare += 1
            c_after = bare.data.subtree_com[1, :2]
            vx = float((c_after[0] - c_before[0]) / bare.dt_ctrl)
            vy = float((c_after[1] - c_before[1]) / bare.dt_ctrl)
            r_vel = 2.0 * math.exp(-(((vx - 1.0) ** 2) + 0.5 * (vy**2)) / (0.25**2))
            pz = float(bare.data.xpos[bare.pelvis_bid, 2])
            tilt = compute_torso_tilt_rad(bare.model, bare.data)
            tb = (pz < bare.fall_pelvis_z_thresh) or (tilt > bare.fall_tilt_rad_thresh)
            trb = (not tb) and (steps_bare >= MAX_EPISODE_CTRL_STEPS)
            r_alive = 0.0 if tb else 1.0
            c_ctrl = 0.05 * float(np.mean(ac**2))
            c_rate = 0.02 * float(np.mean((ac - prev_act) ** 2))
            rb = r_vel + r_alive - c_ctrl - c_rate
            prev_act = ac.copy()
            ob = bare.iface.extract_obs(bare.data, prev_action=prev_act)

            self.assertEqual(float(np.max(np.abs(o1 - ob))), 0.0)
            self.assertEqual(abs(r1 - rb), 0.0)
            self.assertEqual(float(np.max(np.abs(env.data.qpos - bare.data.qpos))), 0.0)
            self.assertEqual(float(np.max(np.abs(env.data.qvel - bare.data.qvel))), 0.0)
            self.assertEqual(t1, tb)
            self.assertEqual(tr1, trb)
            if t1 or tr1:
                env.reset(seed=900 + k)
                bare.reset(seed=900 + k)
                prev_act.fill(0.0)
                steps_bare = 0

    def test_four_variants_mass_inertia_control_and_neutral_fk(self) -> None:
        """All 4 variants match mass/CoM/locked-inertia to <1e-13; locked vs actuated neutral FK matches to 0.0."""
        m1_raw = (MODELS / "M1.xml").read_text(encoding="utf-8")
        models: dict[str, mujoco.MjModel] = {}
        datas: dict[str, mujoco.MjData] = {}

        for fid in FOOT_VARIANT_IDS:
            xml_f = apply_foot_variant(m1_raw, fid)
            rep = check_foot_variant_xml(xml_f, condition_id="M1", foot_variant_id=fid)
            self.assertTrue(rep["poses"]["grounded_touchdown_0deg"]["floor_contact_confirmed"])
            self.assertTrue(rep["poses"]["p1_grounded_reset"]["floor_contact_confirmed"])
            m = mujoco.MjModel.from_xml_string(xml_f)
            d = mujoco.MjData(m)
            mujoco.mj_resetData(m, d)
            mujoco.mj_forward(m, d)
            models[fid] = m
            datas[fid] = d

        ref_m, ref_d = models["B0"], datas["B0"]
        ref_tot_m, ref_com, ref_i = compute_whole_body_com_and_locked_inertia(ref_m, ref_d)

        for fid in FOOT_VARIANT_IDS:
            m, d = models[fid], datas[fid]
            tot_m, com, itot = compute_whole_body_com_and_locked_inertia(m, d)
            self.assertAlmostEqual(tot_m, ref_tot_m, places=13)
            self.assertLess(float(np.max(np.abs(com - ref_com))), 1.0e-14)
            self.assertLess(float(np.max(np.abs(itot - ref_i))), 1.0e-13)
            for side in ("left_foot", "right_foot"):
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, side)
                self.assertAlmostEqual(float(m.body_mass[bid]), B0_SINGLE_FOOT_MASS_KG, places=13)
                self.assertLess(float(np.max(np.abs(m.body_ipos[bid] - np.array([0.0, 0.0, 0.1])))), 1.0e-14)
                self.assertLess(
                    float(np.max(np.abs(m.body_inertia[bid] - np.full(3, B0_SINGLE_FOOT_INERTIA_KGM2)))),
                    1.0e-14,
                )

        # Forward kinematics at neutral pose (qpos0): B0 == S-A and B1-L == B1 to IEEE-754 machine precision (< 1e-15)
        for f_lock, f_act in (("B0", "S-A"), ("B1-L", "B1")):
            d_l, d_a = datas[f_lock], datas[f_act]
            self.assertLess(float(np.max(np.abs(d_l.xpos - d_a.xpos))), 1.0e-15)
            self.assertLess(float(np.max(np.abs(d_l.xmat - d_a.xmat))), 1.0e-15)
            self.assertLess(float(np.max(np.abs(d_l.geom_xpos - d_a.geom_xpos))), 1.0e-15)
            self.assertLess(float(np.max(np.abs(d_l.geom_xmat - d_a.geom_xmat))), 1.0e-15)
            self.assertLess(float(np.max(np.abs(d_l.site_xpos - d_a.site_xpos))), 1.0e-15)

        # Verify uncontrolled inertiafromgeom="auto" drift would occur if <inertial> were omitted
        xml_uncontrolled = apply_foot_variant(m1_raw, "B1-L", include_explicit_inertial=False)
        m_unc = mujoco.MjModel.from_xml_string(xml_uncontrolled)
        expected_box_mass = 0.220 * 0.090 * 0.040 * 1000.0  # 0.792 kg
        rf_bid = mujoco.mj_name2id(m_unc, mujoco.mjtObj.mjOBJ_BODY, "right_foot")
        self.assertAlmostEqual(float(m_unc.body_mass[rf_bid]), expected_box_mass, places=12)
        self.assertAlmostEqual(
            float(mujoco.mj_getTotalmass(m_unc)) - ref_tot_m,
            2.0 * (expected_box_mass - B0_SINGLE_FOOT_MASS_KG),
            places=12,
        )

    def test_r0_per_axis_scale_invariance_on_21_actuators(self) -> None:
        """On 21-actuator models (S-A, B1), base-17 cost scale stays 0.05/17 & 0.02/17 (no 17/21 discount)."""
        env_b1 = SingleGaitEnv("M1", foot_variant_id="B1", reward_id="R0")
        self.assertEqual(env_b1.obs_dim, 74)
        self.assertEqual(env_b1.act_dim, 21)
        env_b1.reset(seed=10)

        act1 = np.zeros(21, dtype=np.float64)
        act1[:17] = np.linspace(-0.8, 0.8, 17)
        # Zero ankle command -> total cost_ctrl must equal exact 17-axis mean formula
        _, _, _, _, inf1 = env_b1.step(act1)
        expected_b17_ctrl = 0.05 * float(np.mean(act1[:17] ** 2))
        self.assertAlmostEqual(inf1["cost_ctrl_base17"], expected_b17_ctrl, places=15)
        self.assertEqual(inf1["cost_ctrl_ankle4"], 0.0)
        self.assertAlmostEqual(inf1["cost_ctrl"], expected_b17_ctrl, places=15)

        act2 = act1.copy()
        act2[17:] = np.array([0.5, -0.25, -0.75, 1.0])
        _, _, _, _, inf2 = env_b1.step(act2)
        expected_a4_ctrl = (0.05 / 17.0) * float(np.sum(act2[17:] ** 2))
        expected_a4_rate = (0.02 / 17.0) * float(np.sum(act2[17:] ** 2))
        self.assertAlmostEqual(inf2["cost_ctrl_base17"], expected_b17_ctrl, places=15)
        self.assertAlmostEqual(inf2["cost_ctrl_ankle4"], expected_a4_ctrl, places=15)
        self.assertAlmostEqual(inf2["cost_ctrl"], expected_b17_ctrl + expected_a4_ctrl, places=15)
        self.assertEqual(inf2["cost_rate_base17"], 0.0)
        self.assertAlmostEqual(inf2["cost_rate_ankle4"], expected_a4_rate, places=15)

    def test_r0_vs_r1_identity_and_lambda_zero(self) -> None:
        """On identical state/action sequences, R0 - R1 == lambda * phi_t and R1(lambda=0) == R0."""
        for fid in ("B0", "B1"):
            e_r0 = SingleGaitEnv("M1", foot_variant_id=fid, reward_id="R0")
            e_r1_z = SingleGaitEnv("M1", foot_variant_id=fid, reward_id="R1", flight_penalty_lambda=0.0)
            e_r1_1 = SingleGaitEnv("M1", foot_variant_id=fid, reward_id="R1", flight_penalty_lambda=1.0)
            e_r1_h = SingleGaitEnv("M1", foot_variant_id=fid, reward_id="R1", flight_penalty_lambda=0.5)

            o0 = e_r0.reset(seed=42)
            oz = e_r1_z.reset(seed=42)
            o1 = e_r1_1.reset(seed=42)
            oh = e_r1_h.reset(seed=42)
            self.assertEqual(float(np.max(np.abs(o0 - oz))), 0.0)
            self.assertEqual(float(np.max(np.abs(o0 - o1))), 0.0)
            self.assertEqual(float(np.max(np.abs(o0 - oh))), 0.0)

            rng = np.random.default_rng(314)
            for _ in range(35):
                a = rng.uniform(-1.0, 1.0, size=e_r0.act_dim)
                o0, r0, t0, _, inf0 = e_r0.step(a)
                oz, rz, tz, _, infz = e_r1_z.step(a)
                o1, r1, t1, _, inf1 = e_r1_1.step(a)
                oh, rh, th, _, infh = e_r1_h.step(a)

                self.assertEqual(float(np.max(np.abs(o0 - oz))), 0.0)
                self.assertEqual(float(np.max(np.abs(o0 - o1))), 0.0)
                self.assertEqual(r0, rz)
                self.assertAlmostEqual(r0 - r1, 1.0 * inf1["phi_low_load"], places=15)
                self.assertAlmostEqual(r0 - rh, 0.5 * infh["phi_low_load"], places=15)
                self.assertEqual(inf0["phi_low_load"], inf1["phi_low_load"])
                self.assertEqual(t0, tz)
                self.assertEqual(t0, t1)
                self.assertEqual(t0, th)
                if t0:
                    break

    def test_r1_support_regimes_boundary_29_30_31ms_shortened_and_multipoint(self) -> None:
        """Test full support, single-leg support, full flight, 29/30/31 ms boundary spans, shortened steps, and multi-point flat contacts."""
        # 1. Full bilateral support (phi = 0.0) & Multi-point flat-sole contact (B1-L has 4 active corner contacts/foot)
        env_flat = SingleGaitEnv("M1", foot_variant_id="B1-L", reward_id="R1", flight_penalty_lambda=1.0)
        env_flat.reset(perturbation=(np.zeros(17), np.zeros(23)))
        # Settle upright flat on floor (knee = 0 deg) so all 4 corners of each box sole engage
        mujoco.mj_resetData(env_flat.model, env_flat.data)
        env_flat.data.qpos[2] = 1.293
        mujoco.mj_forward(env_flat.model, env_flat.data)
        env_flat._reset_episode_accumulators()
        _, _, _, _, inf_full = env_flat.step(np.zeros(17))
        self.assertEqual(inf_full["phi_low_load"], 0.0)
        self.assertEqual(inf_full["cost_flight"], 0.0)
        # Verify multiple contact points on flat foot did not overcount active_contact_steps (> 15)
        self.assertGreaterEqual(int(env_flat.data.ncon), 4)
        self.assertEqual(env_flat.contact_rec.active_contact_steps["left_foot_floor"], 15)
        self.assertEqual(env_flat.contact_rec.active_contact_steps["right_foot_floor"], 15)

        # 2. Single-leg support (right leg flexed into air, left leg bearing > 0.05 Mg -> phi = 0.0)
        env_single = SingleGaitEnv("M1", foot_variant_id="B1-L", reward_id="R1", flight_penalty_lambda=1.0)
        mujoco.mj_resetData(env_single.model, env_single.data)
        rk_jid = mujoco.mj_name2id(env_single.model, mujoco.mjtObj.mjOBJ_JOINT, "right_knee")
        env_single.data.qpos[env_single.model.jnt_qposadr[rk_jid]] = math.radians(-45.0)
        env_single.data.qpos[2] = 1.2925  # left sole firmly on floor, right sole ~120 mm airborne
        mujoco.mj_forward(env_single.model, env_single.data)
        env_single._reset_episode_accumulators()
        _, _, _, _, inf_single = env_single.step(np.zeros(17))
        grf_s = compute_foot_vertical_grf_n(env_single.model, env_single.data)
        self.assertGreater(grf_s["left"], 0.05 * env_single.total_weight_n)
        self.assertEqual(grf_s["right"], 0.0)
        self.assertEqual(inf_single["phi_low_load"], 0.0)
        self.assertEqual(inf_single["cost_flight"], 0.0)

        # 3. Full flight (root_z = 1.60 m -> phi = 1.0) & Shortened step (max_substeps_override = 6)
        env_air = SingleGaitEnv("M1", foot_variant_id="B0", reward_id="R1", flight_penalty_lambda=1.0)
        mujoco.mj_resetData(env_air.model, env_air.data)
        env_air.data.qpos[2] = 1.60
        mujoco.mj_forward(env_air.model, env_air.data)
        env_air._reset_episode_accumulators()
        _, _, _, _, inf_air = env_air.step(np.zeros(17))
        self.assertEqual(inf_air["executed_substeps"], 15)
        self.assertEqual(inf_air["phi_low_load"], 1.0)
        self.assertEqual(inf_air["cost_flight"], 1.0)

        _, _, _, _, inf_short = env_air.step(np.zeros(17), max_substeps_override=6)
        self.assertEqual(inf_short["executed_substeps"], 6)
        self.assertEqual(inf_short["low_load_substeps"], 6)
        self.assertEqual(inf_short["phi_low_load"], 1.0)

        # 4. Exact 29 ms / 30 ms / 31 ms bilateral low-load spans crossing two 15 ms control boundaries!
        # Across 3 consecutive 15 ms control steps (substeps 1..45), impose aerial state on:
        #   - 29 ms: substeps 8..36 (8 in step 1, 15 in step 2, 6 in step 3 -> total 29 ms < 30 ms!)
        #   - 30 ms: substeps 8..37 (8 in step 1, 15 in step 2, 7 in step 3 -> total 30 ms == 30 ms!)
        #   - 31 ms: substeps 8..38 (8 in step 1, 15 in step 2, 8 in step 3 -> total 31 ms > 30 ms!)
        for span_ms, expected_step3_low, expected_latch in ((29, 6, False), (30, 7, True), (31, 8, True)):
            e_b = SingleGaitEnv("M1", foot_variant_id="B0", reward_id="R1", flight_penalty_lambda=1.0)
            e_b0 = SingleGaitEnv("M1", foot_variant_id="B0", reward_id="R0")
            for ev in (e_b, e_b0):
                ev.model.opt.gravity[:] = np.array([0.0, 0.0, -9.81])
                mujoco.mj_resetData(ev.model, ev.data)
                ev.data.qpos[2] = 1.290  # firm bilateral stance (> 0.05 Mg)
                ev.data.qvel[:] = 0.0
                mujoco.mj_forward(ev.model, ev.data)
                ev._reset_episode_accumulators()

            # Pre-position state right before each substep via deterministic schedule callback
            # Note: substep_observer runs at END of substep k (1-indexed within episode), so setting qpos[2]
            # inside substep_observer prepares the exact state for substep k+1!
            start_air = 8   # substep 8..8+span_ms-1 inclusive
            end_air = 8 + span_ms - 1

            def _make_sched():
                counter = {"k": 0}

                def _cb(m: mujoco.MjModel, d: mujoco.MjData, _c: int) -> None:
                    counter["k"] += 1
                    next_k = counter["k"] + 1
                    if start_air <= next_k <= end_air:
                        d.qpos[2] = 1.60
                        d.qvel[:] = 0.0
                    else:
                        d.qpos[2] = 1.289
                        d.qvel[:] = 0.0
                    mujoco.mj_forward(m, d)

                return _cb

            cb1 = _make_sched()
            cb0 = _make_sched()
            phis: list[float] = []
            for _ in range(3):
                _, r_r1, _, _, inf_1 = e_b.step(np.zeros(17), substep_observer=cb1)
                _, r_r0, _, _, _ = e_b0.step(np.zeros(17), substep_observer=cb0)
                phis.append(inf_1["phi_low_load"])
                self.assertAlmostEqual(r_r0 - r_r1, inf_1["phi_low_load"], places=15)

            self.assertAlmostEqual(phis[0], 8.0 / 15.0, places=15)
            self.assertAlmostEqual(phis[1], 15.0 / 15.0, places=15)
            self.assertAlmostEqual(phis[2], expected_step3_low / 15.0, places=15)
            self.assertEqual(e_b.contact_rec.flight_steps_30ms_detected, expected_latch)

        # 5. Multi-geom foot body test (two separate heel + forefoot pad geoms on left_foot)
        multi_pad_xml = """
        <mujoco model="multi_pad_foot_test">
          <option timestep="0.001" gravity="0 0 -9.81"/>
          <worldbody>
            <geom name="floor" type="plane" size="5 5 0.1" condim="3"/>
            <body name="left_foot" pos="0 0 0.02">
              <joint name="tz" type="slide" axis="0 0 1"/>
              <geom name="left_heel_pad" type="box" size="0.03 0.04 0.02" pos="-0.05 0 0" mass="10"/>
              <geom name="left_fore_pad" type="box" size="0.04 0.04 0.02" pos="0.06 0 0" mass="10"/>
            </body>
            <body name="right_foot" pos="0 -0.3 0.5">
              <geom name="right_foot" type="sphere" size="0.05" mass="1"/>
            </body>
          </worldbody>
        </mujoco>
        """
        m_mp = mujoco.MjModel.from_xml_string(multi_pad_xml)
        d_mp = mujoco.MjData(m_mp)
        rec_mp = PhysicsStepContactRecorder.for_model(m_mp)
        for _ in range(35):
            mujoco.mj_step(m_mp, d_mp)
            rec_mp.record_current_physics_step(m_mp, d_mp)
        self.assertGreaterEqual(int(d_mp.ncon), 4)
        self.assertEqual(rec_mp.active_contact_steps["left_foot_floor"], 35)
        self.assertEqual(len(rec_mp.touchdown_events_s), 1)
        self.assertGreater(compute_foot_vertical_grf_n(m_mp, d_mp)["left"], 150.0)

    def test_cross_dimension_rejection_checkpoint_metadata_and_parallel_exactness(self) -> None:
        """17-act and 21-act policies must never silently zero-pad; parallel VecEnv must be bit-exact on B1/R1."""
        env_21 = SingleGaitEnv("M1", foot_variant_id="B1", reward_id="R1", flight_penalty_lambda=1.0)
        env_21.reset(seed=0)
        with self.assertRaises(ValueError):
            env_21.step(np.zeros(17))

        env_17 = SingleGaitEnv("M1", foot_variant_id="B1-L", reward_id="R0")
        env_17.reset(seed=0)
        with self.assertRaises(ValueError):
            env_17.step(np.zeros(21))

        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            # Save B0 (62/17) and B1 (74/21) checkpoints
            ckpt_b0 = tdir / "b0.pt"
            save_atomic_checkpoint(
                ckpt_b0,
                ActorCritic(62, 17),
                RunningMeanStd((62,)),
                update_idx=5,
                control_steps=40960,
                seed=0,
                condition_id="M1",
                is_smoke_only=False,
                foot_variant_id="B0",
                reward_id="R0",
            )
            ckpt_b1 = tdir / "b1_r1.pt"
            save_atomic_checkpoint(
                ckpt_b1,
                ActorCritic(74, 21),
                RunningMeanStd((74,)),
                update_idx=5,
                control_steps=40960,
                seed=0,
                condition_id="M1",
                is_smoke_only=False,
                foot_variant_id="B1",
                reward_id="R1",
                flight_penalty_lambda=1.0,
            )

            _, _, meta_b0 = load_atomic_checkpoint(ckpt_b0, device)
            m_b1, rms_b1, meta_b1 = load_atomic_checkpoint(ckpt_b1, device)
            self.assertEqual(meta_b1["foot_variant_id"], "B1")
            self.assertEqual(meta_b1["reward_id"], "R1")
            self.assertEqual(meta_b1["obs_dim"], 74)
            self.assertEqual(meta_b1["act_dim"], 21)
            self.assertEqual(rms_b1.mean.shape, (74,))
            self.assertEqual(m_b1.act_deterministic(np.zeros(74, dtype=np.float32), device).shape, (21,))

            # Unconditional cross-dimension rejection even when allow_body_transfer=True!
            with self.assertRaises(ValueError):
                resolve_eval_body_context(meta_b0, requested_foot_variant_id="B1", allow_body_transfer=True)
            with self.assertRaises(ValueError):
                resolve_eval_body_context(meta_b1, requested_foot_variant_id="B1-L", allow_body_transfer=True)

            # Same-dimension foot transfer (B0 -> B1-L) rejected in Strict, allowed in explicit Transfer
            with self.assertRaises(ValueError):
                resolve_eval_body_context(meta_b0, requested_foot_variant_id="B1-L", allow_body_transfer=False)
            ctx_tr = resolve_eval_body_context(meta_b0, requested_foot_variant_id="B1-L", allow_body_transfer=True)
            self.assertEqual(ctx_tr["train_foot_variant_id"], "B0")
            self.assertEqual(ctx_tr["eval_foot_variant_id"], "B1-L")
            self.assertEqual(ctx_tr["body_eval_mode"], "explicit_transfer")

        bit_b1 = verify_parallel_bit_exactness(
            condition_id="M1",
            num_envs=4,
            n_workers=2,
            n_ctrl_steps=20,
            base_seed=11,
            foot_variant_id="B1",
            reward_id="R1",
            flight_penalty_lambda=1.0,
        )
        self.assertTrue(bit_b1["bit_exact"])


if __name__ == "__main__":
    unittest.main()
