"""Manifold-Constrained JEPA World-Model MPC Controller for 30-DoF Shadow Hand (`AdroitHandRelocate-v1`).

Features:
- `observe(top_rgb, wrist_rgb, proprio)` encodes every control frame into `z_buffer` `[Z_{t-2}, Z_{t-1}, Z_t]`.
- Visual-grounded Critic scoring:
  * `val = 0.65 * vis_value + 0.35 * full_value`
  * `fail = max(vis_fail, full_fail)`
  * `grasp = sigmoid(grasped_logit)`
- 2-step macro imagination (`Z_hat1`, `Z_hat2`) across `K=20` manifold candidates:
  * `k=0` deterministic ODE mean
  * `warm_start_k=4` perturbed around previous best noise (`warm_start_sigma=0.07`)
  * remaining candidates sampled with `explore_sigma=0.14`
- Safety Gate: trusts `k=0` unless `fail[0] >= cfg.fail_trigger_thresh` (risk rescue) OR best candidate
  improves score by `>= cfg.override_margin` without increasing fail risk (`fail[k*] <= fail[0] + 0.03`)
  and without dropping an already-grasped ball!
- Supports `cfg.policy_only = True` cleanly (skips world model rollout, runs only `k=0` ODE).
- Clamps physical output actions strictly to `[-1.0, 1.0]`.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, Optional

import numpy as np
import torch

try:
    from configs.config import MPCConfig
except ImportError:
    from ..configs.config import MPCConfig

from .jepa_adroit import AdroitDINOJEPA


class AdroitJEPAMPCController:
    def __init__(
        self,
        model: AdroitDINOJEPA,
        action_stats: Optional[Dict[str, np.ndarray]],
        proprio_stats: Optional[Dict[str, np.ndarray]],
        device: torch.device,
        cfg: Optional[MPCConfig] = None,
    ):
        self.model = model.to(device).eval()
        self.device = device
        self.cfg = cfg or MPCConfig()

        self.ctx_len = model.cfg.context_len
        self.chunk_len = model.cfg.chunk_len
        self.action_dim = model.cfg.action_dim
        self.proprio_dim = model.cfg.proprio_dim

        if action_stats is None:
            self.act_scale = np.ones(self.action_dim, dtype=np.float32)
            self.act_offset = np.zeros(self.action_dim, dtype=np.float32)
        elif "scale" in action_stats and "offset" in action_stats:
            self.act_scale = np.asarray(action_stats["scale"], dtype=np.float32)
            self.act_offset = np.asarray(action_stats["offset"], dtype=np.float32)
        else:
            self.act_scale = np.asarray(action_stats.get("std", np.ones(self.action_dim)), dtype=np.float32)
            self.act_offset = np.asarray(action_stats.get("mean", np.zeros(self.action_dim)), dtype=np.float32)

        if proprio_stats is None:
            self.prop_mean = np.zeros(self.proprio_dim, dtype=np.float32)
            self.prop_std = np.ones(self.proprio_dim, dtype=np.float32)
        else:
            self.prop_mean = np.asarray(proprio_stats["mean"], dtype=np.float32)
            self.prop_std = np.asarray(proprio_stats["std"], dtype=np.float32)

        self.z_buffer: deque[torch.Tensor] = deque(maxlen=self.ctx_len)
        self.last_heads: Optional[Dict[str, torch.Tensor]] = None
        self.prev_best_noise: Optional[torch.Tensor] = None
        self.prev_exec_action_norm: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self.z_buffer.clear()
        self.last_heads = None
        self.prev_best_noise = None
        self.prev_exec_action_norm = None

    def _norm_proprio(self, proprio: np.ndarray) -> torch.Tensor:
        p = (np.asarray(proprio, dtype=np.float32) - self.prop_mean) / np.maximum(self.prop_std, 1e-4)
        p = np.clip(p, -8.0, 8.0)
        return torch.from_numpy(p).to(self.device).unsqueeze(0)

    def _denorm_actions(self, act_norm: np.ndarray) -> np.ndarray:
        phys = act_norm * self.act_scale[None, :] + self.act_offset[None, :]
        return np.clip(phys, -1.0, 1.0).astype(np.float32)

    def _img_to_tensor(self, img_rgb: np.ndarray) -> torch.Tensor:
        arr = np.asarray(img_rgb)
        if arr.dtype == np.uint8:
            x = arr.astype(np.float32) / 255.0
        else:
            x = arr.astype(np.float32)
        if x.ndim == 3 and x.shape[-1] == 3:
            x = np.transpose(x, (2, 0, 1))
        return torch.from_numpy(np.ascontiguousarray(x)).to(self.device).unsqueeze(0)

    def _diag_from_heads(self, cur_h: Dict[str, torch.Tensor]) -> Dict[str, float]:
        vis_v = float(cur_h["vis_value"].item())
        full_v = float(cur_h["value"].item())
        f_vis = float(torch.sigmoid(cur_h["vis_fail_logit"]).item())
        f_full = float(torch.sigmoid(cur_h["fail_logit"]).item())
        return {
            "cur_val": 0.65 * vis_v + 0.35 * full_v,
            "cur_grasped": float(torch.sigmoid(cur_h["grasped_logit"]).item()),
            "cur_fail": max(f_vis, f_full),
        }

    def observe(self, top_rgb: np.ndarray, wrist_rgb: np.ndarray, proprio: np.ndarray) -> Dict[str, float]:
        """Encode current observation and push into consecutive `z_buffer`."""
        top_t = self._img_to_tensor(top_rgb)
        wrist_t = self._img_to_tensor(wrist_rgb)
        prop_t = self._norm_proprio(proprio)
        amp_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        with torch.no_grad(), torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype):
            _, Z_t = self.model.encode_frame(top_t, wrist_t, prop_t)
            cur_h = self.model.eval_heads(Z_t)
            if len(self.z_buffer) == 0:
                for _ in range(self.ctx_len):
                    self.z_buffer.append(Z_t)
            else:
                self.z_buffer.append(Z_t)
            self.last_heads = cur_h
            return self._diag_from_heads(cur_h)

    def _eval_visual_grounded_scores(
        self, heads_out: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v_full = heads_out["value"].float()
        v_vis = heads_out.get("vis_value", v_full).float()
        val = 0.65 * v_vis + 0.35 * v_full

        f_full = torch.sigmoid(heads_out["fail_logit"].float())
        f_vis = (
            torch.sigmoid(heads_out["vis_fail_logit"].float())
            if "vis_fail_logit" in heads_out
            else f_full
        )
        fail = torch.maximum(f_vis, f_full)

        grasp = torch.sigmoid(heads_out["grasped_logit"].float())
        return val, fail, grasp

    def _score_rollout(
        self,
        Z_ctx: torch.Tensor,
        A_cand: torch.Tensor,
        lookahead_steps: int,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        K = A_cand.shape[0]
        Z_ctx_k = Z_ctx.expand(K, -1, -1, -1)
        Z_hat1 = self.model.predict_macro(Z_ctx_k, A_cand)
        v1, f1, g1 = self._eval_visual_grounded_scores(self.model.eval_heads(Z_hat1))

        if lookahead_steps >= 2:
            Z_ctx2 = torch.cat([Z_ctx_k[:, 1:], Z_hat1.unsqueeze(1)], dim=1)
            zero_eps = torch.zeros_like(A_cand)
            A_next = self.model.policy_dit.sample_ode(
                Z_ctx2,
                zero_eps,
                grasped_prob=g1,
                steps=self.cfg.lookahead_ode_steps,
                method="euler",
            )
            Z_hat2 = self.model.predict_macro(Z_ctx2, A_next)
            v2, f2, g2 = self._eval_visual_grounded_scores(self.model.eval_heads(Z_hat2))
            Z_end = Z_hat2
        else:
            v2, f2, g2, Z_end = v1, f1, g1, Z_hat1

        max_fail = torch.maximum(f1, f2)
        score = self.cfg.w_val1 * v1 + self.cfg.w_val2 * v2 - self.cfg.w_fail * max_fail
        score = score + self.cfg.w_grasp * (0.4 * g1 + 0.6 * g2)

        if bool(self.model.goal_latent_valid.item()):
            goal = self.model.goal_latent.unsqueeze(0).to(Z_end.dtype)
            dist = (Z_end.float() - goal.float()).flatten(1).norm(dim=-1) / (Z_end.shape[-1] ** 0.5)
            score = score - self.cfg.w_goal * (v2 > 0.65).float() * dist

        if self.prev_exec_action_norm is not None:
            prev = self.prev_exec_action_norm.float()
            a0 = A_cand[:, 0].float()
            wrist_pen = (a0[:, :6] - prev[:6]).square().mean(dim=-1)
            finger_pen = (a0[:, 6:] - prev[6:]).square().mean(dim=-1)
            smooth_pen = 0.55 * wrist_pen + 0.45 * finger_pen
            score = score - self.cfg.w_smooth * smooth_pen

        return score, {"v1": v1, "v2": v2, "fail": max_fail, "g1": g1, "g2": g2}

    def plan(
        self,
        top_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        proprio: np.ndarray,
        already_observed: bool = False,
    ) -> tuple[np.ndarray, Dict[str, float]]:
        """Plan next 30-DoF action chunk (16, 30) clamped to [-1.0, 1.0]."""
        if not already_observed or len(self.z_buffer) == 0 or self.last_heads is None:
            base_diag = self.observe(top_rgb, wrist_rgb, proprio)
        else:
            base_diag = self._diag_from_heads(self.last_heads)

        amp_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        with torch.no_grad(), torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype):
            Z_ctx = torch.stack(list(self.z_buffer), dim=1)  # (1, T_ctx, 102, D)
            grasp_t = torch.sigmoid(self.last_heads["grasped_logit"].float())  # (1,)

            if self.cfg.policy_only or self.cfg.num_candidates <= 1:
                eps0 = torch.zeros(1, self.chunk_len, self.action_dim, device=self.device)
                A_norm = self.model.policy_dit.sample_ode(
                    Z_ctx,
                    eps0,
                    grasped_prob=grasp_t,
                    steps=self.cfg.ode_steps,
                    method="midpoint",
                )[0]
                self.prev_exec_action_norm = A_norm[min(self.cfg.exec_stride - 1, self.chunk_len - 1)].detach()
                base_diag["best_score"] = 0.0
                base_diag["best_idx"] = 0.0
                base_diag["overridden"] = 0.0
                return self._denorm_actions(A_norm.float().cpu().numpy()), base_diag

            K = self.cfg.num_candidates
            seeds = torch.randn(K, self.chunk_len, self.action_dim, device=self.device) * self.cfg.explore_sigma
            seeds[0].zero_()
            if self.prev_best_noise is not None and self.cfg.warm_start_k > 0:
                ws = min(self.cfg.warm_start_k, K - 1)
                seeds[1 : 1 + ws] = (
                    self.prev_best_noise.unsqueeze(0)
                    + self.cfg.warm_start_sigma
                    * torch.randn(ws, self.chunk_len, self.action_dim, device=self.device)
                )

            A_cand = self.model.policy_dit.sample_ode(
                Z_ctx,
                seeds,
                grasped_prob=grasp_t,
                steps=self.cfg.ode_steps,
                method="midpoint",
            )
            scores, info = self._score_rollout(Z_ctx, A_cand, self.cfg.lookahead_macro_steps)

            # Safety Gate:
            # Trust k=0 deterministic mean unless:
            #   (a) fail[0] >= fail_trigger_thresh and candidate reduces risk (risk rescue), OR
            #   (b) best candidate improves score by >= override_margin without increasing fail risk
            #       (fail[k*] <= fail[0] + 0.03)
            # AND NEVER override to a candidate that drops an already-grasped ball!
            best_idx = int(torch.argmax(scores).item())
            fail0 = float(info["fail"][0].item())
            if best_idx != 0:
                score_gain = float((scores[best_idx] - scores[0]).item())
                fail_best = float(info["fail"][best_idx].item())
                fail_delta = fail_best - fail0
                g_min_0 = min(float(info["g1"][0].item()), float(info["g2"][0].item()))
                g_min_best = min(float(info["g1"][best_idx].item()), float(info["g2"][best_idx].item()))
                cur_grasp = float(grasp_t.item())

                risk_rescue = (fail0 >= self.cfg.fail_trigger_thresh) and (fail_delta <= 0.0) and (score_gain > 0.0)
                strong_gain = (score_gain >= self.cfg.override_margin) and (fail_delta <= 0.03)
                grasp_drop = (cur_grasp > 0.65) and (g_min_best < g_min_0 - 0.15)
                if grasp_drop or not (risk_rescue or strong_gain):
                    best_idx = 0

            A_sel = A_cand[best_idx]
            self.prev_best_noise = seeds[best_idx].detach()
            self.prev_exec_action_norm = A_sel[min(self.cfg.exec_stride - 1, self.chunk_len - 1)].detach()

            base_diag["best_score"] = float(scores[best_idx].item())
            base_diag["mean_score"] = float(scores.mean().item())
            base_diag["best_idx"] = float(best_idx)
            base_diag["overridden"] = 1.0 if best_idx != 0 else 0.0
            base_diag["fail0"] = fail0
            base_diag["fail_best"] = float(info["fail"][best_idx].item())
            return self._denorm_actions(A_sel.float().cpu().numpy()), base_diag
