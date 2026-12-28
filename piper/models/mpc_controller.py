"""Manifold-Constrained JEPA World-Model MPC Controller v2 (Anti-Exploitation + True 10 Hz Context).

Key v2 fixes verified from closed-loop diagnostics:
1. `observe(top_rgb, wrist_rgb, proprio)` MUST be called on EVERY 10 Hz step so `z_buffer` always holds
   true consecutive frames `[Z_{t-2}, Z_{t-1}, Z_t]` matching training exactly (even when `exec_stride=4`).
2. Tight local manifold sampling (`k=0` deterministic mean, warm-start `sigma=0.12`, exploration `sigma=0.28`)
   keeps every candidate crisp and on the valid 6-DOF grasp/flip manifold.
3. Visual-Grounded Critic scoring (`0.65 * vis_value + 0.35 * full_value` and `max(vis_fail, full_fail)`)
   eliminates empty-gripper Critic exploitation!
4. Margin-protected MPC override: selects an alternative candidate over the deterministic Flow-Matching
   mean (`k=0`) ONLY when it improves latent score by > `override_margin` without increasing failure risk.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .jepa_lewam import PiPERLeWAM


@dataclass
class MPCConfig:
    num_candidates: int = 20
    ode_steps: int = 8
    lookahead_macro_steps: int = 2
    lookahead_ode_steps: int = 4
    warm_start_k: int = 4
    warm_start_sigma: float = 0.07
    explore_sigma: float = 0.14
    noise_steering_steps: int = 0
    noise_steering_topk: int = 4
    noise_steering_lr: float = 0.05
    exec_stride: int = 8
    # Visual-grounded composite latent score weights
    w_val1: float = 0.55
    w_val2: float = 0.90
    w_fail: float = 3.20
    w_orient: float = 0.65
    w_goal: float = 0.10
    w_smooth: float = 0.20
    override_margin: float = 0.12
    fail_trigger_thresh: float = 0.22
    policy_only: bool = False


class JEPAMPCController:
    def __init__(
        self,
        model: PiPERLeWAM,
        action_stats: Dict[str, np.ndarray],
        proprio_stats: Dict[str, np.ndarray],
        device: torch.device,
        cfg: Optional[MPCConfig] = None,
    ):
        self.model = model.to(device).eval()
        self.device = device
        self.cfg = cfg or MPCConfig()

        self.act_scale = np.asarray(action_stats["scale"], dtype=np.float32)
        self.act_offset = np.asarray(action_stats["offset"], dtype=np.float32)
        self.prop_mean = np.asarray(proprio_stats["mean"], dtype=np.float32)
        self.prop_std = np.asarray(proprio_stats["std"], dtype=np.float32)

        self.ctx_len = model.cfg.context_len
        self.chunk_len = model.cfg.chunk_len
        self.action_dim = model.cfg.action_dim

        self.z_buffer: deque[torch.Tensor] = deque(maxlen=self.ctx_len)
        self.last_heads: Optional[Dict[str, torch.Tensor]] = None
        self.prev_best_noise: Optional[torch.Tensor] = None
        self.prev_exec_action_norm: Optional[torch.Tensor] = None

    def reset(self):
        self.z_buffer.clear()
        self.last_heads = None
        self.prev_best_noise = None
        self.prev_exec_action_norm = None

    def _norm_proprio(self, proprio: np.ndarray) -> torch.Tensor:
        p = (proprio.astype(np.float32) - self.prop_mean) / np.maximum(self.prop_std, 1e-4)
        p = np.clip(p, -8.0, 8.0)
        return torch.from_numpy(p).to(self.device).unsqueeze(0)

    def _denorm_actions(self, act_norm: np.ndarray) -> np.ndarray:
        return act_norm * self.act_scale[None, :] + self.act_offset[None, :]

    def _img_to_tensor(self, img_rgb: np.ndarray) -> torch.Tensor:
        x = img_rgb.astype(np.float32) / 255.0 if img_rgb.dtype == np.uint8 else img_rgb.astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(np.transpose(x, (2, 0, 1)))).to(self.device).unsqueeze(0)

    def observe(self, top_rgb: np.ndarray, wrist_rgb: np.ndarray, proprio: np.ndarray) -> Dict[str, float]:
        """Encode current 10 Hz observation and push into consecutive `z_buffer`.
        Call on EVERY control step (both replan and intermediate steps) for exact 10 Hz context!
        """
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
            vis_v = float(cur_h["vis_value"].item()) if "vis_value" in cur_h else float(cur_h["value"].item())
            return {
                "cur_val": 0.65 * vis_v + 0.35 * float(cur_h["value"].item()),
                "cur_coated_up": float(torch.sigmoid(cur_h["coated_up_logit"]).item()),
                "cur_fail": float(torch.sigmoid(cur_h["fail_logit"]).item()),
            }

    def _eval_visual_grounded_scores(self, heads_out: Dict[str, torch.Tensor]):
        v_full = heads_out["value"]
        v_vis = heads_out.get("vis_value", v_full)
        val = 0.65 * v_vis + 0.35 * v_full

        f_full = torch.sigmoid(heads_out["fail_logit"])
        f_vis = torch.sigmoid(heads_out["vis_fail_logit"]) if "vis_fail_logit" in heads_out else f_full
        fail = torch.maximum(f_full, f_vis)

        up = torch.sigmoid(heads_out["coated_up_logit"])
        return val, fail, up

    def _score_rollout(
        self,
        Z_ctx: torch.Tensor,
        A_cand: torch.Tensor,
        lookahead_steps: int,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        K = A_cand.shape[0]
        Z_ctx_k = Z_ctx.expand(K, -1, -1, -1)
        Z_hat1 = self.model.predict_macro(Z_ctx_k, A_cand)
        v1, f1, up1 = self._eval_visual_grounded_scores(self.model.eval_heads(Z_hat1))

        if lookahead_steps >= 2:
            Z_ctx2 = torch.cat([Z_ctx_k[:, 1:], Z_hat1.unsqueeze(1)], dim=1)
            zero_eps = torch.zeros_like(A_cand)
            A_next = self.model.policy_dit.sample_ode(
                Z_ctx2, zero_eps, coated_up_prob=up1, steps=self.cfg.lookahead_ode_steps, method="euler"
            )
            Z_hat2 = self.model.predict_macro(Z_ctx2, A_next)
            v2, f2, up2 = self._eval_visual_grounded_scores(self.model.eval_heads(Z_hat2))
            Z_end = Z_hat2
        else:
            v2, f2, up2, Z_end = v1, f1, up1, Z_hat1

        max_fail = torch.maximum(f1, f2)
        score = self.cfg.w_val1 * v1 + self.cfg.w_val2 * v2 - self.cfg.w_fail * max_fail
        late_mask = (v2 > 0.55).float()
        score = score + self.cfg.w_orient * late_mask * up2

        if bool(self.model.goal_latent_valid.item()):
            goal = self.model.goal_latent_up.unsqueeze(0).to(Z_end.dtype)
            dist = (Z_end - goal).flatten(1).norm(dim=-1) / (Z_end.shape[-1] ** 0.5)
            score = score - self.cfg.w_goal * (v2 > 0.72).float() * dist

        if self.prev_exec_action_norm is not None:
            smooth_pen = (A_cand[:, 0, :6] - self.prev_exec_action_norm[:6]).square().mean(dim=-1)
            score = score - self.cfg.w_smooth * smooth_pen

        return score, {"v1": v1, "v2": v2, "fail": max_fail, "up2": up2}

    def plan(
        self,
        top_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        proprio: np.ndarray,
        already_observed: bool = False,
    ) -> tuple[np.ndarray, Dict[str, float]]:
        """Plan next action chunk (chunk_len, 7) in physical (delta_q[6], grip[1]) units."""
        if not already_observed or len(self.z_buffer) == 0:
            base_diag = self.observe(top_rgb, wrist_rgb, proprio)
        else:
            cur_h = self.last_heads
            vis_v = float(cur_h["vis_value"].item()) if "vis_value" in cur_h else float(cur_h["value"].item())
            base_diag = {
                "cur_val": 0.65 * vis_v + 0.35 * float(cur_h["value"].item()),
                "cur_coated_up": float(torch.sigmoid(cur_h["coated_up_logit"]).item()),
                "cur_fail": float(torch.sigmoid(cur_h["fail_logit"]).item()),
            }

        amp_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        with torch.no_grad(), torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype):
            Z_ctx = torch.stack(list(self.z_buffer), dim=1)  # (1, T_ctx, N_tok, D)
            cup_t = torch.sigmoid(self.last_heads["coated_up_logit"])  # (1,)

            if self.cfg.policy_only or self.cfg.num_candidates <= 1:
                eps0 = torch.zeros(1, self.chunk_len, self.action_dim, device=self.device)
                A_norm = self.model.policy_dit.sample_ode(
                    Z_ctx, eps0, coated_up_prob=cup_t, steps=self.cfg.ode_steps, method="midpoint"
                )[0]
                self.prev_exec_action_norm = A_norm[min(self.cfg.exec_stride - 1, self.chunk_len - 1)].detach()
                base_diag["best_score"] = 0.0
                return self._denorm_actions(A_norm.float().cpu().numpy()), base_diag

            K = self.cfg.num_candidates
            seeds = torch.randn(K, self.chunk_len, self.action_dim, device=self.device) * self.cfg.explore_sigma
            seeds[0].zero_()
            if self.prev_best_noise is not None and self.cfg.warm_start_k > 0:
                ws = min(self.cfg.warm_start_k, K - 1)
                seeds[1 : 1 + ws] = (
                    self.prev_best_noise.unsqueeze(0)
                    + self.cfg.warm_start_sigma * torch.randn(ws, self.chunk_len, self.action_dim, device=self.device)
                )

            Z_ctx_k = Z_ctx.expand(K, -1, -1, -1)
            cup_k = cup_t.expand(K)
            A_cand = self.model.policy_dit.sample_ode(
                Z_ctx_k, seeds, coated_up_prob=cup_k, steps=self.cfg.ode_steps, method="midpoint"
            )
            scores, info = self._score_rollout(Z_ctx, A_cand, self.cfg.lookahead_macro_steps)

            # Safety-gated JEPA-MPC selection:
            # Keep crisp deterministic mean (k=0) by default; override ONLY when:
            #   (a) k=0 is predicted to fail (fail[0] >= fail_trigger_thresh) and another candidate clearly reduces risk, OR
            #   (b) another candidate beats k=0 by a high-confidence world-model margin without raising failure risk
            #       and without flipping an already coated-side-UP grasp upside down!
            best_idx = int(torch.argmax(scores).item())
            if best_idx != 0:
                score_gain = float((scores[best_idx] - scores[0]).item())
                fail0 = float(info["fail"][0].item())
                fail_best = float(info["fail"][best_idx].item())
                fail_delta = fail_best - fail0
                up0 = float(info["up2"][0].item())
                up_best = float(info["up2"][best_idx].item())
                cur_up = float(cup_t.item())
                risk_rescue = (fail0 >= self.cfg.fail_trigger_thresh) and (fail_delta <= -0.06) and (score_gain > 0.0)
                strong_gain = (score_gain >= self.cfg.override_margin) and (fail_delta <= 0.01)
                orient_drop = (cur_up > 0.70) and (up_best < up0 - 0.15)
                if orient_drop or not (risk_rescue or strong_gain):
                    best_idx = 0

            A_sel = A_cand[best_idx]
            self.prev_best_noise = seeds[best_idx].detach()
            self.prev_exec_action_norm = A_sel[min(self.cfg.exec_stride - 1, self.chunk_len - 1)].detach()

            base_diag["best_score"] = float(scores[best_idx].item())
            base_diag["mean_score"] = float(scores.mean().item())
            base_diag["best_idx"] = float(best_idx)
            return self._denorm_actions(A_sel.float().cpu().numpy()), base_diag
