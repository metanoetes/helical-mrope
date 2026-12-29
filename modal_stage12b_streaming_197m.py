"""Stage 12B (Est $0.55 H100): True End-to-End Continuously Evolving Streaming Decode Benchmark
on Real Trained `197M d_head=128` Weights (Zero Fixed-Position Replay, Apples-to-Apples 4D Layout!).

Fixes the 5D-stacked Inductor copy artifact discovered during forensic audit:
  - BOTH `base_2tier_dense` and `jac_evict` use the EXACT SAME 16-tuple of separate per-layer 4D
    contiguous buffers `(B, H_kv, L_cap, D)` for archive AND `(W=4, W=2)` rulers — zero 5D stacking,
    zero hidden Inductor full-cache copies!
  - Pre-warms 1 evolving frame at `pf` before timing `gf = 16` fresh continuously evolving frames
    (`1,024` freshly sampled tokens, live `(f, p)` coords, live EMA & clock updates, live vectorized
    GPU in-place physical KV compaction inside the timed frame loop!) so zero compilation spikes
    contaminate the measured frame latencies.
  - Logs `prefill_ms`, `total_gen_ms`, `e2e_total_ms`, `mean/p50/p95 ms/frame`, BOTH
    `prefill_peak_mb` and `decode_peak_mb` (`torch.cuda.max_memory_allocated()`), `allocated_kv_mb`,
    and BOTH KV ratios (`kv_ratio_vs_timed_2tier` and `kv_ratio_vs_4grp_dense`).

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage12b_streaming_197m.py
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage12b-streaming-197m"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

bench_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy>=1.26.0")
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)


def _build_act(states_seq: "Any", s_mean: "Any", s_std: "Any", dq3_std: "Any") -> "Any":
    import torch

    s = torch.nan_to_num(states_seq.float(), nan=0.0, posinf=0.0, neginf=0.0)
    q_prev = torch.cat([s[:, :1, :], s[:, :-1, :]], dim=1)
    dq = torch.cat([torch.zeros_like(s[:, :1, :]), s[:, 1:, :] - s[:, :-1, :]], dim=1)
    return torch.cat([((q_prev - s_mean) / s_std).clamp(-10.0, 10.0), (dq / dq3_std).clamp(-10.0, 10.0)], dim=-1)


def build_compiled_streaming_step(model: "Any", is_hel: bool):
    """Build a `torch.compile(dynamic=True, fullgraph=True)` 16-layer `T=1` streaming step with
    IDENTICAL 16-tuple 4D per-layer KV buffer layout for both baseline and Jacobian arms.

    CRITICAL SYSTEMS INVARIANT: Passing `(B, H, L_cap, D)` full contiguous buffers + 0-D GPU write
    index OR zero-copy 4D slice views `buf[:, :, :cur_len]` avoids PyTorch Inductor's 5D-stack
    contiguity materialization bug. Here we pass zero-copy 4D per-layer views `buf[:, :, :L]`
    (which are ALREADY contiguous along the last two dims `(L, D)` for `B=1` and stride-preserving
    for `B>1`!) and write the new `(k, v)` to constant slot `[-1:]` BEFORE `SDPA`.
    """
    import torch
    import torch.nn.functional as F
    from helical_mrope.mrope_gqa import _apply_rotary_interleaved

    n_L = len(model.blocks)

    if is_hel:
        has_jac = [model.blocks[li].attn.enable_jacobian for li in range(n_L)]

        @torch.compile(dynamic=True, fullgraph=True)
        def _step_hel(
            tok_in: torch.Tensor,
            act_in: torch.Tensor,
            h_p: torch.Tensor,
            w_p: torch.Tensor,
            pos_t: torch.Tensor,
            p_idx_t: torch.Tensor,
            thr_t: torch.Tensor,
            m_k_views: Tuple[torch.Tensor, ...],
            m_v_views: Tuple[torch.Tensor, ...],
            r0_k_views: Tuple[torch.Tensor, ...],
            r0_v_views: Tuple[torch.Tensor, ...],
            r1_k_views: Tuple[torch.Tensor, ...],
            r1_v_views: Tuple[torch.Tensor, ...],
            emas_all: torch.Tensor,   # (n_L, B, Hk, P, d_gate)
            clks_all: torch.Tensor,   # (n_L, B, Hk)
            taus_all: torch.Tensor,   # (n_L, 1, Hk)
            kaps_all: torch.Tensor,   # (n_L, 1, Hk)
            flrs_all: torch.Tensor,   # (n_L, 1, Hk)
            jacbs_all: torch.Tensor,  # (n_L, 1, Hk, 1)
            g_sums_all: torch.Tensor, # (n_L, B, Hk)
            keep_all: torch.Tensor,   # (n_L, B, 2, P) bool
        ) -> torch.Tensor:
            B = tok_in.shape[0]
            xt = model.tok_emb(tok_in).unsqueeze(1) + act_in
            for li in range(n_L):
                blk = model.blocks[li]
                h_in = blk.norm1(xt)
                attn = blk.attn
                G = attn.gqa_groups
                q_raw, k_raw, v_raw, u_tok = attn._project_qkvu(h_in)
                u_p = F.normalize(
                    u_tok.reshape(B, attn.n_kv_heads, attn.d_gate).float(),
                    p=2.0, dim=-1, eps=1e-8,
                )
                s_prev = emas_all[li].index_select(2, p_idx_t).squeeze(2)
                s_norm = torch.sqrt(s_prev.pow(2).sum(dim=-1) + 1e-6)
                nu_p = (1.0 - (u_p * s_prev).sum(dim=-1) / s_norm).clamp(min=0.0, max=2.0)
                gam = attn.max_gamma * torch.sigmoid(attn.gamma_logit.float()).view(1, attn.n_kv_heads, 1)
                new_ema = gam * s_prev + (1.0 - gam) * u_p
                emas_all[li].index_copy_(2, p_idx_t, new_ema.unsqueeze(2))

                rel_p = F.relu(nu_p - taus_all[li])
                g_sums_all[li].add_(rel_p)
                g_p = flrs_all[li] + (1.0 - flrs_all[li]) * torch.tanh(kaps_all[li] * rel_p)
                jb = (
                    jacbs_all[li] * torch.log(g_p.unsqueeze(-1).clamp(min=0.0) + attn.jacobian_eps_buf)
                    if has_jac[li]
                    else None
                )
                q_full, k_full, v_in, _ = attn._assemble_dekker_qk_and_rotate_v(
                    q_raw, k_raw, v_raw, clks_all[li].unsqueeze(-1), h_p, w_p,
                    token_positions=pos_t, key_jacobian_bias=jb,
                )
                keep_all[li].index_copy_(2, p_idx_t, (g_p[:, :2] > thr_t).unsqueeze(2))

                mk = m_k_views[li]
                mv = m_v_views[li]
                mk[:, :, -1:] = k_full[:, :2]
                mv[:, :, -1:] = v_in[:, :2]
                r0k = r0_k_views[li]
                r0v = r0_v_views[li]
                r0k[:, :, -1:] = k_full[:, 2:3]
                r0v[:, :, -1:] = v_in[:, 2:3]
                r1k = r1_k_views[li]
                r1v = r1_v_views[li]
                r1k[:, :, -1:] = k_full[:, 3:4]
                r1v[:, :, -1:] = v_in[:, 3:4]

                o_m = F.scaled_dot_product_attention(q_full[:, : 2 * G], mk, mv, is_causal=False, enable_gqa=True)
                o_r0 = F.scaled_dot_product_attention(q_full[:, 2 * G : 3 * G], r0k, r0v, is_causal=False, enable_gqa=True)
                o_r1 = F.scaled_dot_product_attention(q_full[:, 3 * G : 4 * G], r1k, r1v, is_causal=False, enable_gqa=True)
                ao = torch.cat([o_m, o_r0, o_r1], dim=1)
                xt = xt + attn.o_proj(ao.transpose(1, 2).contiguous().view(B, 1, attn.n_heads * attn.d_head))
                xt = xt + blk.mlp(blk.norm2(xt))
            return model.lm_head(model.final_norm(xt))[:, 0, :]

        return _step_hel

    @torch.compile(dynamic=True, fullgraph=True)
    def _step_base(
        tok_in: torch.Tensor,
        act_in: torch.Tensor,
        t_f: torch.Tensor,
        h_p: torch.Tensor,
        w_p: torch.Tensor,
        m_k_views: Tuple[torch.Tensor, ...],
        m_v_views: Tuple[torch.Tensor, ...],
        r0_k_views: Tuple[torch.Tensor, ...],
        r0_v_views: Tuple[torch.Tensor, ...],
        r1_k_views: Tuple[torch.Tensor, ...],
        r1_v_views: Tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        B = tok_in.shape[0]
        xt = model.tok_emb(tok_in).unsqueeze(1) + act_in
        for li in range(n_L):
            blk = model.blocks[li]
            h_in = blk.norm1(xt)
            attn = blk.attn
            G = attn.gqa_groups
            q_f, k_f, v_f = torch.split(attn.qkv(h_in), [attn.q_dim, attn.kv_dim, attn.kv_dim], dim=-1)
            q = attn.q_norm(q_f.reshape(B, 1, attn.n_heads, attn.d_head).transpose(1, 2))
            k = attn.k_norm(k_f.reshape(B, 1, attn.n_kv_heads, attn.d_head).transpose(1, 2))
            v = v_f.reshape(B, 1, attn.n_kv_heads, attn.d_head).transpose(1, 2)
            cos, sin = attn._compute_cos_sin(t_f, h_p, w_p, use_base_t=False)
            q = _apply_rotary_interleaved(q, cos, sin)
            k = _apply_rotary_interleaved(k, cos, sin)

            mk = m_k_views[li]
            mv = m_v_views[li]
            mk[:, :, -1:] = k[:, :2]
            mv[:, :, -1:] = v[:, :2]
            r0k = r0_k_views[li]
            r0v = r0_v_views[li]
            r0k[:, :, -1:] = k[:, 2:3]
            r0v[:, :, -1:] = v[:, 2:3]
            r1k = r1_k_views[li]
            r1v = r1_v_views[li]
            r1k[:, :, -1:] = k[:, 3:4]
            r1v[:, :, -1:] = v[:, 3:4]

            o_m = F.scaled_dot_product_attention(q[:, : 2 * G], mk, mv, is_causal=False, enable_gqa=True)
            o_r0 = F.scaled_dot_product_attention(q[:, 2 * G : 3 * G], r0k, r0v, is_causal=False, enable_gqa=True)
            o_r1 = F.scaled_dot_product_attention(q[:, 3 * G : 4 * G], r1k, r1v, is_causal=False, enable_gqa=True)
            ao = torch.cat([o_m, o_r0, o_r1], dim=1)
            xt = xt + attn.o_proj(ao.transpose(1, 2).contiguous().view(B, 1, attn.q_dim))
            xt = xt + blk.mlp(blk.norm2(xt))
        return model.lm_head(model.final_norm(xt))[:, 0, :]

    return _step_base


@app.function(
    image=bench_image,
    gpu="H100",
    timeout=3600,
    scaledown_window=2,
    single_use_containers=True,
    volumes={"/vol": vol},
)
def run_streaming_197m_bench(steps: int = 3500, gen_frames: int = 16) -> Dict[str, Any]:
    import sys

    import numpy as np
    import torch

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.video_wm import VideoWorldModel

    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    mgqa.USE_FLEX_ATTENTION = False
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    ckpt_dir = Path("/vol/droid_wm_197m_act_v1")
    out_vol = Path("/vol/stage12_results")
    out_vol.mkdir(parents=True, exist_ok=True)

    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_states = torch.load(data_dir / "states_f16.pt", map_location="cpu", weights_only=True)
    ns = index["norm_stats"]
    s_mean = torch.tensor(ns["state_mean"], dtype=torch.float32).view(1, 1, 8)
    s_std = torch.tensor(ns["state_std"], dtype=torch.float32).view(1, 1, 8)
    dq3_std = torch.tensor(ns["dq3_std"], dtype=torch.float32).view(1, 1, 8)

    val_160 = [e for e in index["episodes"] if e["is_val"] and e["length"] >= 160]
    perm = np.random.default_rng(2026).permutation(len(val_160))
    eps_pool = [val_160[int(i)] for i in perm[:64]]

    def _make_fresh_stream(B: int, pf: int, gf: int) -> Tuple[torch.Tensor, torch.Tensor]:
        need_f = pf + gf + 2
        t_rows, s_rows = [], []
        for bi in range(B):
            tk_parts, st_parts = [], []
            acc = 0
            cur_i = bi * 3
            while acc < need_f:
                e = eps_pool[cur_i % len(eps_pool)]
                tk_parts.append(all_tokens[e["offset"] : e["offset"] + e["length"]])
                st_parts.append(all_states[e["offset"] : e["offset"] + e["length"]])
                acc += int(e["length"])
                cur_i += 1
            t_rows.append(torch.cat(tk_parts, dim=0)[:pf].reshape(-1))
            s_rows.append(torch.cat(st_parts, dim=0)[:need_f])
        return (
            torch.stack(t_rows, dim=0).to(device=device, dtype=torch.long),
            _build_act(torch.stack(s_rows, dim=0), s_mean, s_std, dq3_std).to(device=device),
        )

    def _load_197m(arm: str) -> VideoWorldModel:
        sd = torch.load(ckpt_dir / f"{arm}_197m_act_s{steps}_seed42.pt", map_location="cpu", weights_only=False)["model"]
        dff = VideoWorldModel.infer_dff_from_state_dict(sd)
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=16, d_model=1024, n_heads=8, n_kv_heads=4,
            d_head=128, d_ff=dff, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
            ruler_window_frames=2, action_dim=16,
        )
        m.load_state_dict(sd)
        if arm.startswith("jacobian_"):
            m.set_jacobian_eps(1e-4)
        return m.to(device=device, dtype=torch.bfloat16).eval()

    @torch.no_grad()
    def _bench_compiled_live_streaming(
        model: VideoWorldModel, B: int, pf: int, gf: int, ev_thr: Optional[float],
        step_fn: Any, mark_dyn_on_first: bool,
    ) -> Dict[str, Any]:
        gc.collect()
        torch.cuda.empty_cache()
        pr, ab = _make_fresh_stream(B, pf, gf)
        P = 64
        H_p, W_p = 8, 8
        r_grid = torch.arange(H_p, device=device, dtype=torch.float32).repeat_interleave(W_p)
        c_grid = torch.arange(W_p, device=device, dtype=torch.float32).repeat(H_p)
        p_table = torch.arange(P, device=device, dtype=torch.long)
        gen_rng = torch.Generator(device=device).manual_seed(12777)

        is_hel = model.arm.startswith("jacobian_") or model.arm.startswith("helical_")
        n_L = len(model.blocks)
        thr_t = torch.tensor(float(ev_thr) if ev_thr is not None else -1.0, device=device, dtype=torch.float32)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        ev_p0, ev_p1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev_p0.record()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            last_lg, cache = model.prefill_compacted_cache(
                prompt_tokens=pr, prompt_frames=pf, grid_hw=(8, 8),
                evict_gate_threshold=ev_thr, evict_protect_recent_frames=0,
                prefill_chunk_frames=32, gen_frames_hint=gf + 1, action_cond=ab,
            )
        ev_p1.record()
        torch.cuda.synchronize()
        prefill_ms = float(ev_p0.elapsed_time(ev_p1))
        prefill_peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)

        act_emb_full = cache["act_emb_full"]
        r0_ks = [st["rulers"][0]["k"] for st in cache["layers"]]
        r0_vs = [st["rulers"][0]["v"] for st in cache["layers"]]
        r1_ks = [st["rulers"][1]["k"] for st in cache["layers"]]
        r1_vs = [st["rulers"][1]["v"] for st in cache["layers"]]
        r0_prev = int(cache["layers"][0]["rulers"][0]["n_prev_frames"])
        r1_prev = int(cache["layers"][0]["rulers"][1]["n_prev_frames"])
        r0_wf = int(cache["layers"][0]["rulers"][0]["w_frames"])
        r1_wf = int(cache["layers"][0]["rulers"][1]["w_frames"])

        if is_hel:
            m_ks: List[torch.Tensor] = []
            m_vs: List[torch.Tensor] = []
            m_base_l: List[int] = []
            m_caps: List[int] = []
            l_archs_all = torch.zeros((n_L, 2, B), device=device, dtype=torch.long)
            for li, st in enumerate(cache["layers"]):
                l_max = max(int(mg["L_max"]) for mg in st["mem_groups"])
                cap = l_max + (gf + 3) * P + 1
                D_h = int(st["mem_groups"][0]["k"].shape[-1])
                dt_k = st["mem_groups"][0]["k"].dtype
                kp, vp = VideoWorldModel._alloc_dekker_kv(B, 2, cap, D_h, device, dt_k)
                for hk, mg in enumerate(st["mem_groups"]):
                    lm = int(mg["L_max"])
                    if lm > 0:
                        kp[:, hk : hk + 1, :lm] = mg["k"][:, :, :lm]
                        vp[:, hk : hk + 1, :lm] = mg["v"][:, :, :lm]
                    l_archs_all[li, hk] = mg["L_arch_t"]
                m_ks.append(kp)
                m_vs.append(vp)
                m_base_l.append(l_max)
                m_caps.append(cap)
                st["mem_groups"] = []

            emas_all = torch.stack([st["ema"] for st in cache["layers"]], dim=0)
            clks_all = torch.stack([st["clock"] for st in cache["layers"]], dim=0)
            taus_all = torch.stack([st["tau"] for st in cache["layers"]], dim=0)
            kaps_all = torch.stack([st["kappa"] for st in cache["layers"]], dim=0)
            flrs_all = torch.stack([st["floors"] for st in cache["layers"]], dim=0)
            jacbs_all = torch.stack(
                [
                    st["jac_betas"] if st["jac_betas"] is not None else torch.zeros_like(st["tau"]).unsqueeze(-1)
                    for st in cache["layers"]
                ],
                dim=0,
            )
            g_sums_all = torch.zeros_like(clks_all)
            keep_all = torch.zeros((n_L, B, 2, P), device=device, dtype=torch.bool)
        else:
            # IDENTICAL 16-list of separate 4D `(B, 2, cap, 128)` tensors — zero 5D stacking!
            m_ks = [st["mem_k"] for st in cache["layers"]]
            m_vs = [st["mem_v"] for st in cache["layers"]]
            for st in cache["layers"]:
                st["mem_k"] = None
                st["mem_v"] = None

        del cache
        gc.collect()
        torch.cuda.empty_cache()

        probs = torch.softmax(last_lg.float() / 0.85, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1, generator=gen_rng).squeeze(-1)

        # Generate `gf + 1` continuously evolving frames:
        # Frame 0 (`f == pf`) is an untimed warmup frame (triggers 1-time compile/autotune at exact target `pf`),
        # and Frames `1..gf` (`pf+1 .. pf+gf`, 16 full frames = 1,024 freshly sampled tokens) are cleanly timed!
        frame_ms_list: List[float] = []
        did_mark = False
        warmup_frame_ms = 0.0
        for f_step in range(gf + 1):
            f = pf + f_step
            if f_step == 1:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
            ef0, ef1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ef0.record()
            t_f_t = torch.tensor([float(f)], device=device, dtype=torch.float32)
            if is_hel:
                g_sums_all.zero_()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for p in range(P):
                    pred_f = min(f + (1 if p == P - 1 else 0), act_emb_full.shape[1] - 1)
                    act_step = act_emb_full[:, pred_f : pred_f + 1, :]
                    h_t = r_grid[p : p + 1]
                    w_t = c_grid[p : p + 1]
                    r0_len = r0_prev * P + p + 1
                    r1_len = r1_prev * P + p + 1
                    r0_kv = tuple(r0_ks[li][:, :, :r0_len] for li in range(n_L))
                    r0_vv = tuple(r0_vs[li][:, :, :r0_len] for li in range(n_L))
                    r1_kv = tuple(r1_ks[li][:, :, :r1_len] for li in range(n_L))
                    r1_vv = tuple(r1_vs[li][:, :, :r1_len] for li in range(n_L))
                    if is_hel:
                        pos_t = torch.tensor([f * P + p], device=device, dtype=torch.long)
                        p_idx_t = p_table[p : p + 1]
                        mk_views = tuple(m_ks[li][:, :, : m_base_l[li] + p + 1] for li in range(n_L))
                        mv_views = tuple(m_vs[li][:, :, : m_base_l[li] + p + 1] for li in range(n_L))
                        if mark_dyn_on_first and not did_mark:
                            for t_m in mk_views + mv_views + r0_kv + r0_vv + r1_kv + r1_vv:
                                torch._dynamo.mark_dynamic(t_m, 2)
                            did_mark = True
                        last_lg = step_fn(
                            next_tok, act_step, h_t, w_t, pos_t, p_idx_t, thr_t,
                            mk_views, mv_views, r0_kv, r0_vv, r1_kv, r1_vv,
                            emas_all, clks_all, taus_all, kaps_all, flrs_all, jacbs_all,
                            g_sums_all, keep_all,
                        )
                    else:
                        m_len = f * P + p + 1
                        mk_views = tuple(m_ks[li][:, :, :m_len] for li in range(n_L))
                        mv_views = tuple(m_vs[li][:, :, :m_len] for li in range(n_L))
                        if mark_dyn_on_first and not did_mark:
                            for t_m in mk_views + mv_views + r0_kv + r0_vv + r1_kv + r1_vv:
                                torch._dynamo.mark_dynamic(t_m, 2)
                            did_mark = True
                        last_lg = step_fn(
                            next_tok, act_step, t_f_t, h_t, w_t,
                            mk_views, mv_views, r0_kv, r0_vv, r1_kv, r1_vv,
                        )
                    probs = torch.softmax(last_lg.float() / 0.85, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1, generator=gen_rng).squeeze(-1)

            # Frame boundary: rolling (W=4, W=2) ruler shift across all 16 layers
            keep_r0 = min(r0_prev + 1, r0_wf - 1)
            if keep_r0 > 0:
                tot_r0 = (r0_prev + 1) * P
                for li in range(n_L):
                    r0_ks[li][:, :, : keep_r0 * P] = r0_ks[li][:, :, tot_r0 - keep_r0 * P : tot_r0].clone()
                    r0_vs[li][:, :, : keep_r0 * P] = r0_vs[li][:, :, tot_r0 - keep_r0 * P : tot_r0].clone()
            r0_prev = keep_r0

            keep_r1 = min(r1_prev + 1, r1_wf - 1)
            if keep_r1 > 0:
                tot_r1 = (r1_prev + 1) * P
                for li in range(n_L):
                    r1_ks[li][:, :, : keep_r1 * P] = r1_ks[li][:, :, tot_r1 - keep_r1 * P : tot_r1].clone()
                    r1_vs[li][:, :, : keep_r1 * P] = r1_vs[li][:, :, tot_r1 - keep_r1 * P : tot_r1].clone()
            r1_prev = keep_r1

            # Frame boundary: live clock update + VECTORIZED GPU in-place physical KV compaction!
            if is_hel:
                g_frame = flrs_all + (1.0 - flrs_all) * torch.tanh(kaps_all * (g_sums_all / float(P)))
                clks_all.add_(g_frame)
                if ev_thr is not None:
                    D_h = m_ks[0].shape[-1]
                    for li in range(n_L):
                        src_off = m_base_l[li]
                        cap_li = m_caps[li]
                        for hk in range(2):
                            km = keep_all[li, :, hk, :]
                            k_src = m_ks[li][:, hk, src_off : src_off + P].clone()
                            v_src = m_vs[li][:, hk, src_off : src_off + P].clone()
                            m_ks[li][:, hk, src_off : src_off + P, :] = 0
                            m_ks[li][:, hk, src_off : src_off + P, -3] = -2048.0
                            m_vs[li][:, hk, src_off : src_off + P, :] = 0
                            pos_in_f = km.to(torch.long).cumsum(dim=1) - 1
                            nk_b = km.to(torch.long).sum(dim=1)
                            la = l_archs_all[li, hk]
                            dst_idx = la.unsqueeze(1) + pos_in_f
                            safe_dst = torch.where(km, dst_idx, torch.full_like(dst_idx, cap_li - 1))
                            idx_exp = safe_dst.unsqueeze(-1).expand(-1, -1, D_h)
                            m_ks[li][:, hk].scatter_(1, idx_exp, k_src)
                            m_vs[li][:, hk].scatter_(1, idx_exp, v_src)
                            m_ks[li][:, hk, cap_li - 1, :] = 0
                            m_ks[li][:, hk, cap_li - 1, -3] = -2048.0
                            m_vs[li][:, hk, cap_li - 1, :] = 0
                            la.add_(nk_b)
                    m_base_l = [int(x) for x in l_archs_all.amax(dim=(1, 2)).tolist()]
                else:
                    m_base_l = [x + P for x in m_base_l]

            ef1.record()
            torch.cuda.synchronize()
            dt_f = float(ef0.elapsed_time(ef1))
            if f_step == 0:
                warmup_frame_ms = dt_f
            else:
                frame_ms_list.append(dt_f)

        decode_peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        if is_hel:
            alloc_kv_bytes = sum(
                2 * B * 2 * (m_base_l[li] + P) * 128 * 2 for li in range(n_L)
            ) + sum(int(rk.numel() + rv.numel()) * 2 for rk, rv in zip(r0_ks + r1_ks, r0_vs + r1_vs))
            mean_arch_live = float(l_archs_all.float().mean().item())
            live_per_grp = [mean_arch_live, mean_arch_live, float(3 * P), float(1 * P)]
        else:
            alloc_kv_bytes = sum(int(mk.numel() + mv.numel()) * 2 for mk, mv in zip(m_ks, m_vs)) + sum(
                int(rk.numel() + rv.numel()) * 2 for rk, rv in zip(r0_ks + r1_ks, r0_vs + r1_vs)
            )
            live_per_grp = [float((pf + gf + 1) * P), float((pf + gf + 1) * P), float(3 * P), float(1 * P)]

        dense_tok = (pf + gf + 1) * P
        dense_4grp_bytes = 2 * n_L * B * 4 * dense_tok * 128 * 2
        del pr, ab, m_ks, m_vs, r0_ks, r0_vs, r1_ks, r1_vs
        gc.collect()
        torch.cuda.empty_cache()

        arr = np.asarray(frame_ms_list, dtype=np.float64)
        return {
            "B": B,
            "pf": pf,
            "gf": gf,
            "warmup_frame_ms": round(warmup_frame_ms, 2),
            "prefill_ms": round(prefill_ms, 2),
            "total_gen_ms": round(float(arr.sum()), 2),
            "e2e_total_ms": round(prefill_ms + float(arr.sum()), 2),
            "mean_ms_per_frame": round(float(arr.mean()), 2),
            "p50_ms_per_frame": round(float(np.percentile(arr, 50)), 2),
            "p95_ms_per_frame": round(float(np.percentile(arr, 95)), 2),
            "frame_times_ms": [round(float(x), 2) for x in frame_ms_list],
            "prefill_peak_mb": round(prefill_peak_mb, 2),
            "decode_peak_mb": round(decode_peak_mb, 2),
            "peak_alloc_mb": round(max(prefill_peak_mb, decode_peak_mb), 2),
            "allocated_kv_mb": round(alloc_kv_bytes / (1024.0 ** 2), 2),
            "dense_4grp_mb": round(dense_4grp_bytes / (1024.0 ** 2), 2),
            "kv_ratio_vs_4grp": round(float(dense_4grp_bytes) / max(1, alloc_kv_bytes), 2),
            "kv_retention_frac": round(float(np.mean(live_per_grp)) / float(dense_tok), 4),
        }

    m_base = _load_197m("standard_mrope_2tier_w4")
    m_jac = _load_197m("jacobian_helical_2tier_w4")

    results: Dict[str, Any] = {
        "stage": "12B_true_streaming_197m_apples_to_apples",
        "gpu": torch.cuda.get_device_name(0),
        "gen_frames": gen_frames,
        "mode": (
            "torch.compile(dynamic=True, fullgraph=True) apples-to-apples 4D per-layer KV streaming "
            "(fresh sampling + live EMA/clock + vectorized GPU in-place compaction; 1 warmup frame at pf, 16 timed frames)"
        ),
        "regimes": {},
    }
    for B_v in (1, 8, 16):
        torch._dynamo.reset()
        step_base = build_compiled_streaming_step(m_base, is_hel=False)
        step_jac = build_compiled_streaming_step(m_jac, is_hel=True)
        first_base = True
        first_jac = True
        for pf_v in (512, 1024):
            key = f"B{B_v}_pf{pf_v}_gf{gen_frames}"
            print(f"\n[Stage 12B v2] Running apples-to-apples live streaming {key}...", flush=True)
            rec: Dict[str, Any] = {}
            try:
                rb = _bench_compiled_live_streaming(m_base, B_v, pf_v, gen_frames, None, step_base, mark_dyn_on_first=first_base)
                first_base = False
                rec["base_2tier_dense"] = rb
            except RuntimeError as exc:
                rec["base_2tier_dense"] = {"oom_or_error": str(exc)}
                rb = None
                gc.collect()
                torch.cuda.empty_cache()

            thrs = (("jac_evict_tau005", 0.05), ("jac_evict_tau0005", 0.005)) if pf_v == 1024 else (("jac_evict_tau005", 0.05),)
            for lbl, thr in thrs:
                rj = _bench_compiled_live_streaming(m_jac, B_v, pf_v, gen_frames, thr, step_jac, mark_dyn_on_first=first_jac)
                first_jac = False
                if rb is not None:
                    rj["decode_speedup_vs_2tier"] = round(rb["mean_ms_per_frame"] / max(rj["mean_ms_per_frame"], 1e-6), 2)
                    rj["e2e_speedup_vs_2tier"] = round(rb["e2e_total_ms"] / max(rj["e2e_total_ms"], 1e-6), 2)
                    rj["kv_ratio_vs_timed_2tier"] = round(rb["allocated_kv_mb"] / max(rj["allocated_kv_mb"], 1e-6), 2)
                    rj["decode_peak_vram_ratio_vs_2tier"] = round(rb["decode_peak_mb"] / max(rj["decode_peak_mb"], 1e-6), 2)
                rec[lbl] = rj

            results["regimes"][key] = rec
            if rb is not None:
                r5 = rec["jac_evict_tau005"]
                print(
                    f"  [{key}] base2T={rb['mean_ms_per_frame']:.1f} ms/f (p50={rb['p50_ms_per_frame']:.1f}, p95={rb['p95_ms_per_frame']:.1f}, "
                    f"prefill={rb['prefill_ms']:.0f}ms, KV={rb['allocated_kv_mb']:.0f}MB, decPeak={rb['decode_peak_mb']:.0f}MB) | "
                    f"Jac(.05)={r5['mean_ms_per_frame']:.1f} ms/f (p50={r5['p50_ms_per_frame']:.1f}, p95={r5['p95_ms_per_frame']:.1f}, "
                    f"{r5['decode_speedup_vs_2tier']:.2f}x dec, {r5['e2e_speedup_vs_2tier']:.2f}x e2e, "
                    f"KV={r5['allocated_kv_mb']:.0f}MB [{r5['kv_ratio_vs_timed_2tier']:.2f}x vs 2T / {r5['kv_ratio_vs_4grp']:.2f}x vs 4g], "
                    f"decPeak={r5['decode_peak_mb']:.0f}MB [{r5['decode_peak_vram_ratio_vs_2tier']:.2f}x], ret={r5['kv_retention_frac']*100:.1f}%)",
                    flush=True,
                )

    elapsed = time.time() - t0
    results["elapsed_s"] = round(elapsed, 1)
    results["est_cost_usd"] = round((elapsed / 3600.0) * H100_RATE_PER_HR, 3)
    (out_vol / "stage12b_streaming_197m.json").write_text(json.dumps(results, indent=2))
    vol.commit()
    return results


@app.local_entrypoint()
def main() -> None:
    res = run_streaming_197m_bench.remote(steps=3500, gen_frames=16)
    out_p = Path("results/stage12b_streaming_197m.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"[Stage 12B v2] DONE! Est cost = ${res['est_cost_usd']:.3f} (saved {out_p})", flush=True)
