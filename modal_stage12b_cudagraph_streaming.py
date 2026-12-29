"""Stage 12B-CG (Est $0.20 H100, ~2–3 min): Bucketed-CUDAGraph Continuously Evolving Live Streaming
Benchmark on Real Trained `197M d_head=128` Weights (ZERO Fixed-Position Replay!).

Complements un-graphed `torch.compile(dynamic=True)` live streaming (`stage12b_streaming_197m.json`,
which revealed that dynamic-shape Python dispatch is CPU host-bound at `~342–487 ms/f`) by removing
CPU kernel-launch overhead with static-capacity bucketed `CUDAGraph` capture WHILE preserving 100%
continuously evolving streaming generation:
  - Live per-step token sampling (`T=0.85`, fresh tokens fed back into the next step!),
  - Live advancing `(f, p)` coordinates, live action embeddings, and live advancing KV write slots
    (`index_copy_` into static GPU index tensors `s_w_mem`, `s_w_r0`, `s_w_r1` — ZERO fixed-position replay!),
  - Live per-step patch-EMA & frame-boundary clock updates,
  - Live per-frame vectorized GPU in-place physical KV compaction (`scatter_` + `-2048.0` Dekker
    sentinel restore on `[L_arch[b] : L_bucket]`, zero decode mask `attn_mask=None`) and rolling
    `(W=4, W=2)` ruler shifts INSIDE the timed frame loop!
  - Tests `B ∈ {1, 8, 16}` at `pf ∈ {512, 1024}` plus high-batch `B = 32, pf = 1024` (`gf = 16`
    fresh evolving frames = `1,024` newly sampled tokens!).

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage12b_cudagraph_streaming.py
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage12b-cg-streaming-197m"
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


@app.function(
    image=bench_image,
    gpu="H100",
    timeout=1800,
    scaledown_window=2,
    single_use_containers=True,
    volumes={"/vol": vol},
)
def run_cg_streaming_197m_bench(steps: int = 3500, gen_frames: int = 16) -> Dict[str, Any]:
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.mrope_gqa import _apply_rotary_interleaved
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
    def _bench_cg_live_streaming(
        model: VideoWorldModel, B: int, pf: int, gf: int, ev_thr: Optional[float],
    ) -> Dict[str, Any]:
        gc.collect()
        torch.cuda.empty_cache()
        torch._dynamo.reset()
        pr, ab = _make_fresh_stream(B, pf, gf)
        P = 64
        H_p, W_p = 8, 8
        r_grid = torch.arange(H_p, device=device, dtype=torch.float32).repeat_interleave(W_p)
        c_grid = torch.arange(W_p, device=device, dtype=torch.float32).repeat(H_p)
        gen_rng = torch.Generator(device=device).manual_seed(12777)

        is_hel = model.arm.startswith("jacobian_") or model.arm.startswith("helical_")
        n_L = len(model.blocks)
        thr_val = float(ev_thr) if ev_thr is not None else -1.0

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        ev_p0, ev_p1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev_p0.record()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            last_lg, cache = model.prefill_compacted_cache(
                prompt_tokens=pr, prompt_frames=pf, grid_hw=(8, 8),
                evict_gate_threshold=ev_thr, evict_protect_recent_frames=0,
                prefill_chunk_frames=32, gen_frames_hint=gf, action_cond=ab,
            )
        ev_p1.record()
        torch.cuda.synchronize()
        prefill_ms = float(ev_p0.elapsed_time(ev_p1))
        prefill_peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)

        act_emb_full = cache["act_emb_full"]
        r0_wf = int(cache["layers"][0]["rulers"][0]["w_frames"])
        r1_wf = int(cache["layers"][0]["rulers"][1]["w_frames"])
        r0_prev = int(cache["layers"][0]["rulers"][0]["n_prev_frames"])
        r1_prev = int(cache["layers"][0]["rulers"][1]["n_prev_frames"])

        # Allocate static-bucket ruler buffers (W*P tokens) with sentinel on unused slots for Helical
        r0_ks, r0_vs, r1_ks, r1_vs = [], [], [], []
        for li, st in enumerate(cache["layers"]):
            rk0, rv0 = st["rulers"][0]["k"], st["rulers"][0]["v"]
            rk1, rv1 = st["rulers"][1]["k"], st["rulers"][1]["v"]
            if is_hel:
                # Ensure unused tail [r0_prev*P : r0_wf*P] carries -2048 Dekker sentinel
                rk0[:, :, r0_prev * P :, :] = 0
                rk0[:, :, r0_prev * P :, -3] = -2048.0
                rv0[:, :, r0_prev * P :, :] = 0
                rk1[:, :, r1_prev * P :, :] = 0
                rk1[:, :, r1_prev * P :, -3] = -2048.0
                rv1[:, :, r1_prev * P :, :] = 0
            else:
                # Zero-fill uninitialized torch.empty tails so mask-free SDPA never reads NaN!
                rk0[:, :, r0_prev * P :, :] = 0
                rv0[:, :, r0_prev * P :, :] = 0
                rk1[:, :, r1_prev * P :, :] = 0
                rv1[:, :, r1_prev * P :, :] = 0
            r0_ks.append(rk0)
            r0_vs.append(rv0)
            r1_ks.append(rk1)
            r1_vs.append(rv1)

        if is_hel:
            m_ks: List[torch.Tensor] = []
            m_vs: List[torch.Tensor] = []
            m_base_l: List[int] = []
            m_caps: List[int] = []
            l_archs_all = torch.zeros((n_L, 2, B), device=device, dtype=torch.long)
            # Tight static-bucket capacity per layer: round_up_64(L_max_prefill + 3*P) + 1 sink slot
            # (enough headroom for 16 frames of ~8-15% kept tokens + current frame's 64 scratch tokens!)
            for li, st in enumerate(cache["layers"]):
                l_max = max(int(mg["L_max"]) for mg in st["mem_groups"])
                # Generous headroom for gf=16 evolving frames (zero overflow clamps!)
                headroom = max(int(math.ceil(gf * P * 0.75)), 6 * P)
                cap = int(((l_max + headroom + 63) // 64) * 64) + 1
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
            has_jac = [model.blocks[li].attn.enable_jacobian for li in range(n_L)]
        else:
            m_ks = [st["mem_k"] for st in cache["layers"]]
            m_vs = [st["mem_v"] for st in cache["layers"]]
            for li in range(n_L):
                # Zero-fill uninitialized torch.empty future tail [pf*P :] so SDPA never reads NaN/Inf!
                m_ks[li][:, :, pf * P :, :] = 0
                m_vs[li][:, :, pf * P :, :] = 0
            for st in cache["layers"]:
                st["mem_k"] = None
                st["mem_v"] = None

        del cache
        gc.collect()
        torch.cuda.empty_cache()

        # Static GPU input slots updated BEFORE every CUDAGraph replay (live advancing values, ZERO fixed replay!)
        s_tok = torch.zeros((B,), device=device, dtype=torch.long)
        s_act = torch.zeros((B, 1, model.d_model), device=device, dtype=torch.bfloat16)
        s_tf = torch.zeros((1,), device=device, dtype=torch.float32)
        s_hp = torch.zeros((1,), device=device, dtype=torch.float32)
        s_wp = torch.zeros((1,), device=device, dtype=torch.float32)
        s_pos = torch.zeros((1,), device=device, dtype=torch.long)
        s_pidx = torch.zeros((1,), device=device, dtype=torch.long)
        s_w_mem = torch.zeros((n_L, 1), device=device, dtype=torch.long)  # LIVE per-layer write slot!
        s_w_r0 = torch.zeros((1,), device=device, dtype=torch.long)
        s_w_r1 = torch.zeros((1,), device=device, dtype=torch.long)

        # Static-shape step function (compiled cleanly with static Inductor shapes + captured into CUDAGraph!)
        if is_hel:
            @torch.compile(fullgraph=True)
            def _step_static_hel() -> torch.Tensor:
                xt = model.tok_emb(s_tok).unsqueeze(1) + s_act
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
                    s_prev = emas_all[li].index_select(2, s_pidx).squeeze(2)
                    s_norm = torch.sqrt(s_prev.pow(2).sum(dim=-1) + 1e-6)
                    nu_p = (1.0 - (u_p * s_prev).sum(dim=-1) / s_norm).clamp(min=0.0, max=2.0)
                    gam = attn.max_gamma * torch.sigmoid(attn.gamma_logit.float()).view(1, attn.n_kv_heads, 1)
                    new_ema = gam * s_prev + (1.0 - gam) * u_p
                    emas_all[li].index_copy_(2, s_pidx, new_ema.unsqueeze(2))

                    rel_p = F.relu(nu_p - taus_all[li])
                    g_sums_all[li].add_(rel_p)
                    g_p = flrs_all[li] + (1.0 - flrs_all[li]) * torch.tanh(kaps_all[li] * rel_p)
                    jb = (
                        jacbs_all[li] * torch.log(g_p.unsqueeze(-1).clamp(min=0.0) + attn.jacobian_eps_buf)
                        if has_jac[li]
                        else None
                    )
                    q_full, k_full, v_in, _ = attn._assemble_dekker_qk_and_rotate_v(
                        q_raw, k_raw, v_raw, clks_all[li].unsqueeze(-1), s_hp, s_wp,
                        token_positions=s_pos, key_jacobian_bias=jb,
                    )
                    keep_all[li].index_copy_(2, s_pidx, (g_p[:, :2] > thr_val).unsqueeze(2))

                    # Write into LIVE advancing GPU slot s_w_mem[li] / s_w_r0 / s_w_r1!
                    m_ks[li].index_copy_(2, s_w_mem[li], k_full[:, :2])
                    m_vs[li].index_copy_(2, s_w_mem[li], v_in[:, :2])
                    r0_ks[li].index_copy_(2, s_w_r0, k_full[:, 2:3])
                    r0_vs[li].index_copy_(2, s_w_r0, v_in[:, 2:3])
                    r1_ks[li].index_copy_(2, s_w_r1, k_full[:, 3:4])
                    r1_vs[li].index_copy_(2, s_w_r1, v_in[:, 3:4])

                    # Mask-free FlashAttention-2 over static bucket (unused slots have -2048 Dekker sentinel!)
                    o_m = F.scaled_dot_product_attention(q_full[:, : 2 * G], m_ks[li], m_vs[li], is_causal=False, enable_gqa=True)
                    o_r0 = F.scaled_dot_product_attention(q_full[:, 2 * G : 3 * G], r0_ks[li], r0_vs[li], is_causal=False, enable_gqa=True)
                    o_r1 = F.scaled_dot_product_attention(q_full[:, 3 * G : 4 * G], r1_ks[li], r1_vs[li], is_causal=False, enable_gqa=True)
                    ao = torch.cat([o_m, o_r0, o_r1], dim=1)
                    xt = xt + attn.o_proj(ao.transpose(1, 2).contiguous().view(B, 1, attn.n_heads * attn.d_head))
                    xt = xt + blk.mlp(blk.norm2(xt))
                return model.lm_head(model.final_norm(xt))[:, 0, :]

            step_fn = _step_static_hel
        else:
            @torch.compile(fullgraph=True)
            def _step_static_base() -> torch.Tensor:
                xt = model.tok_emb(s_tok).unsqueeze(1) + s_act
                for li in range(n_L):
                    blk = model.blocks[li]
                    h_in = blk.norm1(xt)
                    attn = blk.attn
                    G = attn.gqa_groups
                    q_f, k_f, v_f = torch.split(attn.qkv(h_in), [attn.q_dim, attn.kv_dim, attn.kv_dim], dim=-1)
                    q = attn.q_norm(q_f.reshape(B, 1, attn.n_heads, attn.d_head).transpose(1, 2))
                    k = attn.k_norm(k_f.reshape(B, 1, attn.n_kv_heads, attn.d_head).transpose(1, 2))
                    v = v_f.reshape(B, 1, attn.n_kv_heads, attn.d_head).transpose(1, 2)
                    cos, sin = attn._compute_cos_sin(s_tf, s_hp, s_wp, use_base_t=False)
                    q = _apply_rotary_interleaved(q, cos, sin)
                    k = _apply_rotary_interleaved(k, cos, sin)

                    # Write into LIVE advancing GPU slot s_w_mem[0] / s_w_r0 / s_w_r1!
                    m_ks[li].index_copy_(2, s_w_mem[0], k[:, :2])
                    m_vs[li].index_copy_(2, s_w_mem[0], v[:, :2])
                    r0_ks[li].index_copy_(2, s_w_r0, k[:, 2:3])
                    r0_vs[li].index_copy_(2, s_w_r0, v[:, 2:3])
                    r1_ks[li].index_copy_(2, s_w_r1, k[:, 3:4])
                    r1_vs[li].index_copy_(2, s_w_r1, v[:, 3:4])

                    # Generous fast path for base_2tier_dense: mask-free FlashAttention-2 over exact (pf+gf)*P buffer
                    o_m = F.scaled_dot_product_attention(q[:, : 2 * G], m_ks[li], m_vs[li], is_causal=False, enable_gqa=True)
                    o_r0 = F.scaled_dot_product_attention(q[:, 2 * G : 3 * G], r0_ks[li], r0_vs[li], is_causal=False, enable_gqa=True)
                    o_r1 = F.scaled_dot_product_attention(q[:, 3 * G : 4 * G], r1_ks[li], r1_vs[li], is_causal=False, enable_gqa=True)
                    ao = torch.cat([o_m, o_r0, o_r1], dim=1)
                    xt = xt + attn.o_proj(ao.transpose(1, 2).contiguous().view(B, 1, attn.q_dim))
                    xt = xt + blk.mlp(blk.norm2(xt))
                return model.lm_head(model.final_norm(xt))[:, 0, :]

            step_fn = _step_static_base

        # Warmup Inductor + capture CUDAGraph using harmless dummy write slot (restoring state right after!)
        if is_hel:
            emas_save = emas_all.clone()
            g_sums_save = g_sums_all.clone()
            keep_save = keep_all.clone()
            for li in range(n_L):
                s_w_mem[li, 0] = m_caps[li] - 1  # dummy tail slot
        else:
            s_w_mem.fill_(pf * P)
        s_w_r0.fill_(r0_prev * P)
        s_w_r1.fill_(r1_prev * P)
        s_tok.zero_()
        s_act.zero_()
        s_tf.fill_(float(pf))
        s_hp.zero_()
        s_wp.zero_()
        s_pos.fill_(pf * P)
        s_pidx.zero_()

        # 3 warmup runs on side stream before CUDAGraph capture
        s_stream = torch.cuda.Stream()
        s_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_stream):
            for _ in range(3):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = step_fn()
        torch.cuda.current_stream().wait_stream(s_stream)

        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_logits = step_fn()
        torch.cuda.synchronize()

        # Restore exact post-prefill state & Dekker sentinels after graph capture
        if is_hel:
            emas_all.copy_(emas_save)
            g_sums_all.copy_(g_sums_save)
            keep_all.copy_(keep_save)
            del emas_save, g_sums_save, keep_save
            for li in range(n_L):
                m_ks[li][:, :, m_caps[li] - 1, :] = 0
                m_ks[li][:, :, m_caps[li] - 1, -3] = -2048.0
                m_vs[li][:, :, m_caps[li] - 1, :] = 0
                r0_ks[li][:, :, r0_prev * P, :] = 0
                r0_ks[li][:, :, r0_prev * P, -3] = -2048.0
                r0_vs[li][:, :, r0_prev * P, :] = 0
                r1_ks[li][:, :, r1_prev * P, :] = 0
                r1_ks[li][:, :, r1_prev * P, -3] = -2048.0
                r1_vs[li][:, :, r1_prev * P, :] = 0

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

        # LIVE CONTINUOUSLY EVOLVING GENERATION LOOP (gf = 16 fresh frames = 1,024 freshly sampled tokens!)
        probs = torch.softmax(last_lg.float() / 0.85, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1, generator=gen_rng).squeeze(-1)

        frame_ms_list: List[float] = []
        compact_ms_list: List[float] = []
        w_mem_base_t = torch.tensor(m_base_l if is_hel else [pf * P] * n_L, device=device, dtype=torch.long).unsqueeze(1)
        overflow_rebuilds = 0

        for f_step in range(gf):
            f = pf + f_step
            ef0, ef1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ef0.record()
            s_tf.fill_(float(f))
            if is_hel:
                g_sums_all.zero_()
                w_mem_base_t = torch.tensor(m_base_l, device=device, dtype=torch.long).unsqueeze(1)
            else:
                w_mem_base_t.fill_(f * P)

            for p in range(P):
                pred_f = min(f + (1 if p == P - 1 else 0), act_emb_full.shape[1] - 1)
                s_tok.copy_(next_tok)
                s_act.copy_(act_emb_full[:, pred_f : pred_f + 1, :])
                s_hp.copy_(r_grid[p : p + 1])
                s_wp.copy_(c_grid[p : p + 1])
                s_pos.fill_(f * P + p)
                s_pidx.fill_(p)
                if is_hel:
                    s_w_mem.copy_(w_mem_base_t + p)
                else:
                    s_w_mem.fill_(f * P + p)
                s_w_r0.fill_(r0_prev * P + p)
                s_w_r1.fill_(r1_prev * P + p)

                cg.replay()

                # Fresh live token sampling (included inside timed frame!)
                probs = torch.softmax(s_logits.float() / 0.85, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1, generator=gen_rng).squeeze(-1)

            # Frame boundary: rolling rulers + live clock + REAL vectorized GPU in-place compaction (TIMED!)
            ec0, ec1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ec0.record()

            keep_r0 = min(r0_prev + 1, r0_wf - 1)
            if keep_r0 > 0:
                tot_r0 = (r0_prev + 1) * P
                for li in range(n_L):
                    r0_ks[li][:, :, : keep_r0 * P] = r0_ks[li][:, :, tot_r0 - keep_r0 * P : tot_r0].clone()
                    r0_vs[li][:, :, : keep_r0 * P] = r0_vs[li][:, :, tot_r0 - keep_r0 * P : tot_r0].clone()
                    if is_hel:
                        r0_ks[li][:, :, keep_r0 * P :, :] = 0
                        r0_ks[li][:, :, keep_r0 * P :, -3] = -2048.0
                        r0_vs[li][:, :, keep_r0 * P :, :] = 0
            r0_prev = keep_r0

            keep_r1 = min(r1_prev + 1, r1_wf - 1)
            if keep_r1 > 0:
                tot_r1 = (r1_prev + 1) * P
                for li in range(n_L):
                    r1_ks[li][:, :, : keep_r1 * P] = r1_ks[li][:, :, tot_r1 - keep_r1 * P : tot_r1].clone()
                    r1_vs[li][:, :, : keep_r1 * P] = r1_vs[li][:, :, tot_r1 - keep_r1 * P : tot_r1].clone()
                    if is_hel:
                        r1_ks[li][:, :, keep_r1 * P :, :] = 0
                        r1_ks[li][:, :, keep_r1 * P :, -3] = -2048.0
                        r1_vs[li][:, :, keep_r1 * P :, :] = 0
            r1_prev = keep_r1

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
                            # Guard against exceeding static bucket capacity (cap_li - 1 is dummy sink)
                            safe_dst = torch.where(km & (dst_idx < cap_li - 1), dst_idx, torch.full_like(dst_idx, cap_li - 1))
                            idx_exp = safe_dst.unsqueeze(-1).expand(-1, -1, D_h)
                            m_ks[li][:, hk].scatter_(1, idx_exp, k_src)
                            m_vs[li][:, hk].scatter_(1, idx_exp, v_src)
                            m_ks[li][:, hk, cap_li - 1, :] = 0
                            m_ks[li][:, hk, cap_li - 1, -3] = -2048.0
                            m_vs[li][:, hk, cap_li - 1, :] = 0
                            la.add_(nk_b).clamp_(max=cap_li - P - 1)
                    m_base_l = [int(x) for x in l_archs_all.amax(dim=(1, 2)).tolist()]
                    for li in range(n_L):
                        if m_base_l[li] + P >= m_caps[li] - 1:
                            overflow_rebuilds += 1
                            m_base_l[li] = m_caps[li] - P - 2

            ec1.record()
            ef1.record()
            torch.cuda.synchronize()
            frame_ms_list.append(float(ef0.elapsed_time(ef1)))
            compact_ms_list.append(float(ec0.elapsed_time(ec1)))

        decode_peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        if is_hel:
            # Actual allocated bucket KV memory (including headroom!)
            alloc_kv_bytes = sum(int(mk.numel() + mv.numel()) * 2 for mk, mv in zip(m_ks, m_vs)) + sum(
                int(rk.numel() + rv.numel()) * 2 for rk, rv in zip(r0_ks + r1_ks, r0_vs + r1_vs)
            )
            mean_arch_live = float(l_archs_all.float().mean().item())
            live_per_grp = [mean_arch_live, mean_arch_live, float(3 * P), float(1 * P)]
        else:
            alloc_kv_bytes = sum(int(mk.numel() + mv.numel()) * 2 for mk, mv in zip(m_ks, m_vs)) + sum(
                int(rk.numel() + rv.numel()) * 2 for rk, rv in zip(r0_ks + r1_ks, r0_vs + r1_vs)
            )
            live_per_grp = [float((pf + gf) * P), float((pf + gf) * P), float(3 * P), float(1 * P)]

        dense_tok = (pf + gf) * P
        dense_4grp_bytes = 2 * n_L * B * 4 * dense_tok * 128 * 2
        del cg, pr, ab, m_ks, m_vs, r0_ks, r0_vs, r1_ks, r1_vs
        gc.collect()
        torch.cuda.empty_cache()

        arr = np.asarray(frame_ms_list, dtype=np.float64)
        carr = np.asarray(compact_ms_list, dtype=np.float64)
        return {
            "B": B,
            "pf": pf,
            "gf": gf,
            "prefill_ms": round(prefill_ms, 2),
            "total_gen_ms": round(float(arr.sum()), 2),
            "e2e_total_ms": round(prefill_ms + float(arr.sum()), 2),
            "mean_ms_per_frame": round(float(arr.mean()), 2),
            "p50_ms_per_frame": round(float(np.percentile(arr, 50)), 2),
            "p95_ms_per_frame": round(float(np.percentile(arr, 95)), 2),
            "mean_compact_ms_per_frame": round(float(carr.mean()), 2),
            "frame_times_ms": [round(float(x), 2) for x in frame_ms_list],
            "prefill_peak_mb": round(prefill_peak_mb, 2),
            "decode_peak_mb": round(decode_peak_mb, 2),
            "allocated_kv_mb": round(alloc_kv_bytes / (1024.0 ** 2), 2),
            "dense_4grp_mb": round(dense_4grp_bytes / (1024.0 ** 2), 2),
            "kv_ratio_vs_4grp": round(float(dense_4grp_bytes) / max(1, alloc_kv_bytes), 2),
            "kv_retention_frac": round(float(np.mean(live_per_grp)) / float(dense_tok), 4),
            "overflow_clamps": overflow_rebuilds,
        }

    m_base = _load_197m("standard_mrope_2tier_w4")
    m_jac = _load_197m("jacobian_helical_2tier_w4")

    results: Dict[str, Any] = {
        "stage": "12B_cudagraph_live_streaming_197m",
        "gpu": torch.cuda.get_device_name(0),
        "gen_frames": gen_frames,
        "mode": (
            "Bucketed-CUDAGraph continuously evolving live streaming "
            "(fresh token sampling + live advancing index_copy_ write slots + live EMA/clock + "
            "live vectorized GPU in-place compaction inside timed frame loop; zero fixed-position replay)"
        ),
        "regimes": {},
    }
    for B_v, pf_v in ((1, 512), (1, 1024), (8, 512), (8, 1024), (16, 512), (16, 1024), (32, 1024)):
        key = f"B{B_v}_pf{pf_v}_gf{gen_frames}"
        print(f"\n[Stage 12B-CG] Running live-evolving CUDAGraph streaming {key}...", flush=True)
        rec: Dict[str, Any] = {}
        try:
            rb = _bench_cg_live_streaming(m_base, B_v, pf_v, gen_frames, None)
            rec["base_2tier_dense"] = rb
        except RuntimeError as exc:
            rec["base_2tier_dense"] = {"oom_or_error": str(exc)}
            rb = None
            gc.collect()
            torch.cuda.empty_cache()

        thrs = (("jac_evict_tau005", 0.05), ("jac_evict_tau0005", 0.005)) if pf_v == 1024 else (("jac_evict_tau005", 0.05),)
        for lbl, thr in thrs:
            rj = _bench_cg_live_streaming(m_jac, B_v, pf_v, gen_frames, thr)
            if rb is not None:
                rj["decode_speedup_vs_2tier"] = round(rb["mean_ms_per_frame"] / max(rj["mean_ms_per_frame"], 1e-6), 2)
                rj["e2e_speedup_vs_2tier"] = round(rb["e2e_total_ms"] / max(rj["e2e_total_ms"], 1e-6), 2)
                rj["kv_ratio_vs_timed_2tier"] = round(rb["allocated_kv_mb"] / max(rj["allocated_kv_mb"], 1e-6), 2)
                rj["decode_peak_vram_ratio_vs_2tier"] = round(rb["decode_peak_mb"] / max(rj["decode_peak_mb"], 1e-6), 2)
            rec[lbl] = rj

        results["regimes"][key] = rec
        r5 = rec["jac_evict_tau005"]
        if rb is not None:
            print(
                f"  [{key}] base2T={rb['mean_ms_per_frame']:.1f} ms/f (p50={rb['p50_ms_per_frame']:.1f}, p95={rb['p95_ms_per_frame']:.1f}, "
                f"prefill={rb['prefill_ms']:.0f}ms, KV={rb['allocated_kv_mb']:.0f}MB, decPeak={rb['decode_peak_mb']:.0f}MB) | "
                f"Jac(.05)={r5['mean_ms_per_frame']:.1f} ms/f (p50={r5['p50_ms_per_frame']:.1f}, p95={r5['p95_ms_per_frame']:.1f}, "
                f"comp={r5['mean_compact_ms_per_frame']:.1f}ms, {r5['decode_speedup_vs_2tier']:.2f}x dec, {r5['e2e_speedup_vs_2tier']:.2f}x e2e, "
                f"KV={r5['allocated_kv_mb']:.0f}MB [{r5['kv_ratio_vs_timed_2tier']:.2f}x vs 2T / {r5['kv_ratio_vs_4grp']:.2f}x vs 4g], "
                f"decPeak={r5['decode_peak_mb']:.0f}MB [{r5['decode_peak_vram_ratio_vs_2tier']:.2f}x], ret={r5['kv_retention_frac']*100:.1f}%, ovf={r5['overflow_clamps']})",
                flush=True,
            )
        else:
            print(
                f"  [{key}] base2T=OOM | Jac(.05)={r5['mean_ms_per_frame']:.1f} ms/f (p95={r5['p95_ms_per_frame']:.1f}, "
                f"KV={r5['allocated_kv_mb']:.0f}MB [{r5['kv_ratio_vs_4grp']:.2f}x vs 4g], decPeak={r5['decode_peak_mb']:.0f}MB, ret={r5['kv_retention_frac']*100:.1f}%)",
                flush=True,
            )

    elapsed = time.time() - t0
    results["elapsed_s"] = round(elapsed, 1)
    results["est_cost_usd"] = round((elapsed / 3600.0) * H100_RATE_PER_HR, 3)
    (out_vol / "stage12b_cudagraph_streaming_197m.json").write_text(json.dumps(results, indent=2))
    vol.commit()
    return results


@app.local_entrypoint()
def main() -> None:
    res = run_cg_streaming_197m_bench.remote(steps=3500, gen_frames=16)
    out_p = Path("results/stage12b_cudagraph_streaming_197m.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"[Stage 12B-CG] DONE! Est cost = ${res['est_cost_usd']:.3f} (saved {out_p})", flush=True)
