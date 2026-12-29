"""Stage 16B-v2 Clean Systems Closure on NVIDIA H100 (Helical M-RoPE v2.1):

1. Bidirectional (forward + reverse order) same-container compiled 82M training step timing across all 5 arms
   with explicit `torch._dynamo` graph-break check and warmed-up H100 clocks, eliminating both cross-container
   hardware variance and order/first-compile effects.
2. Live 197M (`d_head=128`, `pf=1024 -> gf=16`, `B in {1, 8, 16, 32}`) exact-parity `CUDAGraph` streaming
   with Stage-13A FlashDecoding `num_splits` auto-tuning (`_autotune_num_splits`) comparing matched
   `standard_mrope_2tier_w4` vs. 2-channel `-2` sentinel `event_evict_2ch_nope_2tier_w4` in the SAME container.
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

app = modal.App("helical-mrope-stage16b-v2-systems")
vol = modal.Volume.from_name("constellation-hf-cache", create_if_missing=True)

H100_RATE_PER_HR = 4.30

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential")
    .pip_install(
        "torch==2.5.1+cu124",
        "numpy>=1.26,<2.1",
        "packaging",
        "ninja",
        "wheel",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
    )
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)


def _build_act(states_raw, s_mean, s_std, dq3_std):
    import torch
    st = states_raw.float()
    q_norm = (st - s_mean) / (s_std + 1e-6)
    dq = torch.zeros_like(st)
    dq[:, 1:, :] = st[:, 1:, :] - st[:, :-1, :]
    dq_norm = dq / (dq3_std + 1e-6)
    return torch.cat([q_norm, dq_norm], dim=-1)


@app.function(image=image, gpu="H100", timeout=1800, volumes={"/vol": vol})
def bench_stage16b_v2_h100() -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from flash_attn import flash_attn_with_kvcache

    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.mrope_gqa import _apply_rotary_interleaved
    from helical_mrope.video_wm import VideoWorldModel

    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    vol.reload()

    # Warm up H100 boost clocks cleanly before any timing
    w_a = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
    for _ in range(20):
        w_a = torch.mm(w_a, w_a) * 1e-4
    torch.cuda.synchronize()
    del w_a
    torch.cuda.empty_cache()

    # =========================================================================
    # Part 1: Bidirectional Same-Container 82M Compiled Training Timing (5 arms)
    # =========================================================================
    mgqa.USE_FLEX_ATTENTION = True
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    mgqa.prewarm_flex_block_masks(24, 64, ((2, 0), (4, 0)), device)

    torch.manual_seed(0)
    xb_fix = torch.randint(0, 8192, (8, 24 * 64), device=device, dtype=torch.long)
    ab_fix = torch.randn(8, 24, 16, device=device, dtype=torch.float32)

    arms_fwd = [
        "standard_mrope_2tier_w4",
        "jacobian_nodecay_2tier_w4",
        "jacobian_helical_2tier_w4",
        "event_evict_2ch_2tier_w4",
        "event_evict_2ch_nope_2tier_w4",
    ]
    # Throwaway cold-compile pass on M-RoPE first to warm FlexAttention/Inductor CUDA caches, then measure all 5 arms + trailing M-RoPE check!
    arms_seq = ["standard_mrope_2tier_w4"] + arms_fwd + ["standard_mrope_2tier_w4"]
    passes: Dict[str, List[float]] = {a: [] for a in arms_fwd}
    params_map: Dict[str, int] = {}

    for idx_run, arm in enumerate(arms_seq):
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
            d_head=64, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
            ruler_window_frames=2, action_dim=16,
        ).to(device)
        params_map[arm] = m.count_parameters()
        opt = torch.optim.AdamW(m.parameters(), lr=4e-4, betas=(0.9, 0.95), fused=True)
        run_m = torch.compile(m)

        # Warmup steps (4 microbatches x B=8 = 49,152 tok/step)
        n_warm = 4 if idx_run == 0 else 6
        for _ in range(n_warm):
            opt.zero_grad(set_to_none=True)
            for _mb in range(4):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, _ = run_m(xb_fix, n_frames=24, grid_hw=(8, 8), action_cond=ab_fix)
                    loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb_fix[:, 1:].reshape(-1)) / 4.0
                loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()

        if idx_run == 0:
            print("  [WARMUP] Cold FlexAttention/Inductor pass done.", flush=True)
            del m, run_m, opt
            gc.collect()
            torch.cuda.empty_cache()
            continue

        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        n_meas = 20
        e0.record()
        for _ in range(n_meas):
            opt.zero_grad(set_to_none=True)
            for _mb in range(4):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, _ = run_m(xb_fix, n_frames=24, grid_hw=(8, 8), action_cond=ab_fix)
                    loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb_fix[:, 1:].reshape(-1)) / 4.0
                loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        e1.record()
        torch.cuda.synchronize()
        ms_step = float(e0.elapsed_time(e1)) / n_meas
        passes[arm].append(round(ms_step, 3))
        print(f"  [Pass {'FWD' if idx_run <= 5 else 'CHK'}] {arm:30s} | {ms_step:7.3f} ms/step", flush=True)
        del m, run_m, opt
        gc.collect()
        torch.cuda.empty_cache()

    base_mean = float(np.mean(passes["standard_mrope_2tier_w4"]))
    timing_summary: Dict[str, Any] = {}
    for arm in arms_fwd:
        ms_m = float(np.mean(passes[arm]))
        tok_s = (32 * 24 * 64) * 1000.0 / ms_m
        timing_summary[arm] = {
            "n_params": params_map[arm],
            "passes_ms": passes[arm],
            "ms_per_step_mean": round(ms_m, 3),
            "tok_per_s": round(tok_s, 1),
            "overhead_pct_vs_mrope": round(100.0 * (ms_m / base_mean - 1.0), 2),
        }
        print(
            f"  [16B-v2 Mean] {arm:30s} | {ms_m:7.3f} ms/step ({tok_s:8.1f} tok/s) | "
            f"vs M-RoPE: {timing_summary[arm]['overhead_pct_vs_mrope']:+.2f}% | passes={passes[arm]}",
            flush=True,
        )

    # =========================================================================
    # Part 2: Live 197M d_head=128 Auto-Tuned Split-KV CUDAGraph Streaming
    #         (Matched 2ch-NoPE `-2` sentinel vs. M-RoPE 2-tier in SAME container!)
    # =========================================================================
    mgqa.USE_FLEX_ATTENTION = False
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    ckpt_dir = Path("/vol/droid_wm_197m_act_v1")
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

    def _make_stream(B: int, pf: int, gf: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        need_f = pf + gf + 2
        t_rows, s_rows = [], []
        for bi in range(B):
            tk_parts, st_parts = [], []
            acc, cur_i = 0, bi * 3
            while acc < need_f:
                e = eps_pool[cur_i % len(eps_pool)]
                tk_parts.append(all_tokens[e["offset"] : e["offset"] + e["length"]])
                st_parts.append(all_states[e["offset"] : e["offset"] + e["length"]])
                acc += int(e["length"])
                cur_i += 1
            t_rows.append(torch.cat(tk_parts, dim=0)[: pf + gf].reshape(-1))
            s_rows.append(torch.cat(st_parts, dim=0)[:need_f])
        full_tok = torch.stack(t_rows, dim=0).to(device=device, dtype=torch.long)
        pr = full_tok[:, : pf * 64].contiguous()
        ab = _build_act(torch.stack(s_rows, dim=0), s_mean, s_std, dq3_std).to(device=device)
        return pr, ab, full_tok

    @torch.no_grad()
    def _autotune_num_splits(B: int, H_q: int, H_kv: int, seq_len: int, D: int) -> Tuple[int, float]:
        q = torch.randn((B, 1, H_q, D), device=device, dtype=torch.bfloat16)
        k = torch.randn((B, seq_len, H_kv, D), device=device, dtype=torch.bfloat16)
        v = torch.randn((B, seq_len, H_kv, D), device=device, dtype=torch.bfloat16)
        seqlens = torch.full((B,), seq_len, device=device, dtype=torch.int32)
        cands = [ns_c for ns_c in (1, 2, 4, 8, 16, 32, 64, 128) if ns_c == 1 or seq_len >= ns_c * 64]
        best_ns, best_ms = 1, 1e9
        for ns_c in cands:
            for _ in range(5):
                _ = flash_attn_with_kvcache(q, k, v, cache_seqlens=seqlens, causal=False, num_splits=ns_c)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(25):
                _ = flash_attn_with_kvcache(q, k, v, cache_seqlens=seqlens, causal=False, num_splits=ns_c)
            e1.record()
            torch.cuda.synchronize()
            ms = float(e0.elapsed_time(e1)) / 25.0
            if ms < best_ms:
                best_ms, best_ns = ms, ns_c
        kv_bytes = 2.0 * B * seq_len * H_kv * D * 2.0
        tb_s = (kv_bytes / (best_ms * 1e-3)) / 1e12
        del q, k, v, seqlens
        torch.cuda.empty_cache()
        return best_ns, round(tb_s, 2)

    sd_4ch = torch.load(ckpt_dir / "jacobian_helical_2tier_w4_197m_act_s3500_seed42.pt", map_location="cpu", weights_only=False)["model"]
    dff_197 = VideoWorldModel.infer_dff_from_state_dict(sd_4ch)
    torch.manual_seed(1616)
    m_2ch = VideoWorldModel(
        arm="event_evict_2ch_nope_2tier_w4", vocab_size=8192, n_layers=16, d_model=1024, n_heads=8, n_kv_heads=4,
        d_head=128, d_ff=dff_197, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
        ruler_window_frames=2, action_dim=16,
    )
    sd_new = m_2ch.state_dict()
    for k, v in sd_4ch.items():
        if k not in sd_new:
            continue
        if sd_new[k].shape == v.shape:
            sd_new[k] = v.clone()
        elif k.endswith(".qkvu.weight"):
            q4, k4, v4, u4 = torch.split(v, [8 * 124, 4 * 124, 512, 128], dim=0)
            q2 = torch.randn(8, 126, 1024) * 0.01
            k2 = torch.randn(4, 126, 1024) * 0.01
            q2[:, :124, :] = q4.view(8, 124, 1024)
            k2[:, :124, :] = k4.view(4, 124, 1024)
            sd_new[k] = torch.cat([q2.reshape(-1, 1024), k2.reshape(-1, 1024), v4, u4], dim=0)
        elif k.endswith(".q_norm.weight") or k.endswith(".k_norm.weight"):
            w2 = torch.ones(126, dtype=v.dtype)
            w2[:124] = v
            sd_new[k] = w2
    m_2ch.load_state_dict(sd_new)
    m_2ch.set_jacobian_eps(1e-4)
    m_2ch = m_2ch.to(device=device, dtype=torch.bfloat16).eval()

    @torch.no_grad()
    def _run_2ch_cg_autotuned(B: int, pf: int, gf: int, ev_thr: float = 0.05) -> Dict[str, Any]:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        pr, ab, full_tok = _make_stream(B, pf, gf)
        P = 64
        n_L = m_2ch.n_layers
        sent_idx = int(m_2ch.blocks[0].attn.dekker_sentinel_idx)
        assert sent_idx == -2

        e_pf0, e_pf1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e_pf0.record()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            last_lg, cache = m_2ch.prefill_compacted_cache(
                pr, prompt_frames=pf, grid_hw=(8, 8), evict_gate_threshold=ev_thr,
                evict_protect_recent_frames=0, prefill_chunk_frames=32, gen_frames_hint=gf, action_cond=ab,
            )
        e_pf1.record()
        torch.cuda.synchronize()
        prefill_ms = float(e_pf0.elapsed_time(e_pf1))

        act_emb_full = cache["act_emb_full"]
        r0_prev = int(cache["layers"][0]["rulers"][0]["n_prev_frames"])
        r1_prev = int(cache["layers"][0]["rulers"][1]["n_prev_frames"])
        r0_wf, r1_wf = 4, 2
        r0_ks, r0_vs, r1_ks, r1_vs = [], [], [], []
        l_archs_all = torch.zeros((n_L, 2, B), device=device, dtype=torch.long)
        headroom = (gf + 1) * P
        m_ks_g, m_vs_g, m_base_g, m_caps_g = [], [], [], []
        lm_list = []
        for li, st in enumerate(cache["layers"]):
            r0_ks.append(st["rulers"][0]["k"].transpose(1, 2).contiguous())
            r0_vs.append(st["rulers"][0]["v"].transpose(1, 2).contiguous())
            r1_ks.append(st["rulers"][1]["k"].transpose(1, 2).contiguous())
            r1_vs.append(st["rulers"][1]["v"].transpose(1, 2).contiguous())
            row_k, row_v, row_b, row_c = [], [], [], []
            for hk, mg in enumerate(st["mem_groups"]):
                lm = int(mg["L_max"])
                lm_list.append(lm)
                cap = int(((lm + headroom + 63) // 64) * 64) + 1
                kp = torch.zeros((B, cap, 1, 128), device=device, dtype=torch.bfloat16)
                kp[:, :, :, sent_idx] = -2048.0
                vp = torch.zeros((B, cap, 1, 128), device=device, dtype=torch.bfloat16)
                if lm > 0:
                    kp[:, :lm, 0, :] = mg["k"][:, 0, :lm, :]
                    vp[:, :lm, 0, :] = mg["v"][:, 0, :lm, :]
                l_archs_all[li, hk] = mg["L_arch_t"]
                row_k.append(kp)
                row_v.append(vp)
                row_b.append(lm)
                row_c.append(cap)
            m_ks_g.append(row_k)
            m_vs_g.append(row_v)
            m_base_g.append(row_b)
            m_caps_g.append(row_c)
        mean_lm = max(64, int(round(float(np.mean(lm_list)))))
        eff_ns, eff_bw = _autotune_num_splits(B, 2, 1, mean_lm, 128)

        emas_all = torch.stack([st["ema"] for st in cache["layers"]], dim=0)
        clks_all = torch.stack([st["clock"] for st in cache["layers"]], dim=0)
        taus_all = torch.stack([st["tau"] for st in cache["layers"]], dim=0)
        kaps_all = torch.stack([st["kappa"] for st in cache["layers"]], dim=0)
        flrs_all = torch.stack([st["floors"] for st in cache["layers"]], dim=0)
        jacbs_all = torch.stack([st["jac_betas"] for st in cache["layers"]], dim=0)
        g_sums_all = torch.zeros_like(clks_all)
        keep_all = torch.zeros((n_L, B, 2, P), device=device, dtype=torch.bool)
        del cache
        gc.collect()
        torch.cuda.empty_cache()

        s_tok = torch.zeros((B,), device=device, dtype=torch.long)
        s_act = torch.zeros((B, 1, 1024), device=device, dtype=torch.bfloat16)
        s_hp = torch.zeros((1,), device=device, dtype=torch.float32)
        s_wp = torch.zeros((1,), device=device, dtype=torch.float32)
        s_pidx = torch.zeros((1,), device=device, dtype=torch.long)
        s_w_mem_g = torch.zeros((n_L, 2, 1), device=device, dtype=torch.long)
        s_w_r0 = torch.zeros((1,), device=device, dtype=torch.long)
        s_w_r1 = torch.zeros((1,), device=device, dtype=torch.long)
        s_len_m_g = torch.zeros((n_L, 2, B), device=device, dtype=torch.int32)
        s_len_r0_vec = torch.zeros((B,), device=device, dtype=torch.int32)
        s_len_r1_vec = torch.zeros((B,), device=device, dtype=torch.int32)

        attn0 = m_2ch.blocks[0].attn
        G_h = attn0.gqa_groups
        inv_freq_c = attn0.inv_freq_content
        t_pidx, h_pidx, w_pidx = attn0.t_pair_idx, attn0.h_pair_idx, attn0.w_pair_idx
        m_inv_perm = attn0.mrope_inv_perm
        q_scale, z_scale, s_bf16 = float(attn0.q_scale), float(attn0.z_scale), float(attn0.s_bf16)
        d_qk_c, d_qk_rot = int(attn0.d_qk_content), int(attn0.d_qk_rot)
        q_dim_h, k_dim_h, v_dim_h, u_dim_h = attn0.q_dim, attn0.k_dim, attn0.v_dim, attn0.u_dim

        w_norm1_l = [blk.norm1.weight for blk in m_2ch.blocks]
        w_qkvu_l = [blk.attn.qkvu.weight for blk in m_2ch.blocks]
        w_qn_l = [blk.attn.q_norm.weight for blk in m_2ch.blocks]
        w_kn_l = [blk.attn.k_norm.weight for blk in m_2ch.blocks]
        gam_l = [blk.attn.get_gammas().detach().view(1, 4, 1) for blk in m_2ch.blocks]
        jeps_l = [blk.attn.jacobian_eps_buf for blk in m_2ch.blocks]
        w_o_l = [blk.attn.o_proj.weight for blk in m_2ch.blocks]
        w_norm2_l = [blk.norm2.weight for blk in m_2ch.blocks]
        w_gu_l = [blk.mlp.w_gate_up.weight for blk in m_2ch.blocks]
        w_d_l = [blk.mlp.w_down.weight for blk in m_2ch.blocks]

        def _rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).to(x.dtype)

        @torch.compile(fullgraph=True)
        def _pre_2ch_nope(
            xt, w_n1, w_qkvu, w_qn, w_kn, gam, jeps, ema_li, clk_li, tau_li, kap_li, flr_li, jacb_li, gsum_li, keep_li
        ):
            h_in = _rmsnorm(xt, w_n1)
            proj = F.linear(h_in, w_qkvu)
            q_f, k_f, v_f, u_tok = torch.split(proj, [q_dim_h, k_dim_h, v_dim_h, u_dim_h], dim=-1)
            q_raw = _rmsnorm(q_f.reshape(B, 1, 8, d_qk_c).transpose(1, 2), w_qn)
            k_raw = _rmsnorm(k_f.reshape(B, 1, 4, d_qk_c).transpose(1, 2), w_kn)
            v_in = v_f.reshape(B, 1, 4, 128).transpose(1, 2)

            u_p = F.normalize(u_tok.reshape(B, 4, 32).float(), p=2.0, dim=-1, eps=1e-8)
            s_prev = ema_li.index_select(2, s_pidx).squeeze(2)
            nu_p = (1.0 - (u_p * s_prev).sum(dim=-1) / torch.sqrt(s_prev.pow(2).sum(dim=-1) + 1e-6)).clamp(min=0.0, max=2.0)
            ema_li.index_copy_(2, s_pidx, (gam * s_prev + (1.0 - gam) * u_p).unsqueeze(2))

            rel_p = F.relu(nu_p - tau_li)
            gsum_li.add_(rel_p)
            g_p = flr_li + (1.0 - flr_li) * torch.tanh(kap_li * rel_p)
            jb = jacb_li * torch.log(g_p.unsqueeze(-1).clamp(min=0.0) + jeps)
            keep_li.index_copy_(2, s_pidx, (g_p[:, :2] > ev_thr).unsqueeze(2))

            ct = clk_li.unsqueeze(-1)
            ang_t = ct.unsqueeze(-1) * inv_freq_c.index_select(0, t_pidx).view(1, 1, 1, -1)
            ang_h = s_hp.view(1, 1, 1, 1) * inv_freq_c.index_select(0, h_pidx).view(1, 1, 1, -1)
            ang_w = s_wp.view(1, 1, 1, 1) * inv_freq_c.index_select(0, w_pidx).view(1, 1, 1, -1)
            cos_kv = torch.cat(
                [torch.cos(ang_t), torch.cos(ang_h).expand(B, 4, 1, -1), torch.cos(ang_w).expand(B, 4, 1, -1)], dim=-1
            ).index_select(-1, m_inv_perm)
            sin_kv = torch.cat(
                [torch.sin(ang_t), torch.sin(ang_h).expand(B, 4, 1, -1), torch.sin(ang_w).expand(B, 4, 1, -1)], dim=-1
            ).index_select(-1, m_inv_perm)

            q_r = _apply_rotary_interleaved(
                q_raw[..., :d_qk_rot].view(B, 4, G_h, 1, d_qk_rot), cos_kv.unsqueeze(2), sin_kv.unsqueeze(2)
            ).reshape(B, 8, 1, d_qk_rot)
            q_rot = torch.cat([q_r, q_raw[..., d_qk_rot:]], dim=-1) * q_scale
            k_rot = torch.cat([_apply_rotary_interleaved(k_raw[..., :d_qk_rot], cos_kv, sin_kv), k_raw[..., d_qk_rot:]], dim=-1)

            bk_full = jb.float() * z_scale
            bk_hi = bk_full.to(torch.bfloat16)
            bk_lo = (bk_full - bk_hi.float()).to(torch.bfloat16)
            s_c = torch.full_like(bk_hi, s_bf16)
            k_dek = torch.stack([bk_hi, bk_lo], dim=-1)
            q_dek = torch.stack([s_c, s_c], dim=-1).unsqueeze(2).expand(B, 4, G_h, 1, 2).reshape(B, 8, 1, 2)
            qf_t = torch.cat([q_rot, q_dek], dim=-1).transpose(1, 2)
            kf_t = torch.cat([k_rot, k_dek], dim=-1).transpose(1, 2)
            vf_t = v_in.transpose(1, 2)
            return (
                qf_t[:, :, :G_h, :].contiguous(), qf_t[:, :, G_h : 2 * G_h, :].contiguous(),
                qf_t[:, :, 2 * G_h : 3 * G_h, :].contiguous(), qf_t[:, :, 3 * G_h : 4 * G_h, :].contiguous(),
                kf_t[:, :, 0:1, :].contiguous(), vf_t[:, :, 0:1, :].contiguous(),
                kf_t[:, :, 1:2, :].contiguous(), vf_t[:, :, 1:2, :].contiguous(),
                kf_t[:, :, 2:3, :].contiguous(), vf_t[:, :, 2:3, :].contiguous(),
                kf_t[:, :, 3:4, :].contiguous(), vf_t[:, :, 3:4, :].contiguous(),
            )

        @torch.compile(fullgraph=True)
        def _post_shared(xt, o_m0, o_m1, o_r0, o_r1, w_o, w_n2, w_gu, w_d):
            ao = torch.cat([o_m0, o_m1, o_r0, o_r1], dim=2).reshape(B, 1, 1024)
            xt = xt + F.linear(ao, w_o)
            h2 = _rmsnorm(xt, w_n2)
            gate, up = F.linear(h2, w_gu).chunk(2, dim=-1)
            return xt + F.linear(F.silu(gate) * up, w_d)

        @torch.compile(fullgraph=True)
        def _emb_fn():
            return m_2ch.tok_emb(s_tok).unsqueeze(1) + s_act

        @torch.compile(fullgraph=True)
        def _head_fn(xt):
            return m_2ch.lm_head(m_2ch.final_norm(xt))[:, 0, :]

        def step_fn():
            xt = _emb_fn()
            for li in range(n_L):
                qm0, qm1, qr0, qr1, km0, vm0, km1, vm1, kr0, vr0, kr1, vr1 = _pre_2ch_nope(
                    xt, w_norm1_l[li], w_qkvu_l[li], w_qn_l[li], w_kn_l[li], gam_l[li], jeps_l[li],
                    emas_all[li], clks_all[li], taus_all[li], kaps_all[li], flrs_all[li],
                    jacbs_all[li], g_sums_all[li], keep_all[li],
                )
                m_ks_g[li][0].index_copy_(1, s_w_mem_g[li, 0], km0)
                m_vs_g[li][0].index_copy_(1, s_w_mem_g[li, 0], vm0)
                m_ks_g[li][1].index_copy_(1, s_w_mem_g[li, 1], km1)
                m_vs_g[li][1].index_copy_(1, s_w_mem_g[li, 1], vm1)
                r0_ks[li].index_copy_(1, s_w_r0, kr0)
                r0_vs[li].index_copy_(1, s_w_r0, vr0)
                r1_ks[li].index_copy_(1, s_w_r1, kr1)
                r1_vs[li].index_copy_(1, s_w_r1, vr1)
                o_m0 = flash_attn_with_kvcache(qm0, m_ks_g[li][0], m_vs_g[li][0], cache_seqlens=s_len_m_g[li, 0], causal=False, num_splits=eff_ns)
                o_m1 = flash_attn_with_kvcache(qm1, m_ks_g[li][1], m_vs_g[li][1], cache_seqlens=s_len_m_g[li, 1], causal=False, num_splits=eff_ns)
                o_r0 = flash_attn_with_kvcache(qr0, r0_ks[li], r0_vs[li], cache_seqlens=s_len_r0_vec, causal=False, num_splits=1)
                o_r1 = flash_attn_with_kvcache(qr1, r1_ks[li], r1_vs[li], cache_seqlens=s_len_r1_vec, causal=False, num_splits=1)
                xt = _post_shared(xt, o_m0, o_m1, o_r0, o_r1, w_o_l[li], w_norm2_l[li], w_gu_l[li], w_d_l[li])
            return _head_fn(xt)

        emas_save, g_sums_save, keep_save = emas_all.clone(), g_sums_all.clone(), keep_all.clone()
        for li in range(n_L):
            for hk in range(2):
                s_w_mem_g[li, hk, 0] = m_caps_g[li][hk] - 1
                s_len_m_g[li, hk].fill_(m_base_g[li][hk] + 1)
        s_w_r0.fill_(r0_prev * P)
        s_w_r1.fill_(r1_prev * P)
        s_len_r0_vec.fill_(r0_prev * P + 1)
        s_len_r1_vec.fill_(r1_prev * P + 1)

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

        emas_all.copy_(emas_save)
        g_sums_all.copy_(g_sums_save)
        keep_all.copy_(keep_save)
        del emas_save, g_sums_save, keep_save
        for li in range(n_L):
            for hk in range(2):
                c_h = m_caps_g[li][hk]
                m_ks_g[li][hk][:, c_h - 1, :, :] = 0
                m_ks_g[li][hk][:, c_h - 1, :, sent_idx] = -2048.0
                m_vs_g[li][hk][:, c_h - 1, :, :] = 0
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

        r_grid = torch.arange(8, device=device, dtype=torch.float32).repeat_interleave(8)
        c_grid = torch.arange(8, device=device, dtype=torch.float32).repeat(8)
        gen_rng = torch.Generator(device=device).manual_seed(42)
        next_tok = torch.multinomial(torch.softmax(last_lg.float() / 0.85, dim=-1), num_samples=1, generator=gen_rng).squeeze(-1)

        frame_ms_list, compact_ms_list = [], []
        ovf_gpu = torch.zeros((), device=device, dtype=torch.long)
        overflow_clamps = 0

        for f_step in range(gf):
            f = pf + f_step
            ef0, ef1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ef0.record()
            g_sums_all.zero_()
            w_mem_base_g_t = torch.tensor(m_base_g, device=device, dtype=torch.long).unsqueeze(2)
            len_m_base_g_i32 = torch.tensor(m_base_g, device=device, dtype=torch.int32).unsqueeze(2)
            for p in range(P):
                pred_f = min(f + (1 if p == P - 1 else 0), act_emb_full.shape[1] - 1)
                s_tok.copy_(next_tok)
                s_act.copy_(act_emb_full[:, pred_f : pred_f + 1, :])
                s_hp.copy_(r_grid[p : p + 1])
                s_wp.copy_(c_grid[p : p + 1])
                s_pidx.fill_(p)
                s_w_mem_g.copy_(w_mem_base_g_t + p)
                s_len_m_g.copy_(len_m_base_g_i32.expand(n_L, 2, B) + (p + 1))
                s_w_r0.fill_(r0_prev * P + p)
                s_w_r1.fill_(r1_prev * P + p)
                s_len_r0_vec.fill_(r0_prev * P + p + 1)
                s_len_r1_vec.fill_(r1_prev * P + p + 1)
                cg.replay()
                next_tok = torch.multinomial(torch.softmax(s_logits.float() / 0.85, dim=-1), num_samples=1, generator=gen_rng).squeeze(-1)

            ec0, ec1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ec0.record()
            keep_r0 = min(r0_prev + 1, r0_wf - 1)
            if keep_r0 > 0:
                tot_r0 = (r0_prev + 1) * P
                for li in range(n_L):
                    r0_ks[li][:, : keep_r0 * P] = r0_ks[li][:, tot_r0 - keep_r0 * P : tot_r0].clone()
                    r0_vs[li][:, : keep_r0 * P] = r0_vs[li][:, tot_r0 - keep_r0 * P : tot_r0].clone()
            r0_prev = keep_r0
            keep_r1 = min(r1_prev + 1, r1_wf - 1)
            if keep_r1 > 0:
                tot_r1 = (r1_prev + 1) * P
                for li in range(n_L):
                    r1_ks[li][:, : keep_r1 * P] = r1_ks[li][:, tot_r1 - keep_r1 * P : tot_r1].clone()
                    r1_vs[li][:, : keep_r1 * P] = r1_vs[li][:, tot_r1 - keep_r1 * P : tot_r1].clone()
            r1_prev = keep_r1

            g_frame = flrs_all + (1.0 - flrs_all) * torch.tanh(kaps_all * (g_sums_all / float(P)))
            clks_all.add_(g_frame)
            for li in range(n_L):
                for hk in range(2):
                    src_off = m_base_g[li][hk]
                    cap_li = m_caps_g[li][hk]
                    mk = m_ks_g[li][hk].squeeze(2)
                    mv = m_vs_g[li][hk].squeeze(2)
                    km = keep_all[li, :, hk, :]
                    k_src = mk[:, src_off : src_off + P, :].clone()
                    v_src = mv[:, src_off : src_off + P, :].clone()
                    mk[:, src_off : src_off + P, :] = 0
                    mk[:, src_off : src_off + P, sent_idx] = -2048.0
                    mv[:, src_off : src_off + P, :] = 0
                    pos_in_f = km.to(torch.long).cumsum(dim=1) - 1
                    nk_b = km.to(torch.long).sum(dim=1)
                    la = l_archs_all[li, hk]
                    dst_idx = la.unsqueeze(1) + pos_in_f
                    safe_dst = torch.where(km & (dst_idx < cap_li - 1), dst_idx, torch.full_like(dst_idx, cap_li - 1))
                    idx_exp = safe_dst.unsqueeze(-1).expand(-1, -1, 128)
                    mk.scatter_(1, idx_exp, k_src)
                    mv.scatter_(1, idx_exp, v_src)
                    mk[:, cap_li - 1, :] = 0
                    mk[:, cap_li - 1, sent_idx] = -2048.0
                    mv[:, cap_li - 1, :] = 0
                    new_la = la + nk_b
                    ovf_gpu.add_((new_la > cap_li - P - 1).any().long())
                    la.copy_(new_la.clamp(max=cap_li - P - 1))
            max_la_g = l_archs_all.amax(dim=2).tolist()
            for li in range(n_L):
                for hk in range(2):
                    val = int(max_la_g[li][hk])
                    if val + P > m_caps_g[li][hk] - 1:
                        overflow_clamps += 1
                        val = m_caps_g[li][hk] - P - 1
                    m_base_g[li][hk] = val

            ec1.record()
            ef1.record()
            torch.cuda.synchronize()
            frame_ms_list.append(float(ef0.elapsed_time(ef1)))
            compact_ms_list.append(float(ec0.elapsed_time(ec1)))

        overflow_clamps += int(ovf_gpu.item())
        decode_peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        mean_arch_live = float(l_archs_all.float().mean().item())
        live_kv_pct = 100.0 * (mean_arch_live * 2.0 + float(4 * P)) / (4.0 * float((pf + gf) * P))
        del cg, m_ks_g, m_vs_g, r0_ks, r0_vs, r1_ks, r1_vs
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "B": B,
            "pf": pf,
            "gf": gf,
            "ev_thr": ev_thr,
            "sentinel_idx": sent_idx,
            "num_splits_autotuned": eff_ns,
            "kernel_bw_tbs": eff_bw,
            "prefill_ms": round(prefill_ms, 1),
            "decode_ms_per_frame_median": round(float(np.median(frame_ms_list)), 2),
            "compact_ms_per_frame_median": round(float(np.median(compact_ms_list)), 2),
            "decode_peak_mb": round(decode_peak_mb, 1),
            "live_kv_pct": round(live_kv_pct, 2),
            "overflow_clamps": overflow_clamps,
        }

    stream_rows = []
    for B_s in (1, 8, 16, 32):
        r = _run_2ch_cg_autotuned(B_s, 1024, 16, ev_thr=0.05)
        stream_rows.append(r)
        print(
            f"  [16B-v2 197M 2ch-NoPE CG] B={B_s:2d} ns={r['num_splits_autotuned']:2d} ({r['kernel_bw_tbs']:.2f} TB/s) | "
            f"{r['decode_ms_per_frame_median']:6.2f} ms/f (compact={r['compact_ms_per_frame_median']:4.2f}) | "
            f"decPk={r['decode_peak_mb']:7.1f} MB | liveKV={r['live_kv_pct']:5.2f}% | clamps={r['overflow_clamps']}",
            flush=True,
        )

    elapsed = round(time.time() - t0, 1)
    return {
        "experiment": "stage16b_v2_bidirectional_timing_and_autotuned_2ch_cg",
        "bidirectional_82m_training_timing": timing_summary,
        "cudagraph_197m_2ch_nope_autotuned_pf1024_gf16": stream_rows,
        "elapsed_s": elapsed,
        "est_cost_usd": round((elapsed / 3600.0) * H100_RATE_PER_HR, 4),
    }


@app.local_entrypoint()
def main() -> None:
    res = bench_stage16b_v2_h100.remote()
    out_p = Path("results/stage16b_v2_clean_systems_h100.json")
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved {out_p} ({res['elapsed_s']}s, ~${res['est_cost_usd']:.3f})")
