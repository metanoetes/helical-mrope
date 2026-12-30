"""Stage 17B: Clean Isolated H100 Systems Hygiene Closure (~2 min, ~$0.15).

Closes the two systems-measurement confounds flagged in independent cold TMLR audit:
  1. Isolated `B=1` context crossover sweep (`pf in {256, 512, 1024, 2048}`, `gf=8` plus
     `(pf=1024, gf=16)` exact check) on the EXACT saved trained 81.9M command-only `seed=42`
     `v2.1` (`tau=0.005`) and `M-RoPE (2-tier)` checkpoints — executed in a fresh container
     BEFORE any `B=32` runs (logging `alloc_before_mib`, `alloc_after_mib`, `prefill_peak_mib`,
     `decode_peak_mib`) to eliminate the `+189 MiB` CUDAGraph pool carry-over.
  2. Clean same-container 81.9M 5-arm `torch._dynamo.explain` + matched 12-step warmup
     compiled training timing with `cuda:0` FlexAttention prewarming so ALL 5 architectures
     (including `M-RoPE (2-tier)`) verify `0` graph breaks apples-to-apples under the guarded
     `helical_mrope/mrope_gqa.py` module.

Writes `results/stage17b_systems_hygiene_h100.json` without touching any frozen `origin/main` JSONs.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

APP_NAME = "helical-mrope-stage17b-systems-hygiene"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30
LOCKED_TAU = 0.005
LOCKED_ARM = "event_evict_2ch_nope_2tier_w4"

FLASH_ATTN_WHL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/"
    "v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

bench_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "numpy==1.26.4",
        "einops",
        "packaging",
        FLASH_ATTN_WHL,
    )
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
    .add_local_file("modal_stage17_tmlr_fresh_test.py", remote_path="/root/modal_stage17_tmlr_fresh_test.py")
)


@app.function(image=bench_image, gpu="H100", timeout=1200, volumes={"/vol": vol})
def bench_b1_isolated_h100(seed: int = 42, steps: int = 3000) -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from flash_attn import flash_attn_with_kvcache

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.mrope_gqa import _apply_rotary_interleaved
    from helical_mrope.stage17_eval import build_fresh_disjoint_split
    from helical_mrope.video_wm import VideoWorldModel
    from modal_stage17_tmlr_fresh_test import _build_cmd_act, _compute_cmd_norm_stats, _seq_to_u_drive

    t0 = time.time()
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    mgqa.USE_FLEX_ATTENTION = False
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    vol.reload()

    w_a = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
    for _ in range(20):
        w_a = torch.mm(w_a, w_a) * 1e-4
    torch.cuda.synchronize()
    del w_a
    gc.collect()
    torch.cuda.empty_cache()

    data_dir = Path("/vol/droid_vq8x8_4m_act_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_cmd_act_v1")
    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    all_actions = torch.load(data_dir / "actions_f16.pt", map_location="cpu", weights_only=True)

    train_eps = [e for e in index["episodes"] if (not e["is_val"]) and e["length"] >= 72]
    a_mean, a_std, du3_std = _compute_cmd_norm_stats(all_actions, train_eps)
    split = build_fresh_disjoint_split(index["episodes"])
    eps_pool = split["fresh_test_64"]

    def _make_fresh_stream(B: int, pf: int, gf: int) -> Tuple[torch.Tensor, torch.Tensor]:
        need_f = pf + gf + 2
        t_rows, a_rows = [], []
        for bi in range(B):
            tk_parts, a_parts = [], []
            acc, cur_i = 0, bi * 3
            while acc < need_f:
                e = eps_pool[cur_i % len(eps_pool)]
                tk_parts.append(all_tokens[e["offset"] : e["offset"] + e["length"]])
                a_parts.append(all_actions[e["offset"] : e["offset"] + e["length"]])
                acc += int(e["length"])
                cur_i += 1
            t_rows.append(torch.cat(tk_parts, dim=0)[: pf + gf].reshape(-1))
            a_rows.append(torch.cat(a_parts, dim=0)[:need_f])
        pr = torch.stack(t_rows, dim=0)[:, : pf * 64].contiguous().to(device=device, dtype=torch.long)
        ab = _build_cmd_act(_seq_to_u_drive(torch.stack(a_rows, dim=0)), a_mean, a_std, du3_std).to(device=device)
        return pr, ab

    @torch.no_grad()
    def _autotune_ns(B: int, H_q: int, H_kv: int, seq_len: int, D: int) -> Tuple[int, float]:
        q = torch.randn((B, 1, H_q, D), device=device, dtype=torch.bfloat16)
        k = torch.randn((B, seq_len, H_kv, D), device=device, dtype=torch.bfloat16)
        v = torch.randn((B, seq_len, H_kv, D), device=device, dtype=torch.bfloat16)
        sl = torch.full((B,), seq_len, device=device, dtype=torch.int32)
        cands = [n for n in (1, 2, 4, 8, 16, 32, 64, 128) if n == 1 or seq_len >= n * 64]
        best_ns, best_ms = 1, 1e9
        for n in cands:
            for _ in range(5):
                _ = flash_attn_with_kvcache(q, k, v, cache_seqlens=sl, causal=False, num_splits=n)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(25):
                _ = flash_attn_with_kvcache(q, k, v, cache_seqlens=sl, causal=False, num_splits=n)
            e1.record()
            torch.cuda.synchronize()
            ms = float(e0.elapsed_time(e1)) / 25.0
            if ms < best_ms:
                best_ms, best_ns = ms, n
        kv_bytes = 2.0 * B * seq_len * H_kv * D * 2.0
        tb_s = (kv_bytes / (best_ms * 1e-3)) / 1e12
        del q, k, v, sl
        torch.cuda.empty_cache()
        return best_ns, round(tb_s, 2)

    def _rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).to(x.dtype)

    def _load_82m(arm: str) -> VideoWorldModel:
        p = ckpt_dir / f"{arm}_82m_cmdact_s{steps}_seed{seed}.pt"
        sd = torch.load(p, map_location="cpu", weights_only=False)["model"]
        dff = VideoWorldModel.infer_dff_from_state_dict(sd)
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
            d_head=64, d_ff=dff, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
            ruler_window_frames=2, action_dim=16,
        )
        m.load_state_dict(sd)
        if arm == LOCKED_ARM:
            m.set_jacobian_eps(1e-4)
        return m.to(device=device, dtype=torch.bfloat16).eval()

    @torch.no_grad()
    def _run_mrope_one(pf: int, gf: int) -> Dict[str, Any]:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        m_mrope = _load_82m("standard_mrope_2tier_w4")
        alloc_before = float(torch.cuda.memory_allocated(device)) / (1024.0 ** 2)
        torch.cuda.reset_peak_memory_stats(device)
        B = 1
        pr, ab = _make_fresh_stream(B, pf, gf)
        P, n_L, D_m, H_q, H_kv, D_h = 64, m_mrope.n_layers, 768, 12, 4, 64
        G_b = H_q // H_kv

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            last_lg, cache = m_mrope.prefill_compacted_cache(
                pr, prompt_frames=pf, grid_hw=(8, 8), evict_gate_threshold=None,
                evict_protect_recent_frames=0, prefill_chunk_frames=32, gen_frames_hint=gf, action_cond=ab,
            )
        torch.cuda.synchronize()
        prefill_pk_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)

        act_emb_full = cache["act_emb_full"]
        r0_prev = int(cache["layers"][0]["rulers"][0]["n_prev_frames"])
        r1_prev = int(cache["layers"][0]["rulers"][1]["n_prev_frames"])
        r0_ks, r0_vs, r1_ks, r1_vs, m_ks, m_vs = [], [], [], [], [], []
        for st in cache["layers"]:
            r0_ks.append(st["rulers"][0]["k"].transpose(1, 2).contiguous())
            r0_vs.append(st["rulers"][0]["v"].transpose(1, 2).contiguous())
            r1_ks.append(st["rulers"][1]["k"].transpose(1, 2).contiguous())
            r1_vs.append(st["rulers"][1]["v"].transpose(1, 2).contiguous())
            m_ks.append(st["mem_k"].transpose(1, 2).contiguous())
            m_vs.append(st["mem_v"].transpose(1, 2).contiguous())
        del cache, pr, ab
        gc.collect()
        torch.cuda.empty_cache()

        eff_ns, _ = _autotune_ns(B, 2 * G_b, 2, pf * P, D_h)
        s_tok = torch.zeros((B,), device=device, dtype=torch.long)
        s_act = torch.zeros((B, 1, D_m), device=device, dtype=torch.bfloat16)
        s_tf = torch.zeros((1,), device=device, dtype=torch.float32)
        s_hp = torch.zeros((1,), device=device, dtype=torch.float32)
        s_wp = torch.zeros((1,), device=device, dtype=torch.float32)
        s_w_mem = torch.zeros((1,), device=device, dtype=torch.long)
        s_w_r0 = torch.zeros((1,), device=device, dtype=torch.long)
        s_w_r1 = torch.zeros((1,), device=device, dtype=torch.long)
        s_len_m_vec = torch.zeros((B,), device=device, dtype=torch.int32)
        s_len_r0_vec = torch.zeros((B,), device=device, dtype=torch.int32)
        s_len_r1_vec = torch.zeros((B,), device=device, dtype=torch.int32)

        attn0 = m_mrope.blocks[0].attn
        inv_ft, inv_fh, inv_fw = attn0.inv_freq_t, attn0.inv_freq_h, attn0.inv_freq_w
        m_inv_perm = attn0.mrope_inv_perm
        q_dim_b, kv_dim_b = attn0.q_dim, attn0.kv_dim
        w_n1 = [b.norm1.weight for b in m_mrope.blocks]
        w_qkv = [b.attn.qkv.weight for b in m_mrope.blocks]
        w_qn = [b.attn.q_norm.weight for b in m_mrope.blocks]
        w_kn = [b.attn.k_norm.weight for b in m_mrope.blocks]
        w_o = [b.attn.o_proj.weight for b in m_mrope.blocks]
        w_n2 = [b.norm2.weight for b in m_mrope.blocks]
        w_gu = [b.mlp.w_gate_up.weight for b in m_mrope.blocks]
        w_d = [b.mlp.w_down.weight for b in m_mrope.blocks]

        @torch.compile(fullgraph=True)
        def _pre(xt, wn1, wqkv, wqn, wkn):
            h_in = _rmsnorm(xt, wn1)
            q_f, k_f, v_f = torch.split(F.linear(h_in, wqkv), [q_dim_b, kv_dim_b, kv_dim_b], dim=-1)
            q = _rmsnorm(q_f.reshape(B, 1, H_q, D_h).transpose(1, 2), wqn)
            k = _rmsnorm(k_f.reshape(B, 1, H_kv, D_h).transpose(1, 2), wkn)
            v = v_f.reshape(B, 1, H_kv, D_h)
            ang = torch.cat(
                [s_tf.unsqueeze(-1) * inv_ft.unsqueeze(0), s_hp.unsqueeze(-1) * inv_fh.unsqueeze(0), s_wp.unsqueeze(-1) * inv_fw.unsqueeze(0)],
                dim=-1,
            ).index_select(-1, m_inv_perm).view(1, 1, 1, D_h // 2)
            cos, sin = torch.cos(ang), torch.sin(ang)
            q = _apply_rotary_interleaved(q, cos, sin).transpose(1, 2)
            k = _apply_rotary_interleaved(k, cos, sin).transpose(1, 2)
            return (
                q[:, :, : 2 * G_b, :].contiguous(), q[:, :, 2 * G_b : 3 * G_b, :].contiguous(), q[:, :, 3 * G_b : 4 * G_b, :].contiguous(),
                k[:, :, :2, :].contiguous(), v[:, :, :2, :].contiguous(),
                k[:, :, 2:3, :].contiguous(), v[:, :, 2:3, :].contiguous(),
                k[:, :, 3:4, :].contiguous(), v[:, :, 3:4, :].contiguous(),
            )

        @torch.compile(fullgraph=True)
        def _post(xt, om, or0, or1, wo, wn2, wgu, wd):
            ao = torch.cat([om, or0, or1], dim=2).reshape(B, 1, D_m)
            xt = xt + F.linear(ao, wo)
            gate, up = F.linear(_rmsnorm(xt, wn2), wgu).chunk(2, dim=-1)
            return xt + F.linear(F.silu(gate) * up, wd)

        @torch.compile(fullgraph=True)
        def _emb():
            return m_mrope.tok_emb(s_tok).unsqueeze(1) + s_act

        @torch.compile(fullgraph=True)
        def _head(xt):
            return m_mrope.lm_head(m_mrope.final_norm(xt))[:, 0, :]

        def step_fn():
            xt = _emb()
            for li in range(n_L):
                qm, qr0, qr1, km, vm, kr0, vr0, kr1, vr1 = _pre(xt, w_n1[li], w_qkv[li], w_qn[li], w_kn[li])
                m_ks[li].index_copy_(1, s_w_mem, km)
                m_vs[li].index_copy_(1, s_w_mem, vm)
                r0_ks[li].index_copy_(1, s_w_r0, kr0)
                r0_vs[li].index_copy_(1, s_w_r0, vr0)
                r1_ks[li].index_copy_(1, s_w_r1, kr1)
                r1_vs[li].index_copy_(1, s_w_r1, vr1)
                om = flash_attn_with_kvcache(qm, m_ks[li], m_vs[li], cache_seqlens=s_len_m_vec, causal=False, num_splits=eff_ns)
                or0 = flash_attn_with_kvcache(qr0, r0_ks[li], r0_vs[li], cache_seqlens=s_len_r0_vec, causal=False, num_splits=1)
                or1 = flash_attn_with_kvcache(qr1, r1_ks[li], r1_vs[li], cache_seqlens=s_len_r1_vec, causal=False, num_splits=1)
                xt = _post(xt, om, or0, or1, w_o[li], w_n2[li], w_gu[li], w_d[li])
            return _head(xt)

        s_w_mem.fill_(pf * P)
        s_len_m_vec.fill_(pf * P + 1)
        s_w_r0.fill_(r0_prev * P)
        s_w_r1.fill_(r1_prev * P)
        s_len_r0_vec.fill_(r0_prev * P + 1)
        s_len_r1_vec.fill_(r1_prev * P + 1)
        s_tf.fill_(float(pf))

        st_s = torch.cuda.Stream()
        st_s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st_s):
            for _ in range(3):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = step_fn()
        torch.cuda.current_stream().wait_stream(st_s)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_logits = step_fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

        r_grid = torch.arange(8, device=device, dtype=torch.float32).repeat_interleave(8)
        c_grid = torch.arange(8, device=device, dtype=torch.float32).repeat(8)
        gen_rng = torch.Generator(device=device).manual_seed(42)
        next_tok = torch.multinomial(torch.softmax(last_lg.float() / 0.85, dim=-1), num_samples=1, generator=gen_rng).squeeze(-1)

        frame_ms_list = []
        for f_step in range(gf):
            f = pf + f_step
            ef0, ef1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ef0.record()
            s_tf.fill_(float(f))
            for p in range(P):
                pos = f * P + p
                pred_f = min(f + (1 if p == P - 1 else 0), act_emb_full.shape[1] - 1)
                s_tok.copy_(next_tok)
                s_act.copy_(act_emb_full[:, pred_f : pred_f + 1, :])
                s_hp.copy_(r_grid[p : p + 1])
                s_wp.copy_(c_grid[p : p + 1])
                s_w_mem.fill_(pos)
                s_len_m_vec.fill_(pos + 1)
                s_w_r0.fill_(r0_prev * P + p)
                s_w_r1.fill_(r1_prev * P + p)
                s_len_r0_vec.fill_(r0_prev * P + p + 1)
                s_len_r1_vec.fill_(r1_prev * P + p + 1)
                cg.replay()
                next_tok = torch.multinomial(torch.softmax(s_logits.float() / 0.85, dim=-1), num_samples=1, generator=gen_rng).squeeze(-1)
            for r_ks, r_vs, r_prev_v, r_wf in ((r0_ks, r0_vs, r0_prev, 4), (r1_ks, r1_vs, r1_prev, 2)):
                kp_r = min(r_prev_v + 1, r_wf - 1)
                if kp_r > 0:
                    tot = (r_prev_v + 1) * P
                    for li in range(n_L):
                        r_ks[li][:, : kp_r * P] = r_ks[li][:, tot - kp_r * P : tot].clone()
                        r_vs[li][:, : kp_r * P] = r_vs[li][:, tot - kp_r * P : tot].clone()
            r0_prev = min(r0_prev + 1, 3)
            r1_prev = min(r1_prev + 1, 1)
            ef1.record()
            torch.cuda.synchronize()
            frame_ms_list.append(float(ef0.elapsed_time(ef1)))

        pk_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        del cg, m_ks, m_vs, r0_ks, r0_vs, r1_ks, r1_vs, m_mrope, act_emb_full, last_lg
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        alloc_after = float(torch.cuda.memory_allocated(device)) / (1024.0 ** 2)
        return {
            "pf": pf, "gf": gf, "ctx_tokens": pf * 64,
            "alloc_before_mib": round(alloc_before, 1),
            "alloc_after_mib": round(alloc_after, 1),
            "prefill_peak_mib": round(prefill_pk_mib, 1),
            "decode_peak_mib": round(pk_mib, 1),
            "decode_ms_mean": round(float(np.mean(frame_ms_list)), 2),
        }

    @torch.no_grad()
    def _run_v21_one(pf: int, gf: int) -> Dict[str, Any]:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        m_v21 = _load_82m(LOCKED_ARM)
        alloc_before = float(torch.cuda.memory_allocated(device)) / (1024.0 ** 2)
        torch.cuda.reset_peak_memory_stats(device)
        B = 1
        pr, ab = _make_fresh_stream(B, pf, gf)
        P, n_L, D_m, H_q, H_kv, D_h = 64, m_v21.n_layers, 768, 12, 4, 64
        G_h = H_q // H_kv
        sent_idx = int(m_v21.blocks[0].attn.dekker_sentinel_idx)
        assert sent_idx == -2

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            last_lg, cache = m_v21.prefill_compacted_cache(
                pr, prompt_frames=pf, grid_hw=(8, 8), evict_gate_threshold=LOCKED_TAU,
                evict_protect_recent_frames=0, prefill_chunk_frames=32, gen_frames_hint=gf, action_cond=ab,
            )
        torch.cuda.synchronize()
        prefill_pk_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)

        act_emb_full = cache["act_emb_full"]
        r0_prev = int(cache["layers"][0]["rulers"][0]["n_prev_frames"])
        r1_prev = int(cache["layers"][0]["rulers"][1]["n_prev_frames"])
        r0_ks, r0_vs, r1_ks, r1_vs = [], [], [], []
        l_archs_all = torch.zeros((n_L, 2, B), device=device, dtype=torch.long)
        headroom = (gf + 1) * P
        m_ks_g, m_vs_g, m_base_g, m_caps_g, lm_list = [], [], [], [], []
        for li, st in enumerate(cache["layers"]):
            r0_ks.append(st["rulers"][0]["k"].transpose(1, 2).contiguous())
            r0_vs.append(st["rulers"][0]["v"].transpose(1, 2).contiguous())
            r1_ks.append(st["rulers"][1]["k"].transpose(1, 2).contiguous())
            r1_vs.append(st["rulers"][1]["v"].transpose(1, 2).contiguous())
            rk, rv, rb, rc = [], [], [], []
            for hk, mg in enumerate(st["mem_groups"]):
                lm = int(mg["L_max"])
                lm_list.append(lm)
                cap = int(((lm + headroom + 63) // 64) * 64) + 1
                kp = torch.zeros((B, cap, 1, D_h), device=device, dtype=torch.bfloat16)
                kp[:, :, :, sent_idx] = -2048.0
                vp = torch.zeros((B, cap, 1, D_h), device=device, dtype=torch.bfloat16)
                if lm > 0:
                    kp[:, :lm, 0, :] = mg["k"][:, 0, :lm, :]
                    vp[:, :lm, 0, :] = mg["v"][:, 0, :lm, :]
                l_archs_all[li, hk] = mg["L_arch_t"]
                rk.append(kp)
                rv.append(vp)
                rb.append(lm)
                rc.append(cap)
            m_ks_g.append(rk)
            m_vs_g.append(rv)
            m_base_g.append(rb)
            m_caps_g.append(rc)
        mean_lm = max(64, int(round(float(np.mean(lm_list)))))
        eff_ns, _ = _autotune_ns(B, G_h, 1, mean_lm, D_h)

        emas_all = torch.stack([st["ema"] for st in cache["layers"]], dim=0)
        clks_all = torch.stack([st["clock"] for st in cache["layers"]], dim=0)
        taus_all = torch.stack([st["tau"] for st in cache["layers"]], dim=0)
        kaps_all = torch.stack([st["kappa"] for st in cache["layers"]], dim=0)
        flrs_all = torch.stack([st["floors"] for st in cache["layers"]], dim=0)
        jacbs_all = torch.stack([st["jac_betas"] for st in cache["layers"]], dim=0)
        g_sums_all = torch.zeros_like(clks_all)
        keep_all = torch.zeros((n_L, B, 2, P), device=device, dtype=torch.bool)
        del cache, pr, ab
        gc.collect()
        torch.cuda.empty_cache()

        s_tok = torch.zeros((B,), device=device, dtype=torch.long)
        s_act = torch.zeros((B, 1, D_m), device=device, dtype=torch.bfloat16)
        s_hp = torch.zeros((1,), device=device, dtype=torch.float32)
        s_wp = torch.zeros((1,), device=device, dtype=torch.float32)
        s_pidx = torch.zeros((1,), device=device, dtype=torch.long)
        s_w_mem_g = torch.zeros((n_L, 2, 1), device=device, dtype=torch.long)
        s_w_r0 = torch.zeros((1,), device=device, dtype=torch.long)
        s_w_r1 = torch.zeros((1,), device=device, dtype=torch.long)
        s_len_m_g = torch.zeros((n_L, 2, B), device=device, dtype=torch.int32)
        s_len_r0_vec = torch.zeros((B,), device=device, dtype=torch.int32)
        s_len_r1_vec = torch.zeros((B,), device=device, dtype=torch.int32)

        attn0 = m_v21.blocks[0].attn
        inv_freq_c = attn0.inv_freq_content
        t_pidx, h_pidx, w_pidx = attn0.t_pair_idx, attn0.h_pair_idx, attn0.w_pair_idx
        m_inv_perm = attn0.mrope_inv_perm
        q_scale, z_scale, s_bf16 = float(attn0.q_scale), float(attn0.z_scale), float(attn0.s_bf16)
        d_qk_c, d_qk_rot = int(attn0.d_qk_content), int(attn0.d_qk_rot)
        q_dim_h, k_dim_h, v_dim_h, u_dim_h = attn0.q_dim, attn0.k_dim, attn0.v_dim, attn0.u_dim

        w_n1 = [b.norm1.weight for b in m_v21.blocks]
        w_qkvu = [b.attn.qkvu.weight for b in m_v21.blocks]
        w_qn = [b.attn.q_norm.weight for b in m_v21.blocks]
        w_kn = [b.attn.k_norm.weight for b in m_v21.blocks]
        gam_l = [b.attn.get_gammas().detach().view(1, H_kv, 1) for b in m_v21.blocks]
        jeps_l = [b.attn.jacobian_eps_buf for b in m_v21.blocks]
        w_o = [b.attn.o_proj.weight for b in m_v21.blocks]
        w_n2 = [b.norm2.weight for b in m_v21.blocks]
        w_gu = [b.mlp.w_gate_up.weight for b in m_v21.blocks]
        w_d = [b.mlp.w_down.weight for b in m_v21.blocks]

        @torch.compile(fullgraph=True)
        def _pre(xt, wn1, wqkvu, wqn, wkn, gam, jeps, ema_li, clk_li, tau_li, kap_li, flr_li, jacb_li, gsum_li, keep_li):
            h_in = _rmsnorm(xt, wn1)
            q_f, k_f, v_f, u_tok = torch.split(F.linear(h_in, wqkvu), [q_dim_h, k_dim_h, v_dim_h, u_dim_h], dim=-1)
            q_raw = _rmsnorm(q_f.reshape(B, 1, H_q, d_qk_c).transpose(1, 2), wqn)
            k_raw = _rmsnorm(k_f.reshape(B, 1, H_kv, d_qk_c).transpose(1, 2), wkn)
            v_in = v_f.reshape(B, 1, H_kv, D_h).transpose(1, 2)

            u_p = F.normalize(u_tok.reshape(B, H_kv, 32).float(), p=2.0, dim=-1, eps=1e-8)
            s_prev = ema_li.index_select(2, s_pidx).squeeze(2)
            nu_p = (1.0 - (u_p * s_prev).sum(dim=-1) / torch.sqrt(s_prev.pow(2).sum(dim=-1) + 1e-6)).clamp(min=0.0, max=2.0)
            ema_li.index_copy_(2, s_pidx, (gam * s_prev + (1.0 - gam) * u_p).unsqueeze(2))

            rel_p = F.relu(nu_p - tau_li)
            gsum_li.add_(rel_p)
            g_p = flr_li + (1.0 - flr_li) * torch.tanh(kap_li * rel_p)
            jb = jacb_li * torch.log(g_p.unsqueeze(-1).clamp(min=0.0) + jeps)
            keep_li.index_copy_(2, s_pidx, (g_p[:, :2] > LOCKED_TAU).unsqueeze(2))

            ct = clk_li.unsqueeze(-1)
            ang_t = ct.unsqueeze(-1) * inv_freq_c.index_select(0, t_pidx).view(1, 1, 1, -1)
            ang_h = s_hp.view(1, 1, 1, 1) * inv_freq_c.index_select(0, h_pidx).view(1, 1, 1, -1)
            ang_w = s_wp.view(1, 1, 1, 1) * inv_freq_c.index_select(0, w_pidx).view(1, 1, 1, -1)
            cos_kv = torch.cat(
                [torch.cos(ang_t), torch.cos(ang_h).expand(B, H_kv, 1, -1), torch.cos(ang_w).expand(B, H_kv, 1, -1)], dim=-1
            ).index_select(-1, m_inv_perm)
            sin_kv = torch.cat(
                [torch.sin(ang_t), torch.sin(ang_h).expand(B, H_kv, 1, -1), torch.sin(ang_w).expand(B, H_kv, 1, -1)], dim=-1
            ).index_select(-1, m_inv_perm)

            q_r = _apply_rotary_interleaved(
                q_raw[..., :d_qk_rot].view(B, H_kv, G_h, 1, d_qk_rot), cos_kv.unsqueeze(2), sin_kv.unsqueeze(2)
            ).reshape(B, H_q, 1, d_qk_rot)
            q_rot = torch.cat([q_r, q_raw[..., d_qk_rot:]], dim=-1) * q_scale
            k_rot = torch.cat([_apply_rotary_interleaved(k_raw[..., :d_qk_rot], cos_kv, sin_kv), k_raw[..., d_qk_rot:]], dim=-1)

            bk_full = jb.float() * z_scale
            bk_hi = bk_full.to(torch.bfloat16)
            bk_lo = (bk_full - bk_hi.float()).to(torch.bfloat16)
            s_c = torch.full_like(bk_hi, s_bf16)
            k_dek = torch.stack([bk_hi, bk_lo], dim=-1)
            q_dek = torch.stack([s_c, s_c], dim=-1).unsqueeze(2).expand(B, H_kv, G_h, 1, 2).reshape(B, H_q, 1, 2)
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
        def _post(xt, om0, om1, or0, or1, wo, wn2, wgu, wd):
            ao = torch.cat([om0, om1, or0, or1], dim=2).reshape(B, 1, D_m)
            xt = xt + F.linear(ao, wo)
            gate, up = F.linear(_rmsnorm(xt, wn2), wgu).chunk(2, dim=-1)
            return xt + F.linear(F.silu(gate) * up, wd)

        @torch.compile(fullgraph=True)
        def _emb():
            return m_v21.tok_emb(s_tok).unsqueeze(1) + s_act

        @torch.compile(fullgraph=True)
        def _head(xt):
            return m_v21.lm_head(m_v21.final_norm(xt))[:, 0, :]

        def step_fn():
            xt = _emb()
            for li in range(n_L):
                qm0, qm1, qr0, qr1, km0, vm0, km1, vm1, kr0, vr0, kr1, vr1 = _pre(
                    xt, w_n1[li], w_qkvu[li], w_qn[li], w_kn[li], gam_l[li], jeps_l[li],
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
                om0 = flash_attn_with_kvcache(qm0, m_ks_g[li][0], m_vs_g[li][0], cache_seqlens=s_len_m_g[li, 0], causal=False, num_splits=eff_ns)
                om1 = flash_attn_with_kvcache(qm1, m_ks_g[li][1], m_vs_g[li][1], cache_seqlens=s_len_m_g[li, 1], causal=False, num_splits=eff_ns)
                or0 = flash_attn_with_kvcache(qr0, r0_ks[li], r0_vs[li], cache_seqlens=s_len_r0_vec, causal=False, num_splits=1)
                or1 = flash_attn_with_kvcache(qr1, r1_ks[li], r1_vs[li], cache_seqlens=s_len_r1_vec, causal=False, num_splits=1)
                xt = _post(xt, om0, om1, or0, or1, w_o[li], w_n2[li], w_gu[li], w_d[li])
            return _head(xt)

        emas_save, g_sums_save, keep_save = emas_all.clone(), g_sums_all.clone(), keep_all.clone()
        for li in range(n_L):
            for hk in range(2):
                s_w_mem_g[li, hk, 0] = m_caps_g[li][hk] - 1
                s_len_m_g[li, hk].fill_(m_base_g[li][hk] + 1)
        s_w_r0.fill_(r0_prev * P)
        s_w_r1.fill_(r1_prev * P)
        s_len_r0_vec.fill_(r0_prev * P + 1)
        s_len_r1_vec.fill_(r1_prev * P + 1)

        st_s = torch.cuda.Stream()
        st_s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st_s):
            for _ in range(3):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = step_fn()
        torch.cuda.current_stream().wait_stream(st_s)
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

        frame_ms_list = []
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
            for r_ks, r_vs, r_prev_v, r_wf in ((r0_ks, r0_vs, r0_prev, 4), (r1_ks, r1_vs, r1_prev, 2)):
                kp_r = min(r_prev_v + 1, r_wf - 1)
                if kp_r > 0:
                    tot = (r_prev_v + 1) * P
                    for li in range(n_L):
                        r_ks[li][:, : kp_r * P] = r_ks[li][:, tot - kp_r * P : tot].clone()
                        r_vs[li][:, : kp_r * P] = r_vs[li][:, tot - kp_r * P : tot].clone()
            r0_prev = min(r0_prev + 1, 3)
            r1_prev = min(r1_prev + 1, 1)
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
                    idx_exp = safe_dst.unsqueeze(-1).expand(-1, -1, D_h)
                    mk.scatter_(1, idx_exp, k_src)
                    mv.scatter_(1, idx_exp, v_src)
                    mk[:, cap_li - 1, :] = 0
                    mk[:, cap_li - 1, sent_idx] = -2048.0
                    mv[:, cap_li - 1, :] = 0
                    la.copy_((la + nk_b).clamp(max=cap_li - P - 1))
            max_la_g = l_archs_all.amax(dim=2).tolist()
            for li in range(n_L):
                for hk in range(2):
                    m_base_g[li][hk] = min(int(max_la_g[li][hk]), m_caps_g[li][hk] - P - 1)
            ef1.record()
            torch.cuda.synchronize()
            frame_ms_list.append(float(ef0.elapsed_time(ef1)))

        pk_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        tot_f = pf + gf
        live_arch_f = float(l_archs_all.float().mean().item()) / float(P)
        live_kv_pct = (2.0 * live_arch_f + 4.0 + 2.0) / (4.0 * float(tot_f)) * 100.0
        del cg, m_ks_g, m_vs_g, r0_ks, r0_vs, r1_ks, r1_vs, m_v21, act_emb_full, last_lg
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        alloc_after = float(torch.cuda.memory_allocated(device)) / (1024.0 ** 2)
        return {
            "pf": pf, "gf": gf, "ctx_tokens": pf * 64,
            "alloc_before_mib": round(alloc_before, 1),
            "alloc_after_mib": round(alloc_after, 1),
            "prefill_peak_mib": round(prefill_pk_mib, 1),
            "decode_peak_mib": round(pk_mib, 1),
            "decode_ms_mean": round(float(np.mean(frame_ms_list)), 2),
            "live_kv_pct": round(live_kv_pct, 2),
        }

    pfs = [(256, 8), (512, 8), (1024, 8), (2048, 8), (1024, 16)]
    mrope_rows = [_run_mrope_one(pf, gf) for pf, gf in pfs]
    v21_rows = [_run_v21_one(pf, gf) for pf, gf in pfs]

    paired = []
    for rm, rv in zip(mrope_rows, v21_rows):
        paired.append({
            "B": 1, "pf": rm["pf"], "gf": rm["gf"], "ctx_tokens": rm["ctx_tokens"],
            "mrope_ms_mean": rm["decode_ms_mean"],
            "v21_ms_mean": rv["decode_ms_mean"],
            "speedup_mean_x": round(rm["decode_ms_mean"] / rv["decode_ms_mean"], 3),
            "mrope_decode_peak_mib": rm["decode_peak_mib"],
            "v21_decode_peak_mib": rv["decode_peak_mib"],
            "mem_reduction_x": round(rm["decode_peak_mib"] / rv["decode_peak_mib"], 3),
            "mrope_prefill_peak_mib": rm["prefill_peak_mib"],
            "v21_prefill_peak_mib": rv["prefill_peak_mib"],
            "mrope_alloc_before_mib": rm["alloc_before_mib"],
            "v21_alloc_before_mib": rv["alloc_before_mib"],
            "v21_live_kv_pct": rv["live_kv_pct"],
        })
    elapsed = round(time.time() - t0, 1)
    return {
        "b1_isolated_sweep": paired,
        "elapsed_s": elapsed,
        "est_cost_usd": round((elapsed / 3600.0) * H100_RATE_PER_HR, 3),
    }


@app.function(image=bench_image, gpu="H100", timeout=1200, volumes={"/vol": vol})
def bench_compile_zero_breaks_h100() -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.video_wm import VideoWorldModel

    t0 = time.time()
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    w_a = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
    for _ in range(20):
        w_a = torch.mm(w_a, w_a) * 1e-4
    torch.cuda.synchronize()
    del w_a
    torch.cuda.empty_cache()

    mgqa.USE_FLEX_ATTENTION = True
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False
    mgqa.prewarm_flex_block_masks(24, 64, ((2, 0), (4, 0)), device)

    torch.manual_seed(0)
    xb_fix = torch.randint(0, 8192, (8, 24 * 64), device=device, dtype=torch.long)
    ab_fix = torch.randn(8, 24, 16, device=device, dtype=torch.float32)

    arms_5 = [
        "standard_mrope_2tier_w4",
        "jacobian_nodecay_2tier_w4",
        "jacobian_helical_2tier_w4",
        "event_evict_2ch_2tier_w4",
        "event_evict_2ch_nope_2tier_w4",
    ]
    explain_train: Dict[str, Any] = {}
    explain_eval_flex: Dict[str, Any] = {}
    for arm in arms_5:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
            d_head=64, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
            ruler_window_frames=2, action_dim=16,
        ).to(device)
        def _fwd_train(x_in, a_in):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = m(x_in, n_frames=24, grid_hw=(8, 8), action_cond=a_in)
            return lg
        exp_tr = torch._dynamo.explain(_fwd_train)(xb_fix, ab_fix)
        explain_train[arm] = {
            "graph_count": int(exp_tr.graph_count),
            "graph_break_count": int(exp_tr.graph_break_count),
            "break_reasons": [str(r.reason) if hasattr(r, "reason") else str(r) for r in (exp_tr.break_reasons or [])][:3],
        }
        torch._dynamo.reset()
        def _fwd_eval(x_in, a_in):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = m(x_in, n_frames=24, grid_hw=(8, 8), action_cond=a_in)
            return lg
        exp_ev = torch._dynamo.explain(_fwd_eval)(xb_fix, ab_fix)
        explain_eval_flex[arm] = {
            "graph_count": int(exp_ev.graph_count),
            "graph_break_count": int(exp_ev.graph_break_count),
            "break_reasons": [str(r.reason) if hasattr(r, "reason") else str(r) for r in (exp_ev.break_reasons or [])][:3],
        }
        del m
        gc.collect()
        torch.cuda.empty_cache()

    arms_seq = ["standard_mrope_2tier_w4"] + arms_5 + ["standard_mrope_2tier_w4"]
    passes_12: Dict[str, List[float]] = {a: [] for a in arms_5}

    def _run_step(run_m, m, opt):
        opt.zero_grad(set_to_none=True)
        for _mb in range(4):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = run_m(xb_fix, n_frames=24, grid_hw=(8, 8), action_cond=ab_fix)
                loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb_fix[:, 1:].reshape(-1)) / 4.0
            loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    for idx_run, arm in enumerate(arms_seq):
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
            d_head=64, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean",
            ruler_window_frames=2, action_dim=16,
        ).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=4e-4, betas=(0.9, 0.95), fused=True)
        run_m = torch.compile(m)
        if idx_run == 0:
            for _ in range(4):
                _run_step(run_m, m, opt)
            torch.cuda.synchronize()
            del m, run_m, opt
            gc.collect()
            torch.cuda.empty_cache()
            continue
        for _ in range(12):
            _run_step(run_m, m, opt)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(20):
            _run_step(run_m, m, opt)
        e1.record()
        torch.cuda.synchronize()
        ms_step = round(float(e0.elapsed_time(e1)) / 20.0, 3)
        passes_12[arm].append(ms_step)
        del m, run_m, opt
        gc.collect()
        torch.cuda.empty_cache()

    base_ms = float(sum(passes_12["standard_mrope_2tier_w4"]) / len(passes_12["standard_mrope_2tier_w4"]))
    drift_pct = round(abs(passes_12["standard_mrope_2tier_w4"][0] - passes_12["standard_mrope_2tier_w4"][1]) / base_ms * 100.0, 3)
    summary = {}
    for arm in arms_5:
        ms = round(float(sum(passes_12[arm]) / len(passes_12[arm])), 3)
        summary[arm] = {
            "passes_ms": passes_12[arm],
            "ms_per_step_mean": ms,
            "tok_per_s": round(49152.0 / (ms * 1e-3), 1),
            "overhead_pct_vs_mrope": round((ms / base_ms - 1.0) * 100.0, 2),
            "dynamo_explain_train_guarded": explain_train[arm],
            "dynamo_explain_eval_flex": explain_eval_flex[arm],
        }
    elapsed = round(time.time() - t0, 1)
    return {
        "torch_version": torch.__version__,
        "flex_backward_gqa_safe": bool(mgqa._FLEX_BACKWARD_GQA_SAFE),
        "mrope_drift_pct": drift_pct,
        "arms": summary,
        "elapsed_s": elapsed,
        "est_cost_usd": round((elapsed / 3600.0) * H100_RATE_PER_HR, 3),
    }


@app.local_entrypoint()
def main() -> None:
    f_b1 = bench_b1_isolated_h100.spawn(seed=42, steps=3000)
    f_cmp = bench_compile_zero_breaks_h100.spawn()
    r_b1 = f_b1.get()
    r_cmp = f_cmp.get()
    out = {
        "stage": "17b_systems_hygiene_h100",
        "b1_isolated": r_b1,
        "compile_zero_breaks": r_cmp,
        "total_est_cost_usd": round(r_b1["est_cost_usd"] + r_cmp["est_cost_usd"], 3),
    }
    p = Path("results/stage17b_systems_hygiene_h100.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"Saved {p} (total_est_cost_usd=${out['total_est_cost_usd']})")
    print(json.dumps(out, indent=2))
