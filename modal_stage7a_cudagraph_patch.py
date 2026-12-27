"""Stage 7A-Patch (~$0.20, ~2.5 min H100): True manual `torch.cuda.CUDAGraph()` Full-Model `T=1` Decode Roofline
+ Exact Training Forward/Backward Component Profiler.

Fixes `skipping cudagraphs due to mutated inputs (72 instances)` from `torch.compile(mode='reduce-overhead')`
by using standard `torch.compile()` + explicit `torch.cuda.CUDAGraph()` capture/replay (which supports
in-place KV writes natively with ZERO CPU dispatch overhead!).

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run modal_stage7a_cudagraph_patch.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage7a-cudagraph-patch"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy>=1.26.0")
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
)


@app.function(
    image=image,
    gpu="H100",
    timeout=1200,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage7a_cudagraph_and_profile() -> Dict[str, Any]:
    import gc
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.mrope_gqa import _apply_rotary_interleaved
    from helical_mrope.video_wm import VideoWorldModel

    t0_all = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    mgqa.USE_FLEX_ATTENTION = True
    mgqa.FORCE_REPEAT_KV_FOR_SDPA = False

    vol.reload()
    data_dir = Path("/vol/droid_vq8x8_v1")
    ckpt_dir = Path("/vol/droid_wm_82m_v1")
    index = json.loads((data_dir / "index.json").read_text())
    all_tokens = torch.load(data_dir / "tokens_i16.pt", map_location="cpu", weights_only=True)
    val_eps_160 = [e for e in index["episodes"] if e["is_val"] and e["length"] >= 160]
    eval_rng = np.random.default_rng(2026)
    val_perm = eval_rng.permutation(len(val_eps_160))
    eval_16_eps = [val_eps_160[int(i)] for i in val_perm[:16]]

    clips_144_16 = torch.stack(
        [all_tokens[e["offset"] : e["offset"] + 144].reshape(-1) for e in eval_16_eps], dim=0
    ).to(device=device, dtype=torch.long)

    def _make_prompt_len(B: int, F_len: int) -> torch.Tensor:
        base = clips_144_16[:B]
        if F_len <= 144:
            return base[:, : F_len * 64].contiguous()
        reps = (F_len + 143) // 144
        return base.repeat(1, reps)[:, : F_len * 64].contiguous()

    def _load_saved_82m(arm: str) -> VideoWorldModel:
        sd = torch.load(ckpt_dir / f"{arm}_82m_s2100.pt", map_location="cpu", weights_only=False)["model"]
        dff = VideoWorldModel.infer_dff_from_state_dict(sd)
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4,
            d_head=64, d_ff=dff, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean", ruler_window_frames=2,
        )
        m.load_state_dict(sd)
        return m.to(device=device, dtype=torch.bfloat16).eval()

    # =========================================================================
    # 1. Exact Per-Component Training Forward+Backward Breakdown (82M, B=8, 24f)
    # =========================================================================
    print("=== 1. Training Forward+Backward Component Breakdown (82M, micro_bs=8, 24f) ===", flush=True)

    def _profile_1layer_train(arm: str, d_ff: int) -> Dict[str, float]:
        torch.manual_seed(42)
        m = VideoWorldModel(
            arm=arm, vocab_size=8192, n_layers=1, d_model=768, n_heads=12, n_kv_heads=4,
            d_head=64, d_ff=d_ff, grid_hw=(8, 8), rope_base=10_000.0, slot_pool_mode="mean", ruler_window_frames=2,
        ).to(device)
        blk = m.blocks[0]
        attn = blk.attn
        mgqa.prewarm_flex_block_masks(24, 64, ((2, 0), (4, 0)), device)
        x = torch.randn((8, 24 * 64, 768), device=device, dtype=torch.bfloat16, requires_grad=True)

        def _time_op(fn, iters: int = 40) -> float:
            for _ in range(8):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = fn()
                    if isinstance(out, tuple):
                        out = out[0]
                out.float().sum().backward()
                m.zero_grad(set_to_none=True)
                if x.grad is not None:
                    x.grad = None
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = fn()
                    if isinstance(out, tuple):
                        out = out[0]
                out.float().sum().backward()
                m.zero_grad(set_to_none=True)
                if x.grad is not None:
                    x.grad = None
            e.record()
            torch.cuda.synchronize()
            return round(float(s.elapsed_time(e)) / float(iters), 3)

        # Compiled full block vs compiled attn vs compiled mlp
        torch._dynamo.reset()
        c_blk = torch.compile(lambda inp: blk(inp, n_frames=24, grid_hw=(8, 8))[0])
        ms_blk = _time_op(lambda: c_blk(x))
        torch._dynamo.reset()
        c_mlp = torch.compile(lambda inp: blk.mlp(blk.norm2(inp)))
        ms_mlp = _time_op(lambda: c_mlp(x))
        res: Dict[str, float] = {
            "compiled_1L_total_ms": ms_blk,
            "compiled_1L_mlp_ms": ms_mlp,
            "compiled_1L_attn_ms": round(ms_blk - ms_mlp, 3),
        }
        if hasattr(attn, "_compute_frame_ticks"):
            # Break down Helical attn sub-components (compiled!)
            torch._dynamo.reset()
            def _ema_only(inp):
                _, _, _, u_f = attn._project_qkvu(inp)
                gf, _, gp = attn._compute_frame_ticks(u_f, 24, (8, 8), return_patch_g=True)
                return gf.sum() + gp.sum()
            c_ema = torch.compile(_ema_only)
            res["compiled_1L_qkvu_plus_ema_ms"] = _time_op(lambda: c_ema(x))

            torch._dynamo.reset()
            def _no_sdpa_rot(inp):
                qr, kr, vr, uf = attn._project_qkvu(inp)
                gf, _, gp = attn._compute_frame_ticks(uf, 24, (8, 8), return_patch_g=True)
                zp = torch.zeros_like(gf[:, :, :1])
                cl = torch.cumsum(torch.cat([zp, gf[:, :, :-1]], dim=-1), dim=-1).repeat_interleave(64, dim=-1)
                jb = attn.get_jacobian_betas().view(1, 4, 1) * torch.log(gp.clamp(min=0.0) + attn.jacobian_eps_buf)
                rg = torch.arange(8, device=device, dtype=torch.float32).repeat_interleave(8).repeat(24)
                cg = torch.arange(8, device=device, dtype=torch.float32).repeat(8).repeat(24)
                qf, kf, vi, _ = attn._assemble_dekker_qk_and_rotate_v(qr, kr, vr, cl, rg, cg, key_jacobian_bias=jb)
                return qf.sum() + kf.sum() + vi.sum()
            c_rot = torch.compile(_no_sdpa_rot)
            res["compiled_1L_qkvu_ema_rot_dekker_ms"] = _time_op(lambda: c_rot(x))
        del m
        gc.collect()
        torch.cuda.empty_cache()
        return res

    prof_base = _profile_1layer_train("standard_mrope_2tier_w4", 2048)
    prof_jac = _profile_1layer_train("jacobian_helical_2tier_w4", 2016)
    train_profile = {
        "base_2tier_w4": prof_base,
        "jac_2tier_w4": prof_jac,
        "delta_12L_x4ga_est_ms": round((prof_jac["compiled_1L_total_ms"] - prof_base["compiled_1L_total_ms"]) * 48.0, 1),
    }
    print(f"  base_2tier_w4: {prof_base}", flush=True)
    print(f"  jac_2tier_w4:  {prof_jac}", flush=True)

    # =========================================================================
    # 2. TRUE Manual `torch.cuda.CUDAGraph()` Full-Model `T=1` Decode Roofline
    # =========================================================================
    print("\n=== 2. TRUE CUDAGraph Full-Model T=1 Decode Roofline (Zero CPU Dispatch!) ===", flush=True)

    def _bench_cudagraph_decode(
        model: VideoWorldModel,
        B: int,
        pf: int,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_thr: Optional[float] = None,
        use_paged_mean_len: bool = False,
    ) -> Dict[str, Any]:
        gc.collect()
        torch.cuda.empty_cache()
        torch._dynamo.reset()
        pr = _make_prompt_len(B, pf)
        chunk_f = 16 if (B >= 16 and pf >= 256) else 32
        P = 64

        with torch.no_grad():
            last_lg, cache = model.prefill_compacted_cache(
                pr, prompt_frames=pf, sink_window_frames=sink_window_frames,
                evict_gate_threshold=evict_thr, evict_protect_recent_frames=0,
                prefill_chunk_frames=chunk_f, gen_frames_hint=2,
            )
            stats_post = model.kv_cache_stats(cache)
            is_hel = cache["layers"][0]["kind"] == "helical"
            n_L = len(model.blocks)

            mem_ks: List[torch.Tensor] = []
            mem_vs: List[torch.Tensor] = []
            rul_ks: List[List[torch.Tensor]] = []
            rul_vs: List[List[torch.Tensor]] = []
            emas: List[torch.Tensor] = []
            clks: List[torch.Tensor] = []
            taus: List[torch.Tensor] = []
            kaps: List[torch.Tensor] = []
            flrs: List[torch.Tensor] = []
            jacbs: List[Optional[torch.Tensor]] = []

            for st in cache["layers"]:
                if is_hel:
                    if use_paged_mean_len and evict_thr is not None:
                        # PagedAttention effective KV length = mean_b(L_arch[b]) + P (no batch-max padding!)
                        l_len = max(
                            int(round(float(mg["L_arch_t"].float().mean().item()))) for mg in st["mem_groups"]
                        )
                    else:
                        l_len = max(int(mg["L_max"]) for mg in st["mem_groups"])
                    static_l = l_len + P
                    n_m = len(st["mem_groups"])
                    D_h = int(st["mem_groups"][0]["k"].shape[-1])
                    dt_k = st["mem_groups"][0]["k"].dtype
                    km_pack, vm_pack = VideoWorldModel._alloc_dekker_kv(B, n_m, static_l, D_h, device, dt_k)
                    for hk, mg in enumerate(st["mem_groups"]):
                        copy_l = min(int(mg["L_max"]), l_len)
                        if copy_l > 0:
                            km_pack[:, hk : hk + 1, :copy_l] = mg["k"][:, :, :copy_l]
                            vm_pack[:, hk : hk + 1, :copy_l] = mg["v"][:, :, :copy_l]
                    mem_ks.append(km_pack)
                    mem_vs.append(vm_pack)
                    emas.append(st["ema"].clone())
                    clks.append(st["clock"].clone())
                    taus.append(st["tau"])
                    kaps.append(st["kappa"])
                    flrs.append(st["floors"])
                    jacbs.append(st["jac_betas"])
                else:
                    l_live = int(st["mem_live_tok"])
                    static_l = l_live + 1
                    mem_ks.append(st["mem_k"][:, :, :static_l].contiguous())
                    mem_vs.append(st["mem_v"][:, :, :static_l].contiguous())
                rk_l, rv_l = [], []
                for rs in st["rulers"]:
                    rk_l.append(rs["k"].contiguous())
                    rv_l.append(rs["v"].contiguous())
                rul_ks.append(rk_l)
                rul_vs.append(rv_l)

            # Measure real branchless GPU compaction once per frame to amortize honestly over 64 tokens
            compact_ms_per_frame = 0.0
            if is_hel and evict_thr is not None:
                for st in cache["layers"]:
                    for mg in st["mem_groups"]:
                        mg["keep_q"].append(torch.rand((B, P), device=device) > 0.89)
                torch.cuda.synchronize()
                cs_c, ce_c = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                cs_c.record()
                for st in cache["layers"]:
                    for mg in st["mem_groups"]:
                        VideoWorldModel._compact_mem_group(mg, n_new_frames=1, P=P, w_prot=0, do_evict=True, tighten_hint=False)
                ce_c.record()
                torch.cuda.synchronize()
                compact_ms_per_frame = float(cs_c.elapsed_time(ce_c))

            del cache, pr
            gc.collect()
            torch.cuda.empty_cache()

            packed_kv_bytes = sum(t.numel() * t.element_size() for seq in (mem_ks, mem_vs) for t in seq) + sum(
                t.numel() * t.element_size() for lst in (rul_ks, rul_vs) for sub in lst for t in sub
            )
            dense_kv_bytes = int(stats_post["dense_kv_bytes"])

            t_f_const = torch.tensor([float(pf)], device=device, dtype=torch.float32)
            h_p_const = torch.tensor([3.0], device=device, dtype=torch.float32)
            w_p_const = torch.tensor([4.0], device=device, dtype=torch.float32)
            pos_const = torch.tensor([pf * P + 32], device=device, dtype=torch.long)

            # Pure manual torch.cuda.CUDAGraph() capture (zero CPU dispatch AND zero 30s Inductor recompile per shape!)
            def _step_eager(tok_in: torch.Tensor) -> torch.Tensor:
                xt = model.tok_emb(tok_in).unsqueeze(1)
                for li in range(n_L):
                    blk = model.blocks[li]
                    h_in = blk.norm1(xt)
                    attn = blk.attn
                    G = attn.gqa_groups
                    if is_hel:
                        q_raw, k_raw, v_raw, u_tok = attn._project_qkvu(h_in)
                        u_p = F.normalize(u_tok.reshape(B, attn.n_kv_heads, attn.d_gate).float(), p=2.0, dim=-1, eps=1e-8)
                        s_prev_p = emas[li][:, :, 0, :]
                        s_norm_p = torch.sqrt(s_prev_p.pow(2).sum(dim=-1) + 1e-6)
                        nu_p = (1.0 - (u_p * s_prev_p).sum(dim=-1) / s_norm_p).clamp(min=0.0, max=2.0)
                        g_p = flrs[li] + (1.0 - flrs[li]) * torch.tanh(kaps[li] * F.relu(nu_p - taus[li]))
                        jb = jacbs[li] * torch.log(g_p.unsqueeze(-1).clamp(min=0.0) + attn.jacobian_eps_buf) if jacbs[li] is not None else None
                        q_full, k_full, v_in, _ = attn._assemble_dekker_qk_and_rotate_v(
                            q_raw, k_raw, v_raw, clks[li].unsqueeze(-1), h_p_const, w_p_const,
                            token_positions=pos_const, key_jacobian_bias=jb,
                        )
                        n_m = mem_ks[li].shape[1]
                        mem_ks[li][:, :, -1:] = k_full[:, :n_m]
                        mem_vs[li][:, :, -1:] = v_in[:, :n_m]
                        outs = [
                            F.scaled_dot_product_attention(
                                q_full[:, : n_m * G], mem_ks[li], mem_vs[li], is_causal=False, enable_gqa=True
                            )
                        ]
                        for r_off in range(len(rul_ks[li])):
                            kv_i = n_m + r_off
                            rul_ks[li][r_off][:, :, -1:] = k_full[:, kv_i : kv_i + 1]
                            rul_vs[li][r_off][:, :, -1:] = v_in[:, kv_i : kv_i + 1]
                            outs.append(
                                F.scaled_dot_product_attention(
                                    q_full[:, kv_i * G : (kv_i + 1) * G],
                                    rul_ks[li][r_off], rul_vs[li][r_off], is_causal=False, enable_gqa=True,
                                )
                            )
                        ao = torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]
                        h_att = attn.o_proj(ao.transpose(1, 2).contiguous().view(B, 1, attn.n_heads * attn.d_head))
                    else:
                        q_f, k_f, v_f = torch.split(attn.qkv(h_in), [attn.q_dim, attn.kv_dim, attn.kv_dim], dim=-1)
                        q = attn.q_norm(q_f.reshape(B, 1, attn.n_heads, attn.d_head).transpose(1, 2))
                        k = attn.k_norm(k_f.reshape(B, 1, attn.n_kv_heads, attn.d_head).transpose(1, 2))
                        v = v_f.reshape(B, 1, attn.n_kv_heads, attn.d_head).transpose(1, 2)
                        cos, sin = attn._compute_cos_sin(t_f_const, h_p_const, w_p_const, use_base_t=False)
                        q = _apply_rotary_interleaved(q, cos, sin)
                        k = _apply_rotary_interleaved(k, cos, sin)
                        n_m = mem_ks[li].shape[1]
                        mem_ks[li][:, :, -1:] = k[:, :n_m]
                        mem_vs[li][:, :, -1:] = v[:, :n_m]
                        outs = [
                            F.scaled_dot_product_attention(
                                q[:, : n_m * G], mem_ks[li], mem_vs[li], is_causal=False, enable_gqa=True
                            )
                        ]
                        for r_off in range(len(rul_ks[li])):
                            kv_i = n_m + r_off
                            rul_ks[li][r_off][:, :, -1:] = k[:, kv_i : kv_i + 1]
                            rul_vs[li][r_off][:, :, -1:] = v[:, kv_i : kv_i + 1]
                            outs.append(
                                F.scaled_dot_product_attention(
                                    q[:, kv_i * G : (kv_i + 1) * G],
                                    rul_ks[li][r_off], rul_vs[li][r_off], is_causal=False, enable_gqa=True,
                                )
                            )
                        ao = torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]
                        h_att = attn.o_proj(ao.transpose(1, 2).contiguous().view(B, 1, attn.q_dim))
                    xt = xt + h_att
                    xt = xt + blk.mlp(blk.norm2(xt))
                return model.lm_head(model.final_norm(xt))[:, 0, :]

            static_tok = last_lg.argmax(dim=-1).contiguous()
            # Warmup on side stream before CUDAGraph capture!
            s_cap = torch.cuda.Stream()
            s_cap.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_cap):
                for _ in range(4):
                    static_out = _step_eager(static_tok)
            torch.cuda.current_stream().wait_stream(s_cap)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_out = _step_eager(static_tok)

            # Warmup replay
            for _ in range(8):
                g.replay()
            torch.cuda.synchronize()

            # Time 128 tokens (2 full frames) for rock-solid sub-ms precision!
            n_rep = 128
            ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for _ in range(n_rep):
                g.replay()
            ev_e.record()
            torch.cuda.synchronize()

            ms_per_tok_dec = float(ev_s.elapsed_time(ev_e)) / float(n_rep)
            ms_frame_dec = ms_per_tok_dec * 64.0
            ms_frame_tot = ms_frame_dec + compact_ms_per_frame
            tok_per_s = (B * 64.0 * 1000.0) / ms_frame_tot

        del g, static_out, mem_ks, mem_vs, rul_ks, rul_vs, emas, clks, _step_eager
        gc.collect()
        torch.cuda.empty_cache()

        ret_frac = float(stats_post["kv_retention_frac"])
        return {
            "B": B,
            "pf": pf,
            "dense_tokens": pf * 64,
            "ms_per_tok_decode": round(ms_per_tok_dec, 4),
            "ms_per_frame_decode": round(ms_frame_dec, 2),
            "compact_ms_per_frame": round(compact_ms_per_frame, 3),
            "ms_per_frame_total": round(ms_frame_tot, 2),
            "tok_per_s": round(tok_per_s, 1),
            "allocated_kv_mb": round(packed_kv_bytes / (1024.0 * 1024.0), 2),
            "dense_kv_mb": round(dense_kv_bytes / (1024.0 * 1024.0), 2),
            "vram_compression_ratio": round(float(dense_kv_bytes) / max(1, packed_kv_bytes), 2),
            "kv_retention_frac": round(ret_frac, 4),
        }

    m_base2 = _load_saved_82m("standard_mrope_2tier_w4")
    m_jac = _load_saved_82m("jacobian_helical_2tier_w4")

    cg_82m: Dict[str, Any] = {"B16": {}, "B1": {}}
    for pf in (144, 256, 512, 1024):
        r_d = _bench_cudagraph_decode(m_base2, B=16, pf=pf)
        r_sw = _bench_cudagraph_decode(m_base2, B=16, pf=pf, sink_window_frames=(2, 22))
        r_jd = _bench_cudagraph_decode(m_jac, B=16, pf=pf)
        r_jc = _bench_cudagraph_decode(m_jac, B=16, pf=pf, evict_thr=0.05, use_paged_mean_len=False)
        r_jp = _bench_cudagraph_decode(m_jac, B=16, pf=pf, evict_thr=0.05, use_paged_mean_len=True)
        cg_82m["B16"][f"pf{pf}"] = {
            "base2_dense": r_d,
            "base2_sink2_w22": r_sw,
            "jac2_dense": r_jd,
            "jac2_phys_contiguous": r_jc,
            "jac2_phys_paged_mean": r_jp,
            "speedup_contig_vs_base2_dense": round(r_d["ms_per_frame_total"] / r_jc["ms_per_frame_total"], 2),
            "speedup_paged_vs_base2_dense": round(r_d["ms_per_frame_total"] / r_jp["ms_per_frame_total"], 2),
        }
        print(
            f"  [82M B=16 pf={pf:4d}] base2_dense={r_d['ms_per_frame_total']:6.2f}ms/f | sink+w={r_sw['ms_per_frame_total']:5.2f}ms/f | "
            f"jac_dense={r_jd['ms_per_frame_total']:6.2f}ms/f | jac_contig={r_jc['ms_per_frame_total']:5.2f}ms/f "
            f"({cg_82m['B16'][f'pf{pf}']['speedup_contig_vs_base2_dense']:.2f}x, {r_jc['vram_compression_ratio']:.1f}x VRAM) | "
            f"jac_paged={r_jp['ms_per_frame_total']:5.2f}ms/f ({cg_82m['B16'][f'pf{pf}']['speedup_paged_vs_base2_dense']:.2f}x, {r_jp['vram_compression_ratio']:.1f}x VRAM)",
            flush=True,
        )

    for pf in (144, 256, 512, 1024):
        r_d = _bench_cudagraph_decode(m_base2, B=1, pf=pf)
        r_jc = _bench_cudagraph_decode(m_jac, B=1, pf=pf, evict_thr=0.05)
        cg_82m["B1"][f"pf{pf}"] = {
            "base2_dense": r_d,
            "jac2_phys_contiguous": r_jc,
            "speedup_vs_base2_dense": round(r_d["ms_per_frame_total"] / r_jc["ms_per_frame_total"], 2),
        }
        print(
            f"  [82M B=1  pf={pf:4d}] base2_dense={r_d['ms_per_frame_total']:5.2f}ms/f ({r_d['allocated_kv_mb']:5.1f}MB) | "
            f"jac_phys={r_jc['ms_per_frame_total']:5.2f}ms/f ({r_jc['allocated_kv_mb']:4.1f}MB, "
            f"{r_jc['vram_compression_ratio']:.1f}x VRAM, {cg_82m['B1'][f'pf{pf}']['speedup_vs_base2_dense']:.2f}x faster)",
            flush=True,
        )

    # 197M d_head=128 matched to ~10.5% empirical DROID retention (honest calibration!)
    del m_base2, m_jac
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(7)
    m_197_b = VideoWorldModel(
        arm="standard_mrope_2tier_w4", vocab_size=8192, n_layers=16, d_model=1024, n_heads=8, n_kv_heads=4, d_head=128
    ).to(device=device, dtype=torch.bfloat16).eval()
    m_197_j = VideoWorldModel(
        arm="jacobian_helical_2tier_w4", vocab_size=8192, n_layers=16, d_model=1024, n_heads=8, n_kv_heads=4, d_head=128
    ).to(device=device, dtype=torch.bfloat16).eval()
    # Calibrate deadzone on untrained 197M so empirical DROID retention ~= 10-12% (matching trained 82M!)
    for blk in m_197_j.blocks:
        with torch.no_grad():
            blk.attn.gamma_logit.fill_(-3.5)
            blk.attn.deadzone_beta.fill_(-1.5)  # tau ~= 0.20 -> ~10-12% retention at evict_thr=0.05!
    cg_197m: Dict[str, Any] = {}
    for pf in (512, 1024):
        r16_d = _bench_cudagraph_decode(m_197_b, B=16, pf=pf)
        r16_jc = _bench_cudagraph_decode(m_197_j, B=16, pf=pf, evict_thr=0.05, use_paged_mean_len=False)
        r16_jp = _bench_cudagraph_decode(m_197_j, B=16, pf=pf, evict_thr=0.05, use_paged_mean_len=True)
        r1_d = _bench_cudagraph_decode(m_197_b, B=1, pf=pf)
        r1_jc = _bench_cudagraph_decode(m_197_j, B=1, pf=pf, evict_thr=0.05)
        cg_197m[f"pf{pf}"] = {
            "B16_base2_dense": r16_d,
            "B16_jac2_contig": r16_jc,
            "B16_jac2_paged_mean": r16_jp,
            "B16_speedup_contig": round(r16_d["ms_per_frame_total"] / r16_jc["ms_per_frame_total"], 2),
            "B16_speedup_paged": round(r16_d["ms_per_frame_total"] / r16_jp["ms_per_frame_total"], 2),
            "B1_base2_dense": r1_d,
            "B1_jac2_contig": r1_jc,
            "B1_speedup": round(r1_d["ms_per_frame_total"] / r1_jc["ms_per_frame_total"], 2),
        }
        print(
            f"  [197M pf={pf:4d}] B16 dense={r16_d['ms_per_frame_total']:6.2f}ms/f ({r16_d['dense_kv_mb']/1024:.1f}GB) -> "
            f"contig={r16_jc['ms_per_frame_total']:5.2f}ms/f ({cg_197m[f'pf{pf}']['B16_speedup_contig']:.2f}x, {r16_jc['vram_compression_ratio']:.1f}x VRAM) | "
            f"paged={r16_jp['ms_per_frame_total']:5.2f}ms/f ({cg_197m[f'pf{pf}']['B16_speedup_paged']:.2f}x, {r16_jp['vram_compression_ratio']:.1f}x VRAM, ret={r16_jc['kv_retention_frac']*100:.1f}%) | "
            f"B1 {r1_d['ms_per_frame_total']:.2f}->{r1_jc['ms_per_frame_total']:.2f}ms/f ({cg_197m[f'pf{pf}']['B1_speedup']:.2f}x)",
            flush=True,
        )

    elapsed_s = time.time() - t0_all
    est_cost = elapsed_s / 3600.0 * H100_RATE_PER_HR
    print(f"\n[Stage 7A CUDAGraph Patch DONE] elapsed={elapsed_s:.1f}s (~${est_cost:.3f})", flush=True)
    return {
        "train_1layer_profile": train_profile,
        "cudagraph_roofline_82m": cg_82m,
        "cudagraph_roofline_197m": cg_197m,
        "elapsed_s": round(elapsed_s, 1),
        "est_cost_usd": round(est_cost, 3),
    }


@app.local_entrypoint()
def main() -> None:
    res = run_stage7a_cudagraph_and_profile.remote()
    p = Path("results/stage7a_systems_benchmark.json")
    data = json.loads(p.read_text()) if p.exists() else {}
    data["stage7a_cudagraph_patch"] = res
    p.write_text(json.dumps(data, indent=2))
    print(f"Merged into {p} | cost=${res['est_cost_usd']}")
