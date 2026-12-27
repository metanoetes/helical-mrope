"""Gate #8 Pre-Phase-2 Micro-Patch B (~$0.35, ~4 min H100):
Clean 4-point Inductor-fused `torch.compile()` + manual `torch.cuda.CUDAGraph()` `T=1` Decode Roofline
at `B=16, pf in {512, 1024}` on BOTH `82M` (`droid_wm_82m_v1`) AND `197M d_head=128` (calibrated `~10.5%`
DROID retention), plus `B=1, pf=1024`!

Eliminates the `~145 ms/f` unfused elementwise floor from `task-960` while capturing in-place KV writes
natively via manual `torch.cuda.CUDAGraph()` (ZERO `skipping cudagraphs due to mutated inputs`).
Explicitly separates:
  - `jac2_phys_contiguous`: true contiguous ragged `B=16` buffer (`max_b(L_arch)`)
  - `jac2_phys_paged_roofline_sim`: simulated PagedAttention mean-length roofline (`mean_b(L_arch)`)

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run modal_stage7_micropatch_inductor_cg.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage7-micropatch-inductor-cg"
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
    timeout=900,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_inductor_cudagraph_4pt() -> Dict[str, Any]:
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
    val_160 = [e for e in index["episodes"] if e["is_val"] and e["length"] >= 160]
    eval_16 = [val_160[int(i)] for i in np.random.default_rng(2026).permutation(len(val_160))[:16]]
    clips_144_16 = torch.stack(
        [all_tokens[e["offset"] : e["offset"] + 144].reshape(-1) for e in eval_16], dim=0
    ).to(device=device, dtype=torch.long)

    def _make_prompt_len(B: int, F_len: int) -> torch.Tensor:
        base = clips_144_16[:B]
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

    def _bench_inductor_cg(
        model: VideoWorldModel,
        B: int,
        pf: int,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_thr: Optional[float] = None,
        use_paged_sim: bool = False,
    ) -> Dict[str, Any]:
        gc.collect()
        torch.cuda.empty_cache()
        torch._dynamo.reset()
        pr = _make_prompt_len(B, pf)
        P = 64

        with torch.no_grad():
            last_lg, cache = model.prefill_compacted_cache(
                pr, prompt_frames=pf, sink_window_frames=sink_window_frames,
                evict_gate_threshold=evict_thr, evict_protect_recent_frames=0,
                prefill_chunk_frames=16, gen_frames_hint=2,
            )
            stats_post = model.kv_cache_stats(cache)
            is_hel = cache["layers"][0]["kind"] == "helical"
            n_L = len(model.blocks)

            mem_ks, mem_vs, rul_ks, rul_vs = [], [], [], []
            emas, clks, taus, kaps, flrs, jacbs = [], [], [], [], [], []
            for st in cache["layers"]:
                if is_hel:
                    if use_paged_sim and evict_thr is not None:
                        l_len = max(int(round(float(mg["L_arch_t"].float().mean().item()))) for mg in st["mem_groups"])
                    else:
                        l_len = max(int(mg["L_max"]) for mg in st["mem_groups"])
                    static_l = l_len + P
                    n_m = len(st["mem_groups"])
                    D_h = int(st["mem_groups"][0]["k"].shape[-1])
                    dt_k = st["mem_groups"][0]["k"].dtype
                    km_p, vm_p = VideoWorldModel._alloc_dekker_kv(B, n_m, static_l, D_h, device, dt_k)
                    for hk, mg in enumerate(st["mem_groups"]):
                        cl = min(int(mg["L_max"]), l_len)
                        if cl > 0:
                            km_p[:, hk : hk + 1, :cl] = mg["k"][:, :, :cl]
                            vm_p[:, hk : hk + 1, :cl] = mg["v"][:, :, :cl]
                    mem_ks.append(km_p)
                    mem_vs.append(vm_p)
                    emas.append(st["ema"].clone())
                    clks.append(st["clock"].clone())
                    taus.append(st["tau"])
                    kaps.append(st["kappa"])
                    flrs.append(st["floors"])
                    jacbs.append(st["jac_betas"])
                else:
                    static_l = int(st["mem_live_tok"]) + 1
                    mem_ks.append(st["mem_k"][:, :, :static_l].contiguous())
                    mem_vs.append(st["mem_v"][:, :, :static_l].contiguous())
                rul_ks.append([rs["k"].contiguous() for rs in st["rulers"]])
                rul_vs.append([rs["v"].contiguous() for rs in st["rulers"]])

            compact_ms = 0.0
            if is_hel and evict_thr is not None:
                for st in cache["layers"]:
                    for mg in st["mem_groups"]:
                        mg["keep_q"].append(torch.rand((B, P), device=device) > 0.89)
                torch.cuda.synchronize()
                cs, ce = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                cs.record()
                for st in cache["layers"]:
                    for mg in st["mem_groups"]:
                        VideoWorldModel._compact_mem_group(mg, n_new_frames=1, P=P, w_prot=0, do_evict=True, tighten_hint=False)
                ce.record()
                torch.cuda.synchronize()
                compact_ms = float(cs.elapsed_time(ce))

            del cache, pr
            gc.collect()
            torch.cuda.empty_cache()

            packed_bytes = sum(t.numel() * t.element_size() for s in (mem_ks, mem_vs) for t in s) + sum(
                t.numel() * t.element_size() for lst in (rul_ks, rul_vs) for sub in lst for t in sub
            )
            dense_bytes = int(stats_post["dense_kv_bytes"])
            t_f_c = torch.tensor([float(pf)], device=device, dtype=torch.float32)
            h_p_c = torch.tensor([3.0], device=device, dtype=torch.float32)
            w_p_c = torch.tensor([4.0], device=device, dtype=torch.float32)
            pos_c = torch.tensor([pf * P + 32], device=device, dtype=torch.long)

            # Standard Inductor fusion + manual torch.cuda.CUDAGraph()!
            @torch.compile
            def _step_inductor(tok_in: torch.Tensor) -> torch.Tensor:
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
                            q_raw, k_raw, v_raw, clks[li].unsqueeze(-1), h_p_c, w_p_c,
                            token_positions=pos_c, key_jacobian_bias=jb,
                        )
                        n_m = mem_ks[li].shape[1]
                        mem_ks[li][:, :, -1:] = k_full[:, :n_m]
                        mem_vs[li][:, :, -1:] = v_in[:, :n_m]
                        outs = [F.scaled_dot_product_attention(q_full[:, : n_m * G], mem_ks[li], mem_vs[li], is_causal=False, enable_gqa=True)]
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
                        cos, sin = attn._compute_cos_sin(t_f_c, h_p_c, w_p_c, use_base_t=False)
                        q = _apply_rotary_interleaved(q, cos, sin)
                        k = _apply_rotary_interleaved(k, cos, sin)
                        n_m = mem_ks[li].shape[1]
                        mem_ks[li][:, :, -1:] = k[:, :n_m]
                        mem_vs[li][:, :, -1:] = v[:, :n_m]
                        outs = [F.scaled_dot_product_attention(q[:, : n_m * G], mem_ks[li], mem_vs[li], is_causal=False, enable_gqa=True)]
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
            s_cap = torch.cuda.Stream()
            s_cap.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_cap):
                for _ in range(4):
                    static_out = _step_inductor(static_tok)
            torch.cuda.current_stream().wait_stream(s_cap)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_out = _step_inductor(static_tok)

            for _ in range(8):
                g.replay()
            torch.cuda.synchronize()

            n_rep = 128
            ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for _ in range(n_rep):
                g.replay()
            ev_e.record()
            torch.cuda.synchronize()

            ms_tok = float(ev_s.elapsed_time(ev_e)) / float(n_rep)
            ms_frame_dec = ms_tok * 64.0
            ms_frame_tot = ms_frame_dec + compact_ms

        del g, static_out, mem_ks, mem_vs, rul_ks, rul_vs, emas, clks, _step_inductor
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "B": B,
            "pf": pf,
            "ms_per_tok_decode": round(ms_tok, 4),
            "ms_per_frame_decode": round(ms_frame_dec, 2),
            "compact_ms_per_frame": round(compact_ms, 3),
            "ms_per_frame_total": round(ms_frame_tot, 2),
            "tok_per_s": round((B * 64.0 * 1000.0) / ms_frame_tot, 1),
            "allocated_kv_mb": round(packed_bytes / (1024.0 * 1024.0), 2),
            "dense_kv_mb": round(dense_bytes / (1024.0 * 1024.0), 2),
            "vram_compression_ratio": round(float(dense_bytes) / max(1, packed_bytes), 2),
            "kv_retention_frac": round(float(stats_post["kv_retention_frac"]), 4),
        }

    print("=== Inductor-Fused Manual CUDAGraph 4-Point Roofline (82M & 197M) ===", flush=True)
    m_b82 = _load_saved_82m("standard_mrope_2tier_w4")
    m_j82 = _load_saved_82m("jacobian_helical_2tier_w4")
    out_82: Dict[str, Any] = {}
    for pf in (512, 1024):
        rd = _bench_inductor_cg(m_b82, B=16, pf=pf)
        rsw = _bench_inductor_cg(m_b82, B=16, pf=pf, sink_window_frames=(2, 22))
        rjc = _bench_inductor_cg(m_j82, B=16, pf=pf, evict_thr=0.05, use_paged_sim=False)
        rjp = _bench_inductor_cg(m_j82, B=16, pf=pf, evict_thr=0.05, use_paged_sim=True)
        out_82[f"B16_pf{pf}"] = {
            "base2_dense": rd,
            "base2_sink2_w22": rsw,
            "jac2_phys_contiguous": rjc,
            "jac2_phys_paged_roofline_sim": rjp,
            "speedup_contig_vs_base2_dense": round(rd["ms_per_frame_total"] / rjc["ms_per_frame_total"], 2),
            "speedup_paged_sim_vs_base2_dense": round(rd["ms_per_frame_total"] / rjp["ms_per_frame_total"], 2),
        }
        print(
            f"  [82M B=16 pf={pf:4d}] dense={rd['ms_per_frame_total']:6.2f}ms/f | sink+w={rsw['ms_per_frame_total']:5.2f}ms/f | "
            f"contig={rjc['ms_per_frame_total']:5.2f}ms/f ({out_82[f'B16_pf{pf}']['speedup_contig_vs_base2_dense']:.2f}x, {rjc['vram_compression_ratio']:.1f}x VRAM) | "
            f"paged_sim={rjp['ms_per_frame_total']:5.2f}ms/f ({out_82[f'B16_pf{pf}']['speedup_paged_sim_vs_base2_dense']:.2f}x, {rjp['vram_compression_ratio']:.1f}x VRAM)",
            flush=True,
        )
    # Also B=1 pf=1024 for 82M!
    r1_d = _bench_inductor_cg(m_b82, B=1, pf=1024)
    r1_j = _bench_inductor_cg(m_j82, B=1, pf=1024, evict_thr=0.05)
    out_82["B1_pf1024"] = {
        "base2_dense": r1_d,
        "jac2_phys_contiguous": r1_j,
        "speedup_vs_base2_dense": round(r1_d["ms_per_frame_total"] / r1_j["ms_per_frame_total"], 2),
    }
    print(
        f"  [82M B=1  pf=1024] dense={r1_d['ms_per_frame_total']:5.2f}ms/f ({r1_d['allocated_kv_mb']:.1f}MB) | "
        f"jac_phys={r1_j['ms_per_frame_total']:5.2f}ms/f ({r1_j['allocated_kv_mb']:.1f}MB, "
        f"{r1_j['vram_compression_ratio']:.1f}x VRAM, {out_82['B1_pf1024']['speedup_vs_base2_dense']:.2f}x faster)",
        flush=True,
    )
    del m_b82, m_j82
    gc.collect()
    torch.cuda.empty_cache()

    torch.manual_seed(7)
    m_b197 = VideoWorldModel(
        arm="standard_mrope_2tier_w4", vocab_size=8192, n_layers=16, d_model=1024, n_heads=8, n_kv_heads=4, d_head=128
    ).to(device=device, dtype=torch.bfloat16).eval()
    m_j197 = VideoWorldModel(
        arm="jacobian_helical_2tier_w4", vocab_size=8192, n_layers=16, d_model=1024, n_heads=8, n_kv_heads=4, d_head=128
    ).to(device=device, dtype=torch.bfloat16).eval()
    for blk in m_j197.blocks:
        with torch.no_grad():
            blk.attn.gamma_logit.fill_(-3.5)
            blk.attn.deadzone_beta.fill_(-1.5)  # calibrated ~10.6% DROID retention!

    out_197: Dict[str, Any] = {}
    for pf in (512, 1024):
        rd = _bench_inductor_cg(m_b197, B=16, pf=pf)
        rjc = _bench_inductor_cg(m_j197, B=16, pf=pf, evict_thr=0.05, use_paged_sim=False)
        rjp = _bench_inductor_cg(m_j197, B=16, pf=pf, evict_thr=0.05, use_paged_sim=True)
        out_197[f"B16_pf{pf}"] = {
            "base2_dense": rd,
            "jac2_phys_contiguous": rjc,
            "jac2_phys_paged_roofline_sim": rjp,
            "speedup_contig_vs_base2_dense": round(rd["ms_per_frame_total"] / rjc["ms_per_frame_total"], 2),
            "speedup_paged_sim_vs_base2_dense": round(rd["ms_per_frame_total"] / rjp["ms_per_frame_total"], 2),
        }
        print(
            f"  [197M B=16 pf={pf:4d}] dense={rd['ms_per_frame_total']:6.2f}ms/f | "
            f"contig={rjc['ms_per_frame_total']:5.2f}ms/f ({out_197[f'B16_pf{pf}']['speedup_contig_vs_base2_dense']:.2f}x, {rjc['vram_compression_ratio']:.1f}x VRAM) | "
            f"paged_sim={rjp['ms_per_frame_total']:5.2f}ms/f ({out_197[f'B16_pf{pf}']['speedup_paged_sim_vs_base2_dense']:.2f}x, {rjp['vram_compression_ratio']:.1f}x VRAM, ret={rjc['kv_retention_frac']*100:.1f}%)",
            flush=True,
        )
    r1_d197 = _bench_inductor_cg(m_b197, B=1, pf=1024)
    r1_j197 = _bench_inductor_cg(m_j197, B=1, pf=1024, evict_thr=0.05)
    out_197["B1_pf1024"] = {
        "base2_dense": r1_d197,
        "jac2_phys_contiguous": r1_j197,
        "speedup_vs_base2_dense": round(r1_d197["ms_per_frame_total"] / r1_j197["ms_per_frame_total"], 2),
    }
    print(
        f"  [197M B=1  pf=1024] dense={r1_d197['ms_per_frame_total']:5.2f}ms/f ({r1_d197['allocated_kv_mb']:.1f}MB) | "
        f"jac_phys={r1_j197['ms_per_frame_total']:5.2f}ms/f ({r1_j197['allocated_kv_mb']:.1f}MB, "
        f"{r1_j197['vram_compression_ratio']:.1f}x VRAM, {out_197['B1_pf1024']['speedup_vs_base2_dense']:.2f}x faster)",
        flush=True,
    )

    elapsed_s = time.time() - t0_all
    est_cost = elapsed_s / 3600.0 * H100_RATE_PER_HR
    print(f"\n[Micro-Patch B Inductor-CG DONE] elapsed={elapsed_s:.1f}s (~${est_cost:.3f})", flush=True)
    return {
        "inductor_cg_82m": out_82,
        "inductor_cg_197m": out_197,
        "elapsed_s": round(elapsed_s, 1),
        "est_cost_usd": round(est_cost, 3),
    }


@app.local_entrypoint()
def main() -> None:
    res = run_inductor_cudagraph_4pt.remote()
    out_p = Path("results/stage7_micropatch_inductor_cg.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved {out_p} | cost=${res['est_cost_usd']}")
