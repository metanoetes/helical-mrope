"""Stage 13A (Est $1.10 H100, Cap $2.50): Exact-Parity, Zero-Clamp Streaming CUDAGraph Benchmark
on Real Trained `197M d_head=128` Weights (`pf=1,024 -> gf=16` AND `gf=64` fresh frames!).

Directly resolves BOTH Stage 12B systems issues flagged by independent code review:
  1. **Exact Valid-Prefix Baseline (Fixing Bug 2A):**
     Replaces zero-filled unmasked SDPA on `base_2tier_dense` with Tri Dao's production FlashDecoding
     kernel (`flash_attn_with_kvcache(..., cache_seqlens=s_len)`) attending STRICTLY over valid prefix
     `[0 : f*P + p + 1]` for archive heads and `[0 : r_prev*P + p + 1]` for `(W=4, W=2)` local rulers —
     ZERO padding softmax dilution (`Z/(Z+m)`) and ZERO stale shifted ruler tails!
     Also benchmarks pure PyTorch exact boolean-masked SDPA (`base_sdpa_masked`) as a secondary reference
     and uses the FASTER exact-parity baseline as headline denominator.
  2. **Zero Bucket Clamping + Off-by-One Fix (Fixing Bug 2B):**
     Allocates static per-layer headroom `>= (gf + 1) * P + 1` so bucket overflow is mathematically
     impossible (`overflow_clamps == 0` across every batch size, horizon, and threshold), uses the
     identical `flash_attn_with_kvcache` FlashDecoding backend with exact `cache_seqlens = m_base_l + p + 1`
     so unused future headroom is never even scanned, and fixes the `cap - P - 2` off-by-one.
  3. **Mandatory Automated Per-Step Parity Gate:**
     Before timing, compares EVERY streaming engine (`base_flash_kvcache`, `base_sdpa_masked`,
     `jac_evict_tau005`, `jac_evict_tau0005`) against `VideoWorldModel.prefill_compacted_cache +
     decode_step_compacted` on identical forced token sequences across a frame boundary (`pf=16 -> gf=2`,
     `128` consecutive steps at `B=2`), logging pre-boundary and post-boundary `max/mean/p99` logit diff
     and `top1_match_pct` (aborting immediately if parity fails!).
  4. **Longer Continuous Trajectory (`gf=16` AND `gf=64` = 4,096 fresh tokens):**
     Measures true prefill amortization into end-to-end wall-clock speedup as rollout length grows.

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run --detach modal_stage13a_exact_parity_streaming.py
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage13a-exact-parity-streaming"
VOL_NAME = "constellation-hf-cache"
H100_RATE_PER_HR = 4.30

FLASH_ATTN_WHL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/"
    "v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

bench_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "numpy>=1.26.0", "einops>=0.8.0")
    .pip_install(FLASH_ATTN_WHL)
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
    timeout=2400,
    scaledown_window=2,
    single_use_containers=True,
    volumes={"/vol": vol},
)
def run_stage13a_exact_parity_streaming(steps: int = 3500) -> Dict[str, Any]:
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F
    from flash_attn import flash_attn_with_kvcache

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.mrope_gqa import _apply_rotary_interleaved, _gqa_sdpa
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
    out_vol = Path("/vol/stage13_results")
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

    def _make_fresh_stream(B: int, pf: int, gf: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
            t_rows.append(torch.cat(tk_parts, dim=0)[: pf + gf].reshape(-1))
            s_rows.append(torch.cat(st_parts, dim=0)[:need_f])
        full_tok = torch.stack(t_rows, dim=0).to(device=device, dtype=torch.long)
        pr = full_tok[:, : pf * 64].contiguous()
        ab = _build_act(torch.stack(s_rows, dim=0), s_mean, s_std, dq3_std).to(device=device)
        return pr, ab, full_tok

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
    def _autotune_num_splits(B: int, H_q: int, H_kv: int, seq_len: int, D: int) -> Tuple[int, float]:
        """Auto-tune FlashDecoding `num_splits` on H100 so both baseline and Jacobian saturate all 132 SMs."""
        q = torch.randn((B, 1, H_q, D), device=device, dtype=torch.bfloat16)
        k = torch.randn((B, seq_len, H_kv, D), device=device, dtype=torch.bfloat16)
        v = torch.randn((B, seq_len, H_kv, D), device=device, dtype=torch.bfloat16)
        seqlens = torch.full((B,), seq_len, device=device, dtype=torch.int32)
        cands = [ns for ns in (1, 2, 4, 8, 16, 32, 64, 128) if ns == 1 or seq_len >= ns * 64]
        best_ns, best_ms = 1, 1e9
        for ns in cands:
            for _ in range(5):
                _ = flash_attn_with_kvcache(q, k, v, cache_seqlens=seqlens, causal=False, num_splits=ns)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(25):
                _ = flash_attn_with_kvcache(q, k, v, cache_seqlens=seqlens, causal=False, num_splits=ns)
            e1.record()
            torch.cuda.synchronize()
            ms = float(e0.elapsed_time(e1)) / 25.0
            if ms < best_ms:
                best_ms, best_ns = ms, ns
        kv_bytes = 2.0 * B * seq_len * H_kv * D * 2.0
        tb_s = (kv_bytes / (best_ms * 1e-3)) / 1e12
        del q, k, v, seqlens
        torch.cuda.empty_cache()
        return best_ns, round(tb_s, 2)

    @torch.no_grad()
    def _run_cg_streaming(
        model: VideoWorldModel,
        B: int,
        pf: int,
        gf: int,
        mode: str,
        ev_thr: Optional[float] = None,
        forced_full_tokens: Optional[torch.Tensor] = None,
        forced_act: Optional[torch.Tensor] = None,
        collect_logits: bool = False,
        num_splits_mem: int = 0,
    ) -> Dict[str, Any]:
        """Exact-parity, zero-clamp bucketed-CUDAGraph live streaming engine.

        Supported `mode` values:
          - `"base_flash_kvcache"`: `standard_mrope_2tier_w4` using Tri Dao `flash_attn_with_kvcache`
            with exact valid-prefix `cache_seqlens` (zero padding dilution, zero stale ruler tail!).
          - `"base_sdpa_masked"`: `standard_mrope_2tier_w4` using pure PyTorch `_gqa_sdpa` +
            explicit GPU-updated boolean valid-prefix masks (zero padding dilution, zero stale tail!).
          - `"jac_flash_kvcache"`: `jacobian_helical_2tier_w4` with mathematically overflow-free
            `(gf + 1) * P + 1` bucket headroom, Dekker `-2048.0` sentinels on ragged batch gaps,
            and exact `flash_attn_with_kvcache(..., cache_seqlens=m_base_l + p + 1)` + ruler `cache_seqlens`.
        """
        assert mode in ("base_flash_kvcache", "base_sdpa_masked", "jac_flash_kvcache")
        gc.collect()
        torch.cuda.empty_cache()
        torch._dynamo.reset()

        P = 64
        H_p, W_p = 8, 8
        if forced_full_tokens is not None and forced_act is not None:
            pr = forced_full_tokens[:, : pf * P].contiguous()
            ab = forced_act
        else:
            pr, ab, _ = _make_fresh_stream(B, pf, gf)

        r_grid = torch.arange(H_p, device=device, dtype=torch.float32).repeat_interleave(W_p)
        c_grid = torch.arange(W_p, device=device, dtype=torch.float32).repeat(H_p)
        gen_rng = torch.Generator(device=device).manual_seed(13777)

        is_hel = mode == "jac_flash_kvcache"
        n_L = len(model.blocks)
        thr_val = float(ev_thr) if ev_thr is not None else -1.0

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        ev_p0, ev_p1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev_p0.record()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            last_lg, cache = model.prefill_compacted_cache(
                prompt_tokens=pr, prompt_frames=pf, grid_hw=(8, 8),
                evict_gate_threshold=ev_thr if is_hel else None,
                evict_protect_recent_frames=0,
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

        # Allocate KV caches in layout matching kernel:
        #   flash_kvcache modes -> (B, cap, H_kv, D)
        #   base_sdpa_masked    -> (B, H_kv, cap, D)
        r0_ks: List[torch.Tensor] = []
        r0_vs: List[torch.Tensor] = []
        r1_ks: List[torch.Tensor] = []
        r1_vs: List[torch.Tensor] = []
        m_ks: List[torch.Tensor] = []
        m_vs: List[torch.Tensor] = []
        m_base_l: List[int] = []
        m_caps: List[int] = []

        if mode in ("base_flash_kvcache", "jac_flash_kvcache"):
            for li, st in enumerate(cache["layers"]):
                rk0, rv0 = st["rulers"][0]["k"], st["rulers"][0]["v"]
                rk1, rv1 = st["rulers"][1]["k"], st["rulers"][1]["v"]
                r0_ks.append(rk0.transpose(1, 2).contiguous())  # (B, 4*P, 1, 128)
                r0_vs.append(rv0.transpose(1, 2).contiguous())
                r1_ks.append(rk1.transpose(1, 2).contiguous())  # (B, 2*P, 1, 128)
                r1_vs.append(rv1.transpose(1, 2).contiguous())
                st["rulers"] = []
        else:
            for li, st in enumerate(cache["layers"]):
                rk0, rv0 = st["rulers"][0]["k"], st["rulers"][0]["v"]
                rk1, rv1 = st["rulers"][1]["k"], st["rulers"][1]["v"]
                # Zero-fill uninitialized tail slots (strictly masked out by s_mask_r0/r1!)
                rk0[:, :, r0_prev * P :, :] = 0
                rv0[:, :, r0_prev * P :, :] = 0
                rk1[:, :, r1_prev * P :, :] = 0
                rv1[:, :, r1_prev * P :, :] = 0
                r0_ks.append(rk0)
                r0_vs.append(rv0)
                r1_ks.append(rk1)
                r1_vs.append(rv1)
                st["rulers"] = []

        if is_hel:
            # Per-group contiguous `(B, cap_li_hk, 1, D_h)` layout: zero strided scatter overhead AND
            # exact per-head-group bucket sizing with mathematically overflow-free `(gf+1)*P + 1` headroom!
            l_archs_all = torch.zeros((n_L, 2, B), device=device, dtype=torch.long)
            headroom = (gf + 1) * P
            m_ks_g: List[List[torch.Tensor]] = []
            m_vs_g: List[List[torch.Tensor]] = []
            m_base_g: List[List[int]] = []
            m_caps_g: List[List[int]] = []
            for li, st in enumerate(cache["layers"]):
                row_k, row_v, row_b, row_c = [], [], [], []
                D_h = int(st["mem_groups"][0]["k"].shape[-1])
                dt_k = st["mem_groups"][0]["k"].dtype
                for hk, mg in enumerate(st["mem_groups"]):
                    lm = int(mg["L_max"])
                    cap = int(((lm + headroom + 63) // 64) * 64) + 1
                    kp = torch.zeros((B, cap, 1, D_h), device=device, dtype=dt_k)
                    kp[:, :, :, -3] = -2048.0
                    vp = torch.zeros((B, cap, 1, D_h), device=device, dtype=dt_k)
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
        elif mode == "base_flash_kvcache":
            # (B, (pf + gf) * P, 2, 128) contiguous layout for Tri Dao flash_attn_with_kvcache!
            cap_m = (pf + gf) * P
            for li, st in enumerate(cache["layers"]):
                mk_t = st["mem_k"].transpose(1, 2).contiguous()  # (B, cap_m, 2, 128)
                mv_t = st["mem_v"].transpose(1, 2).contiguous()
                m_ks.append(mk_t)
                m_vs.append(mv_t)
                m_caps.append(cap_m)
                st["mem_k"] = None
                st["mem_v"] = None
        else:
            # base_sdpa_masked: (B, 2, (pf + gf) * P, 128) + exact boolean prefix masks
            cap_m = (pf + gf) * P
            for li, st in enumerate(cache["layers"]):
                mk = st["mem_k"]
                mv = st["mem_v"]
                mk[:, :, pf * P :, :] = 0
                mv[:, :, pf * P :, :] = 0
                m_ks.append(mk)
                m_vs.append(mv)
                m_caps.append(cap_m)
                st["mem_k"] = None
                st["mem_v"] = None

        del cache
        gc.collect()
        torch.cuda.empty_cache()

        # Static GPU input slots updated BEFORE every CUDAGraph replay
        s_tok = torch.zeros((B,), device=device, dtype=torch.long)
        s_act = torch.zeros((B, 1, model.d_model), device=device, dtype=torch.bfloat16)
        s_tf = torch.zeros((1,), device=device, dtype=torch.float32)
        s_hp = torch.zeros((1,), device=device, dtype=torch.float32)
        s_wp = torch.zeros((1,), device=device, dtype=torch.float32)
        s_pos = torch.zeros((1,), device=device, dtype=torch.long)
        s_pidx = torch.zeros((1,), device=device, dtype=torch.long)
        s_w_mem = torch.zeros((n_L, 1), device=device, dtype=torch.long)
        s_w_mem_g = torch.zeros((n_L, 2, 1), device=device, dtype=torch.long)
        s_w_r0 = torch.zeros((1,), device=device, dtype=torch.long)
        s_w_r1 = torch.zeros((1,), device=device, dtype=torch.long)

        # Exact valid-prefix length / mask buffers
        s_len_m_vec = torch.zeros((B,), device=device, dtype=torch.int32)
        s_len_m_g = torch.zeros((n_L, 2, B), device=device, dtype=torch.int32)
        s_len_r0_vec = torch.zeros((B,), device=device, dtype=torch.int32)
        s_len_r1_vec = torch.zeros((B,), device=device, dtype=torch.int32)

        # Auto-tune optimal H100 split-KV `num_splits` when not explicitly pinned
        eff_ns_mem = int(num_splits_mem)
        eff_bw_tbs = 0.0
        if mode == "base_flash_kvcache" and eff_ns_mem <= 0:
            eff_ns_mem, eff_bw_tbs = _autotune_num_splits(B, 4, 2, pf * P, 128)
        elif mode == "jac_flash_kvcache" and eff_ns_mem <= 0:
            mean_lm = max(64, int(round(float(np.mean([b for row in m_base_g for b in row])))))
            eff_ns_mem, eff_bw_tbs = _autotune_num_splits(B, 2, 1, mean_lm, 128)

        s_mask_m = torch.zeros((1, 1, 1, m_caps[0]), device=device, dtype=torch.bool) if mode == "base_sdpa_masked" else None
        s_mask_r0 = torch.zeros((1, 1, 1, r0_wf * P), device=device, dtype=torch.bool) if mode == "base_sdpa_masked" else None
        s_mask_r1 = torch.zeros((1, 1, 1, r1_wf * P), device=device, dtype=torch.bool) if mode == "base_sdpa_masked" else None
        if mode == "base_sdpa_masked":
            assert s_mask_m is not None and s_mask_r0 is not None and s_mask_r1 is not None
            s_mask_m[:, :, :, : pf * P] = True
            s_mask_r0[:, :, :, : r0_prev * P] = True
            s_mask_r1[:, :, :, : r1_prev * P] = True

        # Build step function for CUDAGraph capture (ONE shared compiled pre/post across all 16 layers!)
        if mode == "jac_flash_kvcache":
            # All 16 layers share identical shapes for pre-attn & post-attn -> compiles ONCE per batch size!
            attn0 = model.blocks[0].attn
            G_h = attn0.gqa_groups
            inv_freq_c = attn0.inv_freq_content
            t_pidx = attn0.t_pair_idx
            h_pidx = attn0.h_pair_idx
            w_pidx = attn0.w_pair_idx
            m_inv_perm = attn0.mrope_inv_perm
            q_scale = float(attn0.q_scale)
            z_scale = float(attn0.z_scale)
            s_bf16 = float(attn0.s_bf16)
            max_gamma = float(attn0.max_gamma)
            d_qk_c = int(attn0.d_qk_content)
            d_head_h = int(attn0.d_head)
            n_heads_h = int(attn0.n_heads)
            n_kv_h = int(attn0.n_kv_heads)
            d_gate_h = int(attn0.d_gate)
            q_dim_h, k_dim_h, v_dim_h, u_dim_h = attn0.q_dim, attn0.k_dim, attn0.v_dim, attn0.u_dim

            # Pre-stack per-layer static weights/buffers for zero-overhead dispatch inside CUDAGraph
            w_norm1_l = [blk.norm1.weight for blk in model.blocks]
            w_qkvu_l = [blk.attn.qkvu.weight for blk in model.blocks]
            w_qn_l = [blk.attn.q_norm.weight for blk in model.blocks]
            w_kn_l = [blk.attn.k_norm.weight for blk in model.blocks]
            gam_l = [blk.attn.get_gammas().detach().view(1, n_kv_h, 1) for blk in model.blocks]
            lam_l = [blk.attn.get_lambdas().detach().view(1, n_kv_h, 1) for blk in model.blocks]
            jeps_l = [blk.attn.jacobian_eps_buf for blk in model.blocks]
            w_o_l = [blk.attn.o_proj.weight for blk in model.blocks]
            w_norm2_l = [blk.norm2.weight for blk in model.blocks]
            w_gu_l = [blk.mlp.w_gate_up.weight for blk in model.blocks]
            w_d_l = [blk.mlp.w_down.weight for blk in model.blocks]

            def _rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                xf = x.float()
                return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).to(x.dtype)

            @torch.compile(fullgraph=True)
            def _pre_hel_shared(
                xt: torch.Tensor,
                w_n1: torch.Tensor,
                w_qkvu: torch.Tensor,
                w_qn: torch.Tensor,
                w_kn: torch.Tensor,
                gam: torch.Tensor,
                lam: torch.Tensor,
                jeps: torch.Tensor,
                ema_li: torch.Tensor,
                clk_li: torch.Tensor,
                tau_li: torch.Tensor,
                kap_li: torch.Tensor,
                flr_li: torch.Tensor,
                jacb_li: torch.Tensor,
                gsum_li: torch.Tensor,
                keep_li: torch.Tensor,
            ):
                h_in = _rmsnorm(xt, w_n1)
                proj = F.linear(h_in, w_qkvu)
                q_f, k_f, v_f, u_tok = torch.split(proj, [q_dim_h, k_dim_h, v_dim_h, u_dim_h], dim=-1)
                q_raw = _rmsnorm(q_f.reshape(B, 1, n_heads_h, d_qk_c).transpose(1, 2), w_qn)
                k_raw = _rmsnorm(k_f.reshape(B, 1, n_kv_h, d_qk_c).transpose(1, 2), w_kn)
                v_in = v_f.reshape(B, 1, n_kv_h, d_head_h).transpose(1, 2)

                u_p = F.normalize(u_tok.reshape(B, n_kv_h, d_gate_h).float(), p=2.0, dim=-1, eps=1e-8)
                s_prev = ema_li.index_select(2, s_pidx).squeeze(2)
                s_norm = torch.sqrt(s_prev.pow(2).sum(dim=-1) + 1e-6)
                nu_p = (1.0 - (u_p * s_prev).sum(dim=-1) / s_norm).clamp(min=0.0, max=2.0)
                new_ema = gam * s_prev + (1.0 - gam) * u_p
                ema_li.index_copy_(2, s_pidx, new_ema.unsqueeze(2))

                rel_p = F.relu(nu_p - tau_li)
                gsum_li.add_(rel_p)
                g_p = flr_li + (1.0 - flr_li) * torch.tanh(kap_li * rel_p)
                jb = jacb_li * torch.log(g_p.unsqueeze(-1).clamp(min=0.0) + jeps)
                keep_li.index_copy_(2, s_pidx, (g_p[:, :2] > thr_val).unsqueeze(2))

                # Inline M-RoPE + 14-bit Dekker coordinate assembly (exact match to HelicalMRoPEGQA)
                ct = clk_li.unsqueeze(-1)  # (B, Hk, 1)
                ang_t = ct.unsqueeze(-1) * inv_freq_c.index_select(0, t_pidx).view(1, 1, 1, -1)
                ang_h = s_hp.view(1, 1, 1, 1) * inv_freq_c.index_select(0, h_pidx).view(1, 1, 1, -1)
                ang_w = s_wp.view(1, 1, 1, 1) * inv_freq_c.index_select(0, w_pidx).view(1, 1, 1, -1)
                cos_kv = torch.cat(
                    [torch.cos(ang_t), torch.cos(ang_h).expand(B, n_kv_h, 1, -1), torch.cos(ang_w).expand(B, n_kv_h, 1, -1)],
                    dim=-1,
                ).index_select(-1, m_inv_perm)
                sin_kv = torch.cat(
                    [torch.sin(ang_t), torch.sin(ang_h).expand(B, n_kv_h, 1, -1), torch.sin(ang_w).expand(B, n_kv_h, 1, -1)],
                    dim=-1,
                ).index_select(-1, m_inv_perm)
                q_rot = (
                    _apply_rotary_interleaved(q_raw.view(B, n_kv_h, G_h, 1, d_qk_c), cos_kv.unsqueeze(2), sin_kv.unsqueeze(2))
                    .reshape(B, n_heads_h, 1, d_qk_c)
                    * q_scale
                )
                k_rot = _apply_rotary_interleaved(k_raw, cos_kv, sin_kv)

                zq_full = (lam * ct) * z_scale
                zk_full = (lam * ct + jb.float()) * z_scale
                zq_hi = zq_full.to(torch.bfloat16)
                zq_lo = (zq_full - zq_hi.float()).to(torch.bfloat16)
                zk_hi = zk_full.to(torch.bfloat16)
                zk_lo = (zk_full - zk_hi.float()).to(torch.bfloat16)
                s_c = torch.full_like(zq_hi, s_bf16)
                k_dek = torch.stack([s_c, zk_hi, s_c, zk_lo], dim=-1)
                q_dek = torch.stack([-zq_hi, s_c, -zq_lo, s_c], dim=-1).unsqueeze(2).expand(B, n_kv_h, G_h, 1, 4).reshape(
                    B, n_heads_h, 1, 4
                )
                qf_t = torch.cat([q_rot, q_dek], dim=-1).transpose(1, 2)  # (B, 1, 8, 128)
                kf_t = torch.cat([k_rot, k_dek], dim=-1).transpose(1, 2)  # (B, 1, 4, 128)
                vf_t = v_in.transpose(1, 2)
                return (
                    qf_t[:, :, :G_h, :].contiguous(),
                    qf_t[:, :, G_h : 2 * G_h, :].contiguous(),
                    qf_t[:, :, 2 * G_h : 3 * G_h, :].contiguous(),
                    qf_t[:, :, 3 * G_h : 4 * G_h, :].contiguous(),
                    kf_t[:, :, 0:1, :].contiguous(),
                    vf_t[:, :, 0:1, :].contiguous(),
                    kf_t[:, :, 1:2, :].contiguous(),
                    vf_t[:, :, 1:2, :].contiguous(),
                    kf_t[:, :, 2:3, :].contiguous(),
                    vf_t[:, :, 2:3, :].contiguous(),
                    kf_t[:, :, 3:4, :].contiguous(),
                    vf_t[:, :, 3:4, :].contiguous(),
                )

            @torch.compile(fullgraph=True)
            def _post_shared(
                xt: torch.Tensor,
                o_m0: torch.Tensor,
                o_m1: torch.Tensor,
                o_r0: torch.Tensor,
                o_r1: torch.Tensor,
                w_o: torch.Tensor,
                w_n2: torch.Tensor,
                w_gu: torch.Tensor,
                w_d: torch.Tensor,
            ) -> torch.Tensor:
                ao = torch.cat([o_m0, o_m1, o_r0, o_r1], dim=2).reshape(B, 1, n_heads_h * d_head_h)
                xt = xt + F.linear(ao, w_o)
                h2 = _rmsnorm(xt, w_n2)
                gate, up = F.linear(h2, w_gu).chunk(2, dim=-1)
                return xt + F.linear(F.silu(gate) * up, w_d)

            @torch.compile(fullgraph=True)
            def _emb_fn() -> torch.Tensor:
                return model.tok_emb(s_tok).unsqueeze(1) + s_act

            @torch.compile(fullgraph=True)
            def _head_fn(xt: torch.Tensor) -> torch.Tensor:
                return model.lm_head(model.final_norm(xt))[:, 0, :]

            def step_fn() -> torch.Tensor:
                xt = _emb_fn()
                for li in range(n_L):
                    qm0, qm1, qr0, qr1, km0, vm0, km1, vm1, kr0, vr0, kr1, vr1 = _pre_hel_shared(
                        xt, w_norm1_l[li], w_qkvu_l[li], w_qn_l[li], w_kn_l[li],
                        gam_l[li], lam_l[li], jeps_l[li],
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
                    o_m0 = flash_attn_with_kvcache(
                        qm0, m_ks_g[li][0], m_vs_g[li][0], cache_seqlens=s_len_m_g[li, 0], causal=False, num_splits=eff_ns_mem
                    )
                    o_m1 = flash_attn_with_kvcache(
                        qm1, m_ks_g[li][1], m_vs_g[li][1], cache_seqlens=s_len_m_g[li, 1], causal=False, num_splits=eff_ns_mem
                    )
                    o_r0 = flash_attn_with_kvcache(qr0, r0_ks[li], r0_vs[li], cache_seqlens=s_len_r0_vec, causal=False, num_splits=1)
                    o_r1 = flash_attn_with_kvcache(qr1, r1_ks[li], r1_vs[li], cache_seqlens=s_len_r1_vec, causal=False, num_splits=1)
                    xt = _post_shared(xt, o_m0, o_m1, o_r0, o_r1, w_o_l[li], w_norm2_l[li], w_gu_l[li], w_d_l[li])
                return _head_fn(xt)

        elif mode == "base_flash_kvcache":
            attn0 = model.blocks[0].attn
            G_b = attn0.gqa_groups
            inv_ft = attn0.inv_freq_t
            inv_fh = attn0.inv_freq_h
            inv_fw = attn0.inv_freq_w
            m_inv_perm = attn0.mrope_inv_perm
            q_dim_b, kv_dim_b = attn0.q_dim, attn0.kv_dim
            n_heads_b, n_kv_b, d_head_b = attn0.n_heads, attn0.n_kv_heads, attn0.d_head

            w_norm1_l = [blk.norm1.weight for blk in model.blocks]
            w_qkv_l = [blk.attn.qkv.weight for blk in model.blocks]
            w_qn_l = [blk.attn.q_norm.weight for blk in model.blocks]
            w_kn_l = [blk.attn.k_norm.weight for blk in model.blocks]
            w_o_l = [blk.attn.o_proj.weight for blk in model.blocks]
            w_norm2_l = [blk.norm2.weight for blk in model.blocks]
            w_gu_l = [blk.mlp.w_gate_up.weight for blk in model.blocks]
            w_d_l = [blk.mlp.w_down.weight for blk in model.blocks]

            def _rmsnorm_b(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                xf = x.float()
                return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).to(x.dtype)

            @torch.compile(fullgraph=True)
            def _pre_base_shared(
                xt: torch.Tensor,
                w_n1: torch.Tensor,
                w_qkv: torch.Tensor,
                w_qn: torch.Tensor,
                w_kn: torch.Tensor,
            ):
                h_in = _rmsnorm_b(xt, w_n1)
                q_f, k_f, v_f = torch.split(F.linear(h_in, w_qkv), [q_dim_b, kv_dim_b, kv_dim_b], dim=-1)
                q = _rmsnorm_b(q_f.reshape(B, 1, n_heads_b, d_head_b).transpose(1, 2), w_qn)
                k = _rmsnorm_b(k_f.reshape(B, 1, n_kv_b, d_head_b).transpose(1, 2), w_kn)
                v = v_f.reshape(B, 1, n_kv_b, d_head_b)  # already (B, 1, H_kv, D)!
                ang = torch.cat(
                    [s_tf.unsqueeze(-1) * inv_ft.unsqueeze(0), s_hp.unsqueeze(-1) * inv_fh.unsqueeze(0), s_wp.unsqueeze(-1) * inv_fw.unsqueeze(0)],
                    dim=-1,
                ).index_select(-1, m_inv_perm).view(1, 1, 1, d_head_b // 2)
                cos, sin = torch.cos(ang), torch.sin(ang)
                q = _apply_rotary_interleaved(q, cos, sin).transpose(1, 2)  # (B, 1, 8, 128)
                k = _apply_rotary_interleaved(k, cos, sin).transpose(1, 2)  # (B, 1, 4, 128)
                return (
                    q[:, :, : 2 * G_b, :].contiguous(),
                    q[:, :, 2 * G_b : 3 * G_b, :].contiguous(),
                    q[:, :, 3 * G_b : 4 * G_b, :].contiguous(),
                    k[:, :, :2, :].contiguous(),
                    v[:, :, :2, :].contiguous(),
                    k[:, :, 2:3, :].contiguous(),
                    v[:, :, 2:3, :].contiguous(),
                    k[:, :, 3:4, :].contiguous(),
                    v[:, :, 3:4, :].contiguous(),
                )

            @torch.compile(fullgraph=True)
            def _post_base_shared(
                xt: torch.Tensor,
                o_m: torch.Tensor,
                o_r0: torch.Tensor,
                o_r1: torch.Tensor,
                w_o: torch.Tensor,
                w_n2: torch.Tensor,
                w_gu: torch.Tensor,
                w_d: torch.Tensor,
            ) -> torch.Tensor:
                ao = torch.cat([o_m, o_r0, o_r1], dim=2).reshape(B, 1, q_dim_b)
                xt = xt + F.linear(ao, w_o)
                h2 = _rmsnorm_b(xt, w_n2)
                gate, up = F.linear(h2, w_gu).chunk(2, dim=-1)
                return xt + F.linear(F.silu(gate) * up, w_d)

            @torch.compile(fullgraph=True)
            def _emb_fn() -> torch.Tensor:
                return model.tok_emb(s_tok).unsqueeze(1) + s_act

            @torch.compile(fullgraph=True)
            def _head_fn(xt: torch.Tensor) -> torch.Tensor:
                return model.lm_head(model.final_norm(xt))[:, 0, :]

            def step_fn() -> torch.Tensor:
                xt = _emb_fn()
                for li in range(n_L):
                    qm, qr0, qr1, km, vm, kr0, vr0, kr1, vr1 = _pre_base_shared(
                        xt, w_norm1_l[li], w_qkv_l[li], w_qn_l[li], w_kn_l[li]
                    )
                    # Write via index_copy_ then run pure k_new=None FlashDecoding (exact 3.0+ TB/s split-KV path!)
                    m_ks[li].index_copy_(1, s_w_mem[0], km)
                    m_vs[li].index_copy_(1, s_w_mem[0], vm)
                    r0_ks[li].index_copy_(1, s_w_r0, kr0)
                    r0_vs[li].index_copy_(1, s_w_r0, vr0)
                    r1_ks[li].index_copy_(1, s_w_r1, kr1)
                    r1_vs[li].index_copy_(1, s_w_r1, vr1)
                    o_m = flash_attn_with_kvcache(
                        qm, m_ks[li], m_vs[li], cache_seqlens=s_len_m_vec, causal=False, num_splits=eff_ns_mem
                    )
                    o_r0 = flash_attn_with_kvcache(qr0, r0_ks[li], r0_vs[li], cache_seqlens=s_len_r0_vec, causal=False, num_splits=1)
                    o_r1 = flash_attn_with_kvcache(qr1, r1_ks[li], r1_vs[li], cache_seqlens=s_len_r1_vec, causal=False, num_splits=1)
                    xt = _post_base_shared(xt, o_m, o_r0, o_r1, w_o_l[li], w_norm2_l[li], w_gu_l[li], w_d_l[li])
                return _head_fn(xt)

        else:
            # base_sdpa_masked: pure PyTorch exact boolean prefix mask inside fullgraph torch.compile
            assert s_mask_m is not None and s_mask_r0 is not None and s_mask_r1 is not None

            @torch.compile(fullgraph=True)
            def _step_base_sdpa_masked() -> torch.Tensor:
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

                    m_ks[li].index_copy_(2, s_w_mem[0], k[:, :2])
                    m_vs[li].index_copy_(2, s_w_mem[0], v[:, :2])
                    r0_ks[li].index_copy_(2, s_w_r0, k[:, 2:3])
                    r0_vs[li].index_copy_(2, s_w_r0, v[:, 2:3])
                    r1_ks[li].index_copy_(2, s_w_r1, k[:, 3:4])
                    r1_vs[li].index_copy_(2, s_w_r1, v[:, 3:4])

                    o_m = _gqa_sdpa(q[:, : 2 * G], m_ks[li], m_vs[li], is_causal=False, attn_mask=s_mask_m)
                    o_r0 = _gqa_sdpa(q[:, 2 * G : 3 * G], r0_ks[li], r0_vs[li], is_causal=False, attn_mask=s_mask_r0)
                    o_r1 = _gqa_sdpa(q[:, 3 * G : 4 * G], r1_ks[li], r1_vs[li], is_causal=False, attn_mask=s_mask_r1)
                    ao = torch.cat([o_m, o_r0, o_r1], dim=1)
                    xt = xt + attn.o_proj(ao.transpose(1, 2).contiguous().view(B, 1, attn.q_dim))
                    xt = xt + blk.mlp(blk.norm2(xt))
                return model.lm_head(model.final_norm(xt))[:, 0, :]

            step_fn = _step_base_sdpa_masked

        # Warmup Inductor + capture CUDAGraph using harmless dummy write slots (restoring state right after!)
        if is_hel:
            emas_save = emas_all.clone()
            g_sums_save = g_sums_all.clone()
            keep_save = keep_all.clone()
            for li in range(n_L):
                for hk in range(2):
                    s_w_mem_g[li, hk, 0] = m_caps_g[li][hk] - 1  # dummy tail slot
                    s_len_m_g[li, hk].fill_(m_base_g[li][hk] + 1)
        else:
            s_w_mem.fill_(pf * P)
            s_len_m_vec.fill_(pf * P + 1)
        s_w_r0.fill_(r0_prev * P)
        s_w_r1.fill_(r1_prev * P)
        s_len_r0_vec.fill_(r0_prev * P + 1)
        s_len_r1_vec.fill_(r1_prev * P + 1)
        if mode == "base_sdpa_masked":
            assert s_mask_m is not None and s_mask_r0 is not None and s_mask_r1 is not None
            s_mask_m[:, :, :, pf * P] = True
            s_mask_r0[:, :, :, r0_prev * P] = True
            s_mask_r1[:, :, :, r1_prev * P] = True
        s_tok.zero_()
        s_act.zero_()
        s_tf.fill_(float(pf))
        s_hp.zero_()
        s_wp.zero_()
        s_pos.fill_(pf * P)
        s_pidx.zero_()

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

        # Restore exact post-prefill state after warmup & graph capture
        if is_hel:
            emas_all.copy_(emas_save)
            g_sums_all.copy_(g_sums_save)
            keep_all.copy_(keep_save)
            del emas_save, g_sums_save, keep_save
            for li in range(n_L):
                for hk in range(2):
                    c_h = m_caps_g[li][hk]
                    m_ks_g[li][hk][:, c_h - 1, :, :] = 0
                    m_ks_g[li][hk][:, c_h - 1, :, -3] = -2048.0
                    m_vs_g[li][hk][:, c_h - 1, :, :] = 0
        elif mode == "base_sdpa_masked":
            assert s_mask_m is not None and s_mask_r0 is not None and s_mask_r1 is not None
            s_mask_m[:, :, :, pf * P :] = False
            s_mask_r0[:, :, :, r0_prev * P :] = False
            s_mask_r1[:, :, :, r1_prev * P :] = False

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

        if forced_full_tokens is None:
            probs = torch.softmax(last_lg.float() / 0.85, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1, generator=gen_rng).squeeze(-1)
        else:
            next_tok = forced_full_tokens[:, pf * P]

        frame_ms_list: List[float] = []
        compact_ms_list: List[float] = []
        logits_log: List[torch.Tensor] = []
        w_mem_base_g_t = torch.tensor(m_base_g, device=device, dtype=torch.long).unsqueeze(2) if is_hel else None
        len_m_base_g_i32 = torch.tensor(m_base_g, device=device, dtype=torch.int32).unsqueeze(2) if is_hel else None
        ovf_gpu = torch.zeros((), device=device, dtype=torch.long)
        overflow_clamps = 0

        for f_step in range(gf):
            f = pf + f_step
            ef0, ef1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ef0.record()
            s_tf.fill_(float(f))
            if is_hel:
                g_sums_all.zero_()
                w_mem_base_g_t = torch.tensor(m_base_g, device=device, dtype=torch.long).unsqueeze(2)
                len_m_base_g_i32 = torch.tensor(m_base_g, device=device, dtype=torch.int32).unsqueeze(2)

            for p in range(P):
                pos = f * P + p
                pred_f = min(f + (1 if p == P - 1 else 0), act_emb_full.shape[1] - 1)
                if forced_full_tokens is not None:
                    s_tok.copy_(forced_full_tokens[:, pos])
                else:
                    s_tok.copy_(next_tok)
                s_act.copy_(act_emb_full[:, pred_f : pred_f + 1, :])
                s_hp.copy_(r_grid[p : p + 1])
                s_wp.copy_(c_grid[p : p + 1])
                s_pos.fill_(pos)
                s_pidx.fill_(p)

                if is_hel:
                    assert w_mem_base_g_t is not None and len_m_base_g_i32 is not None
                    s_w_mem_g.copy_(w_mem_base_g_t + p)
                    s_len_m_g.copy_(len_m_base_g_i32.expand(n_L, 2, B) + (p + 1))
                    s_w_r0.fill_(r0_prev * P + p)
                    s_w_r1.fill_(r1_prev * P + p)
                    s_len_r0_vec.fill_(r0_prev * P + p + 1)
                    s_len_r1_vec.fill_(r1_prev * P + p + 1)
                elif mode == "base_flash_kvcache":
                    s_w_mem.fill_(pos)
                    s_len_m_vec.fill_(pos + 1)
                    s_w_r0.fill_(r0_prev * P + p)
                    s_w_r1.fill_(r1_prev * P + p)
                    s_len_r0_vec.fill_(r0_prev * P + p + 1)
                    s_len_r1_vec.fill_(r1_prev * P + p + 1)
                else:
                    assert s_mask_m is not None and s_mask_r0 is not None and s_mask_r1 is not None
                    s_w_mem.fill_(pos)
                    s_w_r0.fill_(r0_prev * P + p)
                    s_w_r1.fill_(r1_prev * P + p)
                    s_mask_m[:, :, :, pos] = True
                    s_mask_r0[:, :, :, r0_prev * P + p] = True
                    s_mask_r1[:, :, :, r1_prev * P + p] = True

                cg.replay()

                if collect_logits:
                    logits_log.append(s_logits.float().cpu().clone())

                if forced_full_tokens is None:
                    probs = torch.softmax(s_logits.float() / 0.85, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1, generator=gen_rng).squeeze(-1)

            # Frame boundary: rolling rulers + live clock + vectorized GPU in-place compaction (TIMED!)
            ec0, ec1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ec0.record()

            keep_r0 = min(r0_prev + 1, r0_wf - 1)
            if keep_r0 > 0:
                tot_r0 = (r0_prev + 1) * P
                if mode in ("base_flash_kvcache", "jac_flash_kvcache"):
                    for li in range(n_L):
                        r0_ks[li][:, : keep_r0 * P] = r0_ks[li][:, tot_r0 - keep_r0 * P : tot_r0].clone()
                        r0_vs[li][:, : keep_r0 * P] = r0_vs[li][:, tot_r0 - keep_r0 * P : tot_r0].clone()
                else:
                    for li in range(n_L):
                        r0_ks[li][:, :, : keep_r0 * P] = r0_ks[li][:, :, tot_r0 - keep_r0 * P : tot_r0].clone()
                        r0_vs[li][:, :, : keep_r0 * P] = r0_vs[li][:, :, tot_r0 - keep_r0 * P : tot_r0].clone()
                    assert s_mask_r0 is not None
                    s_mask_r0[:, :, :, keep_r0 * P :] = False
            r0_prev = keep_r0

            keep_r1 = min(r1_prev + 1, r1_wf - 1)
            if keep_r1 > 0:
                tot_r1 = (r1_prev + 1) * P
                if mode in ("base_flash_kvcache", "jac_flash_kvcache"):
                    for li in range(n_L):
                        r1_ks[li][:, : keep_r1 * P] = r1_ks[li][:, tot_r1 - keep_r1 * P : tot_r1].clone()
                        r1_vs[li][:, : keep_r1 * P] = r1_vs[li][:, tot_r1 - keep_r1 * P : tot_r1].clone()
                else:
                    for li in range(n_L):
                        r1_ks[li][:, :, : keep_r1 * P] = r1_ks[li][:, :, tot_r1 - keep_r1 * P : tot_r1].clone()
                        r1_vs[li][:, :, : keep_r1 * P] = r1_vs[li][:, :, tot_r1 - keep_r1 * P : tot_r1].clone()
                    assert s_mask_r1 is not None
                    s_mask_r1[:, :, :, keep_r1 * P :] = False
            r1_prev = keep_r1

            if is_hel:
                g_frame = flrs_all + (1.0 - flrs_all) * torch.tanh(kaps_all * (g_sums_all / float(P)))
                clks_all.add_(g_frame)
                if ev_thr is not None:
                    D_h = m_ks_g[0][0].shape[-1]
                    for li in range(n_L):
                        for hk in range(2):
                            src_off = m_base_g[li][hk]
                            cap_li = m_caps_g[li][hk]
                            mk = m_ks_g[li][hk].squeeze(2)  # CONTIGUOUS (B, cap_li, D_h) view!
                            mv = m_vs_g[li][hk].squeeze(2)
                            km = keep_all[li, :, hk, :]  # (B, P)
                            k_src = mk[:, src_off : src_off + P, :].clone()
                            v_src = mv[:, src_off : src_off + P, :].clone()
                            mk[:, src_off : src_off + P, :] = 0
                            mk[:, src_off : src_off + P, -3] = -2048.0
                            mv[:, src_off : src_off + P, :] = 0
                            pos_in_f = km.to(torch.long).cumsum(dim=1) - 1
                            nk_b = km.to(torch.long).sum(dim=1)
                            la = l_archs_all[li, hk]
                            dst_idx = la.unsqueeze(1) + pos_in_f
                            safe_dst = torch.where(
                                km & (dst_idx < cap_li - 1), dst_idx, torch.full_like(dst_idx, cap_li - 1)
                            )
                            idx_exp = safe_dst.unsqueeze(-1).expand(-1, -1, D_h)
                            mk.scatter_(1, idx_exp, k_src)
                            mv.scatter_(1, idx_exp, v_src)
                            mk[:, cap_li - 1, :] = 0
                            mk[:, cap_li - 1, -3] = -2048.0
                            mv[:, cap_li - 1, :] = 0
                            new_la = la + nk_b
                            ovf_gpu.add_((new_la > cap_li - P - 1).any().long())
                            la.copy_(new_la.clamp(max=cap_li - P - 1))
                    max_la_g = l_archs_all.amax(dim=2).tolist()  # single batched GPU->CPU sync per frame!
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
        if is_hel:
            alloc_kv_bytes = sum(
                int(mk.numel() + mv.numel()) * 2
                for rk, rv in zip(m_ks_g, m_vs_g)
                for mk, mv in zip(rk, rv)
            ) + sum(int(rk.numel() + rv.numel()) * 2 for rk, rv in zip(r0_ks + r1_ks, r0_vs + r1_vs))
            mean_arch_live = float(l_archs_all.float().mean().item())
            live_per_grp = [mean_arch_live, mean_arch_live, float(3 * P), float(1 * P)]
            del m_ks_g, m_vs_g
        else:
            alloc_kv_bytes = sum(int(mk.numel() + mv.numel()) * 2 for mk, mv in zip(m_ks, m_vs)) + sum(
                int(rk.numel() + rv.numel()) * 2 for rk, rv in zip(r0_ks + r1_ks, r0_vs + r1_vs)
            )
            live_per_grp = [float((pf + gf) * P), float((pf + gf) * P), float(3 * P), float(1 * P)]
            del m_ks, m_vs

        dense_tok = (pf + gf) * P
        dense_4grp_bytes = 2 * n_L * B * 4 * dense_tok * 128 * 2
        del cg, r0_ks, r0_vs, r1_ks, r1_vs
        gc.collect()
        torch.cuda.empty_cache()

        arr = np.asarray(frame_ms_list, dtype=np.float64)
        carr = np.asarray(compact_ms_list, dtype=np.float64)
        out: Dict[str, Any] = {
            "B": B,
            "pf": pf,
            "gf": gf,
            "mode": mode,
            "num_splits_mem": eff_ns_mem,
            "probe_hbm_tbs": eff_bw_tbs,
            "prefill_ms": round(prefill_ms, 2),
            "total_gen_ms": round(float(arr.sum()), 2),
            "e2e_total_ms": round(prefill_ms + float(arr.sum()), 2),
            "mean_ms_per_frame": round(float(arr.mean()), 2),
            "p50_ms_per_frame": round(float(np.percentile(arr, 50)), 2),
            "p95_ms_per_frame": round(float(np.percentile(arr, 95)), 2),
            "mean_compact_ms_per_frame": round(float(carr.mean()), 2),
            "prefill_peak_mb": round(prefill_peak_mb, 2),
            "decode_peak_mb": round(decode_peak_mb, 2),
            "allocated_kv_mb": round(alloc_kv_bytes / (1024.0 ** 2), 2),
            "dense_4grp_mb": round(dense_4grp_bytes / (1024.0 ** 2), 2),
            "kv_ratio_vs_4grp": round(float(dense_4grp_bytes) / max(1, alloc_kv_bytes), 2),
            "kv_retention_frac": round(float(np.mean(live_per_grp)) / float(dense_tok), 4),
            "overflow_clamps": overflow_clamps,
        }
        if collect_logits:
            out["_logits"] = torch.stack(logits_log, dim=1)  # (B, gf*P, V)
        return out

    m_base = _load_197m("standard_mrope_2tier_w4")
    m_jac = _load_197m("jacobian_helical_2tier_w4")

    # =========================================================================
    # MANDATORY AUTOMATED PER-STEP PARITY GATE (forced identical tokens across
    # frame boundary: B=2, pf=16 -> gf=2 = 128 consecutive steps!)
    # =========================================================================
    # Quick 1-layer H100 kernel sanity diagnostic (eager vs CUDAGraph, k_new=None vs k_new!=None)
    print("\n[Stage 13A] === 1-Layer H100 FlashDecoding Roofline Check (B=16, seqlen=65536, Hq=4, Hkv=2) ===", flush=True)
    with torch.no_grad():
        qd = torch.randn((16, 1, 4, 128), device=device, dtype=torch.bfloat16)
        kd = torch.randn((16, 66560, 2, 128), device=device, dtype=torch.bfloat16)
        vd = torch.randn((16, 66560, 2, 128), device=device, dtype=torch.bfloat16)
        kn = torch.randn((16, 1, 2, 128), device=device, dtype=torch.bfloat16)
        vn = torch.randn((16, 1, 2, 128), device=device, dtype=torch.bfloat16)
        sld = torch.full((16,), 65536, device=device, dtype=torch.int32)
        for tag, fn in (
            ("k_none_ns8_eager", lambda: flash_attn_with_kvcache(qd, kd, vd, cache_seqlens=sld, causal=False, num_splits=8)),
            ("k_new_ns8_eager", lambda: flash_attn_with_kvcache(qd, kd, vd, k=kn, v=vn, cache_seqlens=sld, causal=False, num_splits=8)),
            ("k_none_ns0_eager", lambda: flash_attn_with_kvcache(qd, kd, vd, cache_seqlens=sld, causal=False, num_splits=0)),
        ):
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(25):
                fn()
            e1.record()
            torch.cuda.synchronize()
            ms = float(e0.elapsed_time(e1)) / 25.0
            bw = (2.0 * 16 * 65536 * 2 * 128 * 2.0 / (ms * 1e-3)) / 1e12
            print(f"  [Diag {tag:18s}] {ms:.3f} ms/layer ({ms*16*64:.1f} ms/f @ 16L*64tok, {bw:.2f} TB/s)", flush=True)
        # Also test CUDAGraph capture of k_none_ns8
        s_d = torch.cuda.Stream()
        s_d.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_d):
            for _ in range(3):
                _ = flash_attn_with_kvcache(qd, kd, vd, cache_seqlens=sld, causal=False, num_splits=8)
        torch.cuda.current_stream().wait_stream(s_d)
        cg_d = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_d):
            _ = flash_attn_with_kvcache(qd, kd, vd, cache_seqlens=sld, causal=False, num_splits=8)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(25):
            cg_d.replay()
        e1.record()
        torch.cuda.synchronize()
        ms_cg = float(e0.elapsed_time(e1)) / 25.0
        bw_cg = (2.0 * 16 * 65536 * 2 * 128 * 2.0 / (ms_cg * 1e-3)) / 1e12
        print(f"  [Diag {'k_none_ns8_CG':18s}] {ms_cg:.3f} ms/layer ({ms_cg*16*64:.1f} ms/f @ 16L*64tok, {bw_cg:.2f} TB/s)", flush=True)
        del qd, kd, vd, kn, vn, sld, cg_d
        torch.cuda.empty_cache()

    print("\n[Stage 13A] === Running Mandatory Per-Step Parity Gate (B=2, pf=16 -> gf=2) ===", flush=True)
    p_pr, p_ab, p_full = _make_fresh_stream(2, 16, 2)

    @torch.no_grad()
    def _ref_forced_logits(model: VideoWorldModel, ev_thr: Optional[float]) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, cache = model.prefill_compacted_cache(
                prompt_tokens=p_pr, prompt_frames=16, grid_hw=(8, 8),
                evict_gate_threshold=ev_thr, evict_protect_recent_frames=0,
                prefill_chunk_frames=16, gen_frames_hint=2, action_cond=p_ab,
            )
            lgs = []
            for f in (16, 17):
                for p in range(64):
                    lg = model.decode_step_compacted(p_full[:, f * 64 + p], f=f, p=p, cache=cache)
                    lgs.append(lg.float().cpu())
        return torch.stack(lgs, dim=1)  # (B, 128, V)

    def _compare_logits(ref_lg: torch.Tensor, cg_lg: torch.Tensor, clamps: int) -> Dict[str, Any]:
        diff = (ref_lg - cg_lg).abs()
        top1_eq = (ref_lg.argmax(dim=-1) == cg_lg.argmax(dim=-1)).float()
        f0_diff = diff[:, :64]
        f1_diff = diff[:, 64:]
        f0_top1 = float(top1_eq[:, :64].mean().item()) * 100.0
        f1_top1 = float(top1_eq[:, 64:].mean().item()) * 100.0
        return {
            "n_steps": int(ref_lg.shape[0] * ref_lg.shape[1]),
            "mean_abs_logit_diff": round(float(diff.mean().item()), 5),
            "p99_abs_logit_diff": round(float(torch.quantile(diff.reshape(-1), 0.99).item()), 5),
            "max_abs_logit_diff": round(float(diff.max().item()), 5),
            "top1_match_pct": round(float(top1_eq.mean().item()) * 100.0, 2),
            "pre_boundary_f0_mean_diff": round(float(f0_diff.mean().item()), 5),
            "post_boundary_f1_mean_diff": round(float(f1_diff.mean().item()), 5),
            "pre_boundary_f0_top1_pct": round(f0_top1, 2),
            "post_boundary_f1_top1_pct": round(f1_top1, 2),
            "overflow_clamps": int(clamps),
        }

    ref_base = _ref_forced_logits(m_base, None)
    ref_jac05 = _ref_forced_logits(m_jac, 0.05)
    ref_jac005 = _ref_forced_logits(m_jac, 0.005)

    parity_report: Dict[str, Any] = {}
    for label, mod, mode_s, ev_v, ref_t in (
        ("base_flash_kvcache", m_base, "base_flash_kvcache", None, ref_base),
        ("base_sdpa_masked", m_base, "base_sdpa_masked", None, ref_base),
        ("jac_evict_tau005", m_jac, "jac_flash_kvcache", 0.05, ref_jac05),
        ("jac_evict_tau0005", m_jac, "jac_flash_kvcache", 0.005, ref_jac005),
    ):
        r_par = _run_cg_streaming(
            mod, B=2, pf=16, gf=2, mode=mode_s, ev_thr=ev_v,
            forced_full_tokens=p_full, forced_act=p_ab, collect_logits=True,
        )
        rep = _compare_logits(ref_t, r_par["_logits"], r_par["overflow_clamps"])
        parity_report[label] = rep
        print(f"  [PARITY {label:20s}] {json.dumps(rep)}", flush=True)
        assert rep["overflow_clamps"] == 0, f"Parity clamp failure on {label}"
        assert rep["mean_abs_logit_diff"] < 0.10, f"Parity logit diff too large on {label}: {rep}"
        assert rep["top1_match_pct"] >= 97.0, f"Parity top1 match too low on {label}: {rep}"

    print("[Stage 13A] ALL 4 PARITY GATES PASSED! Proceeding to H100 streaming benchmarks...\n", flush=True)
    del ref_base, ref_jac05, ref_jac005, p_pr, p_ab, p_full
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # TIMED LIVE-EVOLVING STREAMING BENCHMARKS (pf=1,024 -> gf=16 AND gf=64)
    # =========================================================================
    results: Dict[str, Any] = {
        "stage": "13A_exact_parity_cudagraph_streaming_197m",
        "gpu": torch.cuda.get_device_name(0),
        "mode": (
            "Semantically-exact, zero-clamp bucketed-CUDAGraph live streaming using Tri Dao "
            "flash_attn_with_kvcache (exact valid-prefix cache_seqlens on BOTH M-RoPE baseline "
            "and compacted Jacobian; zero padding dilution, zero stale ruler tail, zero bucket clamps)"
        ),
        "parity_gate_B2_pf16_gf2": parity_report,
        "regimes": {},
    }

    # Regimes:
    #   gf=16 (1,024 new tokens): B ∈ {1, 8, 16, 32} (apples-to-apples with Stage 12B)
    #   gf=64 (4,096 new tokens): B ∈ {1, 8, 16}     (4x longer continuous trajectory & prefill amortization!)
    regime_specs = [
        (1, 1024, 16, True),
        (8, 1024, 16, False),
        (16, 1024, 16, False),
        (32, 1024, 16, False),
        (1, 1024, 64, False),
        (8, 1024, 64, False),
        (16, 1024, 64, False),
    ]

    for B_v, pf_v, gf_v, run_sdpa_ref in regime_specs:
        key = f"B{B_v}_pf{pf_v}_gf{gf_v}"
        print(f"\n[Stage 13A] Running exact-parity streaming {key}...", flush=True)
        rec: Dict[str, Any] = {}

        rb_flash = _run_cg_streaming(m_base, B_v, pf_v, gf_v, mode="base_flash_kvcache", ev_thr=None)
        rec["base_2tier_flash_kvcache"] = rb_flash

        if run_sdpa_ref:
            try:
                rb_sdpa = _run_cg_streaming(m_base, B_v, pf_v, gf_v, mode="base_sdpa_masked", ev_thr=None)
                rec["base_2tier_sdpa_masked"] = rb_sdpa
            except RuntimeError as exc:
                rec["base_2tier_sdpa_masked"] = {"oom_or_error": str(exc)}
                rb_sdpa = None
                gc.collect()
                torch.cuda.empty_cache()
        else:
            rb_sdpa = None

        # Choose the FASTEST semantically-exact baseline as official denominator!
        rb_best = rb_flash
        best_base_name = "base_2tier_flash_kvcache"
        if rb_sdpa is not None and rb_sdpa["mean_ms_per_frame"] < rb_flash["mean_ms_per_frame"]:
            rb_best = rb_sdpa
            best_base_name = "base_2tier_sdpa_masked"
        rec["fastest_exact_baseline"] = best_base_name

        for lbl, thr in (("jac_evict_tau005", 0.05), ("jac_evict_tau0005", 0.005)):
            rj = _run_cg_streaming(m_jac, B_v, pf_v, gf_v, mode="jac_flash_kvcache", ev_thr=thr)
            assert rj["overflow_clamps"] == 0, f"Unexpected clamp on {key} {lbl}: {rj['overflow_clamps']}"
            rj["decode_speedup_vs_2tier"] = round(rb_best["mean_ms_per_frame"] / max(rj["mean_ms_per_frame"], 1e-6), 2)
            rj["e2e_speedup_vs_2tier"] = round(rb_best["e2e_total_ms"] / max(rj["e2e_total_ms"], 1e-6), 2)
            rj["kv_ratio_vs_timed_2tier"] = round(rb_best["allocated_kv_mb"] / max(rj["allocated_kv_mb"], 1e-6), 2)
            rj["decode_peak_vram_ratio_vs_2tier"] = round(rb_best["decode_peak_mb"] / max(rj["decode_peak_mb"], 1e-6), 2)
            rec[lbl] = rj

        results["regimes"][key] = rec
        r5 = rec["jac_evict_tau005"]
        r05 = rec["jac_evict_tau0005"]
        sdpa_str = f" | sdpaMask={rb_sdpa['mean_ms_per_frame']:.1f}ms/f" if rb_sdpa is not None else ""
        print(
            f"  [{key}] baseFlash={rb_flash['mean_ms_per_frame']:.1f}ms/f (ns={rb_flash['num_splits_mem']}, "
            f"bw={rb_flash['probe_hbm_tbs']:.2f}TB/s, pre={rb_flash['prefill_ms']:.0f}ms, "
            f"KV={rb_flash['allocated_kv_mb']:.0f}MB, decPk={rb_flash['decode_peak_mb']:.0f}MB){sdpa_str}\n"
            f"         Jac(.05)={r5['mean_ms_per_frame']:.1f}ms/f (ns={r5['num_splits_mem']}, comp={r5['mean_compact_ms_per_frame']:.1f}ms, "
            f"{r5['decode_speedup_vs_2tier']:.2f}x dec, {r5['e2e_speedup_vs_2tier']:.2f}x e2e, "
            f"KV={r5['allocated_kv_mb']:.0f}MB [{r5['kv_ratio_vs_timed_2tier']:.2f}x 2T / {r5['kv_ratio_vs_4grp']:.2f}x 4g], "
            f"decPk={r5['decode_peak_mb']:.0f}MB [{r5['decode_peak_vram_ratio_vs_2tier']:.2f}x], ret={r5['kv_retention_frac']*100:.1f}%, clamps={r5['overflow_clamps']})\n"
            f"         Jac(.005)={r05['mean_ms_per_frame']:.1f}ms/f (ns={r05['num_splits_mem']}, {r05['decode_speedup_vs_2tier']:.2f}x dec, "
            f"{r05['e2e_speedup_vs_2tier']:.2f}x e2e, decPk={r05['decode_peak_mb']:.0f}MB [{r05['decode_peak_vram_ratio_vs_2tier']:.2f}x], "
            f"ret={r05['kv_retention_frac']*100:.1f}%, clamps={r05['overflow_clamps']})",
            flush=True,
        )

    elapsed = time.time() - t0
    results["elapsed_s"] = round(elapsed, 1)
    results["est_cost_usd"] = round((elapsed / 3600.0) * H100_RATE_PER_HR, 3)
    (out_vol / "stage13a_exact_parity_streaming_197m.json").write_text(json.dumps(results, indent=2))
    vol.commit()
    return results


@app.local_entrypoint()
def main() -> None:
    res = run_stage13a_exact_parity_streaming.remote(steps=3500)
    out_p = Path("results/stage13a_exact_parity_streaming_197m.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"[Stage 13A] DONE! Est cost = ${res['est_cost_usd']:.3f} (saved {out_p})", flush=True)
