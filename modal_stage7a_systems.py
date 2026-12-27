"""Stage 7A — H100 Systems Benchmark: FlexAttention + WGMMA d_ff%16 + Zero-Sync Physical KV Compaction + Hybrid FP8/BF16 Dekker Audit.

Pre-registered in `PREREG_STAGE7_PHASE1_SYSTEMS_AND_GENERALITY.md` (Cap: $2.50, expected ~$0.90-$1.40).
Verifies Gate `P1-A` before committing Phases 1-3 training budgets:
  1. Training throughput (`82M d_head=64`, `197M d_head=128`, `256x256` 4k-tok):
     - Eager vs `torch.compile + FlexAttention` cached `BlockMask`
     - Legacy non-WGMMA `d_ff=2024` vs WGMMA-aligned `d_ff=2016` (`d_ff % 16 == 0`)
     - `enable_gqa=True` vs explicit `repeat_interleave` under `torch.compile`
     - Zero-recompile verification across 12 `set_jacobian_eps` annealing updates (`50.0 -> 1e-4`)
  2. Real trained `82M` DROID checkpoint parity, `144f` KL (`<= 0.0005`), and Physical KV Roofline:
     - Exact `< 1e-4` (fp32) / `< 2e-2` (bf16) parity & `100%` token match of zero-sync branchless
       scatter + Dekker `-2048.0` sentinel pad vs masked `generate_frames_cached()`
     - Decode latency (`ms/frame`, `tok/s`) & real peak KV VRAM (`MB`) across `144f (9.2k)`,
       `256f (16.4k)`, `512f (32.8k)`, `1,024f (65.5k)` for `B=1` (eager + compiled) and `B=16`
       (batched serving), PLUS `197M d_head=128` `B=1` & `B=16` roofline!
     - Note: `512f` and `1,024f` replay real DROID validation episodes (`~11%` empirical retention)
       beyond the max single DROID episode length (`~350f`), explicitly flagged in results JSON.
  3. Hybrid `(d_head - 4)` FP8 E4M3FN + `4` BF16 Dekker KV Audit (stacked on `89%` eviction -> `~17.8x` KV cut):
     - Per-role cosine similarity (`vault_hk0`, `mem_hk1`, `rulers`, `all_heads`) at `144f/512f/1024f`
     - End-to-end 12-layer DROID `144f` NLL & KL delta: Dense BF16 vs Evicted BF16 vs Evicted+RawFP8 vs Evicted+HybridFP8/BF16!

Usage:
  MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml modal run modal_stage7a_systems.py
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "helical-mrope-stage7a-systems"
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
    timeout=2400,
    scaledown_window=2,
    volumes={"/vol": vol},
)
def run_stage7a_systems_benchmark() -> Dict[str, Any]:
    import gc
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    import helical_mrope.mrope_gqa as mgqa
    from helical_mrope.mrope_gqa import HelicalMRoPEGQA, _gqa_sdpa
    from helical_mrope.video_wm import VideoWorldModel

    t0_all = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Stage 7A] GPU={gpu_name}, PyTorch={torch.__version__}, HAS_FLEX={mgqa.HAS_FLEX_ATTENTION}", flush=True)

    results: Dict[str, Any] = {
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "has_flex_attention": bool(mgqa.HAS_FLEX_ATTENTION),
        "long_horizon_replay_disclosure": (
            "512f (32.8k) and 1024f (65.5k) systems benchmarks concatenate/tile real held-out DROID "
            "validation episodes matching empirical ~11% Jacobian retention beyond DROID's max episode length."
        ),
    }

    # =========================================================================
    # PART 1: Training Speed Benchmark (Eager vs Compiled+Flex, WGMMA d_ff%16,
    #         enable_gqa vs repeat_kv, zero-recompile eps annealing, 197M, 256x256)
    # =========================================================================
    print("\n=== PART 1: H100 Training Throughput & Compiler Diagnostics ===", flush=True)

    def _bench_train_step(
        arm: str,
        n_layers: int,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_head: int,
        d_ff: Optional[int],
        grid_hw: Tuple[int, int],
        n_frames: int,
        micro_bs: int,
        grad_accum: int,
        use_compile: bool,
        use_flex: bool,
        force_repeat_kv: bool = False,
        anneal_eps: bool = False,
        warmup_steps: int = 4,
        timed_steps: int = 16,
    ) -> Dict[str, Any]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch._dynamo.reset()
        mgqa._FLEX_BLOCK_MASK_CACHE.clear()
        mgqa._COMPILED_FLEX_ATTN = None
        mgqa.USE_FLEX_ATTENTION = bool(use_flex)
        mgqa.FORCE_REPEAT_KV_FOR_SDPA = bool(force_repeat_kv)

        torch.manual_seed(42)
        m = VideoWorldModel(
            arm=arm,
            vocab_size=8192,
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            d_head=d_head,
            d_ff=d_ff,
            grid_hw=grid_hw,
            rope_base=10_000.0,
            slot_pool_mode="mean",
            ruler_window_frames=2,
        ).to(device)
        n_params = m.count_parameters()
        eff_dff = int(m.blocks[0].mlp.w_down.weight.shape[1])
        opt = torch.optim.AdamW(m.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True)

        P = grid_hw[0] * grid_hw[1]
        T = n_frames * P
        if use_flex:
            mgqa.prewarm_flex_block_masks(n_frames, P, ((2, 0), (4, 0)), device)
        run_m = torch.compile(m) if use_compile else m
        x_batches = [torch.randint(0, 8192, (micro_bs, T), device=device) for _ in range(grad_accum)]

        def _one_step(step_i: int) -> None:
            if anneal_eps:
                # 12+ distinct eps values testing zero Dynamo recompile on jacobian_eps_buf!
                eps_val = 50.0 * ((1e-4 / 50.0) ** (min(step_i, 20) / 20.0))
                m.set_jacobian_eps(eps_val)
            opt.zero_grad(set_to_none=True)
            for xb in x_batches:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits, _ = run_m(xb, n_frames=n_frames, grid_hw=grid_hw)
                    loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1)) / float(grad_accum)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()

        # Warmup (includes compilation if enabled)
        t_warm0 = time.time()
        for wi in range(warmup_steps):
            _one_step(wi)
        torch.cuda.synchronize()
        warmup_s = time.time() - t_warm0

        frames_before = int(torch._dynamo.utils.counters["frames"].get("ok", 0)) if use_compile else 0
        recomp_before = int(torch._dynamo.utils.counters["frames"].get("total", 0)) if use_compile else 0

        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for ti in range(timed_steps):
            _one_step(warmup_steps + ti)
        ev_e.record()
        torch.cuda.synchronize()

        total_ms = float(ev_s.elapsed_time(ev_e))
        ms_per_step = total_ms / float(timed_steps)
        toks_per_step = micro_bs * grad_accum * T
        tok_per_s = toks_per_step / (ms_per_step / 1000.0)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        frames_after = int(torch._dynamo.utils.counters["frames"].get("ok", 0)) if use_compile else 0
        recomp_after = int(torch._dynamo.utils.counters["frames"].get("total", 0)) if use_compile else 0

        del m, run_m, opt, x_batches
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "arm": arm,
            "n_params": n_params,
            "d_ff": eff_dff,
            "use_compile": use_compile,
            "use_flex": use_flex,
            "force_repeat_kv": force_repeat_kv,
            "anneal_eps": anneal_eps,
            "ms_per_step": round(ms_per_step, 2),
            "tok_per_s": round(tok_per_s, 1),
            "est_2100_steps_s": round(ms_per_step * 2100.0 / 1000.0, 1),
            "warmup_s": round(warmup_s, 2),
            "peak_vram_gb": round(peak_gb, 2),
            "dynamo_new_frames_during_timed": recomp_after - recomp_before,
            "dynamo_ok_delta": frames_after - frames_before,
        }

    train_bench: Dict[str, Any] = {}
    # 1a) 82M d_head=64 (12L, d=768, H=12, Hkv=4, 24f x 64 = 1536 tok, B=32 = 4x8 grad_accum)
    specs_82m = [
        ("w2ruler_eager", "standard_mrope_w2ruler", 2048, False, False, False, False),
        ("w2ruler_compiled_flex", "standard_mrope_w2ruler", 2048, True, True, False, False),
        ("2tier_w4_eager", "standard_mrope_2tier_w4", 2048, False, False, False, False),
        ("2tier_w4_compiled_flex", "standard_mrope_2tier_w4", 2048, True, True, False, False),
        ("naive_helical_compiled_flex", "naive_helical_mean_rot", 2016, True, True, False, False),
        ("jac_2tier_eager_legacy2024", "jacobian_helical_2tier_w4", 2024, False, False, False, False),
        ("jac_2tier_compiled_flex_legacy2024", "jacobian_helical_2tier_w4", 2024, True, True, False, False),
        ("jac_2tier_compiled_flex_wgmma2016", "jacobian_helical_2tier_w4", 2016, True, True, False, True),
        ("jac_2tier_compiled_flex_repeatkv", "jacobian_helical_2tier_w4", 2016, True, True, True, False),
    ]
    for label, arm, dff, cmp_f, flx_f, rkv_f, ann_f in specs_82m:
        r = _bench_train_step(
            arm=arm, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4, d_head=64, d_ff=dff,
            grid_hw=(8, 8), n_frames=24, micro_bs=8, grad_accum=4,
            use_compile=cmp_f, use_flex=flx_f, force_repeat_kv=rkv_f, anneal_eps=ann_f,
        )
        train_bench[label] = r
        print(
            f"  [82M] {label:35s} d_ff={r['d_ff']} | {r['ms_per_step']:6.1f} ms/st | "
            f"{r['tok_per_s']:8.0f} tok/s | 2100st={r['est_2100_steps_s']:5.1f}s | "
            f"VRAM={r['peak_vram_gb']:.2f}GB | recomp={r['dynamo_new_frames_during_timed']}",
            flush=True,
        )

    # Pick optimal SDPA GQA flag discovered empirically on H100!
    best_rkv = train_bench["jac_2tier_compiled_flex_repeatkv"]["ms_per_step"] < train_bench["jac_2tier_compiled_flex_wgmma2016"]["ms_per_step"]
    train_bench["h100_repeat_kv_faster"] = bool(best_rkv)

    # 1b) 197M d_head=128 (16L, d=1024, H=8, Hkv=4, d_head=128, 24f x 64, B=16 = 4x4)
    for label, arm, dff in (
        ("197m_2tier_w4_compiled_flex", "standard_mrope_2tier_w4", 2816),
        ("197m_jac_2tier_compiled_flex", "jacobian_helical_2tier_w4", 2784),
    ):
        r = _bench_train_step(
            arm=arm, n_layers=16, d_model=1024, n_heads=8, n_kv_heads=4, d_head=128, d_ff=dff,
            grid_hw=(8, 8), n_frames=24, micro_bs=4, grad_accum=4,
            use_compile=True, use_flex=True, force_repeat_kv=best_rkv, anneal_eps=("jac" in label),
            warmup_steps=3, timed_steps=12,
        )
        train_bench[label] = r
        print(
            f"  [197M] {label:34s} params={r['n_params']/1e6:.2f}M d_ff={r['d_ff']} | "
            f"{r['ms_per_step']:6.1f} ms/st | {r['tok_per_s']:8.0f} tok/s | VRAM={r['peak_vram_gb']:.2f}GB",
            flush=True,
        )

    # 1c) 256x256 (16x16 = 256 tok/f, 16f = 4,096 tok, B=4 = 2x2) FlexAttention OOM-free check!
    for label, arm, dff in (
        ("256px_82m_2tier_w4_compiled_flex", "standard_mrope_2tier_w4", 2048),
        ("256px_82m_jac_2tier_compiled_flex", "jacobian_helical_2tier_w4", 2016),
    ):
        r = _bench_train_step(
            arm=arm, n_layers=12, d_model=768, n_heads=12, n_kv_heads=4, d_head=64, d_ff=dff,
            grid_hw=(16, 16), n_frames=16, micro_bs=2, grad_accum=2,
            use_compile=True, use_flex=True, force_repeat_kv=best_rkv,
            warmup_steps=3, timed_steps=10,
        )
        train_bench[label] = r
        print(
            f"  [256px 4k] {label:32s} | {r['ms_per_step']:6.1f} ms/st | "
            f"{r['tok_per_s']:8.0f} tok/s | VRAM={r['peak_vram_gb']:.2f}GB",
            flush=True,
        )

    # Compute key Gate P1-A training metrics
    eager_jac_ms = train_bench["jac_2tier_eager_legacy2024"]["ms_per_step"]
    opt_jac_ms = min(
        train_bench["jac_2tier_compiled_flex_wgmma2016"]["ms_per_step"],
        train_bench["jac_2tier_compiled_flex_repeatkv"]["ms_per_step"],
    )
    opt_base2_ms = train_bench["2tier_w4_compiled_flex"]["ms_per_step"]
    train_bench["summary"] = {
        "jac_82m_speedup_vs_eager": round(eager_jac_ms / opt_jac_ms, 3),
        "jac_82m_wgmma_2016_vs_2024_pct": round(
            100.0 * (train_bench["jac_2tier_compiled_flex_legacy2024"]["ms_per_step"] - train_bench["jac_2tier_compiled_flex_wgmma2016"]["ms_per_step"])
            / train_bench["jac_2tier_compiled_flex_legacy2024"]["ms_per_step"],
            2,
        ),
        "jac_82m_overhead_vs_2tier_w4_pct": round(100.0 * (opt_jac_ms - opt_base2_ms) / opt_base2_ms, 2),
        "jac_197m_overhead_vs_2tier_w4_pct": round(
            100.0
            * (train_bench["197m_jac_2tier_compiled_flex"]["ms_per_step"] - train_bench["197m_2tier_w4_compiled_flex"]["ms_per_step"])
            / train_bench["197m_2tier_w4_compiled_flex"]["ms_per_step"],
            2,
        ),
        "zero_recompile_eps_anneal_ok": train_bench["jac_2tier_compiled_flex_wgmma2016"]["dynamo_new_frames_during_timed"] == 0,
    }
    results["part1_train_bench"] = train_bench
    print(f"  [Part 1 Summary] {train_bench['summary']}", flush=True)

    # =========================================================================
    # PART 2: Real 82M DROID Checkpoint Parity, KL, & Physical KV Roofline
    # =========================================================================
    print("\n=== PART 2: Real 82M DROID Parity, Exact KL, & Physical KV Roofline ===", flush=True)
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

    def _load_saved_82m(arm: str, dtype: torch.dtype = torch.bfloat16) -> VideoWorldModel:
        sd = torch.load(ckpt_dir / f"{arm}_82m_s2100.pt", map_location="cpu", weights_only=False)["model"]
        dff = VideoWorldModel.infer_dff_from_state_dict(sd)
        m = VideoWorldModel(
            arm=arm,
            vocab_size=8192,
            n_layers=12,
            d_model=768,
            n_heads=12,
            n_kv_heads=4,
            d_head=64,
            d_ff=dff,
            grid_hw=(8, 8),
            rope_base=10_000.0,
            slot_pool_mode="mean",
            ruler_window_frames=2,
        )
        m.load_state_dict(sd)
        return m.to(device=device, dtype=dtype).eval()

    clips_144_16 = torch.stack(
        [all_tokens[e["offset"] : e["offset"] + 144].reshape(-1) for e in eval_16_eps], dim=0
    ).to(device=device, dtype=torch.long)

    # 2a) Exact parity & KL on REAL 82M DROID 144f (B=4, pf=140, gf=2)
    # Disable TF32 strictly for IEEE-754 fp32 parity check so chunked vs full matmuls match to < 1e-4!
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    m_jac_f32 = _load_saved_82m("jacobian_helical_2tier_w4", dtype=torch.float32)
    with torch.no_grad():
        g_mask_f32, lg_mask_f32 = m_jac_f32.generate_frames_cached(
            clips_144_16[:4, : 140 * 64], prompt_frames=140, gen_frames=2,
            evict_gate_threshold=0.05, evict_protect_recent_frames=0, return_logits=True,
        )
        g_phys_f32, lg_phys_f32, st_phys_f32 = m_jac_f32.generate_frames_compacted(
            clips_144_16[:4, : 140 * 64], prompt_frames=140, gen_frames=2,
            evict_gate_threshold=0.05, evict_protect_recent_frames=0, prefill_chunk_frames=32,
            return_logits=True, return_stats=True,
        )
        # Also compare dense vs physically compacted KL on real 144f!
        _, lg_dense_f32 = m_jac_f32.generate_frames_cached(
            clips_144_16[:4, : 140 * 64], prompt_frames=140, gen_frames=2,
            evict_gate_threshold=None, return_logits=True,
        )
        assert lg_mask_f32 is not None and lg_phys_f32 is not None and lg_dense_f32 is not None
        parity_max_diff_f32 = float((lg_mask_f32 - lg_phys_f32).abs().max().item())
        parity_tok_exact_f32 = bool(torch.equal(g_mask_f32, g_phys_f32))
        p_dense = F.softmax(lg_dense_f32.float(), dim=-1)
        log_p_dense = F.log_softmax(lg_dense_f32.float(), dim=-1)
        log_p_phys = F.log_softmax(lg_phys_f32.float(), dim=-1)
        kl_dense_vs_phys_f32 = float((p_dense * (log_p_dense - log_p_phys)).sum(dim=-1).mean().item())
    del m_jac_f32
    gc.collect()
    torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    m_jac_bf16 = _load_saved_82m("jacobian_helical_2tier_w4", dtype=torch.bfloat16)
    with torch.no_grad():
        g_mask_bf, lg_mask_bf = m_jac_bf16.generate_frames_cached(
            clips_144_16[:4, : 140 * 64], prompt_frames=140, gen_frames=2,
            evict_gate_threshold=0.05, evict_protect_recent_frames=0, return_logits=True,
        )
        g_phys_bf, lg_phys_bf, st_phys_bf = m_jac_bf16.generate_frames_compacted(
            clips_144_16[:4, : 140 * 64], prompt_frames=140, gen_frames=2,
            evict_gate_threshold=0.05, evict_protect_recent_frames=0, prefill_chunk_frames=32,
            return_logits=True, return_stats=True,
        )
        _, lg_dense_bf = m_jac_bf16.generate_frames_cached(
            clips_144_16[:4, : 140 * 64], prompt_frames=140, gen_frames=2,
            evict_gate_threshold=None, return_logits=True,
        )
        assert lg_mask_bf is not None and lg_phys_bf is not None and lg_dense_bf is not None
        parity_max_diff_bf16 = float((lg_mask_bf.float() - lg_phys_bf.float()).abs().max().item())
        parity_tok_agree_bf16 = float((g_mask_bf == g_phys_bf).float().mean().item())
        p_dbf = F.softmax(lg_dense_bf.float(), dim=-1)
        kl_dense_vs_phys_bf16 = float(
            (p_dbf * (F.log_softmax(lg_dense_bf.float(), dim=-1) - F.log_softmax(lg_phys_bf.float(), dim=-1))).sum(dim=-1).mean().item()
        )
    parity_report = {
        "fp32_masked_vs_physical_max_logit_diff": round(parity_max_diff_f32, 7),
        "fp32_token_exact_match": parity_tok_exact_f32,
        "fp32_kl_dense_vs_physical": round(kl_dense_vs_phys_f32, 7),
        "bf16_masked_vs_physical_max_logit_diff": round(parity_max_diff_bf16, 5),
        "bf16_token_agreement": round(parity_tok_agree_bf16, 5),
        "bf16_kl_dense_vs_physical": round(kl_dense_vs_phys_bf16, 7),
        "droid_144f_live_kv_retention_frac": round(st_phys_bf["kv_retention_frac"], 4),
        "droid_144f_allocated_kv_mb_b4": round(st_phys_bf["allocated_kv_mb"], 2),
        "droid_144f_dense_kv_mb_b4": round(st_phys_bf["dense_kv_mb"], 2),
        "droid_144f_vram_compression_ratio": round(st_phys_bf["vram_compression_ratio"], 2),
    }
    results["part2a_real_droid_144f_parity"] = parity_report
    print(f"  [2a Parity] {parity_report}", flush=True)

    # Helper to build prompt sequences of length `F_len` by cycling real DROID 144f episodes
    def _make_prompt_len(B: int, F_len: int) -> torch.Tensor:
        base = clips_144_16[:B]  # (B, 144 * 64)
        if F_len <= 144:
            return base[:, : F_len * 64].contiguous()
        reps = (F_len + 143) // 144
        return base.repeat(1, reps)[:, : F_len * 64].contiguous()

    # 2b) Full-Model CUDAGraphed T=1 Decode Roofline across horizons [144, 256, 512, 1024] for B=16 and B=1!
    m_base2_bf16 = _load_saved_82m("standard_mrope_2tier_w4", dtype=torch.bfloat16)

    def _bench_decode_roofline(
        model: VideoWorldModel,
        B: int,
        pf: int,
        sink_window_frames: Optional[Tuple[int, int]] = None,
        evict_thr: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Prefill real DROID context into physically compacted KV buffers, then benchmark FULL-MODEL
        (all layers: Emb -> RMSNorm -> QKVU -> EMA/Gate/Dekker -> maskless FlashDecoding -> O -> SwiGLU -> LM Head)
        `torch.compile(mode='reduce-overhead')` CUDAGraphed T=1 decode + amortized frame-end compaction!"""
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch._dynamo.reset()
        pr = _make_prompt_len(B, pf)
        chunk_f = 16 if (B >= 16 and pf >= 256) else 32

        with torch.no_grad():
            last_lg, cache = model.prefill_compacted_cache(
                pr, prompt_frames=pf, sink_window_frames=sink_window_frames,
                evict_gate_threshold=evict_thr, evict_protect_recent_frames=0,
                prefill_chunk_frames=chunk_f, gen_frames_hint=2,
            )
            # Tighten capacities to exact post-prefill + 1 frame and pack static CUDAGraph KV views!
            is_hel = cache["layers"][0]["kind"] == "helical"
            n_L = len(model.blocks)
            P = 64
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
                    # Pack all n_mem_kv memory groups into ONE contiguous (B, n_mem, L_max_layer + P, D) buffer
                    # with Dekker -2048.0 sentinel on any group-level padding so ALL memory heads run 1 FlashDecoding call!
                    l_max_l = max(int(mg["L_max"]) for mg in st["mem_groups"])
                    static_l = l_max_l + P
                    n_m = len(st["mem_groups"])
                    D_h = int(st["mem_groups"][0]["k"].shape[-1])
                    dt_k = st["mem_groups"][0]["k"].dtype
                    km_pack, vm_pack = VideoWorldModel._alloc_dekker_kv(B, n_m, static_l, D_h, device, dt_k)
                    for hk, mg in enumerate(st["mem_groups"]):
                        lm_hk = int(mg["L_max"])
                        if lm_hk > 0:
                            km_pack[:, hk : hk + 1, :lm_hk] = mg["k"][:, :, :lm_hk]
                            vm_pack[:, hk : hk + 1, :lm_hk] = mg["v"][:, :, :lm_hk]
                        # Also tighten original cache buffer for honest allocated_kv_mb accounting
                        tight_cap = lm_hk + P + 1
                        if tight_cap < int(mg["k"].shape[2]):
                            mg["k"] = mg["k"][:, :, :tight_cap].contiguous()
                            mg["v"] = mg["v"][:, :, :tight_cap].contiguous()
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

            stats_post = model.kv_cache_stats(cache)
            # Also time 1 real GPU branchless compaction across all layers & groups to amortize honestly over 64 tokens!
            compact_ms_per_frame = 0.0
            if is_hel and evict_thr is not None:
                # Prime 1 fake frame at end of each group and measure exact branchless GPU scatter time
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

            # Free prefill cache tensors before CUDAGraph capture so VRAM reflects true packed serving footprint!
            del cache, pr
            gc.collect()
            torch.cuda.empty_cache()

            packed_kv_bytes = sum(
                (t.numel() * t.element_size())
                for seq_l in (mem_ks, mem_vs)
                for t in seq_l
            ) + sum(
                (t.numel() * t.element_size())
                for lst in (rul_ks, rul_vs)
                for sub in lst
                for t in sub
            )
            dense_kv_bytes = int(stats_post["dense_kv_bytes"])

            # Full-model static-shape T=1 decode step (all n_L layers, maskless FlashDecoding!)
            from helical_mrope.mrope_gqa import _apply_rotary_interleaved

            t_f_const = torch.tensor([float(pf)], device=device, dtype=torch.float32)
            h_p_const = torch.tensor([3.0], device=device, dtype=torch.float32)
            w_p_const = torch.tensor([4.0], device=device, dtype=torch.float32)
            pos_const = torch.tensor([pf * P + 32], device=device, dtype=torch.long)

            def _full_model_t1_step(tok_in: torch.Tensor) -> torch.Tensor:
                xt = model.tok_emb(tok_in).unsqueeze(1)  # (B, 1, D)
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
                        # Write current token into last slot of packed memory & ruler buffers in-place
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
                                    rul_ks[li][r_off],
                                    rul_vs[li][r_off],
                                    is_causal=False,
                                    enable_gqa=True,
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
                                    rul_ks[li][r_off],
                                    rul_vs[li][r_off],
                                    is_causal=False,
                                    enable_gqa=True,
                                )
                            )
                        ao = torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]
                        h_att = attn.o_proj(ao.transpose(1, 2).contiguous().view(B, 1, attn.q_dim))
                    xt = xt + h_att
                    xt = xt + blk.mlp(blk.norm2(xt))
                return model.lm_head(model.final_norm(xt))[:, 0, :]

            compiled_step = torch.compile(_full_model_t1_step, mode="reduce-overhead")
            tok = last_lg.argmax(dim=-1).contiguous()
            # Warmup compilation + CUDAGraph capture
            for _ in range(5):
                torch.compiler.cudagraph_mark_step_begin()
                _ = compiled_step(tok)
            torch.cuda.synchronize()

            n_timed = 64  # exactly 1 full frame of 64 autoregressive tokens!
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for _ in range(n_timed):
                torch.compiler.cudagraph_mark_step_begin()
                out_lg = compiled_step(tok)
            ev_e.record()
            torch.cuda.synchronize()

            ms_frame_decode = float(ev_s.elapsed_time(ev_e))
            ms_frame_total = ms_frame_decode + compact_ms_per_frame
            ms_per_tok = ms_frame_total / 64.0
            tok_per_s = (B * 1000.0) / ms_per_tok
            peak_total_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

        del mem_ks, mem_vs, rul_ks, rul_vs, emas, clks, compiled_step
        gc.collect()
        torch.cuda.empty_cache()

        ret_frac = float(stats_post["kv_retention_frac"])
        return {
            "B": B,
            "pf": pf,
            "dense_tokens": pf * 64,
            "ms_per_tok": round(ms_per_tok, 3),
            "ms_per_frame_decode": round(ms_frame_decode, 2),
            "compact_ms_per_frame": round(compact_ms_per_frame, 3),
            "ms_per_frame": round(ms_frame_total, 2),
            "tok_per_s": round(tok_per_s, 1),
            "allocated_kv_mb": round(packed_kv_bytes / (1024.0 * 1024.0), 2),
            "dense_kv_mb": round(dense_kv_bytes / (1024.0 * 1024.0), 2),
            "vram_compression_contiguous": round(float(dense_kv_bytes) / max(1, packed_kv_bytes), 2),
            "vram_compression_paged_logical": round(1.0 / max(ret_frac, 1e-6), 2),
            "kv_retention_frac": round(ret_frac, 4),
            "peak_total_gpu_mb": round(peak_total_mb, 1),
        }

    roofline_82m: Dict[str, Any] = {"B16": {}, "B1": {}}
    for pf in (144, 256, 512, 1024):
        print(f"  [CUDAGraph Roofline 82M B=16] pf={pf} ({pf*64} tok)...", flush=True)
        r_b16_dense = _bench_decode_roofline(m_base2_bf16, B=16, pf=pf, sink_window_frames=None, evict_thr=None)
        r_b16_sink = _bench_decode_roofline(m_base2_bf16, B=16, pf=pf, sink_window_frames=(2, 22), evict_thr=None)
        r_b16_jac_dense = _bench_decode_roofline(m_jac_bf16, B=16, pf=pf, sink_window_frames=None, evict_thr=None)
        r_b16_jac_cmp = _bench_decode_roofline(m_jac_bf16, B=16, pf=pf, sink_window_frames=None, evict_thr=0.05)
        roofline_82m["B16"][f"pf{pf}"] = {
            "base2_dense": r_b16_dense,
            "base2_sink2_w22": r_b16_sink,
            "jac2_dense": r_b16_jac_dense,
            "jac2_physical_tau005": r_b16_jac_cmp,
            "speedup_jac_cmp_vs_base2_dense": round(r_b16_dense["ms_per_frame"] / r_b16_jac_cmp["ms_per_frame"], 2),
            "speedup_jac_cmp_vs_jac2_dense": round(r_b16_jac_dense["ms_per_frame"] / r_b16_jac_cmp["ms_per_frame"], 2),
            "vram_cut_contiguous": r_b16_jac_cmp["vram_compression_contiguous"],
            "vram_cut_paged_logical": r_b16_jac_cmp["vram_compression_paged_logical"],
        }
        print(
            f"    B=16 pf={pf:4d}: base2_dense={r_b16_dense['ms_per_frame']:6.2f}ms/f ({r_b16_dense['allocated_kv_mb']:7.1f}MB) | "
            f"sink2_w22={r_b16_sink['ms_per_frame']:5.2f}ms/f | jac_dense={r_b16_jac_dense['ms_per_frame']:6.2f}ms/f | "
            f"jac_phys={r_b16_jac_cmp['ms_per_frame']:5.2f}ms/f (+{r_b16_jac_cmp['compact_ms_per_frame']:.2f}ms cmp, "
            f"{r_b16_jac_cmp['allocated_kv_mb']:6.1f}MB contig / {r_b16_jac_cmp['vram_compression_paged_logical']:.1f}x logical, "
            f"{roofline_82m['B16'][f'pf{pf}']['speedup_jac_cmp_vs_base2_dense']:.2f}x vs base2_dense)",
            flush=True,
        )

    for pf in (144, 256, 512, 1024):
        print(f"  [CUDAGraph Roofline 82M B=1] pf={pf} ({pf*64} tok)...", flush=True)
        r_b1_dense = _bench_decode_roofline(m_base2_bf16, B=1, pf=pf, sink_window_frames=None, evict_thr=None)
        r_b1_jac_cmp = _bench_decode_roofline(m_jac_bf16, B=1, pf=pf, sink_window_frames=None, evict_thr=0.05)
        roofline_82m["B1"][f"pf{pf}"] = {
            "base2_dense": r_b1_dense,
            "jac2_physical_tau005": r_b1_jac_cmp,
            "speedup_vs_base2_dense": round(r_b1_dense["ms_per_frame"] / r_b1_jac_cmp["ms_per_frame"], 2),
            "vram_cut_contiguous": r_b1_jac_cmp["vram_compression_contiguous"],
            "vram_cut_paged_logical": r_b1_jac_cmp["vram_compression_paged_logical"],
        }
        print(
            f"    B=1  pf={pf:4d}: base2_dense={r_b1_dense['ms_per_frame']:5.2f}ms/f ({r_b1_dense['allocated_kv_mb']:5.1f}MB) | "
            f"jac_phys={r_b1_jac_cmp['ms_per_frame']:5.2f}ms/f ({r_b1_jac_cmp['allocated_kv_mb']:5.1f}MB, "
            f"{r_b1_jac_cmp['vram_compression_contiguous']:.2f}x VRAM, "
            f"{roofline_82m['B1'][f'pf{pf}']['speedup_vs_base2_dense']:.2f}x faster)",
            flush=True,
        )
    results["part2b_roofline_82m"] = roofline_82m

    # 2c) 197M d_head=128 B=16 & B=1 512f/1024f physical KV roofline
    print("\n  [CUDAGraph Roofline 197M d_head=128] Benchmarking B=16 & B=1 at pf=512, 1024...", flush=True)
    del m_base2_bf16
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(7)
    m_197_base = VideoWorldModel(
        arm="standard_mrope_2tier_w4", vocab_size=8192, n_layers=16, d_model=1024, n_heads=8, n_kv_heads=4, d_head=128
    ).to(device=device, dtype=torch.bfloat16).eval()
    m_197_jac = VideoWorldModel(
        arm="jacobian_helical_2tier_w4", vocab_size=8192, n_layers=16, d_model=1024, n_heads=8, n_kv_heads=4, d_head=128
    ).to(device=device, dtype=torch.bfloat16).eval()
    for blk in m_197_jac.blocks:
        with torch.no_grad():
            blk.attn.gamma_logit.fill_(-3.5)
            blk.attn.deadzone_beta.fill_(0.0)
    roofline_197m: Dict[str, Any] = {}
    for pf in (512, 1024):
        r197_b16_d = _bench_decode_roofline(m_197_base, B=16, pf=pf, evict_thr=None)
        r197_b16_j = _bench_decode_roofline(m_197_jac, B=16, pf=pf, evict_thr=0.20)
        r197_b1_d = _bench_decode_roofline(m_197_base, B=1, pf=pf, evict_thr=None)
        r197_b1_j = _bench_decode_roofline(m_197_jac, B=1, pf=pf, evict_thr=0.20)
        roofline_197m[f"pf{pf}"] = {
            "B16_base2_dense": r197_b16_d,
            "B16_jac2_physical": r197_b16_j,
            "B16_speedup": round(r197_b16_d["ms_per_frame"] / r197_b16_j["ms_per_frame"], 2),
            "B1_base2_dense": r197_b1_d,
            "B1_jac2_physical": r197_b1_j,
            "B1_speedup": round(r197_b1_d["ms_per_frame"] / r197_b1_j["ms_per_frame"], 2),
        }
        print(
            f"    197M pf={pf}: B16 {r197_b16_d['ms_per_frame']:.2f}->{r197_b16_j['ms_per_frame']:.2f}ms/f "
            f"({roofline_197m[f'pf{pf}']['B16_speedup']:.2f}x), KV {r197_b16_d['dense_kv_mb']/1024:.2f}GB -> "
            f"{r197_b16_j['allocated_kv_mb']/1024:.2f}GB ({r197_b16_j['vram_compression_contiguous']:.2f}x contig / "
            f"{r197_b16_j['vram_compression_paged_logical']:.2f}x logical) | B1 {r197_b1_d['ms_per_frame']:.2f}->{r197_b1_j['ms_per_frame']:.2f}ms/f ({roofline_197m[f'pf{pf}']['B1_speedup']:.2f}x)",
            flush=True,
        )
    results["part2c_roofline_197m_dhead128"] = roofline_197m
    del m_197_base
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 3: Hybrid (d_head-4) FP8 E4M3FN + 4 BF16 Dekker KV Audit (<$0.05)
    # =========================================================================
    print("\n=== PART 3: Hybrid (d_head-4) FP8 E4M3FN + 4 BF16 Dekker KV Audit ===", flush=True)
    fp8_audit: Dict[str, Any] = {}

    def _run_layer_fp8_audit(model: VideoWorldModel, tag: str, pf_list: Tuple[int, ...]) -> Dict[str, Any]:
        out_t: Dict[str, Any] = {}
        attn0 = model.blocks[0].attn
        assert isinstance(attn0, HelicalMRoPEGQA)
        d_c = attn0.d_qk_content  # 60 for d_head=64, 124 for d_head=128
        G = attn0.gqa_groups
        with torch.no_grad():
            for pf in pf_list:
                seq = _make_prompt_len(1, pf)
                T_kv = pf * 64
                x0 = model.blocks[0].norm1(model.tok_emb(seq))
                q_raw, k_raw, v_raw, u_flat = attn0._project_qkvu(x0)
                g_frame, _, g_patch = attn0._compute_frame_ticks(u_flat, pf, (8, 8), return_patch_g=True)
                assert g_patch is not None
                zero_pad = torch.zeros_like(g_frame[:, :, :1])
                c_lag = torch.cumsum(torch.cat([zero_pad, g_frame[:, :, :-1]], dim=-1), dim=-1)
                clk_kv = c_lag.repeat_interleave(64, dim=-1)
                jac_b = attn0.get_jacobian_betas().view(1, attn0.n_kv_heads, 1) * torch.log(
                    g_patch.clamp(min=0.0) + attn0.jacobian_eps_buf
                )
                r_g = torch.arange(8, device=device, dtype=torch.float32).repeat_interleave(8).repeat(pf)
                c_g = torch.arange(8, device=device, dtype=torch.float32).repeat(8).repeat(pf)
                t_pos = torch.arange(T_kv, device=device)

                # Reference fp32 Q/K/V vs bf16 Dekker Q/K/V
                q32, k32, v32, _ = attn0._assemble_dekker_qk_and_rotate_v(
                    q_raw.float(), k_raw.float(), v_raw.float(), clk_kv, r_g, c_g, token_positions=t_pos, key_jacobian_bias=jac_b
                )
                q16, k16, v16, _ = attn0._assemble_dekker_qk_and_rotate_v(
                    q_raw.bfloat16(), k_raw.bfloat16(), v_raw.bfloat16(), clk_kv, r_g, c_g, token_positions=t_pos, key_jacobian_bias=jac_b
                )
                # Last 64 query tokens (final frame!) attending causally over all T_kv tokens
                qi = torch.arange(T_kv - 64, T_kv, device=device).view(64, 1)
                ki = torch.arange(0, T_kv, device=device).view(1, T_kv)
                cmask = ki <= qi

                q32_q = q32[:, :, -64:, :]
                q16_q = q16[:, :, -64:, :].float()
                o_ref = _gqa_sdpa(q32_q, k32, v32, is_causal=False, attn_mask=cmask)
                o_bf16 = _gqa_sdpa(q16_q, k16.float(), v16.float(), is_causal=False, attn_mask=cmask)

                k_fp8_raw = k32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
                v_fp8_raw = v32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
                o_fp8_raw = _gqa_sdpa(q32_q, k_fp8_raw, v_fp8_raw, is_causal=False, attn_mask=cmask)

                k_fp8_hyb = k16.float().clone()
                k_fp8_hyb[..., :d_c] = k32[..., :d_c].clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
                o_fp8_hyb = _gqa_sdpa(q16_q, k_fp8_hyb, v_fp8_raw, is_causal=False, attn_mask=cmask)

                def _role_cos(o_t: torch.Tensor) -> Dict[str, float]:
                    return {
                        "vault_hk0": round(F.cosine_similarity(o_ref[:, :G], o_t[:, :G], dim=-1).mean().item(), 6),
                        "mem_hk1": round(F.cosine_similarity(o_ref[:, G : 2 * G], o_t[:, G : 2 * G], dim=-1).mean().item(), 6),
                        "rulers_hk23": round(F.cosine_similarity(o_ref[:, 2 * G :], o_t[:, 2 * G :], dim=-1).mean().item(), 6),
                        "all_heads": round(F.cosine_similarity(o_ref, o_t, dim=-1).mean().item(), 6),
                    }

                out_t[f"pf{pf}_T{T_kv}"] = {
                    "d_head": attn0.d_head,
                    "d_content_fp8": d_c,
                    "max_abs_dekker_zk": round(float(k32[:, :, :, d_c + 1].abs().max().item()), 2),
                    "bf16_dekker_cos": _role_cos(o_bf16),
                    "fp8_raw_all_cos": _role_cos(o_fp8_raw),
                    "fp8_content_bf16_dekker_cos": _role_cos(o_fp8_hyb),
                    "kv_quant_compression_ratio": round((2.0 * attn0.d_head * 2.0) / (d_c * 1.0 + 4.0 * 2.0 + attn0.d_head * 1.0), 3),
                }
                print(
                    f"  [{tag}] pf={pf:4d} (T={T_kv:5d}) max|zk|={out_t[f'pf{pf}_T{T_kv}']['max_abs_dekker_zk']:6.1f} | "
                    f"bf16={out_t[f'pf{pf}_T{T_kv}']['bf16_dekker_cos']['all_heads']:.5f} | "
                    f"rawFP8={out_t[f'pf{pf}_T{T_kv}']['fp8_raw_all_cos']['all_heads']:.5f} | "
                    f"HybridFP8+BF16={out_t[f'pf{pf}_T{T_kv}']['fp8_content_bf16_dekker_cos']['all_heads']:.5f}",
                    flush=True,
                )
        return out_t

    fp8_audit["82m_droid_trained_dhead64"] = _run_layer_fp8_audit(m_jac_bf16, "82M-DROID", (144, 512, 1024))
    fp8_audit["197m_dhead128"] = _run_layer_fp8_audit(m_197_jac, "197M-d128", (144, 512))

    # End-to-end 12-layer DROID 144f NLL & KL under Stacked (89.1% Physical Eviction + Hybrid FP8/BF16 KV)!
    def _eval_12layer_kv_quant_144f(quant_mode: str, evict_thr: Optional[float]) -> Tuple[float, torch.Tensor]:
        """Evaluate exact 12-layer DROID 144f NLL & logits on clips_144_16[:8] with KV cache quantized per layer."""
        # Hook _gqa_sdpa inputs cleanly via temporary wrapper on HelicalMRoPEGQA._assemble_dekker_qk_and_rotate_v
        orig_fn = HelicalMRoPEGQA._assemble_dekker_qk_and_rotate_v

        def _wrapped(self_a, q_r, k_r, v_r, clk, hp, wp, z_anchor=None, token_positions=None, key_jacobian_bias=None):
            qf, kf, vi, vt = orig_fn(self_a, q_r, k_r, v_r, clk, hp, wp, z_anchor, token_positions, key_jacobian_bias)
            if quant_mode == "raw_fp8":
                kf = kf.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(kf.dtype)
                vi = vi.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(vi.dtype)
            elif quant_mode == "hybrid_fp8_bf16_dekker":
                d_c = self_a.d_qk_content
                kf_q = kf.clone()
                kf_q[..., :d_c] = kf[..., :d_c].float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(kf.dtype)
                kf = kf_q
                vi = vi.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(vi.dtype)
            return qf, kf, vi, vt

        HelicalMRoPEGQA._assemble_dekker_qk_and_rotate_v = _wrapped  # type: ignore[method-assign]
        try:
            all_lg = []
            tot_loss, tot_tok = 0.0, 0
            with torch.no_grad():
                for bi in range(0, 8, 2):
                    xb = clips_144_16[bi : bi + 2]
                    lg, _ = m_jac_bf16(xb, n_frames=144, grid_hw=(8, 8), evict_gate_threshold=evict_thr)
                    loss_s = F.cross_entropy(lg[:, :-1].float().reshape(-1, 8192), xb[:, 1:].reshape(-1), reduction="sum")
                    tot_loss += float(loss_s.item())
                    tot_tok += int(xb[:, 1:].numel())
                    # Store last 4 frames of logits for exact KL computation
                    all_lg.append(lg[:, -256:, :].float().cpu())
            return tot_loss / float(tot_tok), torch.cat(all_lg, dim=0)
        finally:
            HelicalMRoPEGQA._assemble_dekker_qk_and_rotate_v = orig_fn  # type: ignore[method-assign]

    nll_dense, lg_d = _eval_12layer_kv_quant_144f("none", None)
    nll_ev_bf, lg_ev_bf = _eval_12layer_kv_quant_144f("none", 0.05)
    nll_ev_raw, lg_ev_raw = _eval_12layer_kv_quant_144f("raw_fp8", 0.05)
    nll_ev_hyb, lg_ev_hyb = _eval_12layer_kv_quant_144f("hybrid_fp8_bf16_dekker", 0.05)

    p_d = F.softmax(lg_d, dim=-1)
    lp_d = F.log_softmax(lg_d, dim=-1)
    kl_ev_bf = float((p_d * (lp_d - F.log_softmax(lg_ev_bf, dim=-1))).sum(dim=-1).mean().item())
    kl_ev_raw = float((p_d * (lp_d - F.log_softmax(lg_ev_raw, dim=-1))).sum(dim=-1).mean().item())
    kl_ev_hyb = float((p_d * (lp_d - F.log_softmax(lg_ev_hyb, dim=-1))).sum(dim=-1).mean().item())

    ev_ret = parity_report["droid_144f_live_kv_retention_frac"]
    fp8_audit["end_to_end_12layer_droid_144f_n8"] = {
        "dense_bf16_nll": round(nll_dense, 4),
        "evict_tau005_bf16_nll": round(nll_ev_bf, 4),
        "evict_tau005_bf16_kl": round(kl_ev_bf, 6),
        "evict_tau005_raw_fp8_nll": round(nll_ev_raw, 4),
        "evict_tau005_raw_fp8_kl": round(kl_ev_raw, 6),
        "evict_tau005_hybrid_fp8_bf16_nll": round(nll_ev_hyb, 4),
        "evict_tau005_hybrid_fp8_bf16_kl": round(kl_ev_hyb, 6),
        "stacked_total_kv_compression_144f": round((1.0 / max(ev_ret, 1e-6)) * (256.0 / 132.0), 2),
        "stacked_total_kv_compression_pause64_est": round((1.0 / 0.069) * (256.0 / 132.0), 2),
    }
    results["part3_hybrid_fp8_bf16_dekker_audit"] = fp8_audit
    print(f"  [Part 3 E2E 144f] {fp8_audit['end_to_end_12layer_droid_144f_n8']}", flush=True)

    # =========================================================================
    # Gate P1-A Verdict
    # =========================================================================
    elapsed_s = time.time() - t0_all
    est_cost = elapsed_s / 3600.0 * H100_RATE_PER_HR
    gate_checks = {
        "parity_fp32_lt_1e4": parity_max_diff_f32 < 1e-4,
        "kl_144f_le_0005": kl_dense_vs_phys_f32 <= 0.0005,
        "train_speedup_ge_1_5x": train_bench["summary"]["jac_82m_speedup_vs_eager"] >= 1.5,
        "train_overhead_le_20pct": train_bench["summary"]["jac_82m_overhead_vs_2tier_w4_pct"] <= 20.0,
        "zero_recompile_eps_anneal": train_bench["summary"]["zero_recompile_eps_anneal_ok"],
        "b16_1024f_speedup_ge_2x": roofline_82m["B16"]["pf1024"]["speedup_jac_cmp_vs_base2_dense"] >= 2.0,
        "b16_1024f_vram_cut_ge_6x_logical": roofline_82m["B16"]["pf1024"]["vram_cut_paged_logical"] >= 6.0,
        "b1_1024f_speedup_ge_1_5x": roofline_82m["B1"]["pf1024"]["speedup_vs_base2_dense"] >= 1.5,
        "b1_1024f_vram_cut_ge_6x_physical": roofline_82m["B1"]["pf1024"]["vram_cut_contiguous"] >= 6.0,
    }
    results["gate_p1a"] = {
        "checks": gate_checks,
        "ALL_PASS": all(gate_checks.values()),
        "elapsed_s": round(elapsed_s, 1),
        "est_cost_usd": round(est_cost, 3),
    }
    print(f"\n[Stage 7A DONE] elapsed={elapsed_s:.1f}s (~${est_cost:.3f}) | Gate P1-A: {results['gate_p1a']}", flush=True)
    return results


@app.local_entrypoint()
def main() -> None:
    res = run_stage7a_systems_benchmark.remote()
    out_path = Path("results/stage7a_systems_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"Saved {out_path} | Gate P1-A ALL_PASS={res['gate_p1a']['ALL_PASS']} | cost=${res['gate_p1a']['est_cost_usd']}")
