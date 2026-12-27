# Draft Roadmap: Expanding `helical-mrope` from `$25.77` to a Gated `$100.00` Ceiling

- **Status:** DRAFT FOR FRESH GEMINI NEON (XHIGH) AREA-CHAIR REVIEW #7 (NOT YET FROZEN)
- **Current Spend:** `$25.772 / $100.00` (`$74.228` incremental = ~17.26 H100 hrs @ `$4.30/hr`)
- **Current Standing (Review #6):** `Accept (7/10)` — verified across `30M` 3-seed DROID, `82M` 5-arm DROID, `n=16` closed-loop AR rollouts (`11×11` SSIM + AlexNet LPIPS), `UT Austin MUTEX` (`20 fps`), and converged `UC Berkeley RPT` moving wrist camera (`30 fps`, `1,400` steps).
- **Goal of `$100` Expansion:** Push from solid `Accept (7/10)` to an **indisputable NeurIPS/ICLR Oral / Frontier-Ready Benchmark (`9/10`)** by knocking out EVERY remaining technical, empirical, and systems weakness — using strict stop/go Fresh Neon gates after each phase and reserving `>= $10` buffer (target spend `~$85–$90 / $100`).

---

## Verified Data & Systems Assets Ready (`$0` Pre-Flight Checked)
1. **`lerobot/droid_1.0.1`:** `95,658` real episodes, `27.6M` frames @ `15 fps`, `312` MP4s in `chunk-000`, with exact per-frame 8-DoF **`action: float32[8]`** (`joint_0..joint_6, gripper`) and `observation.state: float32[8]` in `data/chunk-000/file-*.parquet`. (Currently cached only `15` MP4s = `836k` frames = `53.5M` raw tokens.)
2. **Public Ungated Non-Robotics Real Video Datasets:**
   - **`tristenjackson/openvid-256`** (`1,000` × `12 MB` pre-resized `256×256` WebDataset `.tar` shards of in-the-wild OpenVid-1M natural/human/scene videos!) and **`Dev-Jahn/OpenVid-1M-wds`** (`1,000` train + `4` official val `.tar` shards).
   - **`quchenyuan/UCF101-ZIP`** (`6.96 GB` single zip, `13,320` real YouTube human action clips across 101 classes @ `25–30 fps`, official train/test splits).

---

## Proposed 3-Phase Gated Roadmap (`$74.23` Incremental; Target `~$60–$64` Spend, `$10+` Reserve)

### Phase 1 — High-Leverage Systems, Generality & Visual Knockout (`~$9.50`, Cumulative `~$35.3 / $100`)

#### **Stage 7A — Real Physical Compacted Sparse-KV Cache + `torch.compile` / Fused Kernel Systems Benchmark (`~$2.20`)**
- **Problem Solved:** Reviewer #5 & #6's #1 systems limitation: eviction is currently masked-SDPA simulation (`4×–6×` slower decode than dense KV-cache), and un-fused Python training at `82M` is `+34%` (`naive`) / `+69%` (`jacobian`) slower than baseline `M-RoPE`.
- **Implementation:**
  1. Implement true **physical per-group compacted KV cache** in `VideoWorldModel.generate_frames_cached()` (for `jacobian_helical_2tier_w4` and `naive_helical_mean_rot`): physically drop past-frame tokens with `g_p <= τ` per memory KV group (`hk=0,1` compact jagged/padded live lengths `L_live << T`, `0` 4D attention mask!) and hold fixed ring-buffers for `W=4, W=2` ruler groups. Unit-test `< 1e-4` exact equivalence against masked eviction locally (`$0`).
  2. Benchmark **real H100 wall-clock decode latency (`ms/frame`, `tok/s`) AND peak KV VRAM (`MB`)** at `T = 144f (9.2k)`, `256f (16.4k)`, `512f (32.8k)`, and `1,024f (65.5k)` tokens comparing `standard_mrope_w2ruler` vs. `jacobian_helical_2tier_w4` (physically compacted, `KL=0.00035`) vs. `Sink(2)+W(22)`.
  3. Benchmark `torch.compile` (and optional Triton fused EMA/Dekker kernel if `torch.compile` leaves >15% gap) on `82M` and `300M (d_head=128)` training throughput — cutting training overhead BEFORE running our larger Phase 2–3 training jobs!

#### **Stage 7B — Non-Robotics Natural Real-Video Benchmark (`~$4.50`)**
- **Problem Solved:** Reviewer #6's #1 domain-scope objection: all 3 current datasets (`DROID`, `MUTEX`, `berkeley_rpt`) are robotics manipulation.
- **Design:** Tokenize `~400k–600k` real natural-video frames (`>= 2,000` diverse in-the-wild clips @ `24–30 fps`, filtered `length >= 160` frames, deterministic `85/15` clip split) from **`tristenjackson/openvid-256`** (or `Dev-Jahn/OpenVid-1M-wds` — verified via Gate 0 for `VQ PSNR > 18 dB`, `flicker <= 10%`, `>= 100` val clips `>= 160f`).
- **Training & Evals:** `30.2M` 5-arm (`standard_mrope_w2ruler`, `hope_hybrid_t_w2ruler`, `standard_mrope_2tier_w4`, `naive_helical_mean_rot`, `jacobian_helical_2tier_w4`), `1,400` steps (`~3–6×` train-FPS epochs, best-val every `100` steps), evaluating `ID (train FPS)`, **`3×` real FPS**, **`6×` `144f` horizon**, strict `Mid-ReExp 24+`, `Pause64`, and physical compacted eviction vs. equal-KV `Sink+W` + `Pause64 Sink(2)+W(22)`.

#### **Stage 7C — Killer Closed-Loop Rollouts (Occlusion Memory vs. `Sink+W`, Moving-Camera Rollouts, & Distributional FVD/DINOv2) (`~$2.80`)**
- **Problem Solved:**
  1. Unconditional pixel MSE favored `copy_last_frame` (`20.12 dB`). Add **distributional FVD (I3D / R3D) or DINOv2 feature distance & temporal consistency** across `n = 32` episodes (longer `16`-frame rollouts!).
  2. **Closed-loop Occlusion-Re-Exposure Visual Proof vs. `Sink(2)+W(22)`:** Select held-out DROID episodes with genuine `24+`-frame arm occlusion & re-exposure, roll out closed-loop, and demonstrate visually + quantitatively whether `Sink(2)+W(22)` hallucinates/corrupts the re-exposed background while `naive_helical` & `89%`-compacted `jacobian_2tier` preserve it.
  3. **Closed-loop Moving-Camera Rollouts (`berkeley_rpt` `1,400`-step checkpoints, `n = 16` eps, `long_120to128` + `fps3x`):** Visually verify `11×11` SSIM, LPIPS, PSNR, and side-by-side RGB strips on a continuously moving wrist camera.

---

### Phase 2 — Action-Conditioned Dynamics + `82M` Multi-Seed Statistical Closure (`~$19.50`, Cumulative `~$54.8 / $100`)

#### **Stage 8A — Expand DROID Corpus (`15 → 75` MP4s: `~4.2M` Real Frames, `~14,000` Episodes + Exact 8-DoF Actions!) (`~$2.50`)**
- **Why Mandatory:** Our `836k`-frame DROID cache (`17.8M` unique `5 fps` tok) already caused `82M` to peak at `step 1750`. Expanding to `~75` MP4s (`~4.2M` real frames = `269M` raw tokens / `90M` unique `5 fps` tokens + aligned per-frame `action[8]` tensors!) unlocks **zero-overfit `82M` Action-Conditioned AND `300M d_head=128` scaling**!

#### **Stage 8B — Action-Conditioned (`a_t`) `82M` DROID Video World Model (`~$7.50`)**
- **Problem Solved:** Eliminates the unconditional `copy_last_frame > model PSNR` caveat permanently!
- **Design:** Inject exact frame-aligned 8-DoF action embeddings `MLP(a_{f-1} -> d_model)` (strictly causal: frame `f` sees action `a_{f-1}` that transitions `f-1 -> f`, `0.000000` leak!) into all 5 `82M` arms (`w2ruler`, `hope`, `2tier_w4`, `naive_helical`, `jacobian_2tier`), trained for `2,100` steps on the expanded `4.2M`-frame DROID corpus, followed by `n = 32` closed-loop `16`-frame action-conditioned rollouts (`ID`, `FPS3x`, `long_120to136`, `Pause64` with zero-action pause `a=0` then motion resume!).
- **Hypothesis:** With action conditioning, Helical & Jacobian beat **BOTH `copy_last_frame` AND all dense + `Sink(2)+W(22)` baselines** on closed-loop PSNR, `11×11` SSIM, LPIPS, and FVD!

#### **Stage 8C — `82M` DROID 3-Seed CIs + `VideoRoPE-lowfreq` + Oracle `YaRN-T` (`~$9.50`)**
- **Problem Solved:** Eliminates "single-seed at `82M`" and "missing `VideoRoPE` / `YaRN-T` at `82M`".
- **Design:** Add `seeds {101, 202}` for the 4 core `82M` unconditional DROID arms (`standard_mrope_w2ruler`, `standard_mrope_2tier_w4`, `naive_helical_mean_rot`, `jacobian_helical_2tier_w4` — sped up by Stage 7A `torch.compile`!), plus `82M videorope_lowfreq_w2ruler` (`seed=42`) and eval-time **oracle `YaRN-T (s=6)`** on saved `82M` baselines.

---

### Phase 3 — Frontier Scale (`300M d_head=128`), High-Res `256×256 (16×16)`, & Multi-Seed Moving Camera (`~$31.50`, Cumulative `~$86.3 / $100`, `~$13.7` Reserve)

*(Only executed after Fresh Neon Area-Chair Gate passes Phases 1–2!)*

#### **Stage 9A — `~300M` `d_head=128` Frontier Scaling Point (`30M → 82M → 300M` Scaling Law) (`~$18.00`)**
- **Architecture:** `24L, d_model=1024, n_heads=16, n_kv_heads=4, d_head=128` (`124+4` Dekker = only `3.1%` channels, `(22,20,20)` vs `(24,20,20)` = only `2/24` T-pairs!), `4` arms (`standard_mrope_w2ruler`, `standard_mrope_2tier_w4`, `naive_helical_mean_rot`, `jacobian_helical_2tier_w4`) trained for `~250M–300M` tokens/arm on the expanded `4.2M`-frame DROID corpus (zero overfit!).

#### **Stage 9B — High-Res `256×256` (`16×16 = 256` tok/frame) Benchmark (`~$9.00`)**
- **Why:** Modern video world models run at `16×16+` patches/frame (`144f = 36,864` tokens!). Tokenize `~400k` `256×256` frames (`amused-256` natively encodes `256×256 -> 16×16`!), train `3–4` `82M` arms (`16f = 4,096` train → `96f = 24,576` / `144f = 36,864` OOD), and showcase **`256×256` crisp closed-loop RGB rollouts + massive physical KV VRAM savings at `36k` tokens**.

#### **Stage 9C — `berkeley_rpt` Moving Wrist Camera 3-Seed CIs (`~$4.50`)**
- Add `seeds {101, 202}` (`1,400` steps) for the 4 core moving-camera arms (`w2ruler`, `2tier_w4`, `naive_helical`, `jacobian_2tier`) so *both* static-camera (`DROID`) and moving-camera (`berkeley_rpt`) flagship claims have full 3-seed confidence intervals.

---

## Questions for Fresh Gemini Neon (XHigh) Area-Chair Plan Reviewer #7
1. **Ruthless Priority & Cut Audit:** Which stages in Phases 1–3 have the highest **Accept (7/10) → Oral (9/10) EV per dollar**, and which ones are bloated, redundant, or risky traps that we should CUT, SHRINK, or REORDER?
2. **Hidden Traps / Failure Modes:** Spot EVERY subtle scientific or engineering trap BEFORE we write a line of code:
   - e.g., In Stage 7A (physical KV compaction): how do we handle batched ragged lengths across episodes (`B > 1`) vs `B = 1` streaming decode without misleading benchmarks?
   - e.g., In Stage 7B (OpenVid-256): are OpenVid clips mostly `2–5s` (`60–150` frames) with scene cuts or camera pans? Would `UCF-101` or `OpenVid-256` filtered `>= 160f` give clean `3×` FPS & `144f` evals, or is there a trap?
   - e.g., In Stage 8B (Action-conditioned `a_t`): if we condition `frame f` on `a_{f-1}`, does `Pause64` (`a=0`) become trivially easy for ALL models unless carefully designed? What about action conditioning at `3×` FPS (`15 fps` actions vs `5 fps` delta-actions)?!
   - e.g., In Stage 8C vs Stage 8B: should we spend `$9.50` on 3-seed *unconditional* `82M` DROID, OR run 3-seed on *action-conditioned* `82M`, OR keep `82M` 1-seed and put the budget into `300M` / `256×256`?
   - e.g., In Stage 9A (`300M` at `250M` tok = `0.8` tok/param): is `300M` under-trained at `250M` tokens (`0.8 tok/param`), vs a better-trained `160M–200M` `d_head=128` at `400M` tokens (`2–2.5 tok/param`)?
3. **Final Approved Blueprint:** Give a concrete, re-ordered, budget-locked Stage-by-Stage plan (total `<= $90 / $100`, preserving `>= $10` buffer) with exact pass/fail kill-gates for Phase 1 so we can pre-register and launch immediately.
