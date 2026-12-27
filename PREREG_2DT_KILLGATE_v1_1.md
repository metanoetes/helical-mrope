# Pre-Registration Amendment `HELICAL_MROPE_2DT_v1.1` (Pre-Execution Bugfix)

- **Date:** `2026-12-25`
- **Status:** **LOCKED BEFORE EXECUTION** (Zero benchmark runs executed prior to lock; supersedes minor data-generation protocol details in [`PREREG_2DT_KILLGATE.md`](PREREG_2DT_KILLGATE.md))

## Exact Pre-Execution Amendments (All Arms, Gates G1–G4, & Hyperparameters Unchanged)

1. **`visual_bandpass_offset` single-query tail `[OFFSET_k, DIR]`:**
   - Replaced `3 queries/seq` in `v1` with **single-query `[OFFSET_k, DIR]`** (2 query tail tokens in both train and eval). Appending multiple sequential queries shifts later queries further along the temporal clock relative to the video end, creating an artificial train/eval temporal offset mismatch on exact event-offset recall (`k`).
2. **Per-batch randomized frame count during training (anti-shortcut):**
   - `visual_kv_overwrite` training samples `F` uniformly per batch in `[12, 20]` (mean `16`) via random composition across the `8` events (rather than fixed `F = 16`).
   - `visual_bandpass_offset` training samples `F` uniformly per batch in `[14, 26]` (mean `20`) via random composition across the `10` events (rather than fixed `F = 20`).
   - Prevents deterministic arms from memorizing a single fixed video duration during training; all evaluation conditions (`id_F16`, `ood_fps4x_F64`, `ood_fps8x_F128`, `ood_updates12_F64`, `fixed1_interior`, `id_F20_interior`, `ood_F60_interior`, `ood_F96_interior`) remain identical to `PREREG_2DT_KILLGATE.md`.
