# Pre-Launch Lock Addendum (`Stage 15 v2.1`): Exact `d_ff` Parameter Parity

- **Date:** 2026-12-29 (committed prior to any Stage 15 GPU execution)
- **Amends:** `PREREG_STAGE15_V2_EVENT_EVICT.md` Part B `d_ff` value
- **Exact Verified Parameter Parity (`event_evict_2ch_2tier_w4`, `d_qk_content = d_head - 2`, `mrope_section = (7, 12, 12)` @ `d=64`, `(23, 20, 20)` @ `d=128`):**
  - `30M` (`d=512, L=8, d_ff=1568`): `30,189,136` vs `standard_mrope_2tier_w4` `30,156,288` (`+0.109%`)
  - `82M` (`d=768, L=12, action_dim=16, d_ff=2016`): **`81,911,800`** vs `standard_mrope_2tier_w4` **`81,911,680`** (**`+0.0001%`**, `120` params difference) and `jacobian_nodecay_2tier_w4` `81,616,840` (`+0.361%`)
  - `197M` (`d=1024, L=16, d_head=128, d_ff=2784`): `197,301,408` vs `standard_mrope_2tier_w4` `197,170,176` (`+0.067%`)
- All hypotheses, null/failure rules, primary metrics, and budget caps in `PREREG_STAGE15_V2_EVENT_EVICT.md` remain unchanged.
