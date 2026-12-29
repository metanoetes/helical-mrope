"""Stage 15 (v2.0) unit tests:
1. Decay-free (`lambda=0`) 2-channel key-only novelty bias (`dekker_mode='key_bias_2ch'`):
   - Reclaims 1 full temporal RoPE plane (`d_qk_content = d_head - 2`: `(7,12,12)` @ d=64, `(23,20,20)` @ d=128).
   - Guardrail: raises ValueError if `disable_dekker_decay=False`.
   - Exact key-only logit bias `q_dek · k_dek / sqrt(d_head) == b_n` across `b_n in [-9.21, 0]` in fp32 & bf16.
   - Exact ragged physical compaction sentinel `-2048.0` at channel `-2` yields `~ -724` nats (`exp == 0`).
2. `event_evict_2ch_2tier_w4` (`VideoWorldModel`):
   - Strict parameter parity (`< 0.5%` spread, `d_ff % 16 == 0`) vs `standard_mrope_2tier_w4` at 512 / 768 / 1024-d128.
   - Exact `0.000000` future-patch leak.
   - Exact `< 1e-4` fp32 parity across `forward()`, `prefill_compacted_cache()`, and `decode_step_compacted()`
     for both dense and ragged `B=2` evicted paths (`evict_gate_threshold=0.5`, `W_prot=0`).
   - Exact `audit_removed_attention_mass` theorem-bound compliance (`max_bound_violation <= 1e-5`) and finite bf16 step.
3. Exact compressed-`t_pos` front-end frame dedup equivalence on `BaselineMRoPEGQA` (`standard_mrope_2tier_w4`):
   - Teacher-forced `forward(x_full, external_evict_mask=ev, external_t_pos=tp, external_evict_rulers=True)`
     matches physically dropping the skipped frames (`forward(x_kept_only)`) to `< 1e-5` on every kept frame!
"""

from __future__ import annotations

import math
import pytest
import torch
import torch.nn.functional as F

from helical_mrope.eval_metrics import build_dedup_compressed_t_pos
from helical_mrope.mrope_gqa import DEKKER_2CH_CONSTANTS, HelicalMRoPEGQA
from helical_mrope.video_wm import VideoWorldModel, audit_removed_attention_mass


@pytest.mark.parametrize("d_head", [64, 128])
def test_key_bias_2ch_math_precision_and_sentinel(d_head: int) -> None:
    # Guardrail: 2-channel mode requires disable_dekker_decay=True
    with pytest.raises(ValueError, match="disable_dekker_decay=True"):
        HelicalMRoPEGQA(
            d_model=256,
            n_heads=4,
            n_kv_heads=2,
            d_head=d_head,
            disable_dekker_decay=False,
            dekker_mode="key_bias_2ch",
        )

    attn = HelicalMRoPEGQA(
        d_model=256,
        n_heads=4,
        n_kv_heads=2,
        d_head=d_head,
        enable_jacobian=True,
        disable_dekker_decay=True,
        dekker_mode="key_bias_2ch",
        ar_raster_causal=True,
        value_mode="none",
    )
    assert attn.dekker_channels == 2
    assert attn.dekker_sentinel_idx == -2
    assert attn.d_qk_content == d_head - 2
    assert attn.mrope_section == ((7, 12, 12) if d_head == 64 else (15, 24, 24))

    # Verify exact logit recovery across full log-novelty range [-9.21, 0] in fp32 and bf16
    B, T = 2, 16
    b_true = torch.linspace(-9.21, 0.0, T).view(1, 1, T).expand(B, 2, T)
    clock_dummy = torch.zeros(B, 2, T)
    h_pos = torch.zeros(T)
    w_pos = torch.zeros(T)
    for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 5e-4)):
        q_raw = torch.zeros(B, 4, T, attn.d_qk_content, dtype=dt)
        k_raw = torch.zeros(B, 2, T, attn.d_qk_content, dtype=dt)
        v_raw = torch.zeros(B, 2, T, d_head, dtype=dt)
        q_f, k_f, _, _ = attn._assemble_dekker_qk_and_rotate_v(
            q_raw, k_raw, v_raw, clock_dummy, h_pos, w_pos, key_jacobian_bias=b_true
        )
        assert q_f.shape[-1] == d_head and k_f.shape[-1] == d_head
        # Content channels are 0, so dot(q_f, k_f)/sqrt(d_head) isolates pure 2-ch bias
        q_tail = q_f[:, 0, :, -2:].float()
        k_tail = k_f[:, 0, :, -2:].float()
        recovered = (q_tail * k_tail).sum(dim=-1) / math.sqrt(float(d_head))
        max_err = float((recovered - b_true[:, 0, :]).abs().max().item())
        assert max_err < tol, f"d_head={d_head} dtype={dt} max_err={max_err}"

        # Sentinel check: k_sentinel = [0, ..., -2048.0, 0.0] gives ~ -724 nats -> exp == 0.0
        k_sent = torch.zeros(d_head, dtype=dt)
        k_sent[attn.dekker_sentinel_idx] = -2048.0
        sent_logit = float((q_f[0, 0, 0].float() * k_sent.float()).sum().item() / math.sqrt(float(d_head)))
        assert sent_logit < -700.0
        assert float(torch.tensor(sent_logit, dtype=torch.float32).exp().item()) == 0.0


def test_event_evict_2ch_parameter_parity_all_scales() -> None:
    configs = [
        dict(n_layers=8, d_model=512, n_heads=8, n_kv_heads=4, d_head=64),
        dict(n_layers=12, d_model=768, n_heads=12, n_kv_heads=4, d_head=64, action_dim=16),
        dict(n_layers=16, d_model=1024, n_heads=8, n_kv_heads=4, d_head=128),
    ]
    for cfg in configs:
        m_base = VideoWorldModel(arm="standard_mrope_2tier_w4", **cfg)
        m_4ch = VideoWorldModel(arm="jacobian_nodecay_2tier_w4", **cfg)
        m_2ch = VideoWorldModel(arm="event_evict_2ch_2tier_w4", **cfg)
        m_2ch_nope = VideoWorldModel(arm="event_evict_2ch_nope_2tier_w4", **cfg)
        p_b, p_4, p_2, p_2n = (
            m_base.count_parameters(),
            m_4ch.count_parameters(),
            m_2ch.count_parameters(),
            m_2ch_nope.count_parameters(),
        )
        rel_vs_base = abs(p_2 - p_b) / float(p_b)
        rel_vs_4ch = abs(p_2 - p_4) / float(p_4)
        assert rel_vs_base < 0.005, f"cfg={cfg}: 2ch={p_2} vs base={p_b} ({rel_vs_base:.4%})"
        assert rel_vs_4ch < 0.005, f"cfg={cfg}: 2ch={p_2} vs 4ch={p_4} ({rel_vs_4ch:.4%})"
        assert p_2n == p_2, f"cfg={cfg}: 2ch_nope={p_2n} != 2ch={p_2}"
        assert m_2ch.blocks[0].mlp.w_down.weight.shape[1] % 16 == 0
        # Rotary inv_freq of 2ch+2NoPE must match 4ch (1,0,1) bit-for-bit!
        assert torch.equal(m_2ch_nope.blocks[0].attn.inv_freq_content, m_4ch.blocks[0].attn.inv_freq_content)
        assert m_2ch_nope.blocks[0].attn.mrope_section == m_4ch.blocks[0].attn.mrope_section
        assert m_2ch_nope.blocks[0].attn.nope_content_pairs == 1
        assert m_2ch_nope.blocks[0].attn.dekker_sentinel_idx == -2


@pytest.mark.parametrize("arm,exp_sec,exp_nope", [
    ("event_evict_2ch_2tier_w4", (7, 12, 12), 0),
    ("event_evict_2ch_nope_2tier_w4", (6, 12, 12), 1),
])
def test_event_evict_2ch_causality_compaction_parity_and_audit(arm: str, exp_sec, exp_nope: int) -> None:
    torch.manual_seed(15)
    common = dict(
        vocab_size=64,
        n_layers=2,
        d_model=256,
        n_heads=4,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(2, 2),
        action_dim=4,
    )
    m = VideoWorldModel(arm=arm, **common).eval()
    m.set_jacobian_eps(1e-4)
    for blk in m.blocks:
        assert isinstance(blk.attn, HelicalMRoPEGQA)
        assert blk.attn.dekker_mode == "key_bias_2ch"
        assert blk.attn.dekker_channels == 2
        assert blk.attn.dekker_sentinel_idx == -2
        assert blk.attn.mrope_section == exp_sec
        assert blk.attn.nope_content_pairs == exp_nope
        assert blk.attn.disable_dekker_decay is True
        assert blk.attn.enable_jacobian is True
        assert float(blk.attn.get_lambdas().abs().max().item()) == 0.0

    # Ragged B=2 input: batch 0 has static pause on frames 2-3, batch 1 moves every frame
    x1 = torch.randint(0, 64, (2, 7 * 4))
    x1[0, 8:12] = x1[0, 4:8]
    x1[0, 12:16] = x1[0, 4:8]
    act = torch.randn(2, 8, 4)

    # 1) Exact zero future-patch leak
    x2 = x1.clone()
    x2[0, 3 * 4 + 3] = (x2[0, 3 * 4 + 3] + 1) % 64
    with torch.no_grad():
        l1, _ = m(x1, n_frames=7, action_cond=act[:, :7])
        l2, _ = m(x2, n_frames=7, action_cond=act[:, :7])
    assert float((l1[0, : 3 * 4 + 3] - l2[0, : 3 * 4 + 3]).abs().max().item()) == 0.0

    # 2) Exact fp32 parity: forward() vs prefill_compacted_cache() + decode_step_compacted() (dense + ragged evicted)
    for ev_thr in (None, 0.5):
        with torch.no_grad():
            l_ref, _ = m(
                x1, n_frames=7, evict_gate_threshold=ev_thr, evict_protect_recent_frames=0, action_cond=act[:, :7]
            )
            l_last, cache = m.prefill_compacted_cache(
                x1[:, : 5 * 4],
                prompt_frames=5,
                evict_gate_threshold=ev_thr,
                evict_protect_recent_frames=0,
                prefill_chunk_frames=2,
                gen_frames_hint=3,
                action_cond=act,
            )
            assert float((l_ref[:, 5 * 4 - 1, :] - l_last).abs().max().item()) < 1e-4
            for f in (5, 6):
                for p in range(4):
                    pos = f * 4 + p
                    lg_step = m.decode_step_compacted(x1[:, pos], f=f, p=p, cache=cache)
                    if pos < 7 * 4 - 1:
                        err = float((l_ref[:, pos, :] - lg_step).abs().max().item())
                        assert err < 1e-4, f"ev={ev_thr} f={f} p={p} err={err}"

    # 3) Removed-attention-mass theorem bound check
    aud = audit_removed_attention_mass(
        m, x1, n_frames=7, grid_hw=(2, 2), evict_gate_threshold=0.5, evict_protect_recent_frames=0, action_cond=act[:, :7]
    )
    assert aud["max_bound_violation"] <= 1e-5

    # 4) Finite bf16 training step
    m_tr = VideoWorldModel(arm=arm, **common).to(dtype=torch.bfloat16).train()
    opt = torch.optim.AdamW(m_tr.parameters(), lr=1e-3)
    lg, _ = m_tr(x1, n_frames=7, action_cond=act[:, :7].to(torch.bfloat16))
    loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, 64), x1[:, 1:].reshape(-1))
    loss.backward()
    assert torch.isfinite(loss)
    for nm, p in m_tr.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {nm}"
    opt.step()


def test_compressed_t_pos_dedup_matches_physical_frame_dropping() -> None:
    """Verify teacher-forced `external_evict_mask + external_t_pos + external_evict_rulers=True`
    reproduces physically dropping skipped frames before `M-RoPE (2-tier)` to `< 1e-5` on every kept frame!"""
    torch.manual_seed(2026)
    P = 4
    m = VideoWorldModel(
        arm="standard_mrope_2tier_w4",
        vocab_size=64,
        n_layers=2,
        d_model=256,
        n_heads=4,
        n_kv_heads=4,
        d_head=64,
        d_ff=256,
        grid_hw=(2, 2),
        action_dim=0,
    ).eval()

    # 8-frame sequence; batch 0 keeps [0, 1, 4, 6, 7], batch 1 keeps [0, 2, 3, 5, 7]
    x_full = torch.randint(0, 64, (2, 8 * P))
    keeps = [[0, 1, 4, 6, 7], [0, 2, 3, 5, 7]]
    ev_rows, tp_rows = [], []
    for k_idx in keeps:
        ev, tp = build_dedup_compressed_t_pos(k_idx, n_frames=8, patches_per_frame=P)
        ev_rows.append(ev)
        tp_rows.append(tp)
    ev_mask = torch.stack(ev_rows, dim=0)
    t_pos = torch.stack(tp_rows, dim=0)

    # Verify exact frame-level t_pos values on batch 0:
    # f=0 (keep)->0, f=1 (keep)->1, f=2 (skip)->2, f=3 (skip)->2, f=4 (keep)->2, f=5 (skip)->3, f=6 (keep)->3, f=7 (keep)->4
    assert t_pos[0, ::P].tolist() == [0.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 4.0]
    assert ev_mask[0, ::P].tolist() == [False, False, True, True, False, True, False, False]

    with torch.no_grad():
        lg_masked, _ = m(
            x_full,
            n_frames=8,
            external_evict_mask=ev_mask,
            external_t_pos=t_pos,
            external_evict_rulers=True,
        )
        # Compare EVERY kept frame against physically removing skipped frames before M-RoPE!
        for b, k_idx in enumerate(keeps):
            x_kept = x_full[b].view(8, P)[k_idx].reshape(1, len(k_idx) * P)
            lg_phys, _ = m(x_kept, n_frames=len(k_idx))
            for j, f_orig in enumerate(k_idx):
                lg_m_f = lg_masked[b, f_orig * P : (f_orig + 1) * P]
                lg_p_f = lg_phys[0, j * P : (j + 1) * P]
                err = float((lg_m_f - lg_p_f).abs().max().item())
                assert err < 1e-5, f"b={b} kept_j={j} f_orig={f_orig} err={err}"
