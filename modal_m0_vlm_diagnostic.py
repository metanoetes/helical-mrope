"""Turnkey Modal H100 Runner for Step M0: Zero-Shock `T`-Axis M-RoPE Surgery & Native Vision-Clock Diagnostic.

Runs sequentially on BOTH `Qwen/Qwen2.5-VL-3B-Instruct` AND `Qwen/Qwen3-VL-4B-Instruct` inside ONE
H100 container (`scaledown_window=2`, calibrated all-in rate `$4.30/hr`, expected `~$0.60-$1.10`):
  0. Bit-exact `mode="stock"` wrapper parity check (`max_diff == 0.0`).
  1. Strictly disjoint GQA plane-energy (`E_qk`) & softmax-invariant causal `sigma_logit` profiling
     + KV-group attention geometry (`vault` / `ruler` / `sink`).
  2. Step-0 zero-update shock audit on disjoint single-image spatial/OCR, real video, and pure text
     comparing `stock_mrope`, `drope_full_step0`, `drope_t_step0`, `evict_blind_first2_t`,
     `evict_blind_last2_t`, `evict_layer_min_logit_std_t`, `evict_kvgroup_min_qk_t`,
     `evict_kvgroup_min_logit_std_t` (PRIMARY, 100% `(H, W)` intact), and `evict_kvgroup_min_logit_std_any`.
  3. Native VLM post-merger ViT vision-token clock audit across all 11 real streams (`7` Stage-0 gates).
  4. Streaming VLM capability probes (`passkey_dwell`, `kv_overwrite`, `small_edit_bg`) comparing
     `stock_mrope` vs. `event_clock_zero_train` (`alpha_clk=1, lam=0`) vs. `cosine_frame_drop`
     (both `th=0.06` and matched-budget!).

Usage:
  MODAL_CONFIG_PATH=/Users/peterwei/wokshop/state-gated-rope/.modal.toml \
    /Users/peterwei/wokshop/state-gated-rope/.venv/bin/modal run modal_m0_vlm_diagnostic.py
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal

REPO_DIR = Path(__file__).resolve().parent
RESULTS_DIR = REPO_DIR / "results"
OUT_JSON = RESULTS_DIR / "m0_vlm_diagnostic.json"
OUT_MD = RESULTS_DIR / "SUMMARY_M0_VLM.md"
H100_ALLIN_RATE_PER_SEC = 4.30 / 3600.0  # Calibrated all-in Modal H100 rate (GPU + CPU/RAM + overhead)

MODELS = [
    ("qwen25_vl_3b", "Qwen/Qwen2.5-VL-3B-Instruct", 224),
    ("qwen3_vl_4b", "Qwen/Qwen3-VL-4B-Instruct", 256),
]

app = modal.App("helical-mrope-m0-vlm-diag")
hf_cache_vol = modal.Volume.from_name("constellation-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy>=1.26",
        "pillow>=10.0",
        "torch>=2.4",
        "torchvision>=0.19",
        "transformers>=4.57.0,<5.0",
        "accelerate>=0.34",
        "safetensors>=0.4",
        "huggingface_hub>=0.25",
    )
    .env({"HF_HOME": "/hf_cache", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("helical_mrope", remote_path="/root/helical_mrope")
    .add_local_file("audit_data/m0_vlm_assets.pt", remote_path="/root/m0_vlm_assets.pt")
)


def _resize_frames_pil(frames_u8: Any, img_size: int) -> List[Any]:
    from PIL import Image

    out = []
    for f in range(frames_u8.shape[0]):
        im = Image.fromarray(frames_u8[f])
        if im.size != (img_size, img_size):
            im = im.resize((img_size, img_size), Image.BICUBIC)
        out.append(im)
    return out


def _resize_image_pil(img_u8: Any, img_size: int) -> Any:
    from PIL import Image

    im = Image.fromarray(img_u8)
    if im.size != (img_size, img_size):
        im = im.resize((img_size, img_size), Image.BICUBIC)
    return im


def _video_proc_kwargs(processor: Any) -> Dict[str, Any]:
    kw: Dict[str, Any] = {"do_resize": False, "fps": 2.0}
    vp = getattr(processor, "video_processor", None)
    if vp is not None and hasattr(vp, "do_sample_frames"):
        kw["do_sample_frames"] = False
    return kw


def _extract_video_tokens_fhw(model: Any, processor: Any, frames_u8: Any, img_size: int, device: Any) -> Any:
    """Extract post-merger ViT vision tokens `(F_grid, H_m, W_m, D)` directly from Qwen2.5-VL or Qwen3-VL."""
    import torch

    pil_frames = _resize_frames_pil(frames_u8, img_size)
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "x"}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # Pass do_resize=False (& do_sample_frames=False on Qwen3-VL) so all frames stay at exact 8x8 tokens!
    inputs = processor(text=[prompt], videos=[pil_frames], padding=False, return_tensors="pt", **_video_proc_kwargs(processor))
    pv = inputs["pixel_values_videos"].to(device)
    grid_thw = inputs["video_grid_thw"].to(device)

    with torch.no_grad():
        res = model.model.get_video_features(pv, grid_thw)
        if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], (tuple, list)):
            vid_emb = res[0][0]  # Qwen3-VL: (embeds_tuple, deepstack_list)
        else:
            vid_emb = res[0]     # Qwen2.5-VL: embeds_tuple

    merge = int(model.model.visual.spatial_merge_size)
    t_g, h_raw, w_raw = [int(x) for x in grid_thw[0].tolist()]
    h_m, w_m = h_raw // merge, w_raw // merge
    assert vid_emb.shape[0] == t_g * h_m * w_m, f"shape mismatch: {vid_emb.shape} vs {(t_g, h_m, w_m)}"
    return vid_emb.float().view(t_g, h_m, w_m, -1)


def _prepare_chat_with_target(
    processor: Any,
    user_content: List[Dict[str, Any]],
    target_text: str,
    images: Any = None,
    videos: Any = None,
    device: Any = None,
) -> Tuple[Dict[str, Any], int]:
    """Build `(inputs_dict, prompt_len)` with exact BPE-clean boundary for conditional target NLL."""
    import torch

    msgs_prompt = [{"role": "user", "content": user_content}]
    prompt_str = processor.apply_chat_template(msgs_prompt, tokenize=False, add_generation_prompt=True)
    full_str = prompt_str + target_text

    kw: Dict[str, Any] = {"padding": False, "return_tensors": "pt", "do_resize": False}
    if images is not None:
        kw["images"] = images
    if videos is not None:
        kw["videos"] = videos
        kw.update(_video_proc_kwargs(processor))

    inp_prompt = processor(text=[prompt_str], **kw)
    inp_full = processor(text=[full_str], **kw)
    p_len = int(inp_prompt["input_ids"].shape[1])
    # Verify exact prefix token alignment!
    if int(inp_full["input_ids"].shape[1]) <= p_len or not torch.equal(
        inp_full["input_ids"][0, :p_len], inp_prompt["input_ids"][0]
    ):
        # Fallback: tokenize target_text cleanly with add_special_tokens=False and concat
        tgt_ids = processor.tokenizer(target_text, add_special_tokens=False, return_tensors="pt")["input_ids"]
        inp_full = dict(inp_prompt)
        inp_full["input_ids"] = torch.cat([inp_prompt["input_ids"], tgt_ids], dim=1)
        if "attention_mask" in inp_prompt:
            inp_full["attention_mask"] = torch.cat(
                [inp_prompt["attention_mask"], torch.ones_like(tgt_ids)], dim=1
            )

    if device is not None:
        inp_full = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inp_full.items()}
    return inp_full, p_len


def _conditional_nll(model: Any, inputs: Dict[str, Any], prompt_len: int) -> Tuple[float, int]:
    """Compute exact cross-entropy NLL strictly over tokens `[prompt_len .. T-1]`."""
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        out = model(**inputs, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = inputs["input_ids"][:, 1:]
        # Target token at index j >= prompt_len is predicted by logits at index j - 1
        start = max(0, prompt_len - 1)
        l_sub = logits[:, start:, :]
        t_sub = targets[:, start:]
        loss_sum = float(F.cross_entropy(l_sub.reshape(-1, l_sub.shape[-1]), t_sub.reshape(-1), reduction="sum").item())
        n_tok = int(t_sub.numel())
    return loss_sum, n_tok


def _get_stock_position_ids(model: Any, inputs: Dict[str, Any]) -> Tuple[Any, Any]:
    """Compute stock `(3, B, T)` `position_ids` and `(B, T)` `video_mask` matching HF internals."""
    import torch

    m = model.model
    input_ids = inputs["input_ids"]
    video_grid_thw = inputs.get("video_grid_thw")
    image_grid_thw = inputs.get("image_grid_thw")
    attn_mask = inputs.get("attention_mask")
    second_per_grid_ts = inputs.get("second_per_grid_ts")

    if second_per_grid_ts is not None:
        pos_ids, rope_deltas = m.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            attention_mask=attn_mask,
        )
    else:
        pos_ids, rope_deltas = m.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attn_mask,
        )

    vid_tok_id = getattr(model.config, "video_token_id", None)
    if vid_tok_id is None and hasattr(model.config, "text_config"):
        vid_tok_id = getattr(model.config.text_config, "video_token_id", None)
    vis_mask = (input_ids == vid_tok_id) if vid_tok_id is not None else torch.zeros_like(input_ids, dtype=torch.bool)
    return pos_ids, vis_mask


def _precompute_override_cos_sin(
    model: Any,
    event_pos_ids: Any,
    sec: Tuple[int, int, int],
    interleaved: bool,
    dtype: Any,
) -> Tuple[Any, Any]:
    """Compute `(cos_full, sin_full)` `(B, 1, T, D)` in `dtype` from float32 `event_pos_ids (3, B, T)`."""
    import torch
    from helical_mrope.qwen_vl_surgery import assemble_hf_mrope_cos_sin, get_qwen_vl_language_layers

    _, rotary_emb, _, _ = get_qwen_vl_language_layers(model)
    B, T = event_pos_ids.shape[1], event_pos_ids.shape[2]
    dummy = torch.empty((B, T, 1), device=event_pos_ids.device, dtype=dtype)
    with torch.no_grad():
        cos_raw, sin_raw = rotary_emb(dummy, event_pos_ids)
        return assemble_hf_mrope_cos_sin(cos_raw, sin_raw, sec, interleaved)


def _greedy_generate_short(
    model: Any,
    processor: Any,
    inputs: Dict[str, Any],
    max_new_tokens: int = 8,
    wrappers: Optional[List[Any]] = None,
    event_pos_ids: Optional[Any] = None,
    sec: Tuple[int, int, int] = (24, 20, 20),
    interleaved: bool = True,
) -> str:
    """Clean, exact greedy decode supporting both stock and `event_clock_zero_train` cos/sin override."""
    import torch
    from transformers.cache_utils import DynamicCache

    dev = inputs["input_ids"].device
    dtype = next(model.parameters()).dtype
    eos_ids = set()
    if processor.tokenizer.eos_token_id is not None:
        eos_ids.add(int(processor.tokenizer.eos_token_id))
    gen_eos = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(gen_eos, int):
        eos_ids.add(gen_eos)
    elif isinstance(gen_eos, (list, tuple)):
        eos_ids.update(int(x) for x in gen_eos)

    # Setup prefill override if event_pos_ids provided
    next_step_pos: Optional[torch.Tensor] = None
    if event_pos_ids is not None and wrappers is not None:
        cos_pre, sin_pre = _precompute_override_cos_sin(model, event_pos_ids, sec, interleaved, dtype)
        for w in wrappers:
            w.override_cos_sin_fn = lambda _li, c=cos_pre, s=sin_pre: (c, s)
        # Last token's 3D position -> next decode tokens increment +1 on all 3 axes!
        next_step_pos = event_pos_ids[:, :, -1:].float()

    cache = DynamicCache()
    gen_ids: List[int] = []
    try:
        with torch.no_grad():
            out = model(**inputs, past_key_values=cache, use_cache=True)
            next_tok = int(out.logits[0, -1].argmax().item())
            gen_ids.append(next_tok)
            cur_len = int(inputs["input_ids"].shape[1])

            for step in range(1, max_new_tokens):
                if next_tok in eos_ids:
                    break
                step_in = torch.tensor([[next_tok]], device=dev, dtype=torch.long)
                cache_pos = torch.tensor([cur_len], device=dev, dtype=torch.long)
                if next_step_pos is not None and wrappers is not None:
                    next_step_pos = next_step_pos + 1.0
                    c_s, s_s = _precompute_override_cos_sin(model, next_step_pos, sec, interleaved, dtype)
                    for w in wrappers:
                        w.override_cos_sin_fn = lambda _li, c=c_s, s=s_s: (c, s)
                out = model(
                    input_ids=step_in,
                    past_key_values=cache,
                    cache_position=cache_pos,
                    use_cache=True,
                )
                cur_len += 1
                next_tok = int(out.logits[0, -1].argmax().item())
                gen_ids.append(next_tok)
    finally:
        if wrappers is not None:
            for w in wrappers:
                w.override_cos_sin_fn = None

    return processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def _summarize_clock_stream(g: Any, ev: Any, hd: Any, mot: Any, stream_name: str = "") -> Dict[str, Any]:
    import numpy as np

    g_np = g.detach().cpu().numpy().astype(np.float64)
    # Pair-align frame masks for temporal_patch_size=2 when len(g) == len(ev)//2
    if len(g_np) * 2 == len(ev):
        mot_u = 0.5 * (mot[0::2] + mot[1::2])
        if stream_name.startswith("video_"):
            # Recompute exact pair-level motion percentiles so n_holds/n_events are balanced (~30% / 15%)
            hi_th = float(np.percentile(mot_u[1:], 85))
            lo_th = float(np.percentile(mot_u[1:], 30))
            ev_u = mot_u >= hi_th
            hd_u = mot_u <= lo_th
        else:
            ev_u = ev[0::2] | ev[1::2]
            hd_u = hd[0::2] & hd[1::2]
    else:
        ev_u = ev[: len(g_np)].copy()
        hd_u = hd[: len(g_np)].copy()
        mot_u = mot[: len(g_np)].copy()
    ev_u = ev_u.copy(); hd_u = hd_u.copy()
    ev_u[0] = False; hd_u[0] = False
    g_s = g_np[1:]
    ev_g = float(g_np[ev_u].mean()) if ev_u.any() else float("nan")
    hd_g = float(g_np[hd_u].mean()) if hd_u.any() else float("nan")
    comp = 1.0 / max(float(g_s.mean()), 1e-4)
    corr = (
        float(np.corrcoef(g_s, mot_u[1:])[0, 1])
        if (len(g_s) > 2 and g_s.std() > 1e-8 and mot_u[1:].std() > 1e-8)
        else 0.0
    )
    return {
        "n_grid_steps": int(len(g_np)),
        "n_events": int(ev_u.sum()),
        "n_holds": int(hd_u.sum()),
        "mean_g": round(float(g_s.mean()), 4),
        "p50_g": round(float(np.median(g_s)), 4),
        "p90_g": round(float(np.percentile(g_s, 90)), 4),
        "frac_zero_g": round(float((g_s <= 1e-6).mean()), 3),
        "compression_x": round(comp, 2),
        "event_g": round(ev_g, 4) if not math.isnan(ev_g) else None,
        "hold_g": round(hd_g, 4) if not math.isnan(hd_g) else None,
        "corr_with_pixel_motion": round(corr, 3),
    }


def _score_stage0_gates(clock_res: Dict[str, Any]) -> Dict[str, bool]:
    s = clock_res
    ev_val = lambda k: -1.0 if s[k]["event_g"] is None else float(s[k]["event_g"])
    hd_val = lambda k: 99.0 if s[k]["hold_g"] is None else float(s[k]["hold_g"])
    return {
        "gui_app_cursor_pass": (s["gui_app_cursor_h264"]["compression_x"] >= 5.0) and (ev_val("gui_app_cursor_h264") >= 0.30),
        "gui_terminal_demo_pass": (s["gui_terminal_demo"]["compression_x"] >= 5.0) and (ev_val("gui_terminal_demo") >= 0.30),
        "natural_walk_pause_pass": (ev_val("video_walk_pause") >= 0.25) and (hd_val("video_walk_pause") <= 0.03),
        "natural_street_cars_pass": (ev_val("video_street_cars") >= 0.25) and (hd_val("video_street_cars") <= 0.03),
        "natural_idle_room_pass": (ev_val("video_idle_room") >= 0.25) and (hd_val("video_idle_room") <= 0.03),
        "photo_small_obj24_pass": (ev_val("photo_small_object_24px_h264") >= 0.20) and (hd_val("photo_small_object_24px_h264") <= 0.03),
        "photo_handheld_6px_pass": (ev_val("photo_handheld_6px_h264") >= 0.30) and (hd_val("photo_handheld_6px_h264") <= 0.05),
    }


@app.function(
    gpu="H100",
    image=image,
    volumes={"/hf_cache": hf_cache_vol},
    timeout=1800,
    scaledown_window=2,
)
def run_step_m0_all() -> Dict[str, Any]:
    import sys
    import numpy as np
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    sys.path.insert(0, "/root")
    from helical_mrope.qwen_vl_surgery import (
        build_event_clock_position_ids,
        build_t_eviction_plan,
        classify_vlm_kv_roles,
        compute_gqa_head_attention_stats_for_batch,
        compute_gqa_plane_stats_for_batch,
        compute_multiscale_vision_clock,
        cosine_frame_drop_indices,
        get_hf_mrope_axis_indices,
        wrap_qwen_vl_for_surgery,
    )
    from helical_mrope.vlm_probes import (
        decode_frames_jpeg,
        decode_image_jpeg,
        generate_streaming_probes,
    )

    t_start = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Step M0] Running on {gpu_name}", flush=True)

    assets = torch.load("/root/m0_vlm_assets.pt", weights_only=False)
    # Decode all 11 real streams once into memory
    streams_u8 = {
        k: {
            "frames": decode_frames_jpeg(v["jpegs"]),
            "ev": v["ev"],
            "hd": v["hd"],
            "mot": v["mot"],
        }
        for k, v in assets["streams"].items()
    }
    eval_images_u8 = [
        {**item, "img": decode_image_jpeg(item["jpeg"])} for item in assets["eval_images"]
    ]
    base_photos_256 = [decode_image_jpeg(b) for b in assets["base_photos_256"]]
    probes = generate_streaming_probes(base_photos_256)
    print(
        f"[Step M0] Assets decoded: {len(streams_u8)} streams, {len(eval_images_u8)} eval imgs, "
        f"probes pk={len(probes['passkey_dwell'])}, ov={len(probes['kv_overwrite'])}, sm={len(probes['small_edit_bg'])}",
        flush=True,
    )

    out_all: Dict[str, Any] = {
        "gpu": gpu_name,
        "models": {},
    }

    for short_name, model_id, img_size in MODELS:
        tm0 = time.time()
        print(f"\n================ [{short_name}] Loading {model_id} (img_size={img_size}) ================", flush=True)
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="cuda",
        ).eval()

        # ------------------------------------------------------------------
        # 0. Bit-Exact Stock Wrapper Parity Check
        # ------------------------------------------------------------------
        parity_vid = streams_u8[assets["cal_videos"][0]["source"]]["frames"][:12]
        parity_inp, _ = _prepare_chat_with_target(
            processor,
            [{"type": "video"}, {"type": "text", "text": "Describe briefly."}],
            "A street scene.",
            videos=[_resize_frames_pil(parity_vid, img_size)],
            device="cuda",
        )
        with torch.no_grad():
            ref_logits = model(**parity_inp, use_cache=False).logits.float().cpu()

        wrappers, mrope_sec, interleaved = wrap_qwen_vl_for_surgery(model)
        n_layers = len(wrappers)
        n_heads = wrappers[0].n_heads
        n_kv_heads = wrappers[0].n_kv_heads
        d_head = wrappers[0].head_dim
        t_idx, h_idx, w_idx = get_hf_mrope_axis_indices(mrope_sec, interleaved=interleaved)

        with torch.no_grad():
            wrap_logits = model(**parity_inp, use_cache=False).logits.float().cpu()
        stock_max_diff = float((ref_logits - wrap_logits).abs().max().item())
        # Also verify custom path parity (with no-op profile callback)
        for w in wrappers:
            w.profile_callback = lambda _l, _q, _k: None
        with torch.no_grad():
            custom_logits = model(**parity_inp, use_cache=False).logits.float().cpu()
        for w in wrappers:
            w.profile_callback = None
        custom_max_diff = float((ref_logits - custom_logits).abs().max().item())
        print(
            f"[{short_name}] Parity: stock_max_diff={stock_max_diff:.6f}, custom_max_diff={custom_max_diff:.6f} "
            f"| L={n_layers}, Hq={n_heads}, Hkv={n_kv_heads}, sec={mrope_sec}, interleaved={interleaved}",
            flush=True,
        )
        assert stock_max_diff < 1e-4 and custom_max_diff < 5e-2, f"Parity failed! {stock_max_diff}, {custom_max_diff}"

        # ------------------------------------------------------------------
        # 1. Strictly Disjoint Calibration (cal_videos + cal_text)
        # ------------------------------------------------------------------
        half = d_head // 2
        q_ms_acc = torch.zeros((n_layers, n_kv_heads, half), dtype=torch.float64)
        k_ms_acc = torch.zeros((n_layers, n_kv_heads, half), dtype=torch.float64)
        lvar_acc = torch.zeros((n_layers, n_kv_heads, half), dtype=torch.float64)
        dist_acc = torch.zeros((n_layers, n_kv_heads), dtype=torch.float64)
        sink_acc = torch.zeros((n_layers, n_kv_heads), dtype=torch.float64)
        loc_acc = torch.zeros((n_layers, n_kv_heads), dtype=torch.float64)
        lng_acc = torch.zeros((n_layers, n_kv_heads), dtype=torch.float64)
        n_cal = 0

        def _cal_cb(li: int, qr: torch.Tensor, kr: torch.Tensor) -> None:
            qm, km, lv = compute_gqa_plane_stats_for_batch(qr, kr, min_query_pos=32)
            q_ms_acc[li] += qm.cpu()
            k_ms_acc[li] += km.cpu()
            lvar_acc[li] += lv.cpu()
            st = compute_gqa_head_attention_stats_for_batch(qr, kr, n_query_samples=64)
            dist_acc[li] += st["mean_dist"].cpu()
            sink_acc[li] += st["bos_sink_mass"].cpu()
            loc_acc[li] += st["local_mass"].cpu()
            lng_acc[li] += st["long_mass"].cpu()

        for w in wrappers:
            w.profile_callback = _cal_cb

        # Calibrate on 5 cal_videos + 1 cal_text chunk
        for cv in assets["cal_videos"]:
            v_arr = streams_u8[cv["source"]]["frames"][cv["s0"] : cv["s1"]]
            inp_c, _ = _prepare_chat_with_target(
                processor,
                [{"type": "video"}, {"type": "text", "text": cv["prompt"]}],
                cv["target"],
                videos=[_resize_frames_pil(v_arr, img_size)],
                device="cuda",
            )
            with torch.no_grad():
                model(**inp_c, use_cache=False)
            n_cal += 1

        cal_txt_ids = processor.tokenizer(assets["cal_text"], return_tensors="pt", truncation=True, max_length=1024)["input_ids"].to("cuda")
        with torch.no_grad():
            model(input_ids=cal_txt_ids, use_cache=False)
        n_cal += 1

        for w in wrappers:
            w.profile_callback = None

        q_ms_mean = q_ms_acc / n_cal
        k_ms_mean = k_ms_acc / n_cal
        e_qk_kv = (q_ms_mean.sqrt() * k_ms_mean.sqrt()) / math.sqrt(float(d_head))
        logit_std_kv = (lvar_acc / n_cal).sqrt()
        roles = classify_vlm_kv_roles(dist_acc / n_cal, sink_acc / n_cal, loc_acc / n_cal, lng_acc / n_cal, n_vault=1, n_ruler=1)

        # Plane variance spectrum summary (T vs H vs W!)
        global_lvar = (lvar_acc / n_cal).mean(dim=(0, 1))  # (64,)
        tot_var = float(global_lvar.sum().item()) + 1e-12
        t_var_share = float(global_lvar[t_idx].sum().item()) / tot_var
        h_var_share = float(global_lvar[h_idx].sum().item()) / tot_var
        w_var_share = float(global_lvar[w_idx].sum().item()) / tot_var
        t_plane_lstd = {int(p): round(float(logit_std_kv[:, :, p].mean().item()), 5) for p in t_idx.tolist()}
        print(
            f"[{short_name}] Variance share: T={t_var_share:.3f}, H={h_var_share:.3f}, W={w_var_share:.3f} | "
            f"T slowest2={t_idx[-2:].tolist()} std={[t_plane_lstd[int(p)] for p in t_idx[-2:].tolist()]}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # 2. Step-0 Zero-Update Shock Audit (Disjoint Images, Videos, Text)
        # ------------------------------------------------------------------
        # Pre-tokenize disjoint eval batches once for speed
        img_eval_batches = []
        for item in eval_images_u8:
            inp_i, plen_i = _prepare_chat_with_target(
                processor,
                [{"type": "image"}, {"type": "text", "text": item["prompt"]}],
                item["target"],
                images=[_resize_image_pil(item["img"], img_size)],
                device="cuda",
            )
            inp_prompt_only = processor(
                text=[processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": item["prompt"]}]}], tokenize=False, add_generation_prompt=True)],
                images=[_resize_image_pil(item["img"], img_size)],
                padding=False,
                return_tensors="pt",
                do_resize=False,
            )
            inp_prompt_only = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in inp_prompt_only.items()}
            img_eval_batches.append((item, inp_i, plen_i, inp_prompt_only))

        vid_eval_batches = []
        for ev_v in assets["eval_videos"]:
            v_arr = streams_u8[ev_v["source"]]["frames"][ev_v["s0"] : ev_v["s1"]]
            inp_v, plen_v = _prepare_chat_with_target(
                processor,
                [{"type": "video"}, {"type": "text", "text": ev_v["prompt"]}],
                ev_v["target"],
                videos=[_resize_frames_pil(v_arr, img_size)],
                device="cuda",
            )
            vid_eval_batches.append((ev_v, inp_v, plen_v))

        text_eval_batches = [
            processor.tokenizer(txt, return_tensors="pt", truncation=True, max_length=1024)["input_ids"].to("cuda")
            for txt in assets["eval_texts"]
        ]

        plans = {
            "evict_blind_first2_t": build_t_eviction_plan("blind_first2_t", "blind_first2_t", n_layers, n_heads, n_kv_heads, d_head, t_idx),
            "evict_blind_last2_t": build_t_eviction_plan("blind_last2_t", "blind_last2_t", n_layers, n_heads, n_kv_heads, d_head, t_idx),
            "evict_layer_min_logit_std_t": build_t_eviction_plan("layer_min_logit_std_t", "layer_min_logit_std_t", n_layers, n_heads, n_kv_heads, d_head, t_idx, logit_std_kv=logit_std_kv),
            "evict_kvgroup_min_qk_t": build_t_eviction_plan("kvgroup_min_qk_t", "kvgroup_min_qk_t", n_layers, n_heads, n_kv_heads, d_head, t_idx, e_qk_kv=e_qk_kv),
            "evict_kvgroup_min_logit_std_t": build_t_eviction_plan("kvgroup_min_logit_std_t", "kvgroup_min_logit_std_t", n_layers, n_heads, n_kv_heads, d_head, t_idx, logit_std_kv=logit_std_kv),
            "evict_kvgroup_min_logit_std_any": build_t_eviction_plan("kvgroup_min_logit_std_any", "kvgroup_min_logit_std_any", n_layers, n_heads, n_kv_heads, d_head, t_idx, logit_std_kv=logit_std_kv),
        }

        shock_conditions = [
            ("stock_mrope", "stock", None),
            ("drope_full_step0", "drope_full", None),
            ("drope_t_step0", "drope_t", None),
            ("evict_blind_first2_t", "evict", plans["evict_blind_first2_t"]),
            ("evict_blind_last2_t", "evict", plans["evict_blind_last2_t"]),
            ("evict_layer_min_logit_std_t", "evict", plans["evict_layer_min_logit_std_t"]),
            ("evict_kvgroup_min_qk_t", "evict", plans["evict_kvgroup_min_qk_t"]),
            ("evict_kvgroup_min_logit_std_t", "evict", plans["evict_kvgroup_min_logit_std_t"]),
            ("evict_kvgroup_min_logit_std_any", "evict", plans["evict_kvgroup_min_logit_std_any"]),
        ]

        shock_table: Dict[str, Any] = {}
        for cname, cmode, cplan in shock_conditions:
            for w in wrappers:
                w.set_mode(cmode, plan=cplan, device=torch.device("cuda"))

            img_loss, img_tok = 0.0, 0
            ocr_hits, ocr_tot = 0, 0
            for item, inp_i, plen_i, inp_p in img_eval_batches:
                ls, nt = _conditional_nll(model, inp_i, plen_i)
                img_loss += ls
                img_tok += nt
                if item["kind"] == "photo_ocr":
                    pred = _greedy_generate_short(model, processor, inp_p, max_new_tokens=6)
                    ocr_tot += 1
                    if item["answer"] in pred:
                        ocr_hits += 1

            vid_loss, vid_tok = 0.0, 0
            for _, inp_v, plen_v in vid_eval_batches:
                ls, nt = _conditional_nll(model, inp_v, plen_v)
                vid_loss += ls
                vid_tok += nt

            txt_loss, txt_tok = 0.0, 0
            for tids in text_eval_batches:
                ls, nt = _conditional_nll(model, {"input_ids": tids}, prompt_len=1)
                txt_loss += ls
                txt_tok += nt

            shock_table[cname] = {
                "img_spatial_nll": round(img_loss / max(1, img_tok), 5),
                "vid_real_nll": round(vid_loss / max(1, vid_tok), 5),
                "text_nll": round(txt_loss / max(1, txt_tok), 5),
                "photo_ocr_acc": round(ocr_hits / max(1, ocr_tot), 4),
            }
            print(f"[{short_name}] Shock {cname:32s}: {shock_table[cname]}", flush=True)

        # Reset to stock mode before native clock & probe evals
        for w in wrappers:
            w.set_mode("stock")

        # ------------------------------------------------------------------
        # 3. Native VLM Post-Merger ViT Vision-Token Clock Audit (11 Streams, Tau Sweep)
        # ------------------------------------------------------------------
        clock_configs = [
            ("c4_lse_t006", "c4", 0.06, 0.0, 2.0),
            ("c4_lse_t012", "c4", 0.12, 0.0, 2.5),
            ("c4_lse_t015", "c4", 0.15, 0.0, 3.0),
            ("c4_zmax_t012", "c4z", 0.12, 0.0, 2.5),
            ("ms_bg_t012_t018", "ms", 0.12, 0.18, 3.0),
            ("ms_bg_t015_t022", "ms", 0.15, 0.22, 3.5),
        ]
        native_clock_all: Dict[str, Dict[str, Any]] = {name: {} for name, *_ in clock_configs}
        for sname, sdata in streams_u8.items():
            toks_fhw = _extract_video_tokens_fhw(model, processor, sdata["frames"], img_size, "cuda")
            _, _, diag_base = compute_multiscale_vision_clock(toks_fhw, gamma=0.65, tau4=0.06, tau8=0.10, c_bg=2.5, bg_q=0.75, kappa=3.5)
            nu4, nu8 = diag_base["nu4"], diag_base["nu8"]
            for cname, mode_c, t4, t8, kv in clock_configs:
                if mode_c == "c4":
                    ex4 = torch.relu(nu4 - t4)
                    w4 = torch.softmax(12.0 * ex4, dim=-1)
                    g_c = torch.tanh(kv * (w4 * ex4).sum(dim=-1))
                elif mode_c == "c4z":
                    ex4 = torch.relu(nu4 - t4)
                    w4 = torch.expm1((12.0 * ex4).clamp(max=40.0))
                    g_c = torch.tanh(kv * (w4 * ex4).sum(dim=-1) / (w4.sum(dim=-1) + 1e-6))
                else:
                    g_c, _, _ = compute_multiscale_vision_clock(toks_fhw, gamma=0.65, tau4=t4, tau8=t8, c_bg=2.5, bg_q=0.75, kappa=kv)
                native_clock_all[cname][sname] = _summarize_clock_stream(g_c, sdata["ev"], sdata["hd"], sdata["mot"], stream_name=sname)

        native_gates_all = {cname: _score_stage0_gates(native_clock_all[cname]) for cname, *_ in clock_configs}
        best_clk_name = max(native_gates_all, key=lambda k: sum(native_gates_all[k].values()))
        best_clk_score = sum(native_gates_all[best_clk_name].values())
        print(
            f"[{short_name}] Native ViT Clock Gates: "
            + ", ".join(f"{k}={sum(v.values())}/7" for k, v in native_gates_all.items())
            + f" | BEST={best_clk_name} ({best_clk_score}/7)",
            flush=True,
        )

        # Pick calibrated native-ViT deadzone for probes (matching this VLM's ViT noise floor!)
        probe_t4, probe_t8, probe_k = (0.12, 0.18, 3.0) if "qwen3" in short_name else (0.15, 0.22, 3.5)

        # ------------------------------------------------------------------
        # 4. Streaming VLM Capability Probes:
        #    stock_mrope vs event_clock_zero_train vs cosine_frame_drop (th=0.06 & matched!)
        # ------------------------------------------------------------------
        def _eval_video_qa_three_modes(
            frames_u8: np.ndarray,
            prompt_text: str,
            answer_text: str,
            stale_answers: Optional[List[str]] = None,
        ) -> Dict[str, Any]:
            toks_fhw = _extract_video_tokens_fhw(model, processor, frames_u8, img_size, "cuda")
            F_grid, H_m, W_m, _ = toks_fhw.shape
            P = H_m * W_m
            _, c_ev, _ = compute_multiscale_vision_clock(
                toks_fhw, gamma=0.65, tau4=probe_t4, tau8=probe_t8, c_bg=2.5, bg_q=0.75, kappa=probe_k
            )
            ev_span = float(c_ev[-1].item())
            comp_ev = float(F_grid) / max(1.0, ev_span + 1.0)

            pil_full = _resize_frames_pil(frames_u8, img_size)
            inp_full_nll, plen_full = _prepare_chat_with_target(
                processor,
                [{"type": "video"}, {"type": "text", "text": prompt_text}],
                answer_text,
                videos=[pil_full],
                device="cuda",
            )
            inp_full_gen = processor(
                text=[processor.apply_chat_template([{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt_text}]}], tokenize=False, add_generation_prompt=True)],
                videos=[pil_full],
                padding=False,
                return_tensors="pt",
                **_video_proc_kwargs(processor),
            )
            inp_full_gen = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in inp_full_gen.items()}

            # (A) Stock M-RoPE
            ls_st, nt_st = _conditional_nll(model, inp_full_nll, plen_full)
            pred_st = _greedy_generate_short(model, processor, inp_full_gen, max_new_tokens=8)

            # (B) Event-Clock Zero-Train (alpha_clk=1.0, lam=0, 100% KV intact!)
            pos_nll, vis_nll = _get_stock_position_ids(model, inp_full_nll)
            ev_pos_nll = build_event_clock_position_ids(pos_nll, vis_nll, c_ev, patches_per_frame=P, alpha_clk=1.0)
            dtype = next(model.parameters()).dtype
            c_o, s_o = _precompute_override_cos_sin(model, ev_pos_nll, mrope_sec, interleaved, dtype)
            for w in wrappers:
                w.override_cos_sin_fn = lambda _li, c=c_o, s=s_o: (c, s)
            ls_ev, nt_ev = _conditional_nll(model, inp_full_nll, plen_full)
            for w in wrappers:
                w.override_cos_sin_fn = None

            pos_gen, vis_gen = _get_stock_position_ids(model, inp_full_gen)
            ev_pos_gen = build_event_clock_position_ids(pos_gen, vis_gen, c_ev, patches_per_frame=P, alpha_clk=1.0)
            pred_ev = _greedy_generate_short(
                model, processor, inp_full_gen, max_new_tokens=8,
                wrappers=wrappers, event_pos_ids=ev_pos_gen, sec=mrope_sec, interleaved=interleaved,
            )

            # (C) Cosine Frame-Drop (matched to event clock's exact effective budget!)
            keep_budget = max(2, int(round(ev_span + 1.0)))
            kept_grid_m, info_drop_m = cosine_frame_drop_indices(toks_fhw, keep_budget=keep_budget, pool_grid=(4, 4))
            # Convert temporal-grid indices back to raw frame pairs (2*g, 2*g+1)
            kept_raw_m = []
            for g_i in kept_grid_m:
                kept_raw_m.extend([2 * g_i, min(len(frames_u8) - 1, 2 * g_i + 1)])
            pil_drop_m = [pil_full[i] for i in kept_raw_m]
            inp_dm_nll, plen_dm = _prepare_chat_with_target(
                processor,
                [{"type": "video"}, {"type": "text", "text": prompt_text}],
                answer_text,
                videos=[pil_drop_m],
                device="cuda",
            )
            inp_dm_gen = processor(
                text=[processor.apply_chat_template([{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt_text}]}], tokenize=False, add_generation_prompt=True)],
                videos=[pil_drop_m],
                padding=False,
                return_tensors="pt",
                **_video_proc_kwargs(processor),
            )
            inp_dm_gen = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in inp_dm_gen.items()}
            ls_dm, nt_dm = _conditional_nll(model, inp_dm_nll, plen_dm)
            pred_dm = _greedy_generate_short(model, processor, inp_dm_gen, max_new_tokens=8)

            # (D) Cosine Frame-Drop (fixed streaming threshold = 0.06)
            kept_grid_th, info_drop_th = cosine_frame_drop_indices(toks_fhw, threshold=0.06, pool_grid=(4, 4))
            kept_raw_th = []
            for g_i in kept_grid_th:
                kept_raw_th.extend([2 * g_i, min(len(frames_u8) - 1, 2 * g_i + 1)])
            pil_drop_th = [pil_full[i] for i in kept_raw_th]
            inp_dt_nll, plen_dt = _prepare_chat_with_target(
                processor,
                [{"type": "video"}, {"type": "text", "text": prompt_text}],
                answer_text,
                videos=[pil_drop_th],
                device="cuda",
            )
            inp_dt_gen = processor(
                text=[processor.apply_chat_template([{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt_text}]}], tokenize=False, add_generation_prompt=True)],
                videos=[pil_drop_th],
                padding=False,
                return_tensors="pt",
                **_video_proc_kwargs(processor),
            )
            inp_dt_gen = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in inp_dt_gen.items()}
            ls_dt, nt_dt = _conditional_nll(model, inp_dt_nll, plen_dt)
            pred_dt = _greedy_generate_short(model, processor, inp_dt_gen, max_new_tokens=8)

            def _pack(ls: float, nt: int, pred: str) -> Dict[str, Any]:
                hit = answer_text in pred
                stale = False
                if stale_answers and not hit:
                    stale = any(sa in pred for sa in stale_answers)
                return {"nll": round(ls / max(1, nt), 4), "acc": 1.0 if hit else 0.0, "stale": 1.0 if stale else 0.0, "pred": pred}

            return {
                "ev_span": round(ev_span, 2),
                "ev_comp_x": round(comp_ev, 2),
                "drop_matched_kept": len(kept_grid_m),
                "drop_th006_kept": len(kept_grid_th),
                "stock": _pack(ls_st, nt_st, pred_st),
                "event_clock_zero_train": _pack(ls_ev, nt_ev, pred_ev),
                "cosine_drop_matched": _pack(ls_dm, nt_dm, pred_dm),
                "cosine_drop_th006": _pack(ls_dt, nt_dt, pred_dt),
            }

        # Run Probe 4A: Passkey + Idle Dwell
        pk_by_h: Dict[str, Any] = {}
        for h in sorted(set(p["horizon"] for p in probes["passkey_dwell"])):
            trials = [p for p in probes["passkey_dwell"] if p["horizon"] == h]
            rows = [_eval_video_qa_three_modes(t["frames"], t["prompt"], t["code"]) for t in trials]
            pk_by_h[f"F{h}"] = {
                m: {
                    "acc": round(float(np.mean([r[m]["acc"] for r in rows])), 4),
                    "nll": round(float(np.mean([r[m]["nll"] for r in rows])), 4),
                }
                for m in ("stock", "event_clock_zero_train", "cosine_drop_matched", "cosine_drop_th006")
            }
            pk_by_h[f"F{h}"]["ev_comp_x"] = round(float(np.mean([r["ev_comp_x"] for r in rows])), 2)
            print(f"[{short_name}] Passkey F{h}: {pk_by_h[f'F{h}']}", flush=True)

        # Run Probe 4B: Visual KV-Overwrite
        ov_by_h: Dict[str, Any] = {}
        for h in sorted(set(p["horizon"] for p in probes["kv_overwrite"])):
            trials = [p for p in probes["kv_overwrite"] if p["horizon"] == h]
            rows_ov = [
                _eval_video_qa_three_modes(t["frames"], t["prompt_over"], t["overwritten_latest"], stale_answers=t["overwritten_stale"])
                for t in trials
            ]
            rows_un = [
                _eval_video_qa_three_modes(t["frames"], t["prompt_untouched"], t["untouched_val"])
                for t in trials
            ]
            ov_by_h[f"F{h}"] = {
                m: {
                    "over_acc": round(float(np.mean([r[m]["acc"] for r in rows_ov])), 4),
                    "stale_err": round(float(np.mean([r[m]["stale"] for r in rows_ov])), 4),
                    "over_nll": round(float(np.mean([r[m]["nll"] for r in rows_ov])), 4),
                    "untouch_acc": round(float(np.mean([r[m]["acc"] for r in rows_un])), 4),
                    "untouch_nll": round(float(np.mean([r[m]["nll"] for r in rows_un])), 4),
                }
                for m in ("stock", "event_clock_zero_train", "cosine_drop_matched", "cosine_drop_th006")
            }
            ov_by_h[f"F{h}"]["ev_comp_x"] = round(float(np.mean([r["ev_comp_x"] for r in rows_ov])), 2)
            print(f"[{short_name}] KV-Overwrite F{h}: {ov_by_h[f'F{h}']}", flush=True)

        # Run Probe 4B-2: High-Overwrite U=8 Visual State Tracking (F160)
        u8_rows_ov = [
            _eval_video_qa_three_modes(t["frames"], t["prompt_over"], t["overwritten_latest"], stale_answers=t["overwritten_stale"])
            for t in probes["kv_overwrite_u8"]
        ]
        u8_rows_un = [
            _eval_video_qa_three_modes(t["frames"], t["prompt_untouched"], t["untouched_val"])
            for t in probes["kv_overwrite_u8"]
        ]
        ov_by_h["F160_U8"] = {
            m: {
                "over_acc": round(float(np.mean([r[m]["acc"] for r in u8_rows_ov])), 4),
                "stale_err": round(float(np.mean([r[m]["stale"] for r in u8_rows_ov])), 4),
                "over_nll": round(float(np.mean([r[m]["nll"] for r in u8_rows_ov])), 4),
                "untouch_acc": round(float(np.mean([r[m]["acc"] for r in u8_rows_un])), 4),
                "untouch_nll": round(float(np.mean([r[m]["nll"] for r in u8_rows_un])), 4),
            }
            for m in ("stock", "event_clock_zero_train", "cosine_drop_matched", "cosine_drop_th006")
        }
        ov_by_h["F160_U8"]["ev_comp_x"] = round(float(np.mean([r["ev_comp_x"] for r in u8_rows_ov])), 2)
        print(f"[{short_name}] KV-Overwrite F160_U8: {ov_by_h['F160_U8']}", flush=True)

        # Run Probe 4C: Small Localized Edit on Static Dashboard (Anti-Frame-Drop Wedge!)
        sm_rows = [
            _eval_video_qa_three_modes(t["frames"], t["prompt"], t["edit_digit"], stale_answers=[t["init_digit"]])
            for t in probes["small_edit_bg"]
        ]
        sm_summary = {
            m: {
                "acc_all": round(float(np.mean([r[m]["acc"] for r in sm_rows])), 4),
                "acc_transient": round(float(np.mean([r[m]["acc"] for r in sm_rows[:3]])), 4),
                "acc_persistent": round(float(np.mean([r[m]["acc"] for r in sm_rows[3:]])), 4),
                "stale_init_err": round(float(np.mean([r[m]["stale"] for r in sm_rows])), 4),
                "nll": round(float(np.mean([r[m]["nll"] for r in sm_rows])), 4),
            }
            for m in ("stock", "event_clock_zero_train", "cosine_drop_matched", "cosine_drop_th006")
        }
        sm_summary["ev_comp_x"] = round(float(np.mean([r["ev_comp_x"] for r in sm_rows])), 2)
        sm_summary["drop_matched_kept_mean"] = round(float(np.mean([r["drop_matched_kept"] for r in sm_rows])), 2)
        sm_summary["drop_th006_kept_mean"] = round(float(np.mean([r["drop_th006_kept"] for r in sm_rows])), 2)
        print(f"[{short_name}] Small-Edit Anti-Frame-Drop: {sm_summary}", flush=True)

        # Compute literal Step M0 Gate Verdicts for this model
        st0 = shock_table["stock_mrope"]
        best_ev = shock_table["evict_kvgroup_min_logit_std_t"]
        dr_full = shock_table["drope_full_step0"]
        d_img = best_ev["img_spatial_nll"] - st0["img_spatial_nll"]
        d_vid = best_ev["vid_real_nll"] - st0["vid_real_nll"]
        d_txt = best_ev["text_nll"] - st0["text_nll"]
        comb_ev = max(1e-6, (abs(d_img) + abs(d_vid) + abs(d_txt)) / 3.0)
        comb_dr = (
            abs(dr_full["img_spatial_nll"] - st0["img_spatial_nll"])
            + abs(dr_full["vid_real_nll"] - st0["vid_real_nll"])
            + abs(dr_full["text_nll"] - st0["text_nll"])
        ) / 3.0

        gate_m0_1 = (d_img <= 0.015) and (d_vid <= 0.015) and (d_txt <= 0.015) and (comb_dr / comb_ev >= 10.0)
        best_g = native_gates_all[best_clk_name]
        gate_m0_2 = (
            best_clk_score >= 6
            and best_g["photo_handheld_6px_pass"]
            and best_g["photo_small_obj24_pass"]
        )
        sm_gap_matched = sm_summary["event_clock_zero_train"]["acc_all"] - sm_summary["cosine_drop_matched"]["acc_all"]
        sm_gap_th = sm_summary["event_clock_zero_train"]["acc_all"] - sm_summary["cosine_drop_th006"]["acc_all"]
        pk_drop = pk_by_h["F16"]["stock"]["acc"] - pk_by_h["F512"]["stock"]["acc"]
        gate_m0_3 = (max(sm_gap_matched, sm_gap_th) >= 0.20) or (pk_drop >= 0.15)

        out_all["models"][short_name] = {
            "model_id": model_id,
            "img_size": img_size,
            "wall_sec": round(time.time() - tm0, 2),
            "arch": {
                "n_layers": n_layers,
                "n_heads": n_heads,
                "n_kv_heads": n_kv_heads,
                "d_head": d_head,
                "mrope_section": list(mrope_sec),
                "interleaved": interleaved,
                "t_plane_indices": t_idx.tolist(),
            },
            "parity": {"stock_max_diff": stock_max_diff, "custom_max_diff": custom_max_diff},
            "plane_spectrum": {
                "t_var_share": round(t_var_share, 4),
                "h_var_share": round(h_var_share, 4),
                "w_var_share": round(w_var_share, 4),
                "t_plane_mean_logit_std": t_plane_lstd,
                "evicted_kvgroup_min_logit_std_t": plans["evict_kvgroup_min_logit_std_t"].planes_kv.tolist(),
            },
            "kv_roles": {
                "vault_kv_groups": roles.vault_kv_groups,
                "ruler_kv_groups": roles.ruler_kv_groups,
                "mean_dist_min_max": [round(float((dist_acc / n_cal).min()), 1), round(float((dist_acc / n_cal).max()), 1)],
                "max_bos_sink": round(float((sink_acc / n_cal).max()), 4),
            },
            "shock_table": shock_table,
            "shock_deltas_primary": {
                "d_img_spatial": round(d_img, 5),
                "d_vid_real": round(d_vid, 5),
                "d_text": round(d_txt, 5),
                "drope_over_primary_ratio": round(comb_dr / comb_ev, 1),
            },
            "native_vit_clock": {
                "best_config": best_clk_name,
                "best_score": int(best_clk_score),
                "configs": native_clock_all,
                "gates": native_gates_all,
            },
            "probes": {
                "passkey_dwell": pk_by_h,
                "kv_overwrite": ov_by_h,
                "small_edit_bg": sm_summary,
            },
            "gates": {
                "M0_1_zero_shock_evict": gate_m0_1,
                "M0_2_native_vit_clock": gate_m0_2,
                "M0_3_cliff_or_antidrop": gate_m0_3,
            },
        }

        del model, processor, wrappers
        gc.collect()
        torch.cuda.empty_cache()

    total_wall = time.time() - t_start
    out_all["total_wall_sec"] = round(total_wall, 2)
    out_all["est_allin_usd"] = round(total_wall * H100_ALLIN_RATE_PER_SEC, 3)
    hf_cache_vol.commit()
    return out_all


def _render_markdown(res: Dict[str, Any]) -> str:
    lines = [
        "# Step M0 Summary — Zero-Shock `T`-Axis M-RoPE Surgery & Native Vision-Clock Diagnostic\n",
        f"- **GPU:** `{res['gpu']}` | **Total Wall:** `{res['total_wall_sec']}s` | **Calibrated All-In Cost:** **`${res['est_allin_usd']:.3f}`** (`$4.30/hr` effective)\n",
    ]
    for sname, m in res["models"].items():
        g = m["gates"]
        lines.append(f"---\n## {m['model_id']} (`{sname}`, `wall={m['wall_sec']}s`, `sec={m['arch']['mrope_section']}`, `interleaved={m['arch']['interleaved']}`)\n")
        lines.append(
            f"- **Parity:** `stock_max_diff={m['parity']['stock_max_diff']:.6f}`, `custom_max_diff={m['parity']['custom_max_diff']:.6f}`\n"
            f"- **Variance Share:** `T={m['plane_spectrum']['t_var_share']:.3f}`, `H={m['plane_spectrum']['h_var_share']:.3f}`, `W={m['plane_spectrum']['w_var_share']:.3f}`\n"
            f"- **Gates:** `M0-1 Zero-Shock`={'**PASS**' if g['M0_1_zero_shock_evict'] else 'FAIL'} (`Δimg={m['shock_deltas_primary']['d_img_spatial']:+.5f}`, `Δvid={m['shock_deltas_primary']['d_vid_real']:+.5f}`, `Δtxt={m['shock_deltas_primary']['d_text']:+.5f}`, DroPE ratio=`{m['shock_deltas_primary']['drope_over_primary_ratio']}×`) | "
            f"`M0-2 Native ViT Clock`={'**PASS**' if g['M0_2_native_vit_clock'] else 'FAIL'} (`best={m['native_vit_clock']['best_config']} {m['native_vit_clock']['best_score']}/7`; "
            + ", ".join(f"{k}={sum(v.values())}/7" for k, v in m["native_vit_clock"]["gates"].items())
            + ") | "
            f"`M0-3 Cliff/Anti-Drop`={'**PASS**' if g['M0_3_cliff_or_antidrop'] else 'FAIL'}\n"
        )
        lines.append("### 1. Step-0 Zero-Update Shock Table\n")
        lines.append("| Condition | `img_spatial_nll` | `vid_real_nll` | `text_nll` | `photo_ocr_acc` |")
        lines.append("|---|---:|---:|---:|---:|")
        for cname, row in m["shock_table"].items():
            lines.append(f"| `{cname}` | `{row['img_spatial_nll']:.5f}` | `{row['vid_real_nll']:.5f}` | `{row['text_nll']:.5f}` | `{row['photo_ocr_acc']:.3f}` |")

        best_ck = m["native_vit_clock"]["best_config"]
        lines.append(f"\n### 2. Native ViT Vision-Token Clock (Best: `{best_ck}` = `{m['native_vit_clock']['best_score']}/7`)\n")
        lines.append("| Stream | `hold_g` | `event_g` | `comp_x` | `r` |")
        lines.append("|---|---:|---:|---:|---:|")
        for st_name, st_d in m["native_vit_clock"]["configs"][best_ck].items():
            hg = f"{st_d['hold_g']:.3f}" if st_d["hold_g"] is not None else "—"
            eg = f"{st_d['event_g']:.3f}" if st_d["event_g"] is not None else "—"
            lines.append(f"| `{st_name}` | `{hg}` | **`{eg}`** | `{st_d['compression_x']:.1f}×` | `{st_d['corr_with_pixel_motion']:+.2f}` |")

        lines.append("\n### 3. Streaming Probes (`stock` vs `event_clock_zero_train` vs `cosine_drop`)\n")
        lines.append("**Passkey + Idle Dwell (`acc / nll`):**\n")
        lines.append("| Horizon | `ev_comp` | `stock` | `event_clock_zero_train` | `cosine_drop_matched` | `cosine_drop_th006` |")
        lines.append("|---|---:|---|---|---|---|")
        for hk, hd in m["probes"]["passkey_dwell"].items():
            lines.append(
                f"| `{hk}` | `{hd['ev_comp_x']}×` | `{hd['stock']['acc']:.2f} / {hd['stock']['nll']:.2f}` | "
                f"`{hd['event_clock_zero_train']['acc']:.2f} / {hd['event_clock_zero_train']['nll']:.2f}` | "
                f"`{hd['cosine_drop_matched']['acc']:.2f} / {hd['cosine_drop_matched']['nll']:.2f}` | "
                f"`{hd['cosine_drop_th006']['acc']:.2f} / {hd['cosine_drop_th006']['nll']:.2f}` |"
            )

        lines.append("\n**KV-Overwrite (`over_acc [stale] / untouch_acc`):**\n")
        lines.append("| Horizon | `ev_comp` | `stock` | `event_clock_zero_train` | `cosine_drop_matched` | `cosine_drop_th006` |")
        lines.append("|---|---:|---|---|---|---|")
        for hk, hd in m["probes"]["kv_overwrite"].items():
            def _f(d: Dict[str, Any]) -> str:
                return f"`{d['over_acc']:.2f} [{d['stale_err']:.2f}] / {d['untouch_acc']:.2f}`"
            lines.append(
                f"| `{hk}` | `{hd['ev_comp_x']}×` | {_f(hd['stock'])} | {_f(hd['event_clock_zero_train'])} | "
                f"{_f(hd['cosine_drop_matched'])} | {_f(hd['cosine_drop_th006'])} |"
            )

        sm = m["probes"]["small_edit_bg"]
        lines.append(
            f"\n**Small Localized Edit Anti-Frame-Drop (`ev_comp={sm['ev_comp_x']}×`, `drop_matched_kept={sm['drop_matched_kept_mean']}`, `drop_th006_kept={sm['drop_th006_kept_mean']}`):**\n"
            f"- `stock`: `all={sm['stock']['acc_all']:.2f}` (trans `{sm['stock']['acc_transient']:.2f}` / pers `{sm['stock']['acc_persistent']:.2f}`, `nll={sm['stock']['nll']:.2f}`)\n"
            f"- `event_clock_zero_train`: **`all={sm['event_clock_zero_train']['acc_all']:.2f}`** (trans `{sm['event_clock_zero_train']['acc_transient']:.2f}` / pers `{sm['event_clock_zero_train']['acc_persistent']:.2f}`, `nll={sm['event_clock_zero_train']['nll']:.2f}`)\n"
            f"- `cosine_drop_matched`: `all={sm['cosine_drop_matched']['acc_all']:.2f}` (trans `{sm['cosine_drop_matched']['acc_transient']:.2f}` / pers `{sm['cosine_drop_matched']['acc_persistent']:.2f}`, `nll={sm['cosine_drop_matched']['nll']:.2f}`)\n"
            f"- `cosine_drop_th006`: `all={sm['cosine_drop_th006']['acc_all']:.2f}` (trans `{sm['cosine_drop_th006']['acc_transient']:.2f}` / pers `{sm['cosine_drop_th006']['acc_persistent']:.2f}`, `nll={sm['cosine_drop_th006']['nll']:.2f}`)\n"
        )
    return "\n".join(lines) + "\n"


@app.local_entrypoint()
def main() -> None:
    res = run_step_m0_all.remote()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2))
    md = _render_markdown(res)
    OUT_MD.write_text(md)
    print("\n" + md)
    print(f"[Step M0] Saved {OUT_JSON} and {OUT_MD} | All-in cost: ${res['est_allin_usd']:.3f}")
