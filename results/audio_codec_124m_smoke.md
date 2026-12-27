# Phase 1 Results — 1D Audio Codec LM (`124M`, `kyutai/mimi` RVQ-0, `mode=smoke`)

- **Estimated total Modal H100 spend:** **`$0.47`** (wall clock: `246.0s` parallel across `5` arms)
- **Overall Pre-Registered Verdict (`PREREG_AUDIO_CODEC_124M.md`):** **`FAIL / PARTIAL`**

## 1. Gate G-B1 — In-Distribution MLS Test NLL (`T = 1024`) & Throughput

| Arm | Params | MLS Val NLL | MLS Test NLL ↓ | MLS Test PPL ↓ | Train tok/s | Long Inf tok/s | Cost USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | `124,822,528` | `5.93709` | **`6.04716`** | `422.91` | `492,206` | `577,724` | `$0.04` |
| `cd_rope_causal` | `124,810,336` | `6.29876` | **`6.39972`** | `601.67` | `342,672` | `396,815` | `$0.08` |
| `fox_dekker_scalar` | `124,822,576` | `6.92524` | **`7.01432`** | `1112.45` | `459,098` | `529,533` | `$0.05` |
| `helical_gqa_v21` | `124,822,708` | `5.70830` | **`5.81213`** | `334.33` | `439,858` | `503,520` | `$0.14` |
| `helical_gqa_v21_deadzone` | `124,822,756` | `5.71118` | **`5.81218`** | `334.35` | `440,265` | `500,710` | `$0.17` |

## 2. Gate G-B2 — Zero-Shot VoiceBank-DEMAND Speaking-Rate & Noisy-Pause Invariance

| Arm | `clean 1.0×` Tr-NLL | `0.5×` Tr-NLL (`Δ`) | `1.5×` Tr-NLL (`Δ`) | `noisy+2s` Tr-NLL (`Δ`) | Mean 3-Cond `Δ` ↓ | `0.5×` Vault Clock Ratio (`1.84×` frames) | `noisy+2s` Vault Clock Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | `6.1380` | `6.0195` (`-0.1185`) | `6.8536` (`+0.7156`) | `6.9890` (`+0.8509`) | **`+0.4827`** | **`1.839×`** | `1.451×` |
| `cd_rope_causal` | `6.7378` | `6.6243` (`-0.1135`) | `7.2245` (`+0.4867`) | `7.3350` (`+0.5971`) | **`+0.3235`** | **`1.839×`** | `1.451×` |
| `fox_dekker_scalar` | `7.1920` | `7.2929` (`+0.1010`) | `7.4276` (`+0.2356`) | `7.6914` (`+0.4994`) | **`+0.2787`** | **`1.966×`** | `1.611×` |
| `helical_gqa_v21` | `5.8026` | `5.6135` (`-0.1892`) | `6.6207` (`+0.8181`) | `6.7071` (`+0.9045`) | **`+0.5111`** | **`1.682×`** | `1.138×` |
| `helical_gqa_v21_deadzone` | `5.8293` | `5.6118` (`-0.2175`) | `6.6147` (`+0.7853`) | `6.7115` (`+0.8821`) | **`+0.4833`** | **`1.676×`** | `1.119×` |

## 3. Gate G-B3a — Unprobed Single-Chapter Audiobook Extrapolation (`MLS test`)

| Arm | T1024 NLL (`Q4-Q1`) | T4096 NLL (`Q4-Q1`) | T8192 NLL (`Q4-Q1`) | T16384 NLL (`Q4-Q1`) |
|---|---:|---:|---:|---:|
| `standard_rope` | `6.0220` (`-0.273`) | `6.0190` (`-0.071`) | `5.9897` (`-0.015`) | `5.9615` (`-0.028`) |
| `cd_rope_causal` | `6.3979` (`-0.252`) | `6.3858` (`-0.074`) | `6.3478` (`-0.019`) | `6.3220` (`-0.015`) |
| `fox_dekker_scalar` | `7.0293` (`-0.219`) | `7.0330` (`-0.054`) | `6.9832` (`-0.034`) | `6.9602` (`-0.031`) |
| `helical_gqa_v21` | `5.7879` (`-0.181`) | `5.7836` (`-0.079`) | `5.7555` (`-0.016`) | `5.7305` (`-0.032`) |
| `helical_gqa_v21_deadzone` | `5.7891` (`-0.197`) | `5.7871` (`-0.079`) | `5.7580` (`-0.016`) | `5.7338` (`-0.033`) |

## 4. Gate G-B3b — 100%-Frozen-Clock Acoustic Recall (`overwritten` / `untouched`) & Zero-Probe Echo

| Arm | T1024 Over / Untouched | T4096 Over / Untouched | T8192 Over / Untouched | Echo T1024 `ΔNLL` / Top1 | Echo T4096 `ΔNLL` / Top1 | Echo T8192 `ΔNLL` / Top1 |
|---|---:|---:|---:|---:|---:|---:|
| `standard_rope` | `0.125` / **`0.125`** | `0.250` / **`0.000`** | `0.062` / **`0.125`** | `+0.966` / `0.134` | `+0.808` / `0.109` | `+0.852` / `0.129` |
| `cd_rope_causal` | `0.000` / **`0.000`** | `0.000` / **`0.125`** | `0.062` / **`0.000`** | `+0.943` / `0.129` | `+0.764` / `0.123` | `+0.743` / `0.117` |
| `fox_dekker_scalar` | `0.000` / **`0.000`** | `0.000` / **`0.188`** | `0.000` / **`0.188`** | `+0.380` / `0.059` | `+0.291` / `0.071` | `+0.290` / `0.056` |
| `helical_gqa_v21` | `0.000` / **`0.000`** | `0.000` / **`0.125`** | `0.062` / **`0.000`** | `+1.036` / `0.132` | `+0.892` / `0.127` | `+0.956` / `0.127` |
| `helical_gqa_v21_deadzone` | `0.125` / **`0.125`** | `0.125` / **`0.125`** | `0.062` / **`0.000`** | `+1.025` / `0.141` | `+0.939` / `0.138` | `+1.004` / `0.127` |

## 5. Literal Kill-Gate Scorecard

```json
{
  "complete": true,
  "G_B1_id_nll": {
    "pass": true,
    "best_helical_nll": 5.81213,
    "gain_vs_standard_nats": 0.23503,
    "gain_vs_cd_rope_nats": 0.58759,
    "gain_vs_fox_nats": 1.20219
  },
  "G_B2a_ood_invariance": {
    "pass": false,
    "mean_3cond_delta_std": 0.48265,
    "mean_3cond_delta_cd": 0.32346,
    "mean_3cond_delta_helical_dz": 0.4833,
    "reduction_vs_std": -0.001,
    "reduction_vs_cd": -0.494,
    "abs_beats_both_all3": true
  },
  "G_B2b_rate_clock": {
    "pass": false,
    "helical_dz_vault_clock_ratio_05x": 1.676,
    "raw_frame_ratio_05x": 1.839
  },
  "G_B3a_extrapolation": {
    "pass": false,
    "horizon": "T16384",
    "best_helical_arm": "helical_gqa_v21",
    "best_helical_nll": 5.73047,
    "best_helical_q4_minus_q1": -0.03187,
    "gain_vs_std_nats": 0.231,
    "gain_vs_cd_nats": 0.5916
  },
  "G_B3b_early_recall": {
    "pass": false,
    "horizon": "T8192",
    "best_helical_untouched_acc": 0.0,
    "fox_untouched_acc": 0.1875,
    "gap_vs_fox_pp": -18.75
  },
  "overall_pass": false
}
```
