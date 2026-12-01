# Gemma 2 2B vs Gemma 3 4B: native model comparison

Analytical RAPID-LLM estimates, not GPU measurements or model-quality scores.
Both models keep their own dimensions and native local/global attention pattern.
One unchanged A100 80 GiB config, BF16 weights/activations/KV; text-only inputs.
Output length: 128 tokens. Prompt + output never exceeds either model's context limit.
Both compute and retain logits for ALL prompt tokens (project_param.prefill_logits: all_tokens, the simulator default).
The prefill vocabulary GEMM produces B x prompt_tokens x vocab_size BF16 logits; decode still produces one position per step.
Decode sampling uses the existing first/last-step approximation (sample_every: -1).

## Model parameters

| Parameter | Gemma 2 2B | Gemma 3 4B |
|---|---:|---:|
| layers | 26 | 34 |
| hidden_dim | 2304 | 2560 |
| intermediate_size | 9216 | 10240 |
| query_heads | 8 | 8 |
| kv_heads | 4 | 4 |
| head_dim | 256 | 256 |
| vocab_size | 256000 | 262208 |
| window_size | 4096 | 1024 |
| local_layers | 13 | 29 |
| global_layers | 13 | 5 |

Dimension/pattern source: [Google Gemma reference configs](https://github.com/google/gemma_pytorch/blob/main/gemma/config.py).
Gemma 3 retains the course config's 262208 embedding/output rows; Google's reference tokenizer vocab is 262144.
The existing Gemma 3 config is unchanged. No vision encoder is simulated.

## Sweep results

G2 = Gemma 2 2B; G3 = Gemma 3 4B. TPOT is per sequence; KV is resident cache at final decode.
Peak is max(prefill, decode), including weights and modeled transient activations.
TPOT ratio = G3 / G2: >1 means Gemma 3 is slower. KV ratio <1 means Gemma 3 uses less KV.

| Batch | Prompt | G2 prefill (s) | G3 prefill (s) | G2 TPOT (ms) | G3 TPOT (ms) | TPOT ratio | G2 KV (GiB) | G3 KV (GiB) | G2 peak (GiB) | G3 peak (GiB) | Fits G2/G3 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 512 | 0.017 | 0.023 | 6.554 | 8.990 | 1.372 | 0.063 | 0.083 | 5.164 | 7.543 | yes/yes |
| 1 | 2048 | 0.054 | 0.073 | 6.633 | 9.030 | 1.362 | 0.216 | 0.155 | 6.049 | 8.379 | yes/yes |
| 1 | 4096 | 0.112 | 0.144 | 6.735 | 9.050 | 1.344 | 0.413 | 0.194 | 7.229 | 9.419 | yes/yes |
| 1 | 8064 | 0.248 | 0.289 | 6.836 | 9.089 | 1.330 | 0.609 | 0.270 | 9.317 | 11.432 | yes/yes |
| 4 | 512 | 0.050 | 0.069 | 6.714 | 9.199 | 1.370 | 0.254 | 0.332 | 6.049 | 8.493 | yes/yes |
| 4 | 2048 | 0.197 | 0.274 | 7.027 | 9.361 | 1.332 | 0.863 | 0.619 | 9.588 | 11.837 | yes/yes |
| 4 | 4096 | 0.433 | 0.558 | 7.437 | 9.441 | 1.269 | 1.650 | 0.775 | 14.307 | 15.994 | yes/yes |
| 4 | 8064 | 0.978 | 1.132 | 7.842 | 9.596 | 1.224 | 2.438 | 1.078 | 22.662 | 24.049 | yes/yes |
| 16 | 512 | 0.179 | 0.258 | 7.353 | 10.034 | 1.365 | 1.016 | 1.328 | 9.588 | 12.290 | yes/yes |
| 16 | 2048 | 0.768 | 1.076 | 8.604 | 10.682 | 1.242 | 3.453 | 2.477 | 23.744 | 25.668 | yes/yes |
| 16 | 4096 | 1.713 | 2.209 | 10.246 | 11.003 | 1.074 | 6.602 | 3.102 | 42.619 | 42.297 | yes/yes |
| 16 | 8064 | 3.896 | 4.504 | 11.862 | 11.624 | 0.980 | 9.750 | 4.312 | 76.041 | 74.516 | yes/yes |

## Interpretation and limits

This compares two differently sized models; differences include layers, FFN width, embeddings and attention.
At short context Gemma 3 retains KV for more layers. At long context its smaller local windows and fewer global layers can offset that.
Reduced KV alone does not imply lower total memory or latency: weights, projections, FFNs and prefill activations also contribute.
Both use the simulator's existing llama-style three-projection gated MLP as a Gemma GeGLU approximation.
Gemma-specific extra RMSNorms, QK normalization, RoPE differences and Gemma 2 softcapping are not separately priced.
Thus this is a dimensional/attention cost model, not a complete Gemma kernel implementation.
Equal token counts do not imply identical input text because the tokenizers differ.
OOM timings, if any, are theoretical only. No language-quality comparison is made.

## Figures

Generate figures from summary.csv with `python plot_gemma_comparison.py` (no simulations are rerun).

![Batch 16 comparison](figures/gemma_compare_batch16.png)

![All batches](figures/gemma_compare_all_batches.png)

Matching SVG files are available in figures/ for presentation editing.

## Reproduce

```sh
python run_gemma_comparison.py
```

summary.csv: individual runs, phase peaks, throughput and final KV; comparison.csv: G3/G2 ratios.
parameters.csv: modeled dimensions. Per-run model.yaml, run.log and results.json are under ../runs/gemma_compare/.
