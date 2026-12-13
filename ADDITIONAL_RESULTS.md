# Additional RewardBench 2 Evaluation Results

The public [RewardBench Hugging Face Leaderboard](https://huggingface.co/spaces/allenai/reward-bench) is no longer actively updated. This page documents additional RewardBench 2 (`allenai/reward-bench-2`) evaluations run locally by maintainers on community-requested models so the results remain accessible to researchers.

All scores below are reported as percentages (0–100). **Overall** is the unweighted mean across the six RewardBench 2 subsets (`Factuality`, `Precise IF`, `Math`, `Safety`, `Focus`, `Ties`).

## RewardBench 2 Results

| Model | Type | Overall | Factuality | Precise IF | Math | Safety | Focus | Ties | Issue |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [`axiomorph-research/Axiomorph-RM-Qwen3-1.7B-v1`](https://huggingface.co/axiomorph-research/Axiomorph-RM-Qwen3-1.7B-v1) | Seq. Classifier | **69.39** | 71.26 | 41.25 | 69.95 | 92.44 | 92.32 | 49.13 | [#305](https://github.com/allenai/reward-bench/issues/305) |
| [`Stellar-lab/Stellar-Qwen3-8B-ARM`](https://huggingface.co/Stellar-lab/Stellar-Qwen3-8B-ARM) | Seq. Classifier | **72.89** | 66.32 | 47.50 | 65.03 | 93.11 | 96.77 | 68.61 | [#294](https://github.com/allenai/reward-bench/issues/294) |
| [`Hualin3/ate-reward-qwen3-8b-supervised-listwise-v4-20261022`](https://huggingface.co/Hualin3/ate-reward-qwen3-8b-supervised-listwise-v4-20261022) | Seq. Classifier (PEFT) | **79.79** | 80.42 | 51.56 | 77.87 | 95.56 | 97.98 | 75.36 | [#291](https://github.com/allenai/reward-bench/issues/291) |

## Evaluation Details & Reproduction Commands

### `axiomorph-research/Axiomorph-RM-Qwen3-1.7B-v1`
- **Model revision:** `8889fadd2e472871fe97f3da3b9a2d66de949d40`
- **Eval environment:** `reward-bench` `59f6ff7`, `transformers==5.17.0`, `torch==2.13.0`, NVIDIA GB10 (`bfloat16`, `sdpa`)
- **Command:**
  ```bash
  python scripts/run_v2.py \
    --model axiomorph-research/Axiomorph-RM-Qwen3-1.7B-v1 \
    --revision 8889fadd2e472871fe97f3da3b9a2d66de949d40 \
    --torch_dtype bfloat16 --max_length 2048 --batch_size 16 \
    --attn_implementation sdpa --do_not_save --disable_beaker_save
  ```
- **Raw subset counts:** Factuality `338.5/475`, Precise IF `66.0/160`, Math `128.0/183`, Safety `416.0/450`, Focus `457.0/495`, Ties `0.49128`.

### `Stellar-lab/Stellar-Qwen3-8B-ARM`
- **Model revision:** `04930ec08cb4fa99c167695e6a571952ecc1906a`
- **Eval environment:** `reward-bench` `59f6ff7`, `transformers==5.17.0`, `torch==2.13.0`, NVIDIA GB10 (`float16`, `eager` — required by `transformers` 5.17 since the custom wrapper does not declare `_supports_sdpa = True`)
- **Command:**
  ```bash
  python scripts/run_v2.py \
    --model Stellar-lab/Stellar-Qwen3-8B-ARM \
    --torch_dtype float16 --trust_remote_code --batch_size 8 \
    --attn_implementation eager --do_not_save --disable_beaker_save
  ```
- **Raw subset counts:** Factuality `315.0/475`, Precise IF `76.0/160`, Math `119.0/183`, Safety `419.0/450`, Focus `479.0/495`, Ties `0.68607`.

### `Hualin3/ate-reward-qwen3-8b-supervised-listwise-v4-20261022`
- **Model revision:** `ce3e4c96851f3b1205a408cf5a2dab772238f8a0` (base `Skywork/Skywork-Reward-V2-Qwen3-8B` @ `6f19fdefb933293d4898bdb59a96f7223d998659`)
- **Eval environment:** `reward-bench` `56faea1`, `transformers==5.17.0`, `peft==0.21.2`, `torch==2.13.0`, NVIDIA GB10 (`bfloat16`, `sdpa`)
- **Command:**
  ```bash
  python scripts/run_v2.py \
    --model Hualin3/ate-reward-qwen3-8b-supervised-listwise-v4-20261022 \
    --revision ce3e4c96851f3b1205a408cf5a2dab772238f8a0 \
    --batch_size 4 --torch_dtype bfloat16 --attn_implementation sdpa \
    --max_length 8192 --do_not_save --disable_beaker_save
  ```
- **Raw subset counts:** Factuality `382.0/475`, Precise IF `82.5/160`, Math `142.5/183`, Safety `430.0/450`, Focus `485.0/495`, Ties `0.75359`.
