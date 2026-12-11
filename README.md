# STAR training package

This folder contains the STAR training implementation for distilling Qwen3-8B into Qwen3-1.7B. It includes the runnable source, one training configuration, and launch scripts.

## Quick start

The software stack used Python 3.11, CUDA 12.8, cuDNN 9.10.2, NCCL 2.27.5, PyTorch 2.9.0, Transformers 4.57.1, vLLM 0.12.0, FlashAttention 2.8.3, and Ray 2.55.1.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
bash scripts/setup_env.sh
```

Provide compatible MATH-lighteval parquet files when launching training:

```bash
MATH_TRAIN=data/math_train.parquet \
MATH_TEST=data/math_test.parquet \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash scripts/train_star.sh
```

The default model identifiers are `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-8B`. Local model directories can be supplied through `STUDENT_MODEL` and `TEACHER_MODEL`.

Generate the resolved command without loading models or GPUs:

```bash
MATH_TRAIN=data/math_train.parquet \
MATH_TEST=data/math_test.parquet \
DRY_RUN=1 bash scripts/train_star.sh
```

Outputs are written under `runs/<timestamp>_star_...`. Set `RUN_ROOT` to place them elsewhere.

## Authors

- [Yara-HYR](https://github.com/Yara-HYR)
- [haibinlv0](https://github.com/haibinlv0)