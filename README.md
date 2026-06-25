# K-DeCore: Facilitating Knowledge Transfer in Continual Structured Knowledge Reasoning via Knowledge Decoupling

Official implementation for our **NeurIPS 2025** conference paper, **K-DeCore: Facilitating Knowledge Transfer in Continual Structured Knowledge Reasoning via Knowledge Decoupling**.

![K-DeCore overview](https://github.com/user-attachments/assets/d13a6aa5-bcb5-4049-a354-3c10e7574872)

K-DeCore addresses continual structured knowledge reasoning (CSKR) with a fixed backbone model and two continual LoRA modules:

- **Stage 1: schema filtering** learns a task-agnostic schema-selection skill over a unified DB-style schema representation.
- **Stage 2: query building** learns task-specific executable query generation with replay over query structures.
- **Dual-perspective memory** stores 5 schema-memory samples and 5 query-memory samples per previous task.
- **Structure-guided pseudo-data synthesis** uses Qwen2.5-7B-Instruct to synthesize query structures and generate natural-language questions.

## Environment

Install LLaMA-Factory in the active Python environment:

```bash
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git /tmp/LLaMA-Factory
pip install -e "/tmp/LLaMA-Factory[torch,metrics]"
pip install -r requirements.txt
```

The experiments in the paper use LoRA rank 8, LoRA alpha 16, learning rate `5e-5`, 5 epochs, input length 1024, output length 256, and Qwen2.5-7B-Instruct for pseudo-sample synthesis.

## Data

This repository includes the order-1 CSKR stream for:

- `data/CSKR_2stages_order1_llama3`
- `data/CSKR_2stages_order1_qwen2.5`

The dataset contains four tasks in order: GrailQA, MTOP, Spider, and CompWebQ.

Generated replay artifacts are intentionally not committed:

- `data/*_qgen/`
- `data/*_replay/`
- `data/*_replay_memory/`
- `config/`, `logs/`, and `saves/`

They are rebuilt by the training script.

## External Resources

Set these paths or Hugging Face model ids before training:

```bash
export BASE_MODEL_PATH=/path/to/Meta-Llama-3-8B-Instruct
export QGEN_BASE_MODEL=/path/to/Qwen2.5-7B-Instruct
export EMBEDDING_MODEL_PATH=/path/to/bge-large-en-v1.5
```

For Qwen2.5 backbone runs:

```bash
export MODEL_NAME=qwen2.5
export BASE_MODEL_PATH=/path/to/Qwen2.5-7B-Instruct
```

### Spider

Spider exact-match evaluation can run from serialized schema metadata when sqlite files are absent. For full compatibility with the official evaluator, place Spider sqlite databases at:

```text
evaluate/database/spider/database/
```

### CompWebQ / Freebase

CompWebQ evaluation requires a Freebase SPARQL endpoint. By default the code uses:

```bash
export KB_ENDPOINT=http://localhost:3001/sparql
```

If you maintain a local Virtuoso deployment, set the endpoint and startup
variables for your machine:

```bash
export VIRTUOSO_DIR=/path/to/virtuoso
export VIRTUOSO_DB=virtuoso_db
export SPARQL_PORT=3001
export KB_ENDPOINT=http://localhost:3001/sparql
export ENSURE_VIRTUOSO=true
```

The startup command used by `ENSURE_VIRTUOSO=true` is:

```bash
cd "$VIRTUOSO_DIR"
python3 virtuoso.py start "$SPARQL_PORT" -d "$VIRTUOSO_DB"
```

## Full K-DeCore Training

Run the complete replay-enabled K-DeCore pipeline:

```bash
MODEL_NAME=llama3 \
BASE_MODEL_PATH=/path/to/Meta-Llama-3-8B-Instruct \
QGEN_BASE_MODEL=/path/to/Qwen2.5-7B-Instruct \
EMBEDDING_MODEL_PATH=/path/to/bge-large-en-v1.5 \
KB_ENDPOINT=http://localhost:3001/sparql \
bash scripts/run_kdecore_full_replay.sh
```

The script performs:

1. Reverse query-to-question data construction.
2. QGen LoRA training.
3. Schema-memory and query-memory construction.
4. LLM-based pseudo query-structure synthesis plus question generation.
5. Stage-1 continual schema-filtering training and inference.
6. Stage-2 continual query-building training, inference, and evaluation.
7. Final AA/BWT metric summarization.

Useful environment variables:

```bash
export TRAIN_GPUS=0
export INFER_GPU=0
export QGEN_GPUS=0
export PSEUDO_GPU=0
export METHOD_NAME=full_kdecore_replay
export FORCE_REBUILD_QGEN_DATA=false
export FORCE_REBUILD_REPLAY_DATA=false
export STRUCTURE_SYNTHESIS=llm
export VALIDATE_PSEUDO_SPARQL=true
```

To use the faster skeleton/schema swap fallback instead of LLM structure synthesis:

```bash
export STRUCTURE_SYNTHESIS=swap
```

## Metrics

After a run, metrics are written under:

```text
saves/<dataset>/<model>/<method>/stage2/task*/result/*_metrics.json
```

Summarize a completed run:

```bash
python scripts/summarize_metrics.py \
  --stage2-root saves/CSKR_2stages_order1_llama3/llama3/full_kdecore_replay/stage2 \
  --output saves/CSKR_2stages_order1_llama3/llama3/full_kdecore_replay/summary_metrics.json
```

The script reports the lower-triangular task metric matrix, final average accuracy (AA), and backward transfer (BWT). GrailQA, MTOP, and Spider use exact match; CompWebQ uses average F1.

## Citation

```bibtex
@inproceedings{chen2025kdecore,
  title={K-DeCore: Facilitating Knowledge Transfer in Continual Structured Knowledge Reasoning via Knowledge Decoupling},
  author={Chen, Yongrui and Huang, Yi and Liu, Yunchang and Zhang, Shenyu and He, Junhao and Wu, Tongtong and Qi, Guilin and Wu, Tianxing},
  booktitle={Advances in Neural Information Processing Systems},
  year={2025}
}
```
