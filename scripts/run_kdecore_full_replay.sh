#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export PYTHONUNBUFFERED=${PYTHONUNBUFFERED:-1}
export VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD:-spawn}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KDECORE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${KDECORE_DIR}"
export PYTHONPATH="${KDECORE_DIR}:${PYTHONPATH:-}"

MODEL_NAME=${MODEL_NAME:-llama3}
if [[ "${MODEL_NAME}" == "qwen2.5" ]]; then
  TEMPLATE=${TEMPLATE:-qwen}
else
  TEMPLATE=${TEMPLATE:-llama3}
fi

: "${BASE_MODEL_PATH:?Set BASE_MODEL_PATH to the backbone model directory or Hugging Face model id.}"
: "${QGEN_BASE_MODEL:?Set QGEN_BASE_MODEL to the Qwen2.5-7B-Instruct path or model id.}"
: "${EMBEDDING_MODEL_PATH:?Set EMBEDDING_MODEL_PATH to the BGE embedding model path or model id.}"

DATASET_NAME=${DATASET_NAME:-CSKR_2stages_order1_${MODEL_NAME}}
REPLAY_DATASET_NAME=${REPLAY_DATASET_NAME:-${DATASET_NAME}_replay}
METHOD_NAME=${METHOD_NAME:-full_kdecore_replay}

SOURCE_DATA_ROOT="${KDECORE_DIR}/data/${DATASET_NAME}"
DATA_ROOT="${KDECORE_DIR}/data/${REPLAY_DATASET_NAME}"
INFO_JSON="${DATA_ROOT}/dataset_info.json"
export INFO_JSON

QGEN_DATA_ROOT="${KDECORE_DIR}/data/${DATASET_NAME}_qgen"
QGEN_SAVE_ROOT="${KDECORE_DIR}/saves/${DATASET_NAME}/qwen2.5/qgen_lora"
QGEN_CFG_ROOT="${KDECORE_DIR}/config/${DATASET_NAME}/qwen2.5/qgen_lora"
MEMORY_ROOT="${KDECORE_DIR}/data/${REPLAY_DATASET_NAME}_memory"
SAVE_ROOT="${KDECORE_DIR}/saves/${DATASET_NAME}/${MODEL_NAME}/${METHOD_NAME}"
CFG_ROOT="${KDECORE_DIR}/config/${DATASET_NAME}/${MODEL_NAME}/${METHOD_NAME}"

TRAIN_GPUS=${TRAIN_GPUS:-0}
INFER_GPU=${INFER_GPU:-0}
QGEN_GPUS=${QGEN_GPUS:-${TRAIN_GPUS}}
PSEUDO_GPU=${PSEUDO_GPU:-${INFER_GPU}}

KB_ENDPOINT=${KB_ENDPOINT:-http://localhost:3001/sparql}
VIRTUOSO_DIR=${VIRTUOSO_DIR:-}
VIRTUOSO_DB=${VIRTUOSO_DB:-virtuoso_db}
SPARQL_PORT=${SPARQL_PORT:-3001}
ENSURE_VIRTUOSO=${ENSURE_VIRTUOSO:-false}

LORA_RANK=${LORA_RANK:-8}
LORA_ALPHA=${LORA_ALPHA:-16}
LORA_DROPOUT=${LORA_DROPOUT:-0}
LR=${LR:-5.0e-05}
EPOCHS=${EPOCHS:-5}
BATCH_SIZE=${BATCH_SIZE:-1}
GRAD_ACCUM=${GRAD_ACCUM:-12}
SAVE_STEPS=${SAVE_STEPS:-1000}
MAX_SAMPLES=${MAX_SAMPLES:-100000}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-256}
VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.8}

QGEN_EPOCHS=${QGEN_EPOCHS:-5}
QGEN_GRAD_ACCUM=${QGEN_GRAD_ACCUM:-${GRAD_ACCUM}}
QGEN_BATCH_SIZE=${QGEN_BATCH_SIZE:-${BATCH_SIZE}}
PREPARE_REPLAY=${PREPARE_REPLAY:-true}
FORCE_REBUILD_QGEN_DATA=${FORCE_REBUILD_QGEN_DATA:-false}
FORCE_REBUILD_REPLAY_DATA=${FORCE_REBUILD_REPLAY_DATA:-false}
VALIDATE_PSEUDO_SPARQL=${VALIDATE_PSEUDO_SPARQL:-true}
STRUCTURE_SYNTHESIS=${STRUCTURE_SYNTHESIS:-llm}
STRUCTURE_BASE_MODEL=${STRUCTURE_BASE_MODEL:-${QGEN_BASE_MODEL}}

TASKS=(task1 task2 task3 task4)
EVAL_SCRIPT="${KDECORE_DIR}/evaluate/evaluate.py"
PREPARE_SCRIPT="${KDECORE_DIR}/scripts/prepare_kdecore_replay_data.py"

mkdir -p "${KDECORE_DIR}/config" "${KDECORE_DIR}/data" "${KDECORE_DIR}/logs" "${KDECORE_DIR}/saves"

sparql_port_ready () {
  timeout 3 bash -lc "</dev/tcp/127.0.0.1/${SPARQL_PORT}" >/dev/null 2>&1
}

ensure_virtuoso () {
  if [[ "${ENSURE_VIRTUOSO}" != "true" ]]; then
    return
  fi
  if sparql_port_ready; then
    echo "SPARQL endpoint is reachable at ${KB_ENDPOINT}"
    return
  fi
  if [[ -z "${VIRTUOSO_DIR}" ]]; then
    echo "ENSURE_VIRTUOSO=true requires VIRTUOSO_DIR." >&2
    exit 1
  fi
  echo "Starting Virtuoso from ${VIRTUOSO_DIR} on port ${SPARQL_PORT}..."
  (
    cd "${VIRTUOSO_DIR}"
    nohup python3 virtuoso.py start "${SPARQL_PORT}" -d "${VIRTUOSO_DB}" \
      >> "${KDECORE_DIR}/logs/virtuoso_${SPARQL_PORT}.log" 2>&1 &
  )
  for _ in {1..60}; do
    sleep 5
    if sparql_port_ready; then
      echo "SPARQL endpoint is reachable at ${KB_ENDPOINT}"
      return
    fi
  done
  echo "Failed to reach ${KB_ENDPOINT}." >&2
  tail -n 80 "${KDECORE_DIR}/logs/virtuoso_${SPARQL_PORT}.log" >&2 || true
  exit 1
}

get_gold_file () {
  local key="$1"
  local rel
  rel=$(python - "$key" <<'PY'
import json
import os
import sys

with open(os.environ["INFO_JSON"], "r", encoding="utf-8") as f:
    data = json.load(f)
key = sys.argv[1]
if key not in data or "file_name" not in data[key]:
    raise SystemExit(1)
print(data[key]["file_name"])
PY
  ) || { echo "Can not find ${key} in ${INFO_JSON}" >&2 ; exit 1; }
  echo "${DATA_ROOT}/${rel}"
}

make_yaml () {
  local yaml=$1 dataset=$2 out_dir=$3 dataset_dir=$4 model_path=$5 template=$6 epochs=$7 grad_accum=$8 batch_size=$9
  cat > "${yaml}" <<EOF
bf16: true
cutoff_len: 1024
dataset: ${dataset}
dataset_dir: ${dataset_dir}
do_train: true
finetuning_type: lora
flash_attn: auto
gradient_accumulation_steps: ${grad_accum}
include_num_input_tokens_seen: true
learning_rate: ${LR}
lora_alpha: ${LORA_ALPHA}
lora_dropout: ${LORA_DROPOUT}
lora_rank: ${LORA_RANK}
lora_target: gate_proj,down_proj,up_proj,q_proj,v_proj,k_proj,o_proj
lr_scheduler_type: cosine
max_grad_norm: 1.0
max_samples: ${MAX_SAMPLES}
model_name_or_path: ${model_path}
num_train_epochs: ${epochs}
optim: adamw_torch
output_dir: ${out_dir}
per_device_train_batch_size: ${batch_size}
plot_loss: true
report_to: none
save_steps: ${SAVE_STEPS}
save_strategy: "no"
save_total_limit: 1
stage: sft
template: ${template}
warmup_steps: 0
EOF
}

prepend_adapter () {
  local yaml=$1 adapter=$2
  python - "${yaml}" "${adapter}" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
adapter = sys.argv[2]
lines = path.read_text(encoding="utf-8").splitlines()
lines.insert(1, f"adapter_name_or_path: {adapter}")
path.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
}

run_train () {
  export CUDA_VISIBLE_DEVICES=${TRAIN_GPUS}
  python run.py "$1"
}

run_infer () {
  local adapter=$1 ds=$2 outfile=$3
  export CUDA_VISIBLE_DEVICES=${INFER_GPU}
  python vllm_infer.py \
    --model_name_or_path "${BASE_MODEL_PATH}" \
    --adapter_name_or_path "${adapter}" \
    --dataset "${ds}" --dataset_dir "${DATA_ROOT}" \
    --template "${TEMPLATE}" --cutoff_len 1024 \
    --save_name "${outfile}" \
    --temperature 0.0 --top_p 0.7 --top_k 50 \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --gpu_memory_utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
    --repetition_penalty 1.0
}

run_eval () {
  local pred=$1 gold=$2 out=$3
  pushd "$(dirname "${EVAL_SCRIPT}")" >/dev/null
  python "$(basename "${EVAL_SCRIPT}")" \
    --pred_file "${pred}" --test_file "${gold}" \
    --save_file "${out}" --kb_endpoint "${KB_ENDPOINT}"
  popd >/dev/null
}

prepare_qgen_data () {
  if [[ "${FORCE_REBUILD_QGEN_DATA}" == "true" || ! -s "${QGEN_DATA_ROOT}/dataset_info.json" ]]; then
    local force_arg=()
    [[ "${FORCE_REBUILD_QGEN_DATA}" == "true" ]] && force_arg=(--force)
    python "${PREPARE_SCRIPT}" prepare-qgen \
      --source-data-root "${SOURCE_DATA_ROOT}" \
      --qgen-data-root "${QGEN_DATA_ROOT}" \
      "${force_arg[@]}"
  fi
}

train_qgen_adapters () {
  mkdir -p "${QGEN_CFG_ROOT}" "${QGEN_SAVE_ROOT}"
  for ((i=0;i<${#TASKS[@]};i++)); do
    task="${TASKS[i]}"
    dataset="${task}_qgen"
    yaml="${QGEN_CFG_ROOT}/${task}.yaml"
    lora_dir="${QGEN_SAVE_ROOT}/${task}"
    mkdir -p "${lora_dir}"
    make_yaml "${yaml}" "${dataset}" "${lora_dir}" "${QGEN_DATA_ROOT}" "${QGEN_BASE_MODEL}" "qwen" "${QGEN_EPOCHS}" "${QGEN_GRAD_ACCUM}" "${QGEN_BATCH_SIZE}"
    if [[ $((i + 1)) -gt 1 ]]; then
      prepend_adapter "${yaml}" "${QGEN_SAVE_ROOT}/${TASKS[i-1]}"
    fi
    [[ -s "${lora_dir}/adapter_config.json" ]] || { export CUDA_VISIBLE_DEVICES=${QGEN_GPUS}; python run.py "${yaml}"; }
  done
}

build_replay_data () {
  if [[ "${FORCE_REBUILD_REPLAY_DATA}" == "true" || ! -s "${MEMORY_ROOT}/replay_data_report.json" || ! -s "${DATA_ROOT}/dataset_info.json" ]]; then
    local force_arg=()
    local sparql_arg=()
    [[ "${FORCE_REBUILD_REPLAY_DATA}" == "true" ]] && force_arg=(--force)
    if [[ "${VALIDATE_PSEUDO_SPARQL}" == "true" ]]; then
      sparql_arg=(--validate-sparql --sparql-endpoint "${KB_ENDPOINT}")
    fi
    export CUDA_VISIBLE_DEVICES=${PSEUDO_GPU}
    python "${PREPARE_SCRIPT}" build-replay \
      --source-data-root "${SOURCE_DATA_ROOT}" \
      --replay-data-root "${DATA_ROOT}" \
      --memory-root "${MEMORY_ROOT}" \
      --embedding-model "${EMBEDDING_MODEL_PATH}" \
      --qgen-base-model "${QGEN_BASE_MODEL}" \
      --qgen-adapter-root "${QGEN_SAVE_ROOT}" \
      --method-name "${METHOD_NAME}" \
      --save-root "${SAVE_ROOT}" \
      --structure-synthesis "${STRUCTURE_SYNTHESIS}" \
      --structure-base-model "${STRUCTURE_BASE_MODEL}" \
      "${sparql_arg[@]}" \
      "${force_arg[@]}"
  else
    python "${PREPARE_SCRIPT}" patch-splits \
      --data-root "${DATA_ROOT}" \
      --method-name "${METHOD_NAME}" \
      --save-root "${SAVE_ROOT}"
  fi
}

ensure_virtuoso
if [[ "${PREPARE_REPLAY}" == "true" ]]; then
  prepare_qgen_data
  train_qgen_adapters
  build_replay_data
fi

STAGE1_CFG="${CFG_ROOT}/stage1_train"
STAGE1_SAVE="${SAVE_ROOT}/stage1"
mkdir -p "${STAGE1_CFG}" "${STAGE1_SAVE}"

for ((i=0;i<${#TASKS[@]};i++)); do
  t_idx=$((i+1))
  task="${TASKS[i]}"
  dataset="${task}_stage1"
  yaml="${STAGE1_CFG}/${task}.yaml"
  lora_dir="${STAGE1_SAVE}/${task}"
  result_dir="${lora_dir}/result"
  mkdir -p "${result_dir}"

  make_yaml "${yaml}" "${dataset}" "${lora_dir}" "${DATA_ROOT}" "${BASE_MODEL_PATH}" "${TEMPLATE}" "${EPOCHS}" "${GRAD_ACCUM}" "${BATCH_SIZE}"
  if [[ ${t_idx} -gt 1 ]]; then
    prepend_adapter "${yaml}" "${STAGE1_SAVE}/${TASKS[i-1]}"
  fi
  [[ -s "${lora_dir}/adapter_config.json" ]] || run_train "${yaml}"

  for ((j=1;j<=t_idx;j++)); do
    test_ds="test${j}_stage1"
    pred="${result_dir}/${test_ds}.json"
    [[ -s "${pred}" ]] || run_infer "${lora_dir}" "${test_ds}" "${pred}"
  done
done

( cd "${DATA_ROOT}/task1" && python grailqa_split_test.py )
( cd "${DATA_ROOT}/task2" && python mtop_split_test.py )
( cd "${DATA_ROOT}/task3" && python spider_split_test.py )
( cd "${DATA_ROOT}/task4" && python compwebq_split_test.py )
cd "${KDECORE_DIR}"

STAGE2_CFG="${CFG_ROOT}/stage2_train"
STAGE2_SAVE="${SAVE_ROOT}/stage2"
mkdir -p "${STAGE2_CFG}" "${STAGE2_SAVE}"

for ((i=0;i<${#TASKS[@]};i++)); do
  t_idx=$((i+1))
  task="${TASKS[i]}"
  dataset="${task}_stage2"
  yaml="${STAGE2_CFG}/${task}.yaml"
  lora_dir="${STAGE2_SAVE}/${task}"
  result_dir="${lora_dir}/result"
  mkdir -p "${result_dir}"

  make_yaml "${yaml}" "${dataset}" "${lora_dir}" "${DATA_ROOT}" "${BASE_MODEL_PATH}" "${TEMPLATE}" "${EPOCHS}" "${GRAD_ACCUM}" "${BATCH_SIZE}"
  if [[ ${t_idx} -gt 1 ]]; then
    prepend_adapter "${yaml}" "${STAGE2_SAVE}/${TASKS[i-1]}"
  fi
  [[ -s "${lora_dir}/adapter_config.json" ]] || run_train "${yaml}"

  for ((j=1;j<=t_idx;j++)); do
    test_ds="task${j}_test${t_idx}"
    pred="${result_dir}/${test_ds}.json"
    metrics="${result_dir}/${test_ds}_metrics.json"
    [[ -s "${pred}" ]] || run_infer "${lora_dir}" "${test_ds}" "${pred}"
    gold=$(get_gold_file "${test_ds}")
    [[ -s "${metrics}" ]] || run_eval "${pred}" "${gold}" "${metrics}"
  done
done

python "${KDECORE_DIR}/scripts/summarize_metrics.py" \
  --stage2-root "${STAGE2_SAVE}" \
  --output "${SAVE_ROOT}/summary_metrics.json"

echo "Finished K-DeCore full replay run."
echo "Replay data: ${DATA_ROOT}"
echo "Memory report: ${MEMORY_ROOT}"
echo "Stage-1 LoRA: ${STAGE1_SAVE}"
echo "Stage-2 LoRA: ${STAGE2_SAVE}"
