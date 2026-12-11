#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PACKAGE_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
export PACKAGE_ROOT

CONFIG_FILE=${STAR_CONFIG:-${PACKAGE_ROOT}/configs/star.env}
RUN_ROOT=${RUN_ROOT:-${PACKAGE_ROOT}/runs}
DRY_RUN=${DRY_RUN:-0}

if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "Missing config: ${CONFIG_FILE}" >&2
  exit 2
fi

set -a
source "${CONFIG_FILE}"
set +a

: "${MATH_TRAIN:?Set MATH_TRAIN to a training parquet file}"
: "${MATH_TEST:?Set MATH_TEST to a validation parquet file}"
for required_file in "${MATH_TRAIN}" "${MATH_TEST}"; do
  if [[ ! -f "${required_file}" ]]; then
    echo "Missing data file: ${required_file}" >&2
    exit 2
  fi
done

if [[ ! -d "${PACKAGE_ROOT}/verl" ]]; then
  echo "Missing bundled verl source: ${PACKAGE_ROOT}/verl" >&2
  exit 2
fi

timestamp=$(date +%Y%m%d_%H%M%S)
RUN_DIR=${RUN_DIR:-${RUN_ROOT}/${timestamp}_${EXPERIMENT_NAME}}
mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/tensorboard"

max_model_len=$((MAX_PROMPT_LENGTH + TRAIN_MAX_RESPONSE_LENGTH + 1))
train_files="['${MATH_TRAIN}']"
val_files="['${MATH_TEST}']"

cmd=(
  python3 -m verl.trainer.main_ppo
  hydra.run.dir="${RUN_DIR}/hydra"
  algorithm.adv_estimator=on_policy
  algorithm.use_kl_in_reward=False
  data.train_files="${train_files}"
  data.val_files="${val_files}"
  data.train_batch_size="${TRAIN_BATCH_SIZE}"
  data.max_prompt_length="${MAX_PROMPT_LENGTH}"
  data.max_response_length="${TRAIN_MAX_RESPONSE_LENGTH}"
  data.filter_overlong_prompts="${FILTER_OVERLONG_PROMPTS}"
  data.truncation="${TRUNCATION}"
  data.dataloader_num_workers=0
  +data.apply_chat_template_kwargs.enable_thinking="${ENABLE_THINKING}"
  actor_rollout_ref.model.path="${STUDENT_MODEL}"
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.actor.use_torch_compile=True
  actor_rollout_ref.actor.optim.lr="${ACTOR_LR}"
  actor_rollout_ref.actor.optim.lr_scheduler_type="${ACTOR_LR_SCHEDULER}"
  actor_rollout_ref.actor.optim.total_training_steps="${TOTAL_TRAINING_STEPS}"
  actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}"
  actor_rollout_ref.actor.use_dynamic_bsz=True
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}"
  actor_rollout_ref.actor.fsdp_config.param_offload="${ACTOR_PARAM_OFFLOAD}"
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="${ACTOR_OPTIMIZER_OFFLOAD}"
  actor_rollout_ref.actor.fsdp_config.seed="${ACTOR_FSDP_SEED}"
  actor_rollout_ref.actor.data_loader_seed="${ACTOR_DATA_LOADER_SEED}"
  actor_rollout_ref.actor.policy_loss.loss_mode=on_policy_distill
  actor_rollout_ref.actor.policy_loss.soft_kd_student_full_vocab=True
  actor_rollout_ref.actor.star_topk="${DISTILLATION_TOPK}"
  actor_rollout_ref.actor.star_progress_total_steps="${TOTAL_TRAINING_STEPS}"
  actor_rollout_ref.actor.star_conflict_lambda="${STAR_CONFLICT_LAMBDA}"
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}"
  actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL}"
  actor_rollout_ref.rollout.n=1
  actor_rollout_ref.rollout.temperature=1.0
  actor_rollout_ref.rollout.top_p=1.0
  +actor_rollout_ref.rollout.seed="${ROLLOUT_SEED}"
  actor_rollout_ref.rollout.max_model_len="${max_model_len}"
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}"
  +actor_rollout_ref.teacher_model.path="${TEACHER_MODEL}"
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}"
  actor_rollout_ref.ref.fsdp_config.param_offload="${REF_PARAM_OFFLOAD}"
  actor_rollout_ref.ref.fsdp_config.fsdp_cpu_offload="${REF_FSDP_CPU_OFFLOAD}"
  +actor_rollout_ref.ref.topk_logits="${DISTILLATION_TOPK}"
  +trainer.trainer_class=OnPolicyDistillTrainer
  trainer.balance_batch=True
  trainer.logger='["console","tensorboard"]'
  trainer.project_name="${PROJECT_NAME}"
  trainer.experiment_name="${EXPERIMENT_NAME}"
  trainer.n_gpus_per_node="${NGPUS_PER_NODE}"
  trainer.nnodes="${NNODES}"
  trainer.val_before_train=False
  trainer.save_freq="${SAVE_FREQ}"
  trainer.test_freq="${TEST_FREQ}"
  trainer.total_epochs="${TOTAL_EPOCHS}"
  trainer.total_training_steps="${TOTAL_TRAINING_STEPS}"
  trainer.default_local_dir="${RUN_DIR}/checkpoints"
  trainer.resume_mode="${RESUME_MODE}"
  critic.enable=False
  reward_model.enable=False
  +ray_kwargs.ray_init.address="${RAY_INIT_ADDRESS}"
)

printf '%q ' "${cmd[@]}" > "${RUN_DIR}/command.txt"
printf '\n' >> "${RUN_DIR}/command.txt"
cp "${CONFIG_FILE}" "${RUN_DIR}/config.env"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "Dry run complete."
  exit 0
fi

cd "${PACKAGE_ROOT}"
PYTHONPATH="${PACKAGE_ROOT}:${PYTHONPATH:-}" \
  "${cmd[@]}" 2>&1 | tee "${RUN_DIR}/logs/train.log"
