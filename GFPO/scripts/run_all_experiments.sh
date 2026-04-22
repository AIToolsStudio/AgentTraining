#!/bin/bash
# ============================================================
# 完整实验启动脚本（主实验 + 消融）
#
# 用法：
#   bash scripts/run_all_experiments.sh \
#     /path/to/Qwen2.5-7B-Instruct \
#     /path/to/train.parquet \
#     /path/to/val.parquet
# ============================================================

# 官方推荐：Qwen3.5-9B 使用 Megatron-LM 后端（verl 官方结论）
# 参考：https://github.com/volcengine/verl  Qwen3-30B+ → Megatron ⭐
MODEL_PATH=${1:-"/apdcephfs_sgmy/share_303999818/hunyuan/common/Qwen/Qwen3.5-9B"}
TRAIN_DATA=${2:-"/path/to/train.parquet"}
VAL_DATA=${3:-"/path/to/val.parquet"}

WORK_DIR="/group/40000/hakanli/AgentTraining/GFPO改进"
VERL_DIR="/group/40000/hakanli/AgentTraining/GFPO改进/verl"
OUTPUT_DIR="${WORK_DIR}/outputs/$(date +%Y%m%d_%H%M%S)"
mkdir -p ${OUTPUT_DIR}

# ==================== 固定超参（所有实验共享）====================
# ✅ 官方推荐：Qwen3.5-9B 使用 Megatron 后端 + TP=4
FIXED_ARGS="
    data.train_files=${TRAIN_DATA}
    data.val_files=${VAL_DATA}
    data.train_batch_size=256
    data.max_prompt_length=1024
    data.max_response_length=8192
    data.filter_overlong_prompts=True
    actor_rollout_ref.model.path=${MODEL_PATH}
    actor_rollout_ref.actor.backend=megatron
    actor_rollout_ref.actor.tensor_parallel_size=4
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.lr_warmup_steps=10
    actor_rollout_ref.actor.optim.lr_scheduler_type=cosine
    actor_rollout_ref.actor.clip_ratio=0.2
    actor_rollout_ref.actor.use_kl_loss=false
    actor_rollout_ref.actor.kl_loss_coef=0.001
    actor_rollout_ref.actor.loss_agg_mode=token-mean
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6
    trainer.total_epochs=1
    trainer.n_gpus_per_node=8
    trainer.nnodes=1
    trainer.save_freq=100
    trainer.test_freq=25
    trainer.val_before_train=True
    trainer.logger=['console','tensorboard']
    trainer.project_name=AFSPO_paper
    trainer.default_local_dir=${OUTPUT_DIR}
"

run_exp() {
    local name=$1; shift
    echo ">>> [$(date +%H:%M:%S)] 启动: ${name}"
    python3 -m verl.trainer.main_ppo \
        --config-path "${VERL_DIR}/verl/trainer/config" \
        --config-name "ppo_megatron_trainer" \
        ${FIXED_ARGS} \
        trainer.experiment_name="${name}" \
        "$@" \
        > "${OUTPUT_DIR}/${name}.log" 2>&1
    echo ">>> [$(date +%H:%M:%S)] 完成: ${name}"
}

# ==================== 串行运行（共享同一节点）====================
echo "========================================"
echo " AFSPO 完整实验（Qwen3.5-9B + Megatron）"
echo " 输出目录: ${OUTPUT_DIR}"
echo "========================================"

# ── 1. GRPO baseline ──────────────────────────────────────────
run_exp "B1_GRPO" \
    "algorithm.adv_estimator=grpo" \
    "actor_rollout_ref.rollout.n=8"

# ── 2. DAPO ───────────────────────────────────────────────────
run_exp "B2_DAPO" \
    "algorithm.adv_estimator=grpo" \
    "actor_rollout_ref.actor.clip_ratio_low=0.2" \
    "actor_rollout_ref.actor.clip_ratio_high=0.28" \
    "algorithm.filter_groups.enable=true" \
    "algorithm.filter_groups.max_num_gen_batches=4" \
    "actor_rollout_ref.rollout.n=8"

# ── 3. Dr.GRPO ────────────────────────────────────────────────
run_exp "B3_DrGRPO" \
    "algorithm.adv_estimator=grpo" \
    "actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm" \
    "actor_rollout_ref.actor.loss_scale_factor=8192" \
    "algorithm.norm_adv_by_std_in_grpo=false" \
    "actor_rollout_ref.rollout.n=8"

# ── 4. GSPO ───────────────────────────────────────────────────
run_exp "B4_GSPO" \
    "algorithm.adv_estimator=grpo" \
    "actor_rollout_ref.actor.policy_loss.loss_mode=gspo" \
    "actor_rollout_ref.rollout.n=8"

# ── 5. GRPO + 长度惩罚 ────────────────────────────────────────
run_exp "B5_GRPO_LenPenalty" \
    "algorithm.adv_estimator=grpo" \
    "actor_rollout_ref.rollout.n=8" \
    "custom_reward_function.path=${WORK_DIR}/reward/grpo_length_penalty.py" \
    "custom_reward_function.name=compute_score_with_length_penalty"

# ── 6. GFPO-Length G=16 k=8 ──────────────────────────────────
run_exp "B6_GFPO_length_G16" \
    "algorithm.adv_estimator=grpo" \
    "actor_rollout_ref.rollout.n=16" \
    "+algorithm.afspo.enabled=true" \
    "+algorithm.afspo.G_base=16" \
    "+algorithm.afspo.G_max=16" \
    "+algorithm.afspo.var_threshold=999" \
    "+algorithm.afspo.k=8" \
    "+algorithm.afspo.filter_metric=length" \
    "+algorithm.afspo.use_seq_level_clip=false" \
    "+algorithm.afspo.use_token_mask=false"

# ── 7. GFPO-TokenEff G=16 k=8 ────────────────────────────────
run_exp "B7_GFPO_tokeneff_G16" \
    "algorithm.adv_estimator=grpo" \
    "actor_rollout_ref.rollout.n=16" \
    "+algorithm.afspo.enabled=true" \
    "+algorithm.afspo.G_base=16" \
    "+algorithm.afspo.G_max=16" \
    "+algorithm.afspo.var_threshold=999" \
    "+algorithm.afspo.k=8" \
    "+algorithm.afspo.filter_metric=token_efficiency" \
    "+algorithm.afspo.use_seq_level_clip=false" \
    "+algorithm.afspo.use_token_mask=false"

# ── 8. 消融 M0~M4 ────────────────────────────────────────────
for m in M0_GFPO_baseline M1_dynamic_sampling M2_seq_clip M3_token_mask M4_AFSPO_full; do
    python3 -c "
import sys; sys.path.insert(0,'${WORK_DIR}')
from experiments.ablation_configs import ABLATION_CONFIGS
cfg = ABLATION_CONFIGS['${m}']
params = [
    f'+algorithm.afspo.G_base={cfg.G_base}',
    f'+algorithm.afspo.G_max={cfg.G_max}',
    f'+algorithm.afspo.var_threshold={cfg.var_threshold}',
    f'+algorithm.afspo.k={cfg.k}',
    f'+algorithm.afspo.filter_metric={cfg.filter_metric}',
    f'+algorithm.afspo.use_seq_level_clip={str(cfg.use_seq_level_clip).lower()}',
    f'+algorithm.afspo.use_token_mask={str(cfg.use_token_mask).lower()}',
    f'+algorithm.afspo.use_difficulty_estimation={str(cfg.use_difficulty_estimation).lower()}',
]
print(' '.join(params))
" > /tmp/afspo_params.txt

    AFSPO_PARAMS=$(cat /tmp/afspo_params.txt)
    run_exp "${m}" \
        "algorithm.adv_estimator=grpo" \
        "actor_rollout_ref.rollout.n=${m//[^0-9]/}" \
        "+algorithm.afspo.enabled=true" \
        ${AFSPO_PARAMS}
done

# ── 9. 完整 AFSPO（最终版本）─────────────────────────────────
run_exp "AFSPO_full" \
    "algorithm.adv_estimator=grpo" \
    "actor_rollout_ref.rollout.n=8" \
    "+algorithm.afspo.enabled=true" \
    "+algorithm.afspo.G_base=8" \
    "+algorithm.afspo.G_max=32" \
    "+algorithm.afspo.var_threshold=0.1" \
    "+algorithm.afspo.k=8" \
    "+algorithm.afspo.filter_metric=pareto" \
    "+algorithm.afspo.use_seq_level_clip=true" \
    "+algorithm.afspo.use_token_mask=true" \
    "+algorithm.afspo.entropy_threshold=0.5" \
    "+algorithm.afspo.low_entropy_scale=0.3" \
    "+algorithm.afspo.use_difficulty_estimation=true"

echo "========================================"
echo "✅ 所有实验完成"
echo "📁 输出目录: ${OUTPUT_DIR}"
echo "========================================"
