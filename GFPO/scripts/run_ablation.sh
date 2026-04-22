#!/bin/bash
# ============================================================
# AFSPO 消融实验启动脚本
# 对应论文 Table 2：逐模块消融
#
# 模型：Qwen3.5-9B
# 后端：Megatron-LM（verl 官方推荐：Qwen3-8B+ 使用 Megatron 避免 FSDP2 bug）
# 算法：GRPO + AFSPO 各模块消融（通过 main_ppo + adv_estimator=grpo 调用）
#
# 用法：
#   bash scripts/run_ablation.sh [模型路径] [训练数据] [验证数据] [实验名前缀]
#
# 示例：
#   bash scripts/run_ablation.sh \
#     /apdcephfs_sgmy/share_303999818/hunyuan/common/Qwen/Qwen3.5-9B \
#     /path/to/math_train.parquet \
#     /path/to/aime_2024_val.parquet \
#     ablation_9b
# ============================================================

# ✅ 官方推荐模型路径
MODEL_PATH=${1:-"/apdcephfs_sgmy/share_303999818/hunyuan/common/Qwen/Qwen3.5-9B"}
TRAIN_DATA=${2:-"/group/40000/hakanli/AgentTraining/GFPO改进/data/math_train.parquet"}
VAL_DATA=${3:-"/group/40000/hakanli/AgentTraining/GFPO改进/data/aime_2024_val.parquet"}
EXP_PREFIX=${4:-"afspo_ablation"}

WORK_DIR="/group/40000/hakanli/AgentTraining/GFPO改进"
VERL_DIR="/group/40000/hakanli/AgentTraining/GFPO改进/verl"
OUTPUT_DIR="${WORK_DIR}/outputs/${EXP_PREFIX}"
mkdir -p ${OUTPUT_DIR}

# ==================== 公共训练参数 ====================
# ✅ Megatron 后端 + TP=4（verl 官方推荐，避免 Qwen3.5-9B FSDP2 bug）
# 注意：verl 中 GRPO 通过 main_ppo + algorithm.adv_estimator=grpo 调用
COMMON_ARGS="
    data.train_files=${TRAIN_DATA}
    data.val_files=${VAL_DATA}
    data.train_batch_size=64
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
    actor_rollout_ref.actor.ppo_mini_batch_size=16
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.n=8
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6
    actor_rollout_ref.rollout.tensor_model_parallel_size=2
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=false
    trainer.total_epochs=1
    trainer.save_freq=100
    trainer.test_freq=25
    trainer.n_gpus_per_node=8
    trainer.nnodes=1
    trainer.val_before_train=False
    trainer.logger=['console','tensorboard']
"

# ==================== 消融实验函数 ====================
# ✅ 使用 ppo_megatron_trainer 配置（Megatron 后端专用 config）
# verl 中 GRPO = main_ppo + adv_estimator=grpo，ppo_megatron_trainer 是正确入口

run_experiment() {
    local exp_name=$1
    shift
    local extra_args="$@"

    echo ">>> 启动实验: ${exp_name}"

    python3 -m verl.trainer.main_ppo \
        --config-path "${VERL_DIR}/verl/trainer/config" \
        --config-name "ppo_megatron_trainer" \
        ${COMMON_ARGS} \
        trainer.project_name="AFSPO_ablation" \
        trainer.experiment_name="${exp_name}" \
        trainer.default_local_dir="${OUTPUT_DIR}/${exp_name}" \
        ${extra_args} \
        2>&1 | tee "${OUTPUT_DIR}/${exp_name}.log" &

    echo "PID: $! | 日志: ${OUTPUT_DIR}/${exp_name}.log"
    # 等待一段时间再启动下一个（避免端口冲突）
    sleep 10
}

# ==================== M0: GFPO baseline ====================
run_experiment "M0_GFPO_baseline" \
    "algorithm.afspo.G_base=16" \
    "algorithm.afspo.G_max=16" \
    "algorithm.afspo.var_threshold=999" \
    "algorithm.afspo.k=8" \
    "algorithm.afspo.filter_metric=token_efficiency" \
    "algorithm.afspo.use_seq_level_clip=false" \
    "algorithm.afspo.use_token_mask=false" \
    "algorithm.afspo.use_difficulty_estimation=false"

# ==================== M1: + 动态采样 ====================
run_experiment "M1_dynamic_sampling" \
    "algorithm.afspo.G_base=8" \
    "algorithm.afspo.G_max=32" \
    "algorithm.afspo.var_threshold=0.1" \
    "algorithm.afspo.k=8" \
    "algorithm.afspo.filter_metric=token_efficiency" \
    "algorithm.afspo.use_seq_level_clip=false" \
    "algorithm.afspo.use_token_mask=false" \
    "algorithm.afspo.use_difficulty_estimation=false"

# ==================== M2: + 序列级 clip ====================
run_experiment "M2_seq_clip" \
    "algorithm.afspo.G_base=8" \
    "algorithm.afspo.G_max=32" \
    "algorithm.afspo.var_threshold=0.1" \
    "algorithm.afspo.k=8" \
    "algorithm.afspo.filter_metric=token_efficiency" \
    "algorithm.afspo.use_seq_level_clip=true" \
    "algorithm.afspo.use_token_mask=false" \
    "algorithm.afspo.use_difficulty_estimation=false"

# ==================== M3: + Token 掩码 ====================
run_experiment "M3_token_mask" \
    "algorithm.afspo.G_base=8" \
    "algorithm.afspo.G_max=32" \
    "algorithm.afspo.var_threshold=0.1" \
    "algorithm.afspo.k=8" \
    "algorithm.afspo.filter_metric=token_efficiency" \
    "algorithm.afspo.use_seq_level_clip=true" \
    "algorithm.afspo.use_token_mask=true" \
    "algorithm.afspo.entropy_threshold=0.5" \
    "algorithm.afspo.low_entropy_scale=0.3" \
    "algorithm.afspo.use_difficulty_estimation=false"

# ==================== M4: 完整 AFSPO ====================
run_experiment "M4_AFSPO_full" \
    "algorithm.afspo.G_base=8" \
    "algorithm.afspo.G_max=32" \
    "algorithm.afspo.var_threshold=0.1" \
    "algorithm.afspo.k=8" \
    "algorithm.afspo.filter_metric=pareto" \
    "algorithm.afspo.use_seq_level_clip=true" \
    "algorithm.afspo.use_token_mask=true" \
    "algorithm.afspo.entropy_threshold=0.5" \
    "algorithm.afspo.low_entropy_scale=0.3" \
    "algorithm.afspo.use_difficulty_estimation=true"

echo "=============================="
echo "所有消融实验已提交"
echo "输出目录: ${OUTPUT_DIR}"
echo "=============================="

wait
echo "所有实验完成"
