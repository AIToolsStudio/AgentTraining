#!/bin/bash
# ============================================================
# AFSPO 多模型实验启动脚本
# 支持：Qwen3.5-2B / 4B / 9B / 27B / 35B-A3B
# 硬件：2节点 × 8卡 H20 = 16卡
# 框架：verl + Ray 集群
#
# 用法：
#   bash run_afspo_experiments.sh <MASTER_IP> <SLAVE_IP> [MODEL_SIZE] [EXP_NAME]
#
# 示例（全量跑）：
#   bash run_afspo_experiments.sh 28.48.54.169 28.48.52.49
#
# 示例（只跑某个模型）：
#   bash run_afspo_experiments.sh 28.48.54.169 28.48.52.49 7b grpo_baseline
# ============================================================

set -e
source ~/.bashrc
conda activate ms 2>/dev/null || true

MASTER_IP=${1:-"28.48.54.169"}
SLAVE_IP=${2:-"28.48.52.49"}
ONLY_MODEL=${3:-"all"}   # all / 2b / 4b / 9b / 27b / 35b
ONLY_EXP=${4:-"all"}     # all / 某个实验名

WORK_DIR="/group/40000/hakanli/AgentTraining/GFPO改进"
VERL_DIR="/group/40000/hakanli/AgentTraining/GFPO改进/verl"
OUTPUT_BASE="${WORK_DIR}/outputs/$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${WORK_DIR}/logs"
mkdir -p ${OUTPUT_BASE} ${LOG_DIR}

# 固定端口（与 ray 默认一致，dashboard 需要 aiohttp_cors/opencensus/opentelemetry 才能启用 HTTP）
RAY_PORT=6379
RAY_DASHBOARD_PORT=8265
RAY_ADDRESS="http://127.0.0.1:${RAY_DASHBOARD_PORT}"

# ==================== 模型路径 ====================
declare -A MODEL_PATHS
MODEL_PATHS["2b"]="/apdcephfs_sgmy/share_303999818/hunyuan/common/Qwen/Qwen3.5-2B"
MODEL_PATHS["4b"]="/apdcephfs_sgmy/share_303999818/hunyuan/common/Qwen/Qwen3.5-4B"
MODEL_PATHS["9b"]="/apdcephfs_sgmy/share_303999818/hunyuan/common/Qwen/Qwen3.5-9B"
MODEL_PATHS["27b"]="/apdcephfs_sgmy/share_303999818/hunyuan/common/Qwen3.5-27B"
MODEL_PATHS["35b"]="/apdcephfs_sgmy/share_303999818/hunyuan/common/Qwen3.5-35B-A3B"

# ==================== 每个模型的并行配置 ====================
# ✅ 全部使用 Megatron-LM 后端（verl 官方推荐，避免 FSDP2 bug）
# 硬件：2节点 × 8卡 H20 = 16卡
# 并行策略：TP × DP = 总actor卡数（PP=1）
# verl colocate 模式：vLLM rollout 与 actor 共享同一批 GPU，交替使用
#   - actor 训练时 vLLM idle；rollout 时 actor 权重仍在显存
#   - free_cache_engine=False 保持 vLLM 常驻（避免 wake_up OOM）
#   - gpu_memory_utilization 控制 vLLM KV cache 上限
declare -A TP_SIZE      # tensor parallel（actor）
declare -A PP_SIZE      # pipeline parallel（actor）
declare -A ROLLOUT_TP   # rollout TP（vLLM）
declare -A NNODES       # 节点数
declare -A GLOBAL_BS
declare -A MINI_BS
declare -A MAX_TOKENS

# 2B：1节点 8卡，TP=2，DP=4（4副本并行）
# rollout_tp=TP，colocate 模式下共享同一 TP 组的 GPU，4× KV cache 容量
TP_SIZE["2b"]=2;    PP_SIZE["2b"]=1;  ROLLOUT_TP["2b"]=2;  NNODES["2b"]=1
GLOBAL_BS["2b"]=128; MINI_BS["2b"]=32; MAX_TOKENS["2b"]=8192

# 4B：1节点 8卡，TP=2，DP=4
TP_SIZE["4b"]=2;    PP_SIZE["4b"]=1;  ROLLOUT_TP["4b"]=2;  NNODES["4b"]=1
GLOBAL_BS["4b"]=128; MINI_BS["4b"]=32; MAX_TOKENS["4b"]=8192

# 9B：2节点 16卡，TP=4，DP=4（充分利用两节点）
# rollout_tp=4 与 actor TP 一致：KV cache 从 6GB → 80GB/replica，不再 OOM
TP_SIZE["9b"]=4;    PP_SIZE["9b"]=1;  ROLLOUT_TP["9b"]=4;  NNODES["9b"]=2
GLOBAL_BS["9b"]=128; MINI_BS["9b"]=32; MAX_TOKENS["9b"]=8192

# 27B：2节点 16卡，TP=8，DP=2
TP_SIZE["27b"]=8;   PP_SIZE["27b"]=1; ROLLOUT_TP["27b"]=8; NNODES["27b"]=2
GLOBAL_BS["27b"]=64; MINI_BS["27b"]=16; MAX_TOKENS["27b"]=8192

# 35B-A3B（MoE）：2节点 16卡，TP=8，DP=2
TP_SIZE["35b"]=8;   PP_SIZE["35b"]=1; ROLLOUT_TP["35b"]=8; NNODES["35b"]=2
GLOBAL_BS["35b"]=64; MINI_BS["35b"]=16; MAX_TOKENS["35b"]=8192


# ==================== 训练数据 ====================
# 控制变量：所有方法/模型使用相同数据
TRAIN_DATA="/group/40000/hakanli/AgentTraining/GFPO改进/data/math_train.parquet"
VAL_DATA="/group/40000/hakanli/AgentTraining/GFPO改进/data/aime_2024_val.parquet"

# 如果数据不存在，自动准备
if [ ! -f "${TRAIN_DATA}" ] || [ ! -f "${VAL_DATA}" ]; then
    echo ">>> 数据不存在，开始下载..."
    python3 ${WORK_DIR}/scripts/prepare_data.py --output_dir ${WORK_DIR}/data
fi


# ==================== Step 1: 启动 Ray 集群 ====================

start_ray_cluster() {
    echo "=============================="
    echo ">>> Step 1: 启动 Ray 集群"
    echo "  Master: ${MASTER_IP}"
    echo "  Slave:  ${SLAVE_IP}"
    echo "  Ray Port: ${RAY_PORT}  Dashboard: ${RAY_DASHBOARD_PORT}"
    echo "=============================="

    # -------- 彻底清理所有节点残留（借鉴 launch_qwen35_122b_a10b.sh）--------
    echo ">>> 清理各节点残留进程和显存..."
    for ip in "${MASTER_IP}" "${SLAVE_IP}"; do
        ssh -o StrictHostKeyChecking=no "${ip}" \
            RAY_PORT="${RAY_PORT}" RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT}" \
            bash << 'CLEANUP'
            # kill ray 相关进程
            pkill -9 -f 'ray'              2>/dev/null || true
            pkill -9 -f 'gcs_server'       2>/dev/null || true
            pkill -9 -f 'dashboard'        2>/dev/null || true
            pkill -9 -f 'plasma_store'     2>/dev/null || true
            pkill -9 -f 'raylet'           2>/dev/null || true
            pkill -9 -f 'main_ppo'         2>/dev/null || true
            pkill -9 -f 'verl.trainer'     2>/dev/null || true
            sleep 3

            # 释放 GPU 显存
            GPU_PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sort -u)
            if [ -n "${GPU_PIDS}" ]; then
                echo "  清理 GPU 进程: ${GPU_PIDS}"
                echo "${GPU_PIDS}" | xargs -r kill -9 2>/dev/null || true
                sleep 2
            fi

            # 释放 Ray 端口
            fuser -k ${RAY_PORT}/tcp          2>/dev/null || true
            fuser -k ${RAY_DASHBOARD_PORT}/tcp 2>/dev/null || true

            # 确认显存
            nvidia-smi --query-gpu=index,memory.used,memory.free \
                       --format=csv,noheader 2>/dev/null || true
CLEANUP
        echo "  节点 ${ip} 清理完成"
    done
    echo ">>> 所有节点清理完成，等待 3 秒..."
    sleep 3

    # -------- 启动 master --------
    ray start --head \
        --port=${RAY_PORT} \
        --dashboard-port=${RAY_DASHBOARD_PORT} \
        --num-cpus=64 \
        --num-gpus=8 \
        --block &
    sleep 10

    # -------- 启动 slave --------
    echo ">>> 启动 Slave: ${SLAVE_IP}..."
    ssh -o StrictHostKeyChecking=no ${SLAVE_IP} \
        "source ~/.bashrc && conda activate ms && \
         ray start --address=${MASTER_IP}:${RAY_PORT} \
                   --num-cpus=64 --num-gpus=8 --block" &
    sleep 15

    # -------- 等待 dashboard 就绪 --------
    echo ">>> 等待 Ray dashboard 就绪 (port ${RAY_DASHBOARD_PORT})..."
    for i in $(seq 1 30); do
        if curl -s --max-time 2 http://127.0.0.1:${RAY_DASHBOARD_PORT}/api/version > /dev/null 2>&1; then
            echo "✅ Ray dashboard 已就绪 (尝试 ${i} 次)"
            break
        fi
        echo "  等待中... (${i}/30)"
        sleep 3
    done

    # 验证集群（借鉴 launch_qwen35_122b_a10b.sh 的 ray status）
    echo ">>> 验证 Ray 集群状态..."
    ray status
    echo "✅ Ray 集群启动完成"
}


# ==================== Step 2: 准备 runtime_env ====================

prepare_runtime_env() {
    cat > /tmp/afspo_runtime_env.yaml << EOF
working_dir: "${VERL_DIR}"
excludes: ["/.git/", "*.log"]
env_vars:
  PYTHONPATH: "${VERL_DIR}:${WORK_DIR}"
  TORCH_NCCL_AVOID_RECORD_STREAMS: "1"
  CUDA_DEVICE_MAX_CONNECTIONS: "1"
  NCCL_P2P_LEVEL: NVL
  NCCL_IB_TIMEOUT: "30"
  NCCL_NVLS_ENABLE: "0"
  TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC: "3600"
  NCCL_IB_GID_INDEX: "3"
  NCCL_IB_SL: "3"
  NCCL_CHECK_DISABLE: "1"
  NCCL_P2P_DISABLE: "0"
  NCCL_IB_DISABLE: "0"
  NCCL_LL_THRESHOLD: "16384"
  NCCL_IB_CUDA_SUPPORT: "1"
  NCCL_SOCKET_IFNAME: bond1
  UCX_NET_DEVICES: bond1
  NCCL_IB_HCA: mlx5_bond_1,mlx5_bond_5,mlx5_bond_3,mlx5_bond_7,mlx5_bond_4,mlx5_bond_8,mlx5_bond_2,mlx5_bond_6
  NCCL_COLLNET_ENABLE: "0"
  NCCL_NET_GDR_LEVEL: "2"
  NCCL_IB_QPS_PER_CONNECTION: "4"
  NCCL_IB_TC: "160"
  NCCL_PXN_DISABLE: "1"
  LD_LIBRARY_PATH: /usr/lib64
  TORCH_CUDA_ARCH_LIST: "9.0+PTX"
  RAY_DEDUP_LOGS: "0"
  VLLM_USE_V1: "0"
EOF
    echo "/tmp/afspo_runtime_env.yaml"
}


# ==================== Step 3: 提交单个实验 ====================

submit_experiment() {
    local exp_name=$1
    local model_size=$2
    local model_path=${MODEL_PATHS[$model_size]}
    local extra_args="$3"

    local tp=${TP_SIZE[$model_size]}
    local pp=${PP_SIZE[$model_size]}
    local rollout_tp=${ROLLOUT_TP[$model_size]}
    local nnodes=${NNODES[$model_size]}
    local gbs=${GLOBAL_BS[$model_size]}
    local mini_bs=${MINI_BS[$model_size]}
    local max_tok=${MAX_TOKENS[$model_size]}
    local output_dir="${OUTPUT_BASE}/${model_size}/${exp_name}"
    local runtime_env=$(prepare_runtime_env)

    # ✅ 全部使用 Megatron-LM 后端（官方推荐）
    # TP/DP/nnodes 均由各模型数组控制，充分利用双节点 16 卡
    # Qwen3.5 GDN 架构：sequence_parallel=False, use_remove_padding=False
    # vLLM：free_cache_engine=False（colocate 模式下 wake_up OOM 问题）
    # gpu_memory_utilization=0.25：给 vLLM 预留 ~24GB KV cache（97GB × 0.25）
    local config_name="ppo_megatron_trainer"
    local gpu_mem_util="0.25"
    local free_cache="False"

    echo ">>> 提交: [${model_size}] ${exp_name}"
    echo "    模型: ${model_path}"
    echo "    backend=megatron, TP=${tp}, nnodes=${nnodes}, GBS=${gbs}, rollout_tp=${rollout_tp}"

    LAST_JOB_ID=$(ray job submit \
        --address="${RAY_ADDRESS}" \
        --runtime-env="${runtime_env}" \
        --no-wait \
        -- \
        python3 -m verl.trainer.main_ppo \
            --config-path "${VERL_DIR}/verl/trainer/config" \
            --config-name "${config_name}" \
            \
            "data.train_files=${TRAIN_DATA}" \
            "data.val_files=${VAL_DATA}" \
            data.train_batch_size=${gbs} \
            data.max_prompt_length=1024 \
            data.max_response_length=${max_tok} \
            data.filter_overlong_prompts=True \
            data.filter_overlong_prompts_workers=16 \
            \
            actor_rollout_ref.model.path="${model_path}" \
            actor_rollout_ref.actor.megatron.tensor_model_parallel_size=${tp} \
            actor_rollout_ref.actor.megatron.use_remove_padding=False \
            actor_rollout_ref.actor.megatron.sequence_parallel=False \
            "actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=selective" \
            actor_rollout_ref.actor.optim.lr=1e-6 \
            actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
            actor_rollout_ref.actor.optim.lr_decay_style=cosine \
            actor_rollout_ref.actor.clip_ratio=0.2 \
            actor_rollout_ref.actor.use_kl_loss=false \
            actor_rollout_ref.actor.kl_loss_coef=0.001 \
            actor_rollout_ref.actor.loss_agg_mode=token-mean \
            actor_rollout_ref.actor.ppo_mini_batch_size=${mini_bs} \
            actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
            actor_rollout_ref.actor.use_dynamic_bsz=true \
            actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$((1024 + max_tok)) \
            \
            actor_rollout_ref.rollout.name=vllm \
            actor_rollout_ref.rollout.temperature=1.0 \
            actor_rollout_ref.rollout.gpu_memory_utilization=${gpu_mem_util} \
            actor_rollout_ref.rollout.tensor_model_parallel_size=${rollout_tp} \
            actor_rollout_ref.rollout.free_cache_engine=${free_cache} \
            actor_rollout_ref.rollout.max_num_batched_tokens=$((1024 + max_tok)) \
            actor_rollout_ref.rollout.disable_log_stats=False \
            actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
            actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$((1024 + max_tok)) \
            \
            actor_rollout_ref.nccl_timeout=7200 \
            \
            algorithm.adv_estimator=grpo \
            algorithm.use_kl_in_reward=false \
            \
            trainer.total_epochs=1 \
            trainer.n_gpus_per_node=8 \
            "trainer.nnodes=${nnodes}" \
            trainer.save_freq=100 \
            trainer.max_actor_ckpt_to_keep=1 \
            "actor_rollout_ref.actor.checkpoint.save_contents=[model]" \
            trainer.test_freq=25 \
            trainer.val_before_train=False \
            "trainer.logger=[console,tensorboard]" \
            trainer.project_name=AFSPO_paper \
            "trainer.experiment_name=${model_size}_${exp_name}" \
            "trainer.default_local_dir=\"${output_dir}\"" \
        2>&1 | grep -oP "'raysubmit_[^']+'" | tr -d "'")

    echo "  ✅ 已提交: ${model_size}_${exp_name}  (Job: ${LAST_JOB_ID})"

    # ---- 等待该 job 完成后再提交下一个（避免 GPU 争抢）----
    echo "  ⏳ 等待完成 (每 2 分钟检查一次)..."
    while true; do
        JOB_STATUS=$(ray job status "${LAST_JOB_ID}" --address="${RAY_ADDRESS}" 2>&1 | grep -oE "RUNNING|SUCCEEDED|FAILED|STOPPED" | head -1)
        echo "  [$(date '+%H:%M:%S')] ${model_size}_${exp_name}: ${JOB_STATUS}"
        if [ "${JOB_STATUS}" = "SUCCEEDED" ]; then
            echo "  ✅ 完成: ${model_size}_${exp_name}"
            break
        elif [ "${JOB_STATUS}" = "FAILED" ] || [ "${JOB_STATUS}" = "STOPPED" ]; then
            echo "  ❌ 失败: ${model_size}_${exp_name}"
            break
        fi
        sleep 120
    done
}


# ==================== 各方法的参数定义 ====================

# B1: GRPO
ARGS_GRPO="actor_rollout_ref.rollout.n=8"

# B2: DAPO
ARGS_DAPO="
    actor_rollout_ref.actor.clip_ratio_low=0.2
    actor_rollout_ref.actor.clip_ratio_high=0.28
    actor_rollout_ref.rollout.n=8
    algorithm.filter_groups.enable=true
    algorithm.filter_groups.max_num_gen_batches=4
    algorithm.filter_groups.metric=acc
"

# B3: Dr.GRPO
ARGS_DRGRPO="
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm
    actor_rollout_ref.actor.loss_scale_factor=8192
    algorithm.norm_adv_by_std_in_grpo=false
    actor_rollout_ref.rollout.n=8
"

# B4: GSPO
ARGS_GSPO="
    actor_rollout_ref.actor.policy_loss.loss_mode=gspo
    actor_rollout_ref.rollout.n=8
"

# B5: GRPO + 长度惩罚
ARGS_GRPO_LENPEN="
    actor_rollout_ref.rollout.n=8
    custom_reward_function.path=${WORK_DIR}/reward/grpo_length_penalty.py
    custom_reward_function.name=compute_score_with_length_penalty
    reward_model.reward_manager=naive
"

# B6: GFPO-Length G=16
ARGS_GFPO_LEN="
    actor_rollout_ref.rollout.n=16
    +algorithm.afspo.enabled=true
    +algorithm.afspo.G_base=16
    +algorithm.afspo.G_max=16
    +algorithm.afspo.var_threshold=999
    +algorithm.afspo.k=8
    +algorithm.afspo.filter_metric=length
    +algorithm.afspo.use_seq_level_clip=false
    +algorithm.afspo.use_token_mask=false
    +algorithm.afspo.use_difficulty_estimation=false
"

# B7: GFPO-TokenEff G=16
ARGS_GFPO_TOKEFF="
    actor_rollout_ref.rollout.n=16
    +algorithm.afspo.enabled=true
    +algorithm.afspo.G_base=16
    +algorithm.afspo.G_max=16
    +algorithm.afspo.var_threshold=999
    +algorithm.afspo.k=8
    +algorithm.afspo.filter_metric=token_efficiency
    +algorithm.afspo.use_seq_level_clip=false
    +algorithm.afspo.use_token_mask=false
    +algorithm.afspo.use_difficulty_estimation=false
"

# M4: AFSPO 完整版
ARGS_AFSPO="
    actor_rollout_ref.rollout.n=8
    +algorithm.afspo.enabled=true
    +algorithm.afspo.G_base=8
    +algorithm.afspo.G_max=32
    +algorithm.afspo.var_threshold=0.1
    +algorithm.afspo.k=8
    +algorithm.afspo.filter_metric=pareto
    +algorithm.afspo.use_seq_level_clip=true
    +algorithm.afspo.use_token_mask=true
    +algorithm.afspo.entropy_threshold=0.5
    +algorithm.afspo.low_entropy_scale=0.3
    +algorithm.afspo.use_difficulty_estimation=true
"

# 消融实验
ARGS_M0="actor_rollout_ref.rollout.n=16
    +algorithm.afspo.enabled=true +algorithm.afspo.G_base=16
    +algorithm.afspo.G_max=16 +algorithm.afspo.var_threshold=999
    +algorithm.afspo.k=8 +algorithm.afspo.filter_metric=token_efficiency
    +algorithm.afspo.use_seq_level_clip=false +algorithm.afspo.use_token_mask=false"

ARGS_M1="actor_rollout_ref.rollout.n=8
    +algorithm.afspo.enabled=true +algorithm.afspo.G_base=8
    +algorithm.afspo.G_max=32 +algorithm.afspo.var_threshold=0.1
    +algorithm.afspo.k=8 +algorithm.afspo.filter_metric=token_efficiency
    +algorithm.afspo.use_seq_level_clip=false +algorithm.afspo.use_token_mask=false"

ARGS_M2="actor_rollout_ref.rollout.n=8
    +algorithm.afspo.enabled=true +algorithm.afspo.G_base=8
    +algorithm.afspo.G_max=32 +algorithm.afspo.var_threshold=0.1
    +algorithm.afspo.k=8 +algorithm.afspo.filter_metric=token_efficiency
    +algorithm.afspo.use_seq_level_clip=true +algorithm.afspo.use_token_mask=false"

ARGS_M3="actor_rollout_ref.rollout.n=8
    +algorithm.afspo.enabled=true +algorithm.afspo.G_base=8
    +algorithm.afspo.G_max=32 +algorithm.afspo.var_threshold=0.1
    +algorithm.afspo.k=8 +algorithm.afspo.filter_metric=token_efficiency
    +algorithm.afspo.use_seq_level_clip=true +algorithm.afspo.use_token_mask=true
    +algorithm.afspo.entropy_threshold=0.5 +algorithm.afspo.low_entropy_scale=0.3"


# ==================== Step 4: 按模型大小决定并行策略 ====================

run_model() {
    local size=$1

    # 检查是否只跑特定模型
    if [ "${ONLY_MODEL}" != "all" ] && [ "${ONLY_MODEL}" != "${size}" ]; then
        return
    fi

    echo ""
    echo "========================================"
    echo " 开始实验: Qwen3.5-${size^^}"
    echo "========================================"

    # 主实验：所有 baseline + AFSPO
    for exp_name in B1_GRPO B2_DAPO B3_DrGRPO B4_GSPO B5_LenPenalty B6_GFPO_Len B7_GFPO_Eff AFSPO; do
        if [ "${ONLY_EXP}" != "all" ] && [ "${ONLY_EXP}" != "${exp_name}" ]; then
            continue
        fi

        case ${exp_name} in
            B1_GRPO)      submit_experiment "${exp_name}" "${size}" "${ARGS_GRPO}" ;;
            B2_DAPO)      submit_experiment "${exp_name}" "${size}" "${ARGS_DAPO}" ;;
            B3_DrGRPO)    submit_experiment "${exp_name}" "${size}" "${ARGS_DRGRPO}" ;;
            B4_GSPO)      submit_experiment "${exp_name}" "${size}" "${ARGS_GSPO}" ;;
            B5_LenPenalty) submit_experiment "${exp_name}" "${size}" "${ARGS_GRPO_LENPEN}" ;;
            B6_GFPO_Len)  submit_experiment "${exp_name}" "${size}" "${ARGS_GFPO_LEN}" ;;
            B7_GFPO_Eff)  submit_experiment "${exp_name}" "${size}" "${ARGS_GFPO_TOKEFF}" ;;
            AFSPO)        submit_experiment "${exp_name}" "${size}" "${ARGS_AFSPO}" ;;
        esac
    done

    # 消融实验（只在 9B 上跑，节省算力）
    if [ "${size}" == "9b" ]; then
        echo ">>> 消融实验（仅 9B）"
        for ablation in M0 M1 M2 M3; do
            if [ "${ONLY_EXP}" != "all" ] && [ "${ONLY_EXP}" != "${ablation}" ]; then
                continue
            fi
            case ${ablation} in
                M0) submit_experiment "ablation_${ablation}" "${size}" "${ARGS_M0}" ;;
                M1) submit_experiment "ablation_${ablation}" "${size}" "${ARGS_M1}" ;;
                M2) submit_experiment "ablation_${ablation}" "${size}" "${ARGS_M2}" ;;
                M3) submit_experiment "ablation_${ablation}" "${size}" "${ARGS_M3}" ;;
            esac
        done
    fi
}


# ==================== 主流程 ====================

echo "========================================"
echo " AFSPO 多模型实验"
echo " Master: ${MASTER_IP}  Slave: ${SLAVE_IP}"
echo " 输出: ${OUTPUT_BASE}"
echo "========================================"

# Step 1: 启动 Ray 集群
start_ray_cluster

# Step 2: 优先跑大模型（35B/27B 用 2 机），然后小模型（单机）
# 全部串行，每个实验等待完成后再启动下一个
for size in 35b 27b 9b 4b 2b; do
    run_model "${size}"
done

echo ""
echo "========================================"
echo "✅ 所有实验已提交 Ray 集群"
echo "📊 Ray Dashboard: http://${MASTER_IP}:${RAY_DASHBOARD_PORT}"
echo "📁 输出目录: ${OUTPUT_BASE}"
echo ""
echo "查看进度："
echo "  ray job list --address=${RAY_ADDRESS}"
echo "  tail -f ${OUTPUT_BASE}/9b/B1_GRPO/*.log"
echo "========================================"
