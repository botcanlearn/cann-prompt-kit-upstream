#!/usr/bin/env bash
# 批量跑多个算子的评测, 支持 cc (claude-agent-sdk) 和 openai (vllm/qwen 等) 两个 backend.
#
# === 用法 ==================================================================
# 1) 直接跑 (用下面 OPS 勾选的算子):
#      BACKEND=cc      ./scripts/run_eval.sh
#      BACKEND=openai  ./scripts/run_eval.sh
# 2) 命令行覆盖算子列表:
#      BACKEND=cc      ./scripts/run_eval.sh sigmoid gelu mha
# 3) 也可以直接改下面的 BACKEND= 默认值, 然后无参跑.
#
# === backend 差异 ==========================================================
# cc     : cpk-gen-claude  + --with-wiki + --with-device (上板反馈 loop, DEVICE_*)
# openai : cpk-gen-openai  单轮, 不走 wiki / 不上板 (api 模式不需要多轮)
#
# === 选算子 ================================================================
# 下面按 level1~4 列了全部算子, 行首加 # 跳过, 去掉 # 启用.
# 命令行传算子会覆盖下面的勾选.
# ==========================================================================
#
# 单个算子出错不影响其它. 已生成的 <op>.txt 默认 skip, 想重跑加 --force.
set -euo pipefail

# ---- 公共配置 ----------------------------------------------------------
BACKEND="${BACKEND:-cc}"             # cc | openai (env 可覆盖)
MODEL_NAME="0601noWiki"       # 输出子目录名, 区分实验 (output/<MODEL_NAME>/...)

# ---- cc backend 配置 (BACKEND=cc 时生效) -------------------------------
# 多卡并发: 列一组卡, 并发路数 = 卡数 (上限 8). 算子塞进队列动态负载均衡——
# 哪张卡先空闲就接下一个算子. agent 评测服务用 8-15, human 用 0-7.
# env 可覆盖: DEVICE_IDS="8 9 10 11" ./scripts/run_eval.sh
DEVICE_IDS=(${DEVICE_IDS:-4 5})         # 上板占用的 NPU 卡组，决定并行生成并行数，当前是并行2个算子生成
DEVICE_ITERATIONS=6                       # try_kernel 上限次数 (模型最多上板几次)

# ---- openai backend 配置 (BACKEND=openai 时生效) -----------------------
OPENAI_MODEL="qwen3-coder"           # vllm --served-model-name
OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://localhost:8000/v1}"
OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
# ------------------------------------------------------------------------

# 想跑的算子: 注释/取消注释下面的行来勾选.
OPS=(
  # ---- level1 ----
  # exp
  # foreach_addcdiv_scalar
  # foreach_norm
  # gelu
  # masked_scale
  # mish
  # sigmoid
  # swi_glu

  # ---- level2 ----
  # apply_adam_w
  apply_rotary_pos_emb        # 看精度和性能优化
  # arg_max
  # cross_entropy_loss
  # cummin
  # dynamic_quant
  gather                      # 看精度和性能优化，离散访存
  # gcd
  # grid_sampler_3d
  # group_norm
  # maximum
  # resize_bilinear
  # rms_norm
  # scatter
  # softmax
  # unsorted_segment_sum

  # ---- level3 ----
  # adaptive_avg_pool_3d
  # add_rms_norm_dynamic_quant
  # conv_2d
  conv_3d_backprop_filter     # 看精度和conv
  # depthwise_conv_2d
  # dequant_swiglu_quant
  # dilation_2d
  engram_gate_fusion          # 看精度，新算子
  # grouped_matmul
  mhc_sinkhorn                # 看精度和性能优化，新算子
  # moe_finalize_routing
  moe_gating_top_k_softmax    # 看性能
  # moe_re_routing
  # nms
  # quant_matmul
  # roi_align
  # strided_slice
  # top_k
  # transpose
  # unique
  # weight_quant_batch_matmul

  # ---- level4 ----
  gqa                         # 看精度和性能优化
  grouped_matmul_swiglu_quant # 看精度和quant
  # gru
  # lstm
  # mha
  # mla
  mla_prolog                  # 看精度，重要算子
  sparse_flash_attention      # 看精度，稀疏注意力
)

# 命令行有传算子就用命令行的, 否则用上面勾选的 OPS
if [ "$#" -gt 0 ]; then
  OPS=("$@")
fi

if [ "${#OPS[@]}" -eq 0 ]; then
  echo "没有选中任何算子: 取消注释 OPS 里的行, 或命令行传算子名." >&2
  exit 1
fi

echo "========================================================"
echo "  backend           : ${BACKEND}"
echo "  model-name        : ${MODEL_NAME}"
case "${BACKEND}" in
  cc)
    echo "  device-ids        : ${DEVICE_IDS[*]} (并发 ${#DEVICE_IDS[@]} 路)"
    echo "  device-iterations : ${DEVICE_ITERATIONS}"
    echo "  with-wiki         : off"
    echo "  with-device       : on"
    ;;
  openai)
    echo "  openai-model      : ${OPENAI_MODEL}"
    echo "  openai-base-url   : ${OPENAI_BASE_URL}"
    echo "  with-wiki         : off (api 单轮)"
    echo "  with-device       : off (api 单轮)"
    ;;
  *)
    echo "未知 BACKEND='${BACKEND}', 只支持 cc | openai" >&2
    exit 1
    ;;
esac
echo "  算子 (${#OPS[@]})         : ${OPS[*]}"
echo "========================================================"

case "${BACKEND}" in
  cc)
    cpk-gen-claude \
      --ops "${OPS[@]}" \
      --with-device \
      --device-ids "${DEVICE_IDS[@]}" \
      --device-iterations "${DEVICE_ITERATIONS}" \
      --model-name "${MODEL_NAME}" \
      --no-progress
    ;;
  openai)
    OPENAI_BASE_URL="${OPENAI_BASE_URL}" OPENAI_API_KEY="${OPENAI_API_KEY}" \
    cpk-gen-openai \
      --ops "${OPS[@]}" \
      --model "${OPENAI_MODEL}" \
      --model-name "${MODEL_NAME}"
    ;;
esac
