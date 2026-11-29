#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# PeerCal-AdaCLIP Minimal Falsifiable Verification Suite
# Default: Single-GPU or Dual-A10 environment, strict ZSAD Source-Holdout split
# ==============================================================================

GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-111}"
EPOCHS="${EPOCHS:-10}"
SOURCE_DATA="${SOURCE_DATA:-mvtec}"
VAL_CLASSES="${VAL_CLASSES:-carpet metal_nut pill}"
DEV_TARGETS="${DEV_TARGETS:-visa colondb}"
WORK_ROOT="${WORK_ROOT:-./workspaces/peercal_suite_s${SEED}}"

# Optional existing baseline checkpoint for Step 0 zero-retrain probe
BASELINE_CKT="${BASELINE_CKT:-./workspaces/baseline_111/models/0s-pretrained-mvtec-colondb-ViT-L-14-336-SD-VL-D4-L5-HSF-K20-Fadd-W0-S111_epoch_5.pth}"

echo "=== [1/4] Step 0: Zero-Retraining Geometry Probe on Source-Val ==="
if [ -f "${BASELINE_CKT}" ]; then
  CUDA_VISIBLE_DEVICES="${GPU_ID}" python test.py \
    --diagnose_peercal_probe \
    --ckt_path "${BASELINE_CKT}" \
    --source_data ${SOURCE_DATA} \
    --source_val_classes ${VAL_CLASSES} \
    --save_path "${WORK_ROOT}/step0_probe"
else
  echo "[Skip Step 0] Baseline checkpoint not found at ${BASELINE_CKT}; proceeding to Round 1 training."
fi

echo "=== [2/4] Round 1: 7 Controlled Ablation & Falsification Runs ==="
run_experiment() {
  local tag="$1"
  local pc_mode="$2"
  local bs="$3"
  local p_len="$4"
  local use_hsf="$5"
  local out_dir="${WORK_ROOT}/${tag}"

  echo ">>> Training ${tag} (peercal_mode=${pc_mode}, batch_size=${bs}, prompt_len=${p_len}) <<<"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" python train.py \
    --training_data ${SOURCE_DATA} \
    --val_split_mode source_holdout \
    --source_val_classes ${VAL_CLASSES} \
    --val_metric aupro_auroc \
    --peercal_mode "${pc_mode}" \
    --batch_size "${bs}" \
    --epoch "${EPOCHS}" \
    --prompting_length "${p_len}" \
    --use_hsf "${use_hsf}" \
    --seed "${SEED}" \
    --save_path "${out_dir}"

  local best_ckt
  best_ckt=$(ls "${out_dir}"/models/*_best.pth | head -n 1)
  for target in ${DEV_TARGETS}; do
    echo ">>> Evaluating ${tag} on ${target} using ${best_ckt} <<<"
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python test.py \
      --ckt_path "${best_ckt}" \
      --testing_data "${target}" \
      --peercal_mode "${pc_mode}" \
      --batch_size "${bs}" \
      --prompting_length "${p_len}" \
      --use_hsf "${use_hsf}" \
      --report_size_buckets True \
      --save_path "${out_dir}"
  done
}

# B0: Strict no-leakage vanilla AdaCLIP baseline (CPU KMeans HSF requires bs=1)
run_experiment "B0_vanilla_strict" "none"       1 5 True
# B1: Unified pre-sigmoid layer fusion + masked positive Dice on anomalous images
run_experiment "B1_clean_loss"     "b1_clean"   1 5 True
# M1: B1 + closed-form Non-Local Peer Residual Calibration (16 scalars), retaining HSF
run_experiment "M1_nprc_only"      "m1_nprc"    1 5 True
# M2: M1 + Cluster-Free Residual Pooling (17 scalars, no CPU KMeans, bs=8 unlocked)
run_experiment "M2_nprc_cfrp"      "m2_cfrp"    8 5 False
# M3: Full PeerCal-AdaCLIP (M2 + Hard-Negative Peak & Intra-Image Margin Loss L_hnm)
run_experiment "M3_peercal_full"   "m3_full"    8 5 False
# C1: Mechanism Control A - Local 3x3+5x5 neighborhood subtraction (SCRA-CLIP CGVA style)
run_experiment "C1_local_ctx"      "c1_local"   8 5 False
# C2: Mechanism Control B - Uniform non-local mean subtraction
run_experiment "C2_uniform_peer"   "c2_uniform" 8 5 False
# C2b: Parameter-expansion control on B1 (prompting_length 5 -> 7, +73K params)
run_experiment "C2b_param_expand"  "b1_clean"   1 7 True

echo "=== [3/4] End-to-End CUDA Event Latency Benchmark ==="
CUDA_VISIBLE_DEVICES="${GPU_ID}" python test.py \
  --benchmark_latency --peercal_mode none --use_hsf True --batch_size 1 \
  --save_path "${WORK_ROOT}/latency_bench"
CUDA_VISIBLE_DEVICES="${GPU_ID}" python test.py \
  --benchmark_latency --peercal_mode m3_full --use_hsf False --batch_size 1 \
  --save_path "${WORK_ROOT}/latency_bench"
CUDA_VISIBLE_DEVICES="${GPU_ID}" python test.py \
  --benchmark_latency --peercal_mode m3_full --use_hsf False --batch_size 16 \
  --save_path "${WORK_ROOT}/latency_bench"

echo "=== [4/4] All PeerCal-AdaCLIP experiments completed under ${WORK_ROOT} ==="
