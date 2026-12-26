#!/usr/bin/env bash
# Open-source Yosys RTL Synthesis Script for RHT-PIDQ, Baselines, and Submodule Breakdown
set -euo pipefail

RTL_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${1:-${RTL_DIR}/../../../results/rtl}"
LANES="${2:-64}"
B_BITS="${3:-4}"

mkdir -p "${OUT_DIR}"

if ! command -v yosys >/dev/null 2>&1; then
    echo "ERROR: yosys is not installed." >&2
    exit 1
fi

run_synth() {
    local top_mod="$1"
    local params="$2"
    local out_name="$3"
    shift 3
    local files=("$@")
    echo "=== Synthesizing ${top_mod} (${params}) ==="
    yosys -q -p "
        read_verilog -sv ${files[*]};
        ${params}
        hierarchy -check -top ${top_mod};
        proc; opt; fsm; opt; memory; opt;
        techmap; opt;
        abc -g NAND,NOR,XOR,XNOR,AND,OR,MUX;
        opt_clean;
        tee -q -o ${OUT_DIR}/${out_name}.json stat -json
    "
}

run_synth baseline_det_int   "chparam -set LANES ${LANES} -set B_BITS ${B_BITS} baseline_det_int;"   "baseline_det_int_L${LANES}_B${B_BITS}"   "${RTL_DIR}/baseline_det_int.sv"
run_synth baseline_full_prng "chparam -set LANES ${LANES} -set B_BITS ${B_BITS} baseline_full_prng;" "baseline_full_prng_L${LANES}_B${B_BITS}" "${RTL_DIR}/baseline_full_prng.sv"
run_synth baseline_drive2    "chparam -set LANES ${LANES} -set B_BITS ${B_BITS} baseline_drive2;"    "baseline_drive2_L${LANES}_B${B_BITS}"    "${RTL_DIR}/rht_pidq_encoder.sv" "${RTL_DIR}/baseline_drive2.sv"
run_synth rht_pidq_encoder   "chparam -set LANES ${LANES} -set K_FOLD 2 -set B_BITS ${B_BITS} rht_pidq_encoder;" "rht_pidq_encoder_L${LANES}_B${B_BITS}" "${RTL_DIR}/rht_pidq_encoder.sv"

# Submodule breakdown for transparent hardware accounting
run_synth bpe_folded_unit     "chparam -set W_IN 16 bpe_folded_unit;"                  "submod_bpe_unit"       "${RTL_DIR}/rht_pidq_encoder.sv"
run_synth m31_eac_dither_lane "chparam -set LANE_IDX 29 -set IDX_W 6 m31_eac_dither_lane;" "submod_m31_dither_lane" "${RTL_DIR}/rht_pidq_encoder.sv"

echo "Synthesis completed. JSON reports written to ${OUT_DIR}"
