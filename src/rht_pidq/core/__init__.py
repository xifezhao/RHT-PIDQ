"""Core mathematical and hardware-accurate RHT-PIDQ operators."""

from rht_pidq.core.baselines import quantize_matrix_product, quantize_vector
from rht_pidq.core.dither import (
    MERSENNE_31,
    generate_galois_lfsr_dither,
    generate_pairwise_dither_m31,
    mersenne_eac_mod,
    sample_m31_seeds,
)
from rht_pidq.core.engine import RHTPIDQEngine, theorem1_analytical_variance
from rht_pidq.core.fwht import (
    fwht,
    fwht_folded_fixed_point,
    next_power_of_two,
    pad_to_pow2,
    rht_single_stage,
    rht_two_stage,
    sample_rademacher,
)
from rht_pidq.core.quantizer import (
    compute_hoeffding_params,
    mid_rise_dequantize,
    mid_rise_quantize,
)

__all__ = [
    "MERSENNE_31",
    "RHTPIDQEngine",
    "compute_hoeffding_params",
    "fwht",
    "fwht_folded_fixed_point",
    "generate_galois_lfsr_dither",
    "generate_pairwise_dither_m31",
    "mersenne_eac_mod",
    "mid_rise_dequantize",
    "mid_rise_quantize",
    "next_power_of_two",
    "pad_to_pow2",
    "quantize_matrix_product",
    "quantize_vector",
    "rht_single_stage",
    "rht_two_stage",
    "sample_m31_seeds",
    "sample_rademacher",
    "theorem1_analytical_variance",
]
