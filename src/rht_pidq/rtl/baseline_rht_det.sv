// Ablation Baseline: Single-Stage RHT + Deterministic Mid-Rise Quantizer (RHT-only, No Dither)
// Strictly equal 64-lane throughput (K_FOLD=1) for architectural ablation vs. RHT-PIDQ and DRIVE-2.

module baseline_rht_det #(
    parameter int LANES  = 64,
    parameter int W_IN   = 16,
    parameter int B_BITS = 4
)(
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     even_stage,
    input  logic [LANES-1:0]         signs_s1,
    input  logic [LANES*W_IN-1:0]    x_in,
    output logic [LANES*B_BITS-1:0]  q_out
);
    logic [LANES*W_IN-1:0] rot_out;

    genvar i;
    generate
        for (i = 0; i < LANES / 2; i = i + 1) begin : gen_bpe
            bpe_folded_unit #(.W_IN(W_IN)) u_bpe (
                .clk       (clk),
                .rst_n     (rst_n),
                .even_stage(even_stage),
                .sign_a    (signs_s1[2*i]),
                .sign_b    (signs_s1[2*i+1]),
                .in_a      (x_in[(2*i)*W_IN +: W_IN]),
                .in_b      (x_in[(2*i+1)*W_IN +: W_IN]),
                .out_add   (rot_out[(2*i)*W_IN +: W_IN]),
                .out_sub   (rot_out[(2*i+1)*W_IN +: W_IN])
            );
        end

        for (i = 0; i < LANES; i = i + 1) begin : gen_q
            logic signed [W_IN-1:0] ri;
            logic [B_BITS-1:0] q_raw;
            logic ovf_pos, ovf_neg;

            assign ri      = rot_out[i*W_IN +: W_IN];
            assign q_raw   = ri[W_IN-1 -: B_BITS];
            assign ovf_pos = (!ri[W_IN-1]) && (&ri[W_IN-2 -: B_BITS-1]);
            assign ovf_neg = ( ri[W_IN-1]) && (~|ri[W_IN-2 -: B_BITS-1]);

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n)
                    q_out[i*B_BITS +: B_BITS] <= '0;
                else if (ovf_pos)
                    q_out[i*B_BITS +: B_BITS] <= {1'b0, {(B_BITS-1){1'b1}}};
                else if (ovf_neg)
                    q_out[i*B_BITS +: B_BITS] <= {1'b1, {(B_BITS-1){1'b0}}};
                else
                    q_out[i*B_BITS +: B_BITS] <= q_raw;
            end
        end
    endgenerate
endmodule
