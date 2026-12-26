// Baseline 1: Deterministic Uniform Mid-Rise Quantizer with 2-bit Saturation Clamp (Det-INT)
// Unrotated, zero dither, minimal area lower bound (Section VI-A).

module baseline_det_int #(
    parameter int LANES  = 64,
    parameter int W_IN   = 16,
    parameter int B_BITS = 4
)(
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic [LANES*W_IN-1:0]    x_in,
    output logic [LANES*B_BITS-1:0]  q_out
);
    genvar i;
    generate
        for (i = 0; i < LANES; i = i + 1) begin : gen_det
            logic signed [W_IN-1:0] xi;
            logic [B_BITS-1:0] q_raw;
            logic ovf_pos, ovf_neg;

            assign xi      = x_in[i*W_IN +: W_IN];
            assign q_raw   = xi[W_IN-1 -: B_BITS];
            assign ovf_pos = (!xi[W_IN-1]) && (&xi[W_IN-2 -: B_BITS-1]);
            assign ovf_neg = ( xi[W_IN-1]) && (~|xi[W_IN-2 -: B_BITS-1]);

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
