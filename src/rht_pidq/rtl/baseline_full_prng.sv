// Baseline 2: Full-PRNG Multi-Lane 32-bit Galois LFSR Subtractive Dithering
// Allocates an independent 32-bit Galois LFSR + seed initialization register per lane (Section VI-A).

module galois_lfsr32 #(
    parameter logic [31:0] INIT_SEED = 32'hACE1_1234
)(
    input  logic        clk,
    input  logic        rst_n,
    input  logic        seed_load,
    input  logic [31:0] seed_in,
    output logic [31:0] state
);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= INIT_SEED;
        end else if (seed_load) begin
            state <= (seed_in == 32'd0) ? INIT_SEED : seed_in;
        end else begin
            if (state[0])
                state <= (state >> 1) ^ 32'h8020_0003;
            else
                state <= (state >> 1);
        end
    end
endmodule


module baseline_full_prng #(
    parameter int LANES  = 64,
    parameter int W_IN   = 16,
    parameter int B_BITS = 4
)(
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     seed_load,
    input  logic [31:0]              seed_bus,
    input  logic [LANES*W_IN-1:0]    x_in,
    output logic [LANES*B_BITS-1:0]  q_out
);
    genvar i;
    generate
        for (i = 0; i < LANES; i = i + 1) begin : gen_lfsr
            logic [31:0] lfsr_val;
            logic signed [W_IN-1:0] xi;
            logic signed [W_IN:0] dithered;
            logic [B_BITS-1:0] q_raw;
            logic ovf_pos, ovf_neg;

            assign xi = x_in[i*W_IN +: W_IN];

            galois_lfsr32 #(
                .INIT_SEED(32'hACE1_0001 ^ (i * 32'h9E37_79B9))
            ) u_lfsr (
                .clk      (clk),
                .rst_n    (rst_n),
                .seed_load(seed_load),
                .seed_in  (seed_bus ^ (i * 32'h9E37_79B9)),
                .state    (lfsr_val)
            );

            assign dithered = xi + ($signed(lfsr_val[31:16]) >>> B_BITS);
            assign q_raw    = dithered[W_IN-1 -: B_BITS];
            assign ovf_pos  = (!dithered[W_IN]) && (dithered[W_IN-1] == 1'b1);
            assign ovf_neg  = ( dithered[W_IN]) && (dithered[W_IN-1] == 1'b0);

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
