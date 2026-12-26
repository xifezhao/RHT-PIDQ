// Synthesizable SystemVerilog RTL for RHT-PIDQ Encoder (Section IV Architecture)
// Strictly faithful to Section IV-B/C/D:
//   1) Centralized O(1) 62-bit seed register (reg_sa, reg_sb) shared across all lanes.
//   2) Combinational constant-index M31 EAC dither lane: K_i = (s_a * LANE_IDX + s_b) mod (2^31 - 1)
//      with ZERO per-lane state flip-flops (Section IV-C Remark).
//   3) Folded single-stage BPE bank (K_fold = 2 -> LANES/4 BPEs processing LANES/2 coords/cycle)
//      with fused Rademacher sign XOR and alternating convergent RNE right-shift (>> 1).
//   4) Symmetric mid-rise quantizer with 2-bit fast saturation clamp.

module m31_eac_dither_lane #(
    parameter int LANE_IDX = 0,
    parameter int IDX_W    = 6
)(
    input  logic [30:0]        s_a,
    input  logic [30:0]        s_b,
    output logic [30:0]        k_canon,
    output logic signed [15:0] dither_q15
);
    // Hardwired constant-index product: s_a * LANE_IDX (synthesizes to sparse shift-adds)
    // and M31 End-Around Carry (EAC) modulo reduction: purely combinational (0 FFs).
    localparam logic [IDX_W-1:0] C_IDX = LANE_IDX[IDX_W-1:0];

    logic [30+IDX_W:0] sum_unreduced;
    logic [30:0]       a_l;
    logic [IDX_W:0]    a_h;
    logic [31:0]       eac_sum;
    logic [30:0]       k_raw;
    logic signed [31:0] j_centered;

    assign sum_unreduced = (s_a * C_IDX) + {{IDX_W{1'b0}}, s_b};
    assign a_l           = sum_unreduced[30:0];
    assign a_h           = sum_unreduced[30+IDX_W:31];
    assign eac_sum       = {1'b0, a_l} + {{(31-IDX_W){1'b0}}, a_h};
    assign k_raw         = eac_sum[30:0] + {30'b0, eac_sum[31]};
    assign k_canon       = (&k_raw) ? 31'd0 : k_raw;

    // Center J_i = K_i - (2^30 - 1) and truncate via >> 15 (division-free shift scaling)
    assign j_centered    = $signed({1'b0, k_canon}) - 32'sd1073741823;
    assign dither_q15    = j_centered[30:15];
endmodule


module bpe_folded_unit #(
    parameter int W_IN = 16
)(
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    even_stage,
    input  logic                    sign_a,
    input  logic                    sign_b,
    input  logic signed [W_IN-1:0]  in_a,
    input  logic signed [W_IN-1:0]  in_b,
    output logic signed [W_IN-1:0]  out_add,
    output logic signed [W_IN-1:0]  out_sub
);
    logic signed [W_IN:0] sa, sb, raw_add, raw_sub;

    assign sa      = sign_a ? -$signed(in_a) : $signed(in_a);
    assign sb      = sign_b ? -$signed(in_b) : $signed(in_b);
    assign raw_add = sa + sb;
    assign raw_sub = sa - sb;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_add <= '0;
            out_sub <= '0;
        end else if (even_stage) begin
            out_add <= raw_add[W_IN:1] + (raw_add[0] & raw_add[1]);
            out_sub <= raw_sub[W_IN:1] + (raw_sub[0] & raw_sub[1]);
        end else begin
            out_add <= raw_add[W_IN-1:0];
            out_sub <= raw_sub[W_IN-1:0];
        end
    end
endmodule


module rht_pidq_encoder #(
    parameter int LANES  = 64,
    parameter int K_FOLD = 2,
    parameter int W_IN   = 16,
    parameter int B_BITS = 4
)(
    input  logic                               clk,
    input  logic                               rst_n,
    input  logic                               even_stage,
    input  logic [30:0]                        seed_a_in,
    input  logic [30:0]                        seed_b_in,
    input  logic [(LANES/K_FOLD)-1:0]          rademacher_signs,
    input  logic [(LANES/K_FOLD)*W_IN-1:0]     x_in,
    output logic [(LANES/K_FOLD)*B_BITS-1:0]   q_out,
    output logic [(LANES/K_FOLD)-1:0]          ovf_out
);
    localparam int ACTIVE_LANES = LANES / K_FOLD;

    // O(1) centralized seed register bank (62 FFs total, independent of vector dimension d)
    logic [30:0] reg_sa, reg_sb;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            reg_sa <= 31'd1;
            reg_sb <= 31'd1;
        end else begin
            reg_sa <= seed_a_in;
            reg_sb <= seed_b_in;
        end
    end

    logic [ACTIVE_LANES*W_IN-1:0] rot_out;

    genvar i;
    generate
        // Folded BPE bank (ACTIVE_LANES/2 = LANES/(2*K_FOLD) butterfly units)
        for (i = 0; i < ACTIVE_LANES / 2; i = i + 1) begin : gen_bpe
            bpe_folded_unit #(.W_IN(W_IN)) u_bpe (
                .clk       (clk),
                .rst_n     (rst_n),
                .even_stage(even_stage),
                .sign_a    (rademacher_signs[2*i]),
                .sign_b    (rademacher_signs[2*i+1]),
                .in_a      (x_in[(2*i)*W_IN +: W_IN]),
                .in_b      (x_in[(2*i+1)*W_IN +: W_IN]),
                .out_add   (rot_out[(2*i)*W_IN +: W_IN]),
                .out_sub   (rot_out[(2*i+1)*W_IN +: W_IN])
            );
        end

        // Combinational M31 dither + mid-rise quantizer + 2-bit saturation clamp
        for (i = 0; i < ACTIVE_LANES; i = i + 1) begin : gen_lane
            logic [30:0] k_unused;
            logic signed [15:0] dither_i;
            logic signed [W_IN-1:0] rot_i;
            logic signed [W_IN:0] dithered;
            logic [B_BITS-1:0] q_raw;
            logic ovf_pos, ovf_neg;

            m31_eac_dither_lane #(.LANE_IDX(i), .IDX_W(6)) u_dith (
                .s_a       (reg_sa),
                .s_b       (reg_sb),
                .k_canon   (k_unused),
                .dither_q15(dither_i)
            );

            assign rot_i    = rot_out[i*W_IN +: W_IN];
            assign dithered = rot_i + (dither_i >>> B_BITS);
            assign q_raw    = dithered[W_IN-1 -: B_BITS];
            assign ovf_pos  = (!dithered[W_IN]) && (dithered[W_IN-1] == 1'b1);
            assign ovf_neg  = ( dithered[W_IN]) && (dithered[W_IN-1] == 1'b0);

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    q_out[i*B_BITS +: B_BITS] <= '0;
                    ovf_out[i] <= 1'b0;
                end else if (ovf_pos) begin
                    q_out[i*B_BITS +: B_BITS] <= {1'b0, {(B_BITS-1){1'b1}}};
                    ovf_out[i] <= 1'b1;
                end else if (ovf_neg) begin
                    q_out[i*B_BITS +: B_BITS] <= {1'b1, {(B_BITS-1){1'b0}}};
                    ovf_out[i] <= 1'b1;
                end else begin
                    q_out[i*B_BITS +: B_BITS] <= q_raw;
                    ovf_out[i] <= 1'b0;
                end
            end
        end
    endgenerate
endmodule
