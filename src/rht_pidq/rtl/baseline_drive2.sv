// Baseline 3: DRIVE-2 Cascaded Two-Stage RHT with Ping-Pong Staging Buffers

module baseline_drive2 #(
    parameter int LANES  = 64,
    parameter int W_IN   = 16,
    parameter int B_BITS = 4
)(
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     even_stage,
    input  logic [LANES-1:0]         signs_s1,
    input  logic [LANES-1:0]         signs_s2,
    input  logic [LANES*W_IN-1:0]    x_in,
    output logic [LANES*B_BITS-1:0]  q_out
);
    logic [LANES*W_IN-1:0] stage1_out;
    logic [LANES*W_IN-1:0] ping_buf;
    logic [LANES*W_IN-1:0] pong_buf;
    logic [LANES*W_IN-1:0] stage2_out;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ping_buf <= '0;
            pong_buf <= '0;
        end else begin
            ping_buf <= stage1_out;
            pong_buf <= ping_buf;
        end
    end

    genvar i;
    generate
        for (i = 0; i < LANES / 2; i = i + 1) begin : gen_stage
            bpe_folded_unit #(.W_IN(W_IN)) u_bpe1 (
                .clk       (clk),
                .rst_n     (rst_n),
                .even_stage(even_stage),
                .sign_a    (signs_s1[2*i]),
                .sign_b    (signs_s1[2*i+1]),
                .in_a      (x_in[(2*i)*W_IN +: W_IN]),
                .in_b      (x_in[(2*i+1)*W_IN +: W_IN]),
                .out_add   (stage1_out[(2*i)*W_IN +: W_IN]),
                .out_sub   (stage1_out[(2*i+1)*W_IN +: W_IN])
            );

            bpe_folded_unit #(.W_IN(W_IN)) u_bpe2 (
                .clk       (clk),
                .rst_n     (rst_n),
                .even_stage(even_stage),
                .sign_a    (signs_s2[2*i]),
                .sign_b    (signs_s2[2*i+1]),
                .in_a      (pong_buf[(2*i)*W_IN +: W_IN]),
                .in_b      (pong_buf[(2*i+1)*W_IN +: W_IN]),
                .out_add   (stage2_out[(2*i)*W_IN +: W_IN]),
                .out_sub   (stage2_out[(2*i+1)*W_IN +: W_IN])
            );
        end

        for (i = 0; i < LANES; i = i + 1) begin : gen_q
            logic [W_IN-1:0] s2_i;
            assign s2_i = stage2_out[i*W_IN +: W_IN];
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n)
                    q_out[i*B_BITS +: B_BITS] <= '0;
                else
                    q_out[i*B_BITS +: B_BITS] <= s2_i[W_IN-1 -: B_BITS];
            end
        end
    endgenerate
endmodule
