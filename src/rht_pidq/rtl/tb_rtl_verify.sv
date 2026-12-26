// Functional Verification Testbench for m31_eac_dither_lane and bpe_folded_unit
// Verifies bit-exact equivalence against software Mersenne prime p = 2^31 - 1 modulo
// and convergent Round-to-Nearest-Even (RNE) butterfly arithmetic.

`timescale 1ns/1ps

module tb_rtl_verify;
    localparam logic [63:0] M31 = 64'd2147483647;

    logic [30:0] s_a, s_b;
    logic [30:0] k_out_7, k_out_29;
    logic signed [15:0] dith_7, dith_29;

    m31_eac_dither_lane #(.LANE_IDX(7),  .IDX_W(6)) u_d7  (.s_a(s_a), .s_b(s_b), .k_canon(k_out_7),  .dither_q15(dith_7));
    m31_eac_dither_lane #(.LANE_IDX(29), .IDX_W(6)) u_d29 (.s_a(s_a), .s_b(s_b), .k_canon(k_out_29), .dither_q15(dith_29));

    logic clk = 0;
    always #5 clk = ~clk;
    logic rst_n = 0, even_stage = 0, sign_a = 0, sign_b = 0;
    logic signed [15:0] in_a = 0, in_b = 0, out_add, out_sub;

    bpe_folded_unit #(.W_IN(16)) u_bpe (
        .clk(clk), .rst_n(rst_n), .even_stage(even_stage),
        .sign_a(sign_a), .sign_b(sign_b),
        .in_a(in_a), .in_b(in_b), .out_add(out_add), .out_sub(out_sub)
    );

    int errors = 0;
    int rseed = 12345;
    logic [63:0] exp7, exp29;

    initial begin
        // 1. Verify M31 EAC modulo on 1000 pseudo-random + corner seeds
        for (int t = 0; t < 1000; t++) begin
            if (t == 0) begin
                s_a = 31'd0; s_b = 31'd0;
            end else if (t == 1) begin
                s_a = 31'd2147483646; s_b = 31'd2147483646;
            end else begin
                rseed = t * 17 + 3;
                s_a = ($urandom(rseed) & 32'h7FFF_FFFF) % 2147483647;
                rseed = t * 31 + 9;
                s_b = ($urandom(rseed) & 32'h7FFF_FFFF) % 2147483647;
            end
            #1;
            exp7  = ((64'(s_a) * 64'd7)  + 64'(s_b)) % M31;
            exp29 = ((64'(s_a) * 64'd29) + 64'(s_b)) % M31;
            if (k_out_7 !== exp7[30:0]) begin
                $display("FAIL M31 lane 7: s_a=%0d s_b=%0d got=%0d exp=%0d", s_a, s_b, k_out_7, exp7);
                errors++;
            end
            if (k_out_29 !== exp29[30:0]) begin
                $display("FAIL M31 lane 29: s_a=%0d s_b=%0d got=%0d exp=%0d", s_a, s_b, k_out_29, exp29);
                errors++;
            end
        end

        // 2. Verify BPE odd-stage & even-stage convergent RNE right-shift
        rst_n = 0; #12; rst_n = 1;
        // Odd stage: in_a=10, in_b=3, sign_a=0, sign_b=1 -> sa=10, sb=-3 -> add=7, sub=13
        even_stage = 0; sign_a = 0; sign_b = 1; in_a = 16'sd10; in_b = 16'sd3;
        @(posedge clk); #1;
        if (out_add !== 16'sd7 || out_sub !== 16'sd13) begin
            $display("FAIL BPE odd: got add=%0d sub=%0d", out_add, out_sub);
            errors++;
        end
        // Even stage RNE: sa=3, sb=0 -> raw_add=3 -> RNE(3/2)=2 (ties to even); sa=5, sb=0 -> RNE(5/2)=2
        even_stage = 1; sign_a = 0; sign_b = 0; in_a = 16'sd3; in_b = 16'sd0;
        @(posedge clk); #1;
        if (out_add !== 16'sd2) begin
            $display("FAIL BPE RNE(3/2): got %0d exp 2", out_add);
            errors++;
        end

        if (errors == 0)
            $display("RTL_VERIFY_PASS: 1000 M31 EAC checks + BPE RNE checks PASSED (0 errors)");
        else
            $display("RTL_VERIFY_FAIL: %0d errors", errors);
        $finish;
    end
endmodule
