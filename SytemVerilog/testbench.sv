`timescale 1ns / 1ps

// Testbench for mlp (13 -> 128 -> 64 -> 32 -> 1, 12,161 parameters) with trained weights
// Test: one 2025 receiver game (actual receiving yards = 72).
// using w1..w4.mem and b1..b4.mem
// predicts Q8.8 value 11528 = 45.03 yards for this input
// same over all 2025 games gives MAE = 22.91 yards.
// One inference takes 11,936 MAC cycles which is about 119.4 us at a 10 ns clock.

module testbench;
    logic  clk = 1'b0;
    logic  rst_n = 1'b0;
    logic   start = 1'b0;
    logic signed [13*16-1:0] features_q8_8 = '0;
    logic busy;
    logic done;
    logic signed [15:0]  predicted_yards_q8_8;

    localparam logic signed [15:0] EXPECTED_Q8_8 = 16'sd11528;

    always #5 clk = ~clk;

    mlp #(
        .INPUTS(13), .H1(128), .H2(64), .H3(32), .ACC_W(40),
        .LOAD_MEM(1'b1)            // load trained weights from the .mem files
    ) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .features_q8_8(features_q8_8),
        .busy(busy), .done(done),
        .predicted_yards_q8_8(predicted_yards_q8_8)
    );

    initial begin
        $display("Starting WR MLP testbench with trained weights (13-128-64-32-1)");

        repeat (4) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // features in Q8.8, feature j at bits [j*16 +: 16]
        features_q8_8[0*16 +: 16] = 16'shfeff;  // home
        features_q8_8[1*16 +: 16] = 16'sh002d;  // targets_avg3
        features_q8_8[2*16 +: 16] = 16'sh001a;  // rec_avg3
        features_q8_8[3*16 +: 16] = 16'sh0067;  // yds_avg3
        features_q8_8[4*16 +: 16] = 16'shff3d;  // td_avg3
        features_q8_8[5*16 +: 16] = 16'sh004f;  // targets_avg8
        features_q8_8[6*16 +: 16] = 16'sh00a9;  // rec_avg8
        features_q8_8[7*16 +: 16] = 16'sh006f;  // yds_avg8
        features_q8_8[8*16 +: 16] = 16'sh0159;  // yac_avg8
        features_q8_8[9*16 +: 16] = 16'shff57;  // team_pass_att_avg3
        features_q8_8[10*16 +: 16] = 16'shff5c;  // opp_wr_yds_allowed_avg5
        features_q8_8[11*16 +: 16] = 16'shff7b;  // opp_pass_def_rank
        features_q8_8[12*16 +: 16] = 16'sh0254;  // games_played_career

        start = 1'b1;
        @(posedge clk);
        start = 1'b0;

        wait (done == 1'b1);
        #1;
        $display("output_q8.8=%0d  output_yards=%f  (expected %0d)",
                 predicted_yards_q8_8,
                 ($signed(predicted_yards_q8_8)) / 256.0,
                 EXPECTED_Q8_8);

        if (predicted_yards_q8_8 !== EXPECTED_Q8_8)
            $error("Mismatch: got %0d, expected %0d", predicted_yards_q8_8, EXPECTED_Q8_8);
        else
            $display("PASS: hardware output matches the Python fixed-point model");

        repeat (3) @(posedge clk);
        $display("TESTBENCH FINISHED");
        $finish;
    end

    initial begin
        #500000;   // 500 us, well above the ~119.4 us inference time
        $fatal(1, "Timeout waiting for MLP completion");
    end
endmodule
