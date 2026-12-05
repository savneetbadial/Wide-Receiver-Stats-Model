`timescale 1ns / 1ps


// ReLU for signed Q8.8 values
module relu (
    input  logic signed [15:0] value_in,
    output logic signed [15:0] value_out
);
    always_comb begin
        value_out = value_in[15] ? 16'sd0 : value_in;
    end
endmodule
