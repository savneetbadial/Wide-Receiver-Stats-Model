`timescale 1ns / 1ps



// Inputs are signed Q8.8, product uses Q16.16
module mac #(
    parameter int ACC_W = 40 // bits to prevent overflow
) (
    input  logic signed [15:0] a,
    input  logic signed [15:0] b,
    input  logic signed [ACC_W-1:0]  acc_in,
    output logic signed [ACC_W-1:0]  acc_out
);
    logic signed [31:0] product;

    always_comb begin
        product = a * b;
        acc_out = acc_in + {{(ACC_W-32){product[31]}}, product};
    end
endmodule


