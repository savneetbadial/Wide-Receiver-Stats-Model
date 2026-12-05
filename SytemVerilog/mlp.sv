`timescale 1ns / 1ps


// 13 -> 128 -> 64 -> 32 -> 1 (12,161 parameters, 11,936 MAC cycles)
// 3 hidden layers
// Weight flattening order is [output_neuron * input_count + input_index]

module mlp #(
    parameter int INPUTS = 13,
    parameter int H1 = 128,
    parameter int H2 = 64,
    parameter int H3  = 32,
    parameter int ACC_W  = 40,
    parameter bit LOAD_MEM = 1'b1
) (
    input  logic clk,
    input  logic rst_n,
    input  logic start,
    input  logic signed [13*16-1:0]  features_q8_8,
    output logic busy,
    output logic done,
    output logic signed [15:0]  predicted_yards_q8_8
);
    typedef enum logic [2:0] {
        S_IDLE,
        S_LAYER1,
        S_LAYER2,
        S_LAYER3,
        S_OUTPUT,
        S_DONE
    } state_t;

    state_t state;

    // Flattened parameters Index = neuron * fan_in + input_index
    logic signed [15:0] w1 [0:(H1*INPUTS)-1];
    logic signed [15:0] b1 [0:H1-1];
    logic signed [15:0] w2 [0:(H2*H1)-1];
    logic signed [15:0] b2 [0:H2-1];
    logic signed [15:0] w3 [0:(H3*H2)-1];
    logic signed [15:0] b3 [0:H3-1];
    logic signed [15:0] w4 [0:H3-1];
    logic signed [15:0] b4 [0:0];

    logic signed [15:0] input_vec [0:INPUTS-1];
    logic signed [15:0] act1 [0:H1-1];
    logic signed [15:0] act2 [0:H2-1];
    logic signed [15:0] act3 [0:H3-1];

    logic [7:0] neuron_idx;
    logic [7:0] input_idx;
    logic [7:0] fan_in;
    logic [7:0] fan_out;

    logic signed [15:0] x_cur;
    logic signed [15:0]  weight_cur;
    logic signed [15:0]  bias_cur;
    logic signed [ACC_W-1:0] accumulator;
    logic signed [ACC_W-1:0] mac_result;
    logic signed [ACC_W-1:0] sum_with_bias;
    logic signed [15:0] quantized_value;
    logic signed [15:0] activated_value;

    mac #(.ACC_W(ACC_W)) mac_i (
        .a(x_cur),
        .b(weight_cur),
        .acc_in(accumulator),
        .acc_out(mac_result)
    );

    relu relu_i (
        .value_in(quantized_value),
        .value_out(activated_value)
    );

    always_comb begin
        x_cur  = 16'sd0;
        weight_cur = 16'sd0;
        bias_cur = 16'sd0;
        fan_in = 8'd0;
        fan_out = 8'd0;

        case (state)
            S_LAYER1: begin
                x_cur = input_vec[input_idx];
                weight_cur = w1[(neuron_idx * INPUTS) + input_idx];
                bias_cur = b1[neuron_idx];
                fan_in  = INPUTS[7:0];
                fan_out  = H1[7:0];
            end
            S_LAYER2: begin
                x_cur = act1[input_idx];
                weight_cur = w2[(neuron_idx * H1) + input_idx];
                bias_cur = b2[neuron_idx];
                fan_in  = H1[7:0];
                fan_out = H2[7:0];
            end
            S_LAYER3: begin
                x_cur = act2[input_idx];
                weight_cur = w3[(neuron_idx * H2) + input_idx];
                bias_cur   = b3[neuron_idx];
                fan_in = H2[7:0];
                fan_out  = H3[7:0];
            end
            S_OUTPUT: begin
                x_cur = act3[input_idx];
                weight_cur = w4[input_idx];
                bias_cur  = b4[0];
                fan_in  = H3[7:0];
                fan_out = 8'd1;
            end
            default: begin end
        endcase
    end

    // Bias is Q8.8 and accumulator is Q16.16, so shift bias left by 8
    always_comb begin
        sum_with_bias = mac_result + ({{(ACC_W-16){bias_cur[15]}}, bias_cur} <<< 8);
        quantized_value = sum_with_bias >>> 8;
    end

    integer i, j;
    initial begin
        for (i = 0; i < H1*INPUTS; i = i + 1) w1[i] = 16'sd0;
        for (i = 0; i < H1;  i = i + 1) b1[i] = 16'sd0;
        for (i = 0; i < H2*H1;  i = i + 1) w2[i] = 16'sd0;
        for (i = 0; i < H2;   i = i + 1) b2[i] = 16'sd0;
        for (i = 0; i < H3*H2;   i = i + 1) w3[i] = 16'sd0;
        for (i = 0; i < H3;  i = i + 1) b3[i] = 16'sd0;
        for (i = 0; i < H3;  i = i + 1) w4[i] = 16'sd0;
        b4[0] = 16'sd0;

        if (LOAD_MEM) begin
            $readmemh("w1.mem", w1);
            $readmemh("b1.mem", b1);
            $readmemh("w2.mem", w2);
            $readmemh("b2.mem", b2);
            $readmemh("w3.mem", w3);
            $readmemh("b3.mem", b3);
            $readmemh("w4.mem", w4);
            $readmemh("b4.mem", b4);
        end
    end

    // Synchronous reset 
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state  <= S_IDLE;
            neuron_idx  <= 8'd0;
            input_idx <= 8'd0;
            accumulator  <= '0;
            busy  <= 1'b0;
            done   <= 1'b0;
            predicted_yards_q8_8 <= 16'sd0;

            for (j = 0; j < INPUTS; j = j + 1) input_vec[j] <= 16'sd0;
            for (j = 0; j < H1;   j = j + 1) act1[j]   <= 16'sd0;
            for (j = 0; j < H2;  j = j + 1) act2[j]  <= 16'sd0;
            for (j = 0; j < H3;   j = j + 1) act3[j]   <= 16'sd0;
        end else begin
            done <= 1'b0;

            case (state)
                S_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        for (j = 0; j < INPUTS; j = j + 1) begin
                            input_vec[j] <= features_q8_8[j*16 +: 16];
                        end
                        neuron_idx  <= 8'd0;
                        input_idx   <= 8'd0;
                        accumulator <= '0;
                        busy  <= 1'b1;
                        state  <= S_LAYER1;
                    end
                end

                S_LAYER1, S_LAYER2, S_LAYER3, S_OUTPUT: begin
                    if (input_idx == fan_in - 8'd1) begin
                        if (state == S_OUTPUT) begin
                            predicted_yards_q8_8 <= quantized_value;
                        end else begin
                            case (state)
                                S_LAYER1: act1[neuron_idx] <= activated_value;
                                S_LAYER2: act2[neuron_idx] <= activated_value;
                                S_LAYER3: act3[neuron_idx] <= activated_value;
                                default: begin end
                            endcase
                        end

                        input_idx   <= 8'd0;
                        accumulator <= '0;

                        if (neuron_idx == fan_out - 8'd1) begin
                            neuron_idx <= 8'd0;
                            case (state)
                                S_LAYER1: state <= S_LAYER2;
                                S_LAYER2: state <= S_LAYER3;
                                S_LAYER3: state <= S_OUTPUT;
                                S_OUTPUT: state <= S_DONE;
                                default:  state <= S_IDLE;
                            endcase
                        end else begin
                            neuron_idx <= neuron_idx + 8'd1;
                        end
                    end else begin
                        accumulator <= mac_result;
                        input_idx   <= input_idx + 8'd1;
                    end
                end

                S_DONE: begin
                    busy  <= 1'b0;
                    done  <= 1'b1;
                    state <= S_IDLE;
                end

                default: begin
                    state <= S_IDLE;
                    busy  <= 1'b0;
                end
            endcase
        end
    end
endmodule