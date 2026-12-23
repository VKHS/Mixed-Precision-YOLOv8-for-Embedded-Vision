// From the eight banks to the operands: four pixels, eight channels each. Two clocks behind the memory; masks and zero points in the third.
//
// x[64 j + 8 i +: 8]: channel i of pixel j. Four-bit values stand in the lower half of their byte. For the packed multipliers (pair = 1) the second pixel
// of a pair stands in the upper half: there it is already at bit 20 of the multiplier.
module mx_window (
    input  wire          clk,
    input  wire [511:0]  q,                      // valid one clock behind sel
    input  wire [2:0]    lo,                     // bank of the first pixel
    input  wire          wide,                   // pixels two columns apart
    input  wire          half, four, pair,
    input  wire [3:0]    out,
    input  wire [7:0]    zero,
    output reg  [255:0]  raw,                    // two clocks behind lo
    output reg  [255:0]  x                       // four clocks behind lo
);
    genvar i, j;
    reg       h1, h2;
    reg [3:0] o1, o2, o3;
    always @(posedge clk) begin
        h1 <= half;  h2 <= h1;
        o1 <= out;   o2 <= o1;  o3 <= o2;
    end
    generate
        for (j = 0; j < 4; j = j + 1) begin : pixel
            reg  [2:0]  sel;
            always @(posedge clk) begin
                sel <= lo + (wide ? 2 * j : j);
                raw[64*j +: 64] <= q[64*sel +: 64];
            end
            wire high = pair && j % 2 == 1;
            for (i = 0; i < 8; i = i + 1) begin : channel
                wire [7:0] b = raw[64*j + 8*i +: 8];
                wire [3:0] n = h2 ? raw[64*j + 32 + 4*i +: 4] : raw[64*j + 4*i +: 4];
                reg  [7:0] f;
                always @(posedge clk) begin
                    f <= !four ? b : high ? {n, 4'd0} : {4'd0, n};
                    x[64*j + 8*i +: 8] <= !o3[j] ? f : high ? {zero[3:0], 4'd0} : zero;
                end
            end
        end
    endgenerate
endmodule
