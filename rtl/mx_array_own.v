// An array of your own (ARRAY = 3): the function of the other three in its plainest form, as a template. It passes every test as it is.
//
//     part  =  sum over i of  w[i][o] x x[j][i]               eight inputs i, four pixels j, eight outputs o: 256 products per clock
//
// The chip has 220 DSP slices. One multiplier per product is therefore too much, and here two of the four pixels do without: their products come from look-up
// tables. That fits, but it is no good use of the chip: `fixed` does the same work with a third of the look-up tables, `packed` twice the work with four bits.
// Now it is your turn. docs/16-make-it-yours.md tells what may change, which command compares every sum, and how GitHub makes a bitstream of it.
module mx_array_own #(parameter WA = 12) (
    input  wire          clk, rst,
    input  wire [1:0]    mode,                   // 0: weights of eight bits; 1: of four bits, two steps share a row
    // the weights arrive: input lbeat of row lrow, one byte per output
    input  wire [63:0]   ld,
    input  wire          lwe,
    input  wire [2:0]    lbeat,
    input  wire [WA-1:0] lrow,
    // a step: its row of weights is known seven clocks before its pixels
    input  wire [WA-1:0] wrow,
    input  wire          wodd,                   // mode 1: the step that uses the upper halves of the bytes
    input  wire [255:0]  x,                      // [64 j + 8 i +: 8]: pixel j, input i, a number from 0 to 255
    input  wire          valid, first, last,     // first and last step of a sum
    // the sums leave, four outputs of four pixels per clock
    output wire          pre,                    // one clock before phase 0
    output reg           run,
    output reg  [2:0]    phase,                  // 0: outputs 0 to 3; 1: outputs 4 to 7
    output wire [399:0]  a                       // [25 (4 j + c) +: 25]: pixel j, output 4 phase + c
);
    localparam STAGES = 5;                       // clocks from x to part. Other arithmetic, other number: sim/test_rtl.py then says what to write into y8mix/clocks.py

    // ------------------------------------------------------------------ clock 1: the pixels in a register of the array, and beside them the weights, from a memory per input
    reg  [255:0]  px;
    reg           we;                            // a register on the way in: the memories lie all over the chip
    reg  [2:0]    wb;
    reg  [WA-1:0] wt;
    reg  [63:0]   wd;
    reg  [WA-1:0] row [1:6];
    reg  [7:1]    odd;
    reg           four;                          // mode 1. The mode rests while a layer runs, so a copy may come a clock later
    reg  [511:0]  w;                             // [8 (8 i + o) +: 8]
    wire [511:0]  q;
    integer       k;
    genvar        n, h, i, j, o;
    generate
        for (n = 0; n < 8; n = n + 1) begin : in
            for (h = 0; h < 2; h = h + 1) begin : half
                mx_weights #(WA) u_weights (.clk(clk), .we(we && wb == n), .wa(wt), .wd(wd[32*h +: 32]), .ra(row[6]), .q(q[64*n + 32*h +: 32]));
            end
        end
    endgenerate
    always @(posedge clk) begin
        we <= lwe && !rst;
        wb <= lbeat;
        wt <= lrow;
        wd <= ld;
        px <= x;
        row[1] <= wrow;
        for (k = 2; k <= 6; k = k + 1) row[k] <= row[k-1];
        odd  <= {odd[6:1], wodd};
        four <= mode != 2'd0;
        for (k = 0; k < 64; k = k + 1)
            w[8*k +: 8] <= !four ? q[8*k +: 8] : odd[7] ? {{4{q[8*k + 7]}}, q[8*k + 4 +: 4]} : {{4{q[8*k + 3]}}, q[8*k +: 4]};
    end

    // ------------------------------------------------------------------ flags on their way beside the arithmetic
    reg [STAGES:1] v, f, e;                      // valid, first, last
    always @(posedge clk) begin
        v <= {v, valid};
        f <= {f, first};
        e <= {e, last && valid};
        if (rst) begin v <= 0; e <= 0; end
    end

    // ------------------------------------------------------------------ the arithmetic: this is the part to replace
    function [9:0] two(input [1:0] b, input [7:0] c);                            // 0, c, 2 c or 3 c
        two = {2'b0, b[0] ? c : 8'd0} + {1'b0, b[1] ? c : 8'd0, 1'b0};
    endfunction
    function signed [16:0] tables(input [7:0] b, input [7:0] c);                 // b x c without a multiplier, two bits of b at a time; bit 7 counts negative
        tables = ({7'b0, two(b[1:0], c)} + {5'b0, two(b[3:2], c), 2'b0}) + ({3'b0, two(b[5:4], c), 4'b0} + {1'b0, two(b[7:6], c), 6'b0}) - {1'b0, b[7] ? c : 8'd0, 8'b0};
    endfunction
    wire [799:0] sums;                           // [25 (8 j + o) +: 25]
    generate
        for (j = 0; j < 4; j = j + 1) begin : pixel
            for (o = 0; o < 8; o = o + 1) begin : output_
                wire [135:0]      p;             // clock 2: eight products
                for (i = 0; i < 8; i = i + 1) begin : product
                    wire signed [7:0]  b = w[8*(8*i + o) +: 8];
                    wire        [7:0]  c = px[64*j + 8*i +: 8];
                    reg  signed [16:0] y;
                    if (j < 2) begin : slice
                        always @(posedge clk) y <= b * $signed({1'b0, c});
                    end else begin : logic_
                        always @(posedge clk) y <= tables(b, c);
                    end
                    assign p[17*i +: 17] = y;
                end
                reg signed [17:0] a0, a1, a2, a3;                                // clocks 3, 4 and 5: their sum
                reg signed [18:0] b0, b1;
                reg signed [19:0] part;
                reg signed [24:0] sum;                                           // and the sum over all steps
                always @(posedge clk) begin
                    a0   <= $signed(p[0  +: 17]) + $signed(p[17  +: 17]);
                    a1   <= $signed(p[34 +: 17]) + $signed(p[51  +: 17]);
                    a2   <= $signed(p[68 +: 17]) + $signed(p[85  +: 17]);
                    a3   <= $signed(p[102 +: 17]) + $signed(p[119 +: 17]);
                    b0   <= a0 + a1;
                    b1   <= a2 + a3;
                    part <= b0 + b1;
                    if (v[STAGES]) sum <= part + (f[STAGES] ? 25'sd0 : sum);
                end
                assign sums[25*(8*j + o) +: 25] = sum;
            end
        end
    endgenerate

    // ------------------------------------------------------------------ four outputs per clock leave. The next sum begins at once, so outputs 4 to 7 wait in a register
    assign pre = e[STAGES];
    always @(posedge clk) begin
        run   <= !rst && (pre || (run && phase == 3'd0));
        phase <= pre ? 3'd0 : phase + 3'd1;
    end
    generate
        for (j = 0; j < 4; j = j + 1) begin : away
            reg [99:0] late;
            always @(posedge clk) late <= sums[200*j + 100 +: 100];
            assign a[100*j +: 100] = phase[0] ? late : sums[200*j +: 100];
        end
    endgenerate
endmodule
