// An array of your own (ARRAY = 3). What the three arrays compute, written down in the plainest way: a template that already passes every test.
//
//     part[j][o]  =  sum over i of  w[i][o] x x[j][i]         eight inputs i, four pixels j, eight outputs o: 256 products per clock
//
// Three pixels use DSP slices, one multiplier per product; the chip has 220 of them, so the fourth pixel has to do with look-up tables. That fits, but it is no
// good use of the chip: `packed` does the same work with 128 slices, and twice the work with four bits. Now it is your turn. docs/16-make-it-yours.md tells
// what may change, which command compares every sum, and how GitHub makes a bitstream of it.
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
    localparam STAGES = 1;                       // clocks from w and x to part. With registers inside your arithmetic: more, and WAY in y8mix/clocks.py grows with them

    // ------------------------------------------------------------------ weights: a memory per input; w stands beside the pixels of its step
    reg  [WA-1:0] row [1:5];
    reg  [6:1]    odd;
    reg  [511:0]  w;                             // [8 (8 i + o) +: 8]
    wire [511:0]  q;
    integer       k;
    genvar        n, h, j, o;
    generate
        for (n = 0; n < 8; n = n + 1) begin : in
            for (h = 0; h < 2; h = h + 1) begin : half
                mx_weights #(WA) u_weights (.clk(clk), .we(lwe && !rst && lbeat == n), .wa(lrow), .wd(ld[32*h +: 32]), .ra(row[5]), .q(q[64*n + 32*h +: 32]));
            end
        end
    endgenerate
    always @(posedge clk) begin
        row[1] <= wrow;
        for (k = 2; k <= 5; k = k + 1) row[k] <= row[k-1];
        odd <= {odd[5:1], wodd};
        for (k = 0; k < 64; k = k + 1)
            w[8*k +: 8] <= mode == 2'd0 ? q[8*k +: 8] : odd[6] ? {{4{q[8*k + 7]}}, q[8*k + 4 +: 4]} : {{4{q[8*k + 3]}}, q[8*k +: 4]};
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
    function signed [16:0] tables(input signed [7:0] b, input [7:0] c);          // b x c without a multiplier: an addition per bit of the weight
        integer n;
        begin
            tables = b[7] ? -$signed({2'b0, c, 7'b0}) : 17'sd0;
            for (n = 0; n < 7; n = n + 1) if (b[n]) tables = tables + $signed({9'b0, c} << n);
        end
    endfunction
    wire [799:0] sums;                           // [25 (8 j + o) +: 25]
    generate
        for (j = 0; j < 4; j = j + 1) begin : pixel
            for (o = 0; o < 8; o = o + 1) begin : output_
                reg signed [18:0] t, part;
                reg signed [24:0] sum;
                integer           i;
                always @(posedge clk) begin
                    t = 0;
                    for (i = 0; i < 8; i = i + 1)
                        if (j < 3) t = t + $signed(w[8*(8*i + o) +: 8]) * $signed({1'b0, x[64*j + 8*i +: 8]});
                        else       t = t + tables(w[8*(8*i + o) +: 8], x[64*j + 8*i +: 8]);
                    part <= t;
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
