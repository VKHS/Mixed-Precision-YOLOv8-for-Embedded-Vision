// The same place in the pipeline, without a single multiplier: every *bit* of the weights has an adder tree of its own.
//
//     sum of w x  =  - 2^(W-1) (sum of the x whose weight has bit W-1)  + ... +  2 (... bit 1)  +  (... bit 0)
//
// A row of the weights has 64 bits per input. Each of the 64 columns of bits selects, for each of the four pixels, among eight inputs, and a tree of adders sums
// them up. The inputs go to the trees in pairs, together with the sum of the pair: two bits of the weights then choose 0, a, b or a + b, and the first of the
// three rows of adders exists once per pixel instead of 64 times. Behind the trees two, four or eight neighbouring columns are put together, so the same 64
// columns are
//
//     mode 0: 8 weights of eight bits    mode 2: 16 of four bits    mode 3: 32 of two bits
//
// and the inputs may have eight bits in every mode.
//
// "keep" marks copies of one register for loads that lie far apart. It stands twice, because Yosys looks for it at the process and Vivado at the register;
// without it the synthesis would find that the copies are equal, and leave one.
module mx_array_lut #(parameter WA = 12) (
    input  wire          clk, rst,
    input  wire [1:0]    mode,
    input  wire [63:0]   ld,
    input  wire          lwe,
    input  wire [2:0]    lbeat,
    input  wire [WA-1:0] lrow,
    input  wire [WA-1:0] wrow,
    input  wire          wodd,                   // not used: a row holds one step
    input  wire [255:0]  x,
    input  wire          valid, first, last,
    output wire          pre,
    output reg           run,
    output reg  [2:0]    phase,
    output reg  [399:0]  a
);
    genvar i, j, n, s;
    integer k;
    reg          we;
    reg [2:0]    wb;
    reg [WA-1:0] wt;
    reg [63:0]   wd;
    always @(posedge clk) begin we <= lwe && !rst; wb <= lbeat; wt <= lrow; wd <= ld; end

    // ------------------------------------------------------------------ weights: all inputs at once
    reg  [WA-1:0] wa [1:4];
    always @(posedge clk) begin
        wa[1] <= wrow;
        for (k = 2; k <= 4; k = k + 1) wa[k] <= wa[k-1];
    end
    wire [511:0] w;                              // [64 n + i]: input i, column n
    generate
        for (i = 0; i < 8; i = i + 1) begin : input_
            (* keep *) reg [WA-1:0] ra;
            (* keep *) always @(posedge clk) ra <= wa[4];
            wire [63:0] q;
            mx_weights #(WA) u_low  (.clk(clk), .we(we && wb == i), .wa(wt), .wd(wd[31:0]),  .ra(ra), .q(q[31:0]));
            mx_weights #(WA) u_high (.clk(clk), .we(we && wb == i), .wa(wt), .wd(wd[63:32]), .ra(ra), .q(q[63:32]));
            reg [63:0] r;                        // one more register follows in every tree
            always @(posedge clk) r <= q;
            for (n = 0; n < 64; n = n + 1) begin : turn
                assign w[8*n + i] = r[n];
            end
        end
    endgenerate

    // ------------------------------------------------------------------ trees: 64 columns x 4 pixels
    wire [4*64*11-1:0] t;
    generate
        for (j = 0; j < 4; j = j + 1) begin : pixel
            for (s = 0; s < 4; s = s + 1) begin : block                    // a copy of the pixel and of its four sums of pairs for sixteen columns
                (* keep *) reg [63:0] c;
                (* keep *) reg [35:0] p;
                (* keep *) always @(posedge clk) begin
                    c <= x[64*j +: 64];
                    for (k = 0; k < 4; k = k + 1) p[9*k +: 9] <= x[64*j + 16*k +: 8] + x[64*j + 16*k + 8 +: 8];
                end
                for (n = 16 * s; n < 16 * s + 16; n = n + 1) begin : column
                    mx_tree u_tree (.clk(clk), .x(c), .p(p), .w(w[8*n +: 8]), .y(t[(64*j + n)*11 +: 11]));
                end
            end
        end
    endgenerate

    // ------------------------------------------------------------------ columns put together. Byte o of a row holds output o and, in its upper bits, o + 8 ...
    // valid x | copy 1 | tree 2, 3 | pairs 4 | nibbles 5 | bytes 6
    reg [6:1] e;
    reg [1:0] kind;                              // the mode rests while a layer runs: copies of it may come a clock later
    always @(posedge clk) begin
        kind <= mode;
        e    <= {e[5:1], last && valid};
        if (rst) e <= 0;
    end
    wire [4*32*22-1:0] sums;                     // [j][output]; outputs 0 to 7 have three more bits
    wire [4*8*3-1:0]   over;
    generate
        for (j = 0; j < 4; j = j + 1) begin : merge
            (* keep *) reg [5:1] v, f;           // the flags once per pixel, close to its adders
            (* keep *) always @(posedge clk) begin
                v <= {v[4:1], valid && !rst};
                f <= {f[4:1], first};
            end
            for (n = 0; n < 8; n = n + 1) begin : byte_
                (* keep *) reg [1:0] mode_;
                (* keep *) always @(posedge clk) mode_ <= mode;
                reg  signed [13:0] d [0:3];      // two bits each
                reg  signed [15:0] h [0:1];      // four bits
                reg  signed [19:0] g;            // eight bits
                for (s = 0; s < 4; s = s + 1) begin : two
                    wire [10:0] p0 = t[(64*j + 8*n + 2*s)*11 +: 11], p1 = t[(64*j + 8*n + 2*s + 1)*11 +: 11];
                    wire minus = mode_ == 2'd3 || (mode_ == 2'd2 && s % 2 == 1) || s == 3;   // the highest bit of a weight counts negative
                    always @(posedge clk) d[s] <= $signed({3'b0, p0}) + ($signed({2'b0, p1, 1'b0}) ^ {14{minus}}) + $signed({13'b0, minus});
                    // the sum of this output: bytes in place 0, nibbles in places 0 and 1, pairs in all four. Places that a mode does not use may add what they like
                    wire signed [19:0] pair = {{6{d[s][13]}}, d[s]}, nibble = {{4{h[s%2][15]}}, h[s%2]};
                    wire signed [19:0] add_ = mode_ == 2'd3 || s > 1 ? pair : mode_ == 2'd2 || s > 0 ? nibble : g;
                    localparam B = s == 0 ? 25 : s == 1 ? 22 : 20;     // 1,152 products with 127, 7 and 1
                    reg  signed [B-1:0] acc;
                    (* keep *) reg add, load;
                    (* keep *) always @(posedge clk) begin
                        add  <= mode_ == 2'd3 ? v[3] : mode_ == 2'd2 ? v[4] : v[5];
                        load <= mode_ == 2'd3 ? f[3] : mode_ == 2'd2 ? f[4] : f[5];
                    end
                    always @(posedge clk) begin
                        if (add) acc <= $signed({{(B-19){add_[19]}}, add_[18:0]}) + $signed(acc & {B{!load}});
                    end
                    wire signed [24:0] wide = acc;
                    assign sums[(32*j + 8*s + n)*22 +: 22] = wide[21:0];
                    if (s == 0) begin : tall
                        assign over[(8*j + n)*3 +: 3] = wide[24:22];
                    end
                end
                always @(posedge clk) begin
                    h[0] <= $signed({{2{d[0][13]}}, d[0]}) + $signed({d[1], 2'b0});
                    h[1] <= $signed({{2{d[2][13]}}, d[2]}) + $signed({d[3], 2'b0});
                    g    <= $signed({{4{h[0][15]}}, h[0]}) + $signed({h[1], 4'b0});
                end
            end
        end
    endgenerate

    // ------------------------------------------------------------------ four outputs per clock; the first four leave at once, the others wait
    assign pre = kind == 2'd3 ? e[4] : kind == 2'd2 ? e[5] : e[6];
    wire [2:0] top = kind == 2'd3 ? 3'd7 : kind == 2'd2 ? 3'd3 : 3'd1;
    reg  [4*32*22-1:0] hold;
    reg  [4*8*3-1:0]   hover;
    always @(posedge clk) begin
        if (pre) begin
            run   <= 1'b1;
            phase <= 3'd0;
        end else if (run) begin
            phase <= phase + 3'd1;
            if (phase == top) run <= 1'b0;
        end
        if (rst) run <= 1'b0;
    end
    generate
        for (j = 0; j < 4; j = j + 1) begin : away
            for (s = 0; s < 4; s = s + 1) begin : wait_
                (* keep *) reg open;             // the clock of phase 0
                (* keep *) always @(posedge clk) open <= pre;
                always @(posedge clk) if (open) hold[(32*j + 8*s)*22 +: 176] <= sums[(32*j + 8*s)*22 +: 176];
                if (s == 0) begin : tall
                    always @(posedge clk) if (open) hover[24*j +: 24] <= over[24*j +: 24];
                end
            end
            (* keep *) reg [2:0] now;            // the phase, once more for every pixel
            (* keep *) always @(posedge clk)
                if (pre) now <= 3'd0;
                else if (run) now <= now + 3'd1;
            for (n = 0; n < 4; n = n + 1) begin : lane
                reg  [21:0] low;
                reg  [2:0]  up;
                always @(*) begin
                    case (now)
                        3'd0:    low = sums[(32*j + n)*22 +: 22];
                        3'd1:    low = hold[(32*j + 4 + n)*22 +: 22];
                        3'd2:    low = hold[(32*j + 8 + n)*22 +: 22];
                        3'd3:    low = hold[(32*j + 12 + n)*22 +: 22];
                        3'd4:    low = hold[(32*j + 16 + n)*22 +: 22];
                        3'd5:    low = hold[(32*j + 20 + n)*22 +: 22];
                        3'd6:    low = hold[(32*j + 24 + n)*22 +: 22];
                        default: low = hold[(32*j + 28 + n)*22 +: 22];
                    endcase
                    up = now == 3'd0 ? over[(8*j + n)*3 +: 3] : now == 3'd1 ? hover[(8*j + 4 + n)*3 +: 3] : {3{low[21]}};
                    a[25*(4*j + n) +: 25] = {up, low};
                end
            end
        end
    endgenerate
endmodule

// The sum of the x[i] with w[i] = 1. p[k] = x[2 k] + x[2 k + 1]. Two clocks from x and p, three from w: every bit of the weights listens to about twenty
// look-up tables here, and the four pixels of a column lie far apart, so each tree keeps its own copy.
module mx_tree (
    input  wire        clk,
    input  wire [63:0] x,
    input  wire [35:0] p,
    input  wire [7:0]  w,
    output reg  [10:0] y
);
    // two bits of the weights choose from three numbers: one look-up table per bit
    function [8:0] pick(input [7:0] a, input [7:0] b, input [8:0] both, input [1:0] s);
        pick = s == 2'd3 ? both : s == 2'd2 ? {1'b0, b} : s == 2'd1 ? {1'b0, a} : 9'd0;
    endfunction
    reg [9:0] e, f;
    (* keep *) reg [7:0] s;
    (* keep *) always @(posedge clk) s <= w;
    always @(posedge clk) begin
        e <= pick(x[7:0],   x[15:8],  p[8:0],   s[1:0]) + pick(x[23:16], x[31:24], p[17:9],  s[3:2]);
        f <= pick(x[39:32], x[47:40], p[26:18], s[5:4]) + pick(x[55:48], x[63:56], p[35:27], s[7:6]);
        y <= e + f;
    end
endmodule
