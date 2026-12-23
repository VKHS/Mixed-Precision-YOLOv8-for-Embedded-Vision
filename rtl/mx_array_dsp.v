// The array of 128 DSP slices, with its weights and its sums: eight inputs x four pixels x eight outputs per clock, or sixteen outputs with four bits.
//
// Sixteen cascades of eight slices: eight outputs, two pairs of pixels. Slice i needs its operands i clocks after slice 0. The weights come later because their
// memories are read later; the pixels wait in shift registers. Outputs 4 to 7 run one clock behind outputs 0 to 3, so that the finished sums leave
// in the order in which the sixteen lanes behind the array take them: four outputs of four pixels per clock.
//
//     phase 0: outputs 0 ... 3    1: 4 ... 7    2: 8 ... 11    3: 12 ... 15
//
// "keep" marks copies of one register for loads that lie far apart; for Yosys it stands at the process, for Vivado at the register.
module mx_array_dsp #(parameter PACK = 1, WA = 12) (
    input  wire          clk, rst,
    input  wire [1:0]    mode,                   // 0 eight-bit weights, 1 four bits and eight outputs, 2 four bits and sixteen outputs
    // table load
    input  wire [63:0]   ld,
    input  wire          lwe,
    input  wire [2:0]    lbeat,
    input  wire [WA-1:0] lrow,
    // operands: the row of the weights seven clocks before the pixels
    input  wire [WA-1:0] wrow,
    input  wire          wodd,
    input  wire [255:0]  x,
    input  wire          valid, first, last,
    // sums: run and phase tell which four outputs stand at a; pre comes one clock before phase 0
    output wire          pre,
    output reg           run,
    output reg  [2:0]    phase,
    output reg  [399:0]  a                       // [25 (4 j + c) +: 25]: pixel j, output 4 phase + c
);
    genvar i, o, u, j;
    integer k;
    // The mode rests while a layer runs, so copies of it may come a clock later: one stands beside every group of its many loads.
    reg [2:0] top;
    always @(posedge clk) top <= PACK && mode == 2'd2 ? 3'd3 : 3'd1;

    // ------------------------------------------------------------------ rows of the weights on their way
    reg [WA-1:0] wa [1:14];
    reg [13:1]   od;
    always @(posedge clk) begin
        wa[1] <= wrow;
        for (k = 2; k <= 14; k = k + 1) wa[k] <= wa[k-1];
        od <= {od[12:1], wodd};
    end
    reg          we;
    reg [2:0]    wb;
    reg [WA-1:0] wt;
    reg [63:0]   wd;
    always @(posedge clk) begin we <= lwe && !rst; wb <= lbeat; wt <= lrow; wd <= ld; end

    // ------------------------------------------------------------------ operands of the cascades: u = 1 is one clock behind u = 0
    wire [2*4*8*18-1:0] ww;                      // [u][o][i]
    wire [2*4*8*8-1:0]  xx;                      // [u][j][i]
    generate
        for (i = 0; i < 8; i = i + 1) begin : in
            for (u = 0; u < 2; u = u + 1) begin : side
                wire [31:0] q;
                mx_weights #(WA) u_weights (.clk(clk), .we(we && wb == i), .wa(wt), .wd(wd[32*u +: 32]), .ra(wa[5+i+u]), .q(q));
                (* keep *) reg [1:0] mode_;
                (* keep *) reg       odd;
                (* keep *) always @(posedge clk) begin mode_ <= mode; odd <= od[5+i+u]; end
                for (o = 0; o < 4; o = o + 1) begin : out
                    wire [7:0]  b = q[8*o +: 8];
                    wire [3:0]  n = odd ? b[7:4] : b[3:0];
                    reg  [17:0] v;
                    always @(posedge clk) v <= mode_ == 2'd0 ? {{10{b[7]}}, b} : PACK && mode_ == 2'd2 ? {{4{b[7]}}, b[7:4], {6{b[3]}}, b[3:0]} : {{14{n[3]}}, n};
                    assign ww[(u*32 + o*8 + i)*18 +: 18] = v;
                end
            end
            for (j = 0; j < 4; j = j + 1) begin : pixel
                wire [7:0] here;                 // delayed by i clocks
                if (i == 0) begin : now
                    assign here = x[64*j +: 8];
                end else begin : later
                    reg [8*i-1:0] line;
                    always @(posedge clk) line <= {line, x[64*j + 8*i +: 8]};
                    assign here = line[8*i-1 -: 8];
                end
                reg [7:0] then;
                always @(posedge clk) then <= here;
                assign xx[(0*32 + j*8 + i)*8 +: 8] = here;
                assign xx[(1*32 + j*8 + i)*8 +: 8] = then;
            end
        end
    endgenerate

    // ------------------------------------------------------------------ cascades and sums
    reg [13:1] v, f, e;                          // valid, first, last: e[12] with the last product of outputs 0 to 3
    always @(posedge clk) begin
        v <= {v[12:1], valid};
        f <= {f[12:1], first};
        e <= {e[12:1], last && valid};
        if (rst) begin v <= 0; e <= 0; end
    end
    assign pre = e[12];
    wire [2*16*25-1:0] lo;                       // [u][4 j + c], first output
    wire [2*16*25-1:0] hi;
    generate
        for (u = 0; u < 2; u = u + 1) begin : half
            for (o = 0; o < 4; o = o + 1) begin : out
                for (j = 0; j < 2; j = j + 1) begin : pair
                    wire signed [18:0] a0, a1;
                    wire signed [11:0] b0, b1;
                    (* keep *) reg add, load;    // copies close to the adders
                    (* keep *) always @(posedge clk) begin add <= v[11+u]; load <= f[11+u]; end
                    wire two;
                    mx_chain #(PACK) u_chain (.clk(clk), .two(two), .w(ww[(u*32 + o*8)*18 +: 8*18]), .x0(xx[(u*32 + 2*j*8)*8 +: 64]), .x1(xx[(u*32 + (2*j+1)*8)*8 +: 64]),
                                              .a0(a0), .a1(a1), .b0(b0), .b1(b1));
                    reg signed [24:0] s0, s1;
                    always @(posedge clk) if (add) begin
                        s0 <= a0 + (load ? 25'sd0 : s0);
                        s1 <= a1 + (load ? 25'sd0 : s1);
                    end
                    assign lo[(u*16 + 4*(2*j)   + o)*25 +: 25] = s0;
                    assign lo[(u*16 + 4*(2*j+1) + o)*25 +: 25] = s1;
                    if (PACK) begin : second
                        reg signed [21:0] t0, t1, h0, h1;
                        (* keep *) reg done, both;
                        assign two = both;
                        (* keep *) always @(posedge clk) begin
                            done <= e[12+u];
                            both <= mode == 2'd2;
                        end
                        always @(posedge clk) begin
                            if (add) begin
                                t0 <= b0 + (load ? 22'sd0 : t0);
                                t1 <= b1 + (load ? 22'sd0 : t1);
                            end
                            if (done) begin h0 <= t0; h1 <= t1; end          // they wait two clocks for their turn
                        end
                        assign hi[(u*16 + 4*(2*j)   + o)*25 +: 25] = {{3{h0[21]}}, h0};
                        assign hi[(u*16 + 4*(2*j+1) + o)*25 +: 25] = {{3{h1[21]}}, h1};
                    end else begin : none
                        assign two = 1'b0;
                        assign hi[(u*16 + 4*(2*j)   + o)*25 +: 25] = 25'd0;
                        assign hi[(u*16 + 4*(2*j+1) + o)*25 +: 25] = 25'd0;
                    end
                end
            end
        end
    endgenerate

    // ------------------------------------------------------------------ four outputs per clock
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
            (* keep *) reg [1:0] now;            // the phase, once more for every pixel
            (* keep *) always @(posedge clk)
                if (pre) now <= 2'd0;
                else if (run) now <= now + 2'd1;
            always @(*)
                case (now)
                    2'd0:    a[100*j +: 100] = lo[100*j +: 100];
                    2'd1:    a[100*j +: 100] = lo[400 + 100*j +: 100];
                    2'd2:    a[100*j +: 100] = hi[100*j +: 100];
                    default: a[100*j +: 100] = hi[400 + 100*j +: 100];
                endcase
        end
    endgenerate
endmodule
