// The loops of a layer and the addresses of its inputs. One step per clock:
//
//     for y, for quad (four pixels), for group of outputs, for kernel row, for kernel column, for group of eight inputs
//
// Behind the steps of a group come the clocks that read the addend of a bottleneck, and rest clocks if the group is shorter than its way out.
// A maximum filter has no loop over inputs: every group of eight channels is its own output.
module mx_issue #(parameter FA = 11, WA = 12) (
    input  wire          clk, rst, go,
    input  wire [255:0]  cfg,
    // to the feature memory: address of every bank and which bank holds the first pixel
    output reg  [8*FA-1:0] ba,
    output reg  [2:0]    lo,
    output reg           wide,                   // the four pixels are two columns apart
    // what belongs to the word that is read, valid with the bank addresses
    output reg           half,                   // four-bit maps: which half of the word
    output reg  [3:0]    out,                    // pixel outside the map
    output reg           conv, maxi, add, first, last, lastgroup,
    // weights: row and half, one clock behind the loops
    output reg  [WA-1:0] wrow,
    output reg           wodd
);
    // ------------------------------------------------------------------ the layer
    wire         c_max = cfg[4], c_s2 = cfg[5], c_in4 = cfg[6], c_out4 = cfg[7];
    wire [1:0]   c_mode = cfg[9:8], c_first = cfg[13:12];
    wire [2:0]   c_kn = cfg[16:14], c_adds = cfg[57:55], c_rest = cfg[60:58];
    wire [5:0]   c_gi = cfg[22:17];
    wire [4:0]   c_go = cfg[27:23], c_quads = cfg[38:34];
    wire [7:0]   c_ho = cfg[46:39], c_h = cfg[54:47], c_w = cfg[128+40 +: 8];
    wire [FA-1:0] c_ib = cfg[64 +: FA], c_irow = cfg[64+11 +: FA], c_ob = cfg[64+36 +: FA], c_orow = cfg[64+47 +: FA];
    wire [6:0]   c_ipitch = cfg[64+22 +: 7], c_iat = cfg[64+29 +: 7], c_opitch = cfg[128 +: 7], c_sat = cfg[128+14 +: 7];
    wire [WA-1:0] c_wb = cfg[192 +: WA];

    // ------------------------------------------------------------------ loops
    localparam IDLE = 2'd0, STEP = 2'd1, ADD = 2'd2, REST = 2'd3;
    reg  [1:0]   st;
    reg  [7:0]   y;
    reg  [4:0]   quad, o;
    reg  [2:0]   j, i, n;                        // kernel row, kernel column, clock of ADD or REST
    reg  [5:0]   g;
    reg  signed [2:0] kx;
    reg  [FA-1:0] rowk, rowb, rowd, blk, blkd;   // rows of the input: this kernel row, first kernel row; row of the result; blocks of eight pixels
    reg  signed [9:0] yk, yb;
    reg  [7:0]   px;
    reg  [6:0]   ga;                             // word of the addend; half a word if a group has eight outputs of four bits
    reg  [WA-1:0] wn;
    reg          odd;
    wire         eg = c_max || g == c_gi, ei = i == c_kn, ej = j == c_kn, eo = o == c_go, eq = quad == c_quads;
    wire         ends = st == STEP && eg && ei && ej;                      // last step of a group
    wire         noadd = c_adds == 0, norest = c_rest == 0;
    wire         endadd = st == ADD && n + 3'd1 == c_adds, endrest = st == REST && n + 3'd1 == c_rest;
    wire         endg = (ends && noadd && norest) || (endadd && norest) || endrest;
    wire         halves = c_out4 && !c_mode[1];
    wire [FA-1:0] back = c_first == 0 ? {FA{1'b0}} : c_first == 1 ? c_irow : {c_irow[FA-2:0], 1'b0};
    always @(posedge clk) begin
        if (st == STEP) begin
            g <= eg ? 6'd0 : g + 6'd1;
            if (eg) begin
                i  <= ei ? 3'd0 : i + 3'd1;
                kx <= ei ? -$signed({1'b0, c_first}) : kx + 3'sd1;
                if (ei) begin
                    j    <= ej ? 3'd0 : j + 3'd1;
                    rowk <= ej ? rowb : rowk + c_irow;
                    yk   <= ej ? yb : yk + 10'sd1;
                end
            end
            odd <= !ends && !odd;
            if (c_mode != 2'd1 || odd || ends) wn <= ends && eo ? c_wb : wn + 1'b1;
            if (ends) begin
                n  <= 3'd0;
                st <= !noadd ? ADD : !norest ? REST : STEP;
            end
        end else if (st != IDLE) begin
            n <= n + 3'd1;
            if (st == ADD) ga <= ga + 7'd1;
            if (endadd) begin n <= 3'd0; st <= norest ? STEP : REST; end
            if (endrest) st <= STEP;
        end
        if (endg) begin
            o <= eo ? 5'd0 : o + 5'd1;
            if (eo) begin
                ga   <= c_out4 && !halves ? {1'b0, c_sat[6:1]} : c_sat;
                quad <= eq ? 5'd0 : quad + 5'd1;
                px   <= eq ? 8'd0 : px + (c_s2 ? 8'd8 : 8'd4);
                blk  <= eq ? {FA{1'b0}} : c_s2 || px[2] ? blk + {4'd0, c_ipitch} : blk;
                blkd <= eq ? {FA{1'b0}} : quad[0] ? blkd + {4'd0, c_opitch} : blkd;
                if (eq) begin
                    y    <= y + 8'd1;
                    rowb <= rowb + (c_s2 ? {c_irow[FA-2:0], 1'b0} : c_irow);
                    rowk <= rowb + (c_s2 ? {c_irow[FA-2:0], 1'b0} : c_irow);
                    rowd <= rowd + c_orow;
                    yb   <= yb + (c_s2 ? 10'sd2 : 10'sd1);
                    yk   <= yb + (c_s2 ? 10'sd2 : 10'sd1);
                    if (y == c_ho) st <= IDLE;
                end
            end
        end
        if (go) begin
            st   <= STEP;
            y    <= 0;  quad <= 0;  o <= 0;  j <= 0;  i <= 0;  n <= 0;  g <= 0;  px <= 0;  blk <= 0;  blkd <= 0;  odd <= 0;
            kx   <= -$signed({1'b0, c_first});
            rowb <= c_ib - back;
            rowk <= c_ib - back;
            rowd <= c_ob;
            yb   <= -$signed({8'd0, c_first});
            yk   <= -$signed({8'd0, c_first});
            ga   <= c_out4 && !halves ? {1'b0, c_sat[6:1]} : c_sat;
            wn   <= c_wb;
        end
        if (rst) st <= IDLE;
    end

    // ------------------------------------------------------------------ clock 1: position of the first pixel, parts of the address
    // Pixel p lies in bank p mod 8 and block p div 8. A column of the kernel left of the picture reaches into the block before.
    wire signed [9:0] p = $signed({2'b0, px}) + kx;
    wire [6:0]   group = c_iat + (c_max ? {2'd0, o} : {1'b0, g});
    reg  [2:0]   lo1, lo2, lo3;
    reg          w1, w2, w3, h1, h2, h3;
    reg  [5:0]   f1, f2, f3;                     // conv, max, add, first, last, last group
    reg  [FA-1:0] r1, c1, a2, x3, y3;
    reg  [6:0]   g1, u2, v2;
    reg          m1;
    reg  signed [9:0] p1;
    reg  [3:0]   o2, o3;
    wire signed [9:0] far0 = p1, far1 = p1 + (w1 ? 10'sd2 : 10'sd1), far2 = p1 + (w1 ? 10'sd4 : 10'sd2), far3 = p1 + (w1 ? 10'sd6 : 10'sd3);
    wire signed [9:0] width = {2'b0, c_w}, height = {2'b0, c_h};
    wire         isadd = st == ADD;
    integer b;
    always @(posedge clk) begin
        lo1 <= isadd ? {quad[0], 2'b00} : p[2:0];
        w1  <= !isadd && c_s2;
        r1  <= isadd ? rowd : rowk;
        c1  <= isadd ? blkd : px[2:0] == 0 && kx < 0 ? blk - {4'd0, c_ipitch} : blk;
        g1  <= isadd ? (halves ? {1'b0, ga[6:1]} : ga) : c_in4 ? {1'b0, group[6:1]} : group;
        h1  <= group[0];
        p1  <= p;
        m1  <= yk < 0 || yk >= height;
        f1  <= {st == STEP && !c_max, st == STEP && c_max, isadd, g == 0 && i == 0 && j == 0, ends, eo};
        wrow <= wn;
        wodd <= odd;
        // clock 2: two sums; which of the four pixels exist
        lo2 <= lo1;  w2 <= w1;  h2 <= h1;  f2 <= f1;
        a2  <= r1 + c1;
        u2  <= g1;
        v2  <= g1 + c_ipitch;
        o2  <= {m1 || far3 < 0 || far3 >= width, m1 || far2 < 0 || far2 >= width, m1 || far1 < 0 || far1 >= width, m1 || far0 < 0 || far0 >= width};
        // clock 3: address in this block, address in the next one
        lo3 <= lo2;  w3 <= w2;  h3 <= h2;  f3 <= f2;  o3 <= o2;
        x3  <= a2 + {4'd0, u2};
        y3  <= a2 + {4'd0, v2};
        // clock 4: banks before the first pixel hold pixels of the next block
        lo   <= lo3;  wide <= w3;  half <= h3;  out <= o3;
        {conv, maxi, add, first, last, lastgroup} <= f3;
        for (b = 0; b < 8; b = b + 1) ba[b*FA +: FA] <= b < lo3 ? y3 : x3;
        if (rst) begin
            f1 <= 0; f2 <= 0; f3 <= 0;
            {conv, maxi, add} <= 3'd0;
        end
    end
endmodule
