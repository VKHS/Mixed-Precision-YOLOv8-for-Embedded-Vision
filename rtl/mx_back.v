// Behind the array: sixteen lanes turn sums into codes, add the input of a bottleneck, and write four pixels x eight channels at a time. The maximum
// filter has its own short way into the same write port.
//
// Registers with many loads exist once per pixel ("keep"; for Yosys it stands at the process, for Vivado at the register). The settings of a layer rest while
// it runs, so their copies may come a clock later.
module mx_back #(parameter FA = 11, CA = 9) (
    input  wire          clk, rst, go,
    input  wire [255:0]  cfg,
    // table load
    input  wire [63:0]   ld,
    input  wire          lwec, lwet,
    input  wire [2:0]    lbeat,
    input  wire [8:0]    lrow,
    // sums, four outputs of four pixels per clock
    input  wire          pre, run,
    input  wire [2:0]    phase,
    input  wire [399:0]  a,
    // the addend: words of four pixels, in order
    input  wire          push,
    input  wire [255:0]  raw,
    // maximum filter: operands
    input  wire          mvalid, mfirst, mlast,
    input  wire [255:0]  x,
    // write port of the feature memory
    output reg  [15:0]   we,
    output reg  [FA-1:0] wa,
    output reg  [255:0]  wd,
    output reg           done
);
    genvar i, j, c;
    integer k;
    wire         c_max = cfg[4], c_out4 = cfg[7], c_skip = cfg[10], c_slot = cfg[11];
    wire [1:0]   c_mode = cfg[9:8];
    wire [4:0]   c_go = cfg[27:23], c_quads = cfg[38:34];
    wire [5:0]   c_gw = cfg[33:28];
    wire [7:0]   c_ho = cfg[46:39], c_zero = cfg[128+32 +: 8];
    wire [FA-1:0] c_ob = cfg[64+36 +: FA], c_orow = cfg[64+47 +: FA];
    wire [6:0]   c_opitch = cfg[128 +: 7], c_oat = cfg[128+7 +: 7];
    wire [CA-1:0] c_cb = cfg[192+16 +: CA];
    reg  [2:0]   top;                            // phases of a group, minus one
    always @(posedge clk) top <= c_mode == 2'd3 ? 3'd7 : c_mode == 2'd2 ? 3'd3 : 3'd1;

    // ------------------------------------------------------------------ constants: one row per phase, the address a clock ahead of the sums
    reg  [CA-1:0] ca;
    reg  [4:0]    oc;
    wire          more = run && phase != top;
    wire          endo = run && phase + 3'd1 == top;                       // address of the last phase of a group
    wire [191:0]  q;
    mx_table #(CA, 3) u_constants (.clk(clk), .we(lwec), .wa(lrow[CA-1:0]), .beat(lbeat), .wd(ld), .ra(ca), .q(q));
    always @(posedge clk) begin
        if (pre || more) ca <= endo && oc == c_go ? c_cb : ca + 1'b1;
        if (endo) oc <= oc == c_go ? 5'd0 : oc + 5'd1;
        if (go) oc <= 5'd0;
        if (go) ca <= cfg[192+16 +: CA];
    end

    // ------------------------------------------------------------------ lanes and tables
    wire [127:0] y;                              // [8 (4 j + c) +: 8], nine clocks behind the sums
    generate
        for (j = 0; j < 4; j = j + 1) begin : pixel
            for (c = 0; c < 4; c = c + 1) begin : lane
                wire [9:0] t;
                mx_lane u_lane (.clk(clk), .a(a[25*(4*j + c) +: 25]), .b(q[48*c +: 25]), .m(q[48*c + 25 +: 17]), .s(q[48*c + 42 +: 4]), .t(t));
                mx_silu u_silu (.clk(clk), .we(lwet), .wa(lrow), .wd(ld[31:0]), .slot(c_slot), .t(t), .y(y[8*(4*j + c) +: 8]));
            end
        end
    endgenerate
    reg [11:1] v;
    reg [2:0]  ph [1:11];
    reg        odd;                              // every second group; bit 1 of the phase if a group has only two phases
    always @(posedge clk) begin
        v <= {v[10:1], run};
        ph[1] <= {phase[2], c_mode[1] ? phase[1] : odd, phase[0]};
        if (run && phase == top) odd <= !odd;
        if (go) odd <= 1'b0;
        for (k = 2; k <= 11; k = k + 1) ph[k] <= ph[k-1];
        if (rst) v <= 0;
    end

    // ------------------------------------------------------------------ addend: a queue of sixteen words; a word lasts two phases, or four if it holds the sixteen outputs of a group
    wire         pop = v[8] && c_skip && (c_out4 && c_mode[1] ? &ph[8][1:0] : ph[8][0]);
    reg  [127:0] sk;
    generate
        for (j = 0; j < 4; j = j + 1) begin : addend
            reg  [63:0] queue [0:15];
            (* keep *) reg [3:0] wp, rp;
            (* keep *) reg [1:0] now;            // phase
            (* keep *) reg       skip, out4;
            wire [63:0] head = queue[rp];
            always @(posedge clk) if (push) queue[wp] <= raw[64*j +: 64];
            (* keep *) always @(posedge clk) begin
                if (push) wp <= wp + 4'd1;
                if (pop) rp <= rp + 4'd1;
                if (rst || go) begin wp <= 0; rp <= 0; end
                now  <= ph[7][1:0];
                skip <= c_skip;
                out4 <= c_out4;
            end
            for (c = 0; c < 4; c = c + 1) begin : lane
                wire [7:0] b = now[0] ? head[32 + 8*c +: 8] : head[8*c +: 8];
                wire [3:0] n = head[4*c + 16*now +: 4];
                always @(posedge clk) sk[8*(4*j + c) +: 8] <= !skip ? 8'd0 : out4 ? {4'd0, n} : b;
            end
        end
    endgenerate

    // ------------------------------------------------------------------ y + x' - z, limited to the range of the codes; two phases make a word
    reg  [127:0] hold;                           // outputs 0 to 3 of a group of eight
    reg  [127:0] z;
    generate
        for (j = 0; j < 4; j = j + 1) begin : sum
            (* keep *) reg [7:0] zero;
            (* keep *) reg       out4, open;
            (* keep *) always @(posedge clk) begin
                zero <= c_skip ? c_zero : 8'd0;
                out4 <= c_out4;
                open <= !ph[10][0];
            end
            always @(posedge clk) if (open) hold[32*j +: 32] <= z[32*j +: 32];
            for (c = 0; c < 4; c = c + 1) begin : lane
                reg [8:0] s;
                wire signed [9:0] d = $signed({1'b0, s}) - $signed({2'b0, zero});
                always @(posedge clk) begin
                    s <= y[8*(4*j + c) +: 8] + sk[8*(4*j + c) +: 8];
                    z[8*(4*j + c) +: 8] <= d < 0 ? 8'd0 : out4 ? (d > 15 ? 8'd15 : d[7:0]) : d > 255 ? 8'd255 : d[7:0];
                end
            end
        end
    endgenerate

    // ------------------------------------------------------------------ maximum of the window
    reg  [255:0] m;
    reg          mdone;
    generate
        for (i = 0; i < 32; i = i + 1) begin : largest
            always @(posedge clk) if (mvalid && (mfirst || x[8*i +: 8] > m[8*i +: 8])) m[8*i +: 8] <= x[8*i +: 8];
        end
    endgenerate
    always @(posedge clk) mdone <= mvalid && mlast && !rst;

    // ------------------------------------------------------------------ write port: the results of a layer come in order, so counters know their places
    wire         word = c_max ? mdone : v[11] && ph[11][0];
    reg  [6:0]   g, gend;                        // group of eight outputs; the last one that the array delivers
    reg  [4:0]   quad;
    reg  [7:0]   row;
    reg  [FA-1:0] rowa, blka;
    wire [6:0]   at = c_oat + g;
    wire         endg = g == gend, endq = quad == c_quads;
    always @(posedge clk) begin
        gend <= c_max || c_mode <= 2'd1 ? {2'd0, c_go} : c_mode == 2'd2 ? {1'b0, c_go, 1'b1} : {c_go, 2'b11};
        we   <= 16'd0;
        done <= 1'b0;
        wa   <= rowa + blka + (c_out4 ? {5'd0, at[6:1]} : {4'd0, at});
        for (k = 0; k < 8; k = k + 1)
            we[2*k +: 2] <= {2{word && g <= {1'b0, c_gw} && k[2] == quad[0]}} & (c_out4 ? {at[0], !at[0]} : 2'b11);
        if (word) begin
            g <= endg ? 7'd0 : g + 7'd1;
            if (endg) begin
                quad <= endq ? 5'd0 : quad + 5'd1;
                blka <= endq ? {FA{1'b0}} : quad[0] ? blka + {4'd0, c_opitch} : blka;
                if (endq) begin
                    rowa <= rowa + c_orow;
                    row  <= row + 8'd1;
                    if (row == c_ho) done <= 1'b1;
                end
            end
        end
        if (go) begin g <= 0; quad <= 0; row <= 0; blka <= 0; rowa <= c_ob; end
        if (rst) begin we <= 0; done <= 0; end
    end
    generate
        for (j = 0; j < 4; j = j + 1) begin : out
            (* keep *) reg maxi, out4;
            wire [63:0] b = maxi ? m[64*j +: 64] : {z[32*j +: 32], hold[32*j +: 32]};
            wire [31:0] n = {b[59:56], b[51:48], b[43:40], b[35:32], b[27:24], b[19:16], b[11:8], b[3:0]};
            (* keep *) always @(posedge clk) begin maxi <= c_max; out4 <= c_out4; end
            always @(posedge clk) wd[64*j +: 64] <= out4 ? {n, n} : b;
        end
    endgenerate
endmodule
