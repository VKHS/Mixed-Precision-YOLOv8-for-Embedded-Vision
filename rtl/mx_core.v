// The accelerator: one stream of 64-bit words in, one out. ARRAY chooses the arithmetic, everything else is the same; 3 is the place for an array of your own:
//     0  fixed    DSP slices, always eight outputs per clock
//     1  packed   DSP slices, sixteen outputs if weights and inputs have four bits
//     2  planes   look-up tables, one adder tree per bit of the weights: 8, 16 or 32 outputs
module mx_core #(parameter ARRAY = 1, FA = 11, WA = 12, CA = 9) (
    input  wire        clk, rst,
    input  wire [63:0] s_tdata,
    input  wire        s_tvalid,
    output wire        s_tready,
    output wire [63:0] m_tdata,
    output wire        m_tvalid, m_tlast,
    input  wire        m_tready,
    output wire [3:0]  o_state
);
    wire           go, done, reading, writing, cwe, wide, half, conv, maxi, add, first, last, lastgroup, wodd, pre, run;
    wire [255:0]   cfg, raw, x, bwd;
    wire [63:0]    ld, cwd;
    wire [2:0]     lwe, lbeat, cbank, rbank, lo, phase;
    wire [WA-1:0]  lrow, wrow;
    wire [FA-1:0]  cwa, rda, bwa;
    wire [8*FA-1:0] ba;
    wire [3:0]     out;
    wire [15:0]    bwe;
    wire [399:0]   a;
    wire [511:0]   q;
    mx_control #(FA, WA, CA) u_control (.clk(clk), .rst(rst), .s_tdata(s_tdata), .s_tvalid(s_tvalid), .s_tready(s_tready),
        .m_tdata(m_tdata), .m_tvalid(m_tvalid), .m_tlast(m_tlast), .m_tready(m_tready), .o_state(o_state), .go(go), .cfg(cfg), .done(done),
        .ld(ld), .lwe(lwe), .lbeat(lbeat), .lrow(lrow), .fwe(cwe), .fbank(cbank), .fwa(cwa), .fwd(cwd), .writing(writing), .reading(reading), .rbank(rbank), .rda(rda), .rdd(raw[63:0]));
    mx_issue #(FA, WA) u_issue (.clk(clk), .rst(rst), .go(go), .cfg(cfg), .ba(ba), .lo(lo), .wide(wide), .half(half), .out(out),
        .conv(conv), .maxi(maxi), .add(add), .first(first), .last(last), .lastgroup(lastgroup), .wrow(wrow), .wodd(wodd));

    // ------------------------------------------------------------------ feature memory
    // The stream owns it only while no layer runs, and the state says so a clock before the first word: one copy of the decision per pixel and per bank.
    reg  [15:0]    we;
    reg  [FA-1:0]  wa;
    reg  [255:0]   wd;
    wire [8*FA-1:0] ra;
    genvar k;
    always @(posedge clk) begin
        we <= cwe ? 16'd3 << {cbank, 1'b0} : bwe;
        wa <= cwe ? cwa : bwa;
        if (rst) we <= 0;
    end
    generate
        for (k = 0; k < 4; k = k + 1) begin : write
            (* keep *) reg stream;
            (* keep *) always @(posedge clk) stream <= writing;
            always @(posedge clk) wd[64*k +: 64] <= stream ? cwd : bwd[64*k +: 64];
        end
        for (k = 0; k < 8; k = k + 1) begin : read
            (* keep *) reg stream;
            (* keep *) always @(posedge clk) stream <= reading;
            assign ra[FA*k +: FA] = stream ? rda : ba[FA*k +: FA];
        end
    endgenerate
    (* keep *) reg away;
    (* keep *) always @(posedge clk) away <= reading;
    mx_features #(FA) u_features (.clk(clk), .we(we), .wa(wa), .wd(wd), .ra(ra), .q(q));
    mx_window #(ARRAY == 1) u_window (.clk(clk), .q(q), .lo(away ? rbank : lo), .wide(wide && !away), .half(half), .four(cfg[6]), .pair(cfg[9:8] == 2'd2), .out(out), .zero(cfg[128+24 +: 8]), .raw(raw), .x(x));

    // ------------------------------------------------------------------ flags, up to the operands: four clocks behind the addresses
    reg [4:1] f_conv, f_max, f_add, f_first, f_last;
    always @(posedge clk) begin
        f_conv  <= {f_conv[3:1], conv};
        f_max   <= {f_max[3:1], maxi};
        f_add   <= {f_add[3:1], add};
        f_first <= {f_first[3:1], first};
        f_last  <= {f_last[3:1], last};
        if (rst) begin f_conv <= 0; f_max <= 0; f_add <= 0; end
    end
    generate
        if (ARRAY == 2) begin : lut
            mx_array_lut #(WA) u_array (.clk(clk), .rst(rst), .mode(cfg[9:8]), .ld(ld), .lwe(lwe[0]), .lbeat(lbeat), .lrow(lrow), .wrow(wrow), .wodd(wodd),
                .x(x), .valid(f_conv[4]), .first(f_first[4]), .last(f_last[4]), .pre(pre), .run(run), .phase(phase), .a(a));
        end
        if (ARRAY < 2) begin : dsp
            mx_array_dsp #(ARRAY, WA) u_array (.clk(clk), .rst(rst), .mode(cfg[9:8]), .ld(ld), .lwe(lwe[0]), .lbeat(lbeat), .lrow(lrow), .wrow(wrow), .wodd(wodd),
                .x(x), .valid(f_conv[4]), .first(f_first[4]), .last(f_last[4]), .pre(pre), .run(run), .phase(phase), .a(a));
        end
        if (ARRAY == 3) begin : own
            mx_array_own #(WA) u_array (.clk(clk), .rst(rst), .mode(cfg[9:8]), .ld(ld), .lwe(lwe[0]), .lbeat(lbeat), .lrow(lrow), .wrow(wrow), .wodd(wodd),
                .x(x), .valid(f_conv[4]), .first(f_first[4]), .last(f_last[4]), .pre(pre), .run(run), .phase(phase), .a(a));
        end
    endgenerate
    mx_back #(FA, CA) u_back (.clk(clk), .rst(rst), .go(go), .cfg(cfg), .ld(ld), .lwec(lwe[1]), .lwet(lwe[2]), .lbeat(lbeat), .lrow(lrow[8:0]), .pre(pre), .run(run), .phase(phase), .a(a),
        .push(f_add[2]), .raw(raw), .mvalid(f_max[4]), .mfirst(f_first[4]), .mlast(f_last[4]), .x(x), .we(bwe), .wa(bwa), .wd(bwd), .done(done));
endmodule
