// Eight cascaded DSP48E1 slices: the products of eight inputs, summed, for two neighbouring pixels and one or two outputs.
//
// One output, two pixels, up to eight bits each:              (x1 2^16 + x0) w                  P = S1 2^16 + S0
// Two outputs, two pixels, four bits each (PACK, two = 1):     (x1 2^20 + x0) (w1 2^10 + w0)     P = F3 2^30 + F2 2^20 + F1 2^10 + F0
//
// The sum of a lower field may be negative or too long for its field; then it borrows from, or carries into, the field above. How much is found beside the
// column, with a few look-up tables per product:
//     one output    S0 has 19 bits in a field of 16. S1 is computed once more modulo 8; k = (P >> 16) - S1 (modulo 8) is what S0 has added to it.
//     two outputs   |F| <= 8 * 15 * 7 = 840 < 2^10, so a field can only lack one. The parity of the field above tells whether it does.
// So both sums, or all four, are exact.
//
// Input i (w, x0, x1) enters i clocks after input 0. The sums follow input 0 by twelve clocks.
module mx_chain #(parameter PACK = 1) (
    input  wire               clk,
    input  wire               two,
    input  wire [8*18-1:0]    w,                 // one weight with sign, or w1 2^10 + w0
    input  wire [8*8-1:0]     x0, x1,            // with two outputs x1 stands in the upper half of its byte
    output reg signed [18:0]  a0, a1,            // first output: pixel 0, pixel 1
    output reg signed [11:0]  b0, b1             // second output
);
    wire [9*48-1:0] p;
    wire [9*3-1:0]  c;
    assign p[47:0] = 48'd0;
    assign c[2:0]  = 3'd0;
    genvar i;
    generate
        for (i = 0; i < 8; i = i + 1) begin : stage
            reg signed [24:0] a;
            reg signed [17:0] b;
            reg signed [42:0] m;
            reg signed [47:0] s;
            wire signed [47:0] above = p[48*i +: 48];
            wire [17:0] v = w[18*i +: 18];
            wire [7:0]  y0 = x0[8*i +: 8], y1 = x1[8*i +: 8];
            always @(posedge clk) begin
                a <= {1'b0, y1, 8'd0, y0};
                b <= v;
                m <= a * b;
            end
            if (i == 0) begin : head
                always @(posedge clk) s <= m;
            end else begin : next
                always @(posedge clk) s <= m + above;
            end
            assign p[48*(i+1) +: 48] = s;
            // beside the slice: y1 v modulo 8, or the parities of the three upper fields
            reg  [2:0] t, r;
            wire       odd = v[10] ^ v[3];       // lowest bit of w1: the assembler has taken one from it if w0 is negative
            wire [2:0] f = c[3*i +: 3];
            wire       sep = PACK && two;
            always @(posedge clk) begin
                t[0] <= sep ? y0[0] & odd  : y1[0] & v[0];
                t[1] <= sep ? y1[4] & v[0] : (y1[1] & v[0]) ^ (y1[0] & v[1]);
                t[2] <= sep ? y1[4] & odd  : (y1[2] & v[0]) ^ (y1[1] & v[1]) ^ (y1[0] & v[2]) ^ (y1[1] & v[0] & y1[0] & v[1]);
                r[0] <= f[0] ^ t[0];
                r[1] <= f[1] ^ t[1] ^ (f[0] & t[0] & !sep);
                r[2] <= f[2] ^ t[2] ^ (((f[1] & t[1]) | ((f[1] ^ t[1]) & f[0] & t[0])) & !sep);
            end
            assign c[3*(i+1) +: 3] = r;
        end
    endgenerate
    wire [47:0] sum = p[48*8 +: 48];
    reg  [2:0]  c1;
    reg  signed [2:0]  k;                        // -4 ... 3
    reg  [2:0]  l;                               // fields 0, 1, 2 lack one
    reg  [41:0] h;
    always @(posedge clk) begin
        c1 <= c[3*8 +: 3];
        k  <= sum[18:16] - c1;
        l  <= {sum[30], sum[20], sum[10]} ^ {c1[2], c1[1], c1[0]};
        h  <= sum[41:0];
    end
    generate
        if (PACK) begin : four
            always @(posedge clk) begin
                a0 <= two ? {{9{l[0]}}, h[9:0]} : {k, h[15:0]};
                a1 <= two ? $signed({{9{l[2]}}, h[29:20]}) + $signed({1'b0, l[1]}) : $signed(h[34:16]) - k;
                b0 <= $signed({{2{l[1]}}, h[19:10]}) + $signed({1'b0, l[0]});
                b1 <= $signed(h[41:30]) + $signed({1'b0, l[2]});
            end
        end else begin : pair
            always @(posedge clk) begin
                a0 <= {k, h[15:0]};
                a1 <= $signed(h[34:16]) - k;
                b0 <= 12'sd0;
                b1 <= 12'sd0;
            end
        end
    endgenerate
endmodule
