// One 3 x 3 convolution with as much parallelism as the parameters say: the lower rungs of the ladder in docs/08. The upper rungs are the arrays in rtl/.
//
//     SLOW = 1   a state machine: fetch, multiply, add, count; one product every four clocks
//     SLOW = 0   a pipeline: PI x PO x PX products every clock
//     PI         input channels side by side     wider words in both memories, a tree of adders
//     PO         output channels side by side    wider words in the memory of the weights, more sums at the same time
//     PX         pixels side by side             the map in PX banks; all pixels share the weights
//
// The result is the sum of every output, [25 (PO j + o) +: 25] for pixel j and output o; tables and shifters follow in rtl/mx_lane.v and are the same for all rungs.
module ladder #(parameter SLOW = 0, PI = 1, PO = 1, PX = 1, N = 32, CI = 16, CO = 16) (
    input  wire                  clk, rst, start,
    input  wire [7:0]            zero,              // code of the number 0, also outside the picture
    input  wire [PX-1:0]         we_x,              // loading: one bank of the map, or a row of the weights
    input  wire                  we_w,
    input  wire [15:0]           addr,
    input  wire [8*PI*PO-1:0]    data,
    output reg                   valid,
    output reg  [25*PO*PX-1:0]   sums,
    output reg                   busy
);
    localparam GI = CI / PI, GO = CO / PO, NX = N / PX;
    // ---------------------------------------------------------------- where we are: line, group of pixels, group of outputs, row and column of the window, group of inputs
    reg [1:0]  wait4;
    reg [15:0] y, x, o, g;
    reg [1:0]  ky, kx;
    wire step = busy && (SLOW == 0 || wait4 == 3);
    wire eg = g == GI - 1, ex = kx == 2, ey = ky == 2, eo = o == GO - 1, epx = x == NX - 1, eln = y == N - 1;
    always @(posedge clk) begin
        wait4 <= busy ? wait4 + 1'b1 : 2'd0;
        if (start) begin busy <= 1; y <= 0; x <= 0; o <= 0; ky <= 0; kx <= 0; g <= 0; end
        else if (step) begin
            g <= eg ? 0 : g + 1'b1;
            if (eg) kx <= ex ? 0 : kx + 1'b1;
            if (eg && ex) ky <= ey ? 0 : ky + 1'b1;
            if (eg && ex && ey) o <= eo ? 0 : o + 1'b1;
            if (eg && ex && ey && eo) x <= epx ? 0 : x + 1'b1;
            if (eg && ex && ey && eo && epx) y <= y + 1'b1;
            if (eg && ex && ey && eo && epx && eln) busy <= 0;
        end
        if (rst) busy <= 0;
    end

    // ---------------------------------------------------------------- one clock later: the row of the weights, and in every bank the pixel of the window
    reg [6:0]  on, first, last;
    reg [15:0] aw;
    always @(posedge clk) begin
        on    <= {on[5:0], step};
        first <= {first[5:0], g == 0 && ky == 0 && kx == 0};
        last  <= {last[5:0], eg && ex && ey};
        aw    <= (o * 9 + ky * 3 + kx) * GI + g;
        if (rst) on <= 0;
    end
    (* ram_style = "block" *) reg [8*PI*PO-1:0] weights [0:GO*9*GI-1];
    reg [8*PI*PO-1:0] w;
    always @(posedge clk) begin
        if (we_w) weights[addr] <= data;
        w <= weights[aw];
    end
    wire signed [17:0] row = $signed({2'b0, y}) + $signed({1'b0, ky}) - 1, col = $signed({2'b0, x}) * PX + $signed({1'b0, kx}) - 1;
    reg [1:0] turn [1:2];
    always @(posedge clk) begin turn[1] <= col[1:0]; turn[2] <= turn[1]; end
    wire [8*PI*PX-1:0] q;                                       // the banks as they come
    wire [PX-1:0]      in;
    genvar b, i, c, j;
    generate
        for (b = 0; b < PX; b = b + 1) begin : bank
            (* ram_style = "block" *) reg [8*PI-1:0] map [0:N*NX*GI-1];
            wire signed [17:0] p = col + ((b - col) & (PX - 1));     // the pixel among col ... col + PX - 1 that lives in this bank
            reg [15:0]     a;
            reg [8*PI-1:0] r;
            reg            i1, i2;
            always @(posedge clk) begin
                a  <= (row * NX + p / PX) * GI + g;
                i1 <= row >= 0 && row < N && p >= 0 && p < N;
                i2 <= i1;
                if (we_x[b]) map[addr] <= data[8*PI-1:0];
                r  <= map[a];
            end
            assign q[8*PI*b +: 8*PI] = r;
            assign in[b] = i2;
        end
        // ------------------------------------------------------------ products, adders, sums
        for (j = 0; j < PX; j = j + 1) begin : pixel
            wire [1:0] s = (turn[2] + j) & (PX - 1);
            reg [8*PI-1:0] v;
            always @(posedge clk) v <= in[s] ? q[8*PI*s +: 8*PI] : {PI{zero}};
            for (c = 0; c < PO; c = c + 1) begin : output_
                reg  signed [16:0] m [0:PI-1];
                reg  signed [24:0] t, acc;
                for (i = 0; i < PI; i = i + 1) begin : input_
                    reg signed [7:0] k;
                    always @(posedge clk) begin
                        k    <= w[8*(PI*c + i) +: 8];
                        m[i] <= $signed({1'b0, v[8*i +: 8]}) * k;
                    end
                end
                integer n;
                reg signed [24:0] sum;
                always @* begin sum = 0; for (n = 0; n < PI; n = n + 1) sum = sum + m[n]; end
                always @(posedge clk) begin
                    t <= sum;
                    if (on[4]) acc <= first[4] ? t : acc + t;
                    sums[25*(PO*j + c) +: 25] <= acc;
                end
            end
        end
    endgenerate
    always @(posedge clk) valid <= on[5] && last[5] && !rst;
endmodule
