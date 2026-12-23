// Block memories of the accelerator. One port writes, one port reads, one clock from address to data.

// Feature maps: eight banks of 2^A words of 64 bits; the column of a pixel modulo 8 is its bank. Four neighbouring pixels are written at once, or one word.
module mx_features #(parameter A = 11) (
    input  wire            clk,
    input  wire [15:0]     we,                   // two halves of eight banks
    input  wire [A-1:0]    wa,
    input  wire [255:0]    wd,                   // banks 0 and 4 take word 0, banks 1 and 5 word 1, ...
    input  wire [8*A-1:0]  ra,
    output wire [511:0]    q
);
    genvar b, k;
    generate
        for (b = 0; b < 8; b = b + 1) begin : bank
            for (k = 0; k < 4; k = k + 1) begin : part                  // RAMB36E1 as 2,048 x 16 for A = 11
                (* ram_style = "block" *) reg [15:0] mem [0:(1<<A)-1];
                reg [15:0] r;
                always @(posedge clk) begin
                    if (we[2*b + k/2]) mem[wa] <= wd[64*(b%4) + 16*k +: 16];
                    r <= mem[ra[b*A +: A]];
                end
                assign q[64*b + 16*k +: 16] = r;
            end
        end
    endgenerate
endmodule

// Constants of the output channels: rows of W words of 64 bits, written word by word. Every word lies in two memories of 32 bits (512 x 32 is a RAMB18E1).
module mx_table #(parameter A = 9, W = 3) (
    input  wire            clk,
    input  wire            we,
    input  wire [A-1:0]    wa,
    input  wire [2:0]      beat,
    input  wire [63:0]     wd,
    input  wire [A-1:0]    ra,
    output wire [W*64-1:0] q
);
    genvar i, j;
    generate
        for (i = 0; i < W; i = i + 1) begin : word
            for (j = 0; j < 2; j = j + 1) begin : part
                (* ram_style = "block" *) reg [31:0] mem [0:(1<<A)-1];
                reg [31:0] r;
                always @(posedge clk) begin
                    if (we && beat == i) mem[wa] <= wd[32*j +: 32];
                    r <= mem[ra];
                end
                assign q[i*64 + 32*j +: 32] = r;
            end
        end
    endgenerate
endmodule

// SiLU and rounding: 1,024 codes for one lane, two tables. Four codes per row, so a RAMB18E1 takes them four at a time. The code follows t by two clocks.
module mx_silu (
    input  wire        clk,
    input  wire        we,
    input  wire [8:0]  wa,
    input  wire [31:0] wd,
    input  wire        slot,
    input  wire [9:0]  t,
    output reg  [7:0]  y
);
    (* ram_style = "block" *) reg [31:0] mem [0:511];
    reg [31:0] r;
    reg [1:0]  low;
    always @(posedge clk) begin
        if (we) mem[wa] <= wd;
        r   <= mem[{slot, t[9:2]}];
        low <= t[1:0];
        y   <= r[8*low +: 8];
    end
endmodule

// Weights of one input channel, or of one half of its outputs: 2^A rows of 32 bits. A stop on the way in, because the memories fill half the chip.
module mx_weights #(parameter A = 12) (
    input  wire          clk,
    input  wire          we,
    input  wire [A-1:0]  wa,
    input  wire [31:0]   wd,
    input  wire [A-1:0]  ra,
    output wire [31:0]   q
);
    genvar k;
    generate
        for (k = 0; k < 4; k = k + 1) begin : part                      // RAMB36E1 as 4,096 x 8 for A = 12
            (* ram_style = "block" *) reg [7:0] mem [0:(1<<A)-1];
            reg [7:0] r;
            always @(posedge clk) begin
                if (we) mem[wa] <= wd[8*k +: 8];
                r <= mem[ra];
            end
            assign q[8*k +: 8] = r;
        end
    endgenerate
endmodule
