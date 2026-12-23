// Reads the stream: fills the tables, writes pictures, starts layers, sends maps and the status (the words are described in y8mix/program.py).
//
// Tables may arrive while a layer is at work. So the weights of the next layer do not cost time as long as they travel faster than the layer computes. All
// other commands wait until the engine rests.
module mx_control #(parameter FA = 11, WA = 12, CA = 9) (
    input  wire          clk, rst,
    input  wire [63:0]   s_tdata,
    input  wire          s_tvalid,
    output wire          s_tready,
    output wire [63:0]   m_tdata,
    output wire          m_tvalid, m_tlast,
    input  wire          m_tready,
    output wire [3:0]    o_state,
    // the layer: four words, valid from go on
    output reg           go,
    output reg  [255:0]  cfg,
    input  wire          done,
    // tables: one word per clock
    output reg  [63:0]   ld,
    output reg  [2:0]    lwe,                    // weights, constants, SiLU
    output reg  [2:0]    lbeat,                  // word of the row
    output reg  [WA-1:0] lrow,
    // feature memory, word by word: pictures in, maps out
    output reg           fwe,
    output reg  [2:0]    fbank,
    output reg  [FA-1:0] fwa,
    output reg  [63:0]   fwd,
    output wire          writing, reading,       // the state, one clock before the first word
    output reg  [2:0]    rbank,
    output reg  [FA-1:0] rda,
    input  wire [63:0]   rdd                     // follows rda by two clocks
);
    localparam HEAD = 4'd0, LOAD = 4'd1, HALF = 4'd2, DATA = 4'd3, READ = 4'd4, RUN1 = 4'd5, RUN2 = 4'd6, RUN3 = 4'd7, START = 4'd8, WAIT = 4'd9, STOP = 4'd10, DRAIN = 4'd11;
    reg  [3:0]  state, then;
    reg         busy;                            // a layer is at work
    assign o_state = busy ? 4'd15 : state;
    wire        beat = s_tvalid && s_tready;
    reg         live;                            // the reset comes from far away and ends in this register
    always @(posedge clk) live <= !rst;
    assign s_tready = live && (state == HEAD || state == LOAD || state == DATA || state == RUN1 || state == RUN2 || state == RUN3);

    // ------------------------------------------------------------------ answers: a queue of 32 words
    reg  [64:0] queue [0:31];
    reg  [4:0]  wp, rp;
    reg  [5:0]  level;
    reg         put, putl;
    reg  [63:0] putd;
    wire        take = m_tvalid && m_tready;
    assign m_tvalid = level != 0;
    assign {m_tlast, m_tdata} = queue[rp];
    always @(posedge clk) begin
        if (put) begin queue[wp] <= {putl, putd}; wp <= wp + 5'd1; end
        if (take) rp <= rp + 5'd1;
        level <= level + {5'd0, put} - {5'd0, take};
        if (rst) begin wp <= 0; rp <= 0; level <= 0; end
    end

    // ------------------------------------------------------------------ walking through a map: rows, pixels, words of a pixel
    reg  [FA-1:0] mrow, mblk, rowwords;
    reg  [6:0]    pitch, words, w;
    reg  [7:0]    x, y, wid, hei;
    wire          room  = level < 6'd20;         // up to five words are under way
    wire          step  = state == DATA ? beat : state == READ && room;
    wire          endw  = w == words, endx = x == wid, endy = y == hei;
    assign        writing = state == DATA;
    assign        reading = state == READ || state == DRAIN;
    reg  [2:0]    way;                           // a word of the map is under way
    always @(posedge clk) begin
        way  <= {way[1:0], state == READ && step};
        rda  <= mrow + mblk + {4'd0, w};
        rbank <= x[2:0];
        fwe  <= state == DATA && beat;
        fwa  <= mrow + mblk + {4'd0, w};
        fbank <= x[2:0];
        fwd  <= s_tdata;
        if (step) begin
            w <= endw ? 7'd0 : w + 7'd1;
            if (endw) begin
                x    <= endx ? 8'd0 : x + 8'd1;
                mblk <= endx ? {FA{1'b0}} : x[2:0] == 3'd7 ? mblk + {4'd0, pitch} : mblk;
                if (endx) begin
                    y    <= y + 8'd1;
                    mrow <= mrow + rowwords;
                end
            end
        end
        if (state == HEAD && beat) begin
            mrow     <= s_tdata[4 +: FA];
            rowwords <= s_tdata[15 +: FA];
            pitch    <= s_tdata[32:26];
            words    <= s_tdata[39:33] - 7'd1;
            wid      <= s_tdata[47:40] - 8'd1;
            hei      <= s_tdata[55:48] - 8'd1;
            mblk     <= 0;
            w        <= 0;
            x        <= 0;
            y        <= 0;
        end
        if (rst) begin way <= 0; fwe <= 0; end
    end

    // ------------------------------------------------------------------ commands
    reg [1:0]   memory;
    reg [23:0]  count;
    reg [2:0]   lb;
    reg [WA-1:0] lr;
    reg [31:0]  keep;
    reg [255:0] next;
    reg [31:0]  clocks, work;
    reg         alive;
    wire [2:0]  beats = memory == 2'd0 ? 3'd7 : memory == 2'd1 ? 3'd2 : 3'd0;
    wire        go_now = state == START && !busy && !go;
    always @(posedge clk) begin
        go    <= go_now;
        lwe   <= 3'd0;
        lbeat <= lb;
        lrow  <= lr;
        put   <= way[2];
        putl  <= 1'b0;
        putd  <= rdd;
        // the words themselves are taken over in every clock of their state, and the last one, which was valid, stays: many registers that need not know "beat"
        ld <= state == HALF ? {32'd0, keep} : s_tdata;
        if (state == LOAD) keep <= s_tdata[63:32];
        if (state == HEAD) next[63:0]    <= s_tdata;
        if (state == RUN1) next[127:64]  <= s_tdata;
        if (state == RUN2) next[191:128] <= s_tdata;
        if (state == RUN3) next[255:192] <= s_tdata;
        if (beat) alive <= 1'b1;
        clocks <= alive ? clocks + 32'd1 : 32'd1;
        work   <= !alive ? 32'd0 : work + {31'd0, busy};
        if (go_now) busy <= 1'b1;
        else if (done) busy <= 1'b0;
        case (state)
            HEAD: if (beat) begin
                memory <= s_tdata[5:4];
                lr     <= s_tdata[16 +: WA];
                count  <= s_tdata[55:32];
                lb     <= 3'd0;
                case (s_tdata[3:0])
                    4'd1: state <= LOAD;
                    4'd2: begin state <= WAIT; then <= DATA; end
                    4'd3: state <= RUN1;
                    4'd4: begin state <= WAIT; then <= READ; end
                    4'd5: begin state <= WAIT; then <= STOP; end
                    default: state <= HEAD;      // anything else is skipped
                endcase
            end
            LOAD: if (beat) begin
                lwe[memory] <= 1'b1;
                lb    <= lb == beats ? 3'd0 : lb + 3'd1;
                if (lb == beats) lr <= lr + 1'b1;
                count <= count - 24'd1;
                state <= memory == 2'd2 ? HALF : count == 24'd1 ? HEAD : LOAD;
            end
            HALF: begin                          // the SiLU tables take four codes per clock: the upper half of the word follows
                lwe[2] <= 1'b1;
                lr    <= lr + 1'b1;
                state <= count == 24'd0 ? HEAD : LOAD;
            end
            WAIT: if (!busy) state <= then;
            DATA: if (beat && endw && endx && endy) state <= HEAD;
            READ: if (step && endw && endx && endy) state <= DRAIN;
            DRAIN: if (way == 3'd0 && !put) state <= HEAD;
            RUN1: if (beat) state <= RUN2;
            RUN2: if (beat) state <= RUN3;
            RUN3: if (beat) state <= START;
            START: if (go_now) begin
                cfg   <= next;
                state <= HEAD;
            end
            STOP: if (room) begin
                put   <= 1'b1;
                putl  <= 1'b1;
                putd  <= {work, clocks};
                alive <= 1'b0;
                state <= HEAD;
            end
            default: state <= HEAD;
        endcase
        if (rst) begin
            state <= HEAD;
            busy  <= 1'b0;
            go    <= 1'b0;
            alive <= 1'b0;
            put   <= 1'b0;
        end
    end
endmodule
