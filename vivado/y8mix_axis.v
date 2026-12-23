// The accelerator as a block for a Vivado block design: two AXI streams, a clock, a reset.
// ARRAY chooses the arithmetic: 0 fixed, 1 packed, 2 planes, 3 own.
module y8mix_axis #(parameter ARRAY = 1) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK", X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axis:m_axis, ASSOCIATED_RESET aresetn" *)
    input  wire        aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST", X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire        aresetn,
    input  wire [63:0] s_axis_tdata,
    input  wire        s_axis_tvalid, s_axis_tlast,
    output wire        s_axis_tready,
    output wire [63:0] m_axis_tdata,
    output wire [7:0]  m_axis_tkeep,
    output wire        m_axis_tvalid, m_axis_tlast,
    input  wire        m_axis_tready,
    output reg  [3:0]  led                          // number of finished pictures, binary
);
    reg  [1:0]  rst;
    wire [3:0]  state;
    always @(posedge aclk) begin
        rst <= {rst[0], !aresetn};
        if (m_axis_tvalid && m_axis_tready && m_axis_tlast) led <= led + 1'b1;
        if (rst[1]) led <= 0;
    end
    assign m_axis_tkeep = 8'hff;
    mx_core #(.ARRAY(ARRAY)) u_core (.clk(aclk), .rst(rst[1]), .s_tdata(s_axis_tdata), .s_tvalid(s_axis_tvalid), .s_tready(s_axis_tready),
        .m_tdata(m_axis_tdata), .m_tvalid(m_axis_tvalid), .m_tlast(m_axis_tlast), .m_tready(m_axis_tready), .o_state(state));
endmodule
