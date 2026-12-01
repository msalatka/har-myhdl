module tb_har_core_P1_K561;

reg clk;
reg reset;
reg we;
reg [0:0] wsel;
reg [0:0] wlane;
reg [15:0] waddr;
reg [31:0] wdata;
reg x_valid;
reg [7:0] x_data;
wire done;
wire [2:0] cls;

initial begin
    $from_myhdl(
        clk,
        reset,
        we,
        wsel,
        wlane,
        waddr,
        wdata,
        x_valid,
        x_data
    );
    $to_myhdl(
        done,
        cls
    );
end

har_core_P1_K561 dut(
    clk,
    reset,
    we,
    wsel,
    wlane,
    waddr,
    wdata,
    x_valid,
    x_data,
    done,
    cls
);

endmodule
