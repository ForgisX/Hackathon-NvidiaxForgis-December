import socket
import threading
import time

import pytest
from gripper_system.rg2ft import RG2FT
from pymodbus.client import ModbusTcpClient
from pymodbus.server import ServerStop, StartTcpServer
from pymodbus.simulator import DataType, SimData, SimDevice


@pytest.fixture(scope="module")
def box():
    """A Modbus TCP server standing in for the Compute Box (device 65, 300 registers), the RG2FT under test, and a
    plain client (probe) to set the registers the gripper reports and read back the ones it is commanded with."""
    device = SimDevice(65, simdata=SimData(0, count=300, values=0, datatype=DataType.REGISTERS))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = threading.Thread(
        target=StartTcpServer,
        kwargs={"context": device, "address": ("127.0.0.1", port)},
        daemon=True,
    )
    server.start()
    probe = ModbusTcpClient("127.0.0.1", port=port)
    deadline = time.time() + 5.0
    while not probe.connect() and time.time() < deadline:
        time.sleep(0.05)
    gripper = RG2FT("127.0.0.1", port=port)
    gripper.connect()
    yield gripper, probe
    gripper.close()
    probe.close()
    ServerStop()


def test_read_state_decodes_registers(box) -> None:
    gripper, probe = box
    raw = [0] * RG2FT.STATE_COUNT
    # left: fx 12.3 N, fy -4.5 N, fz 0, tx 2.5 Nm, ty -0.01 Nm, tz 0
    raw[2:8] = [123, 0x10000 - 45, 0, 250, 0x10000 - 1, 0]
    raw[9] = 3  # right F/T status
    raw[18] = 150  # left proximity 15 mm
    raw[23] = 512  # width 51.2 mm
    raw[24:26] = [1, 0]  # busy, no grip
    probe.write_registers(RG2FT.STATE_ADDR, raw, device_id=65)

    state = gripper.read_state()

    assert state.left_wrench.fx == pytest.approx(12.3)
    assert state.left_wrench.fy == pytest.approx(-4.5)
    assert state.left_wrench.tx == pytest.approx(2.5)
    assert state.left_wrench.ty == pytest.approx(-0.01)
    assert state.right_ft_status == 3
    assert state.left_proximity_m == pytest.approx(0.015)
    assert state.width_m == pytest.approx(0.0512)
    assert state.busy and not state.grip_detected

    # width -0.4 mm: fingertips pressed together
    probe.write_registers(RG2FT.STATE_ADDR + 23, [0x10000 - 4], device_id=65)
    assert gripper.read_state().width_m == pytest.approx(-0.0004)


def test_commands_write_registers(box) -> None:
    gripper, probe = box

    def registers(address: int, count: int) -> list[int]:
        return probe.read_holding_registers(address, count=count, device_id=65).registers

    gripper.grip(0.05, 20.0)
    assert registers(2, 3) == [200, 500, 1]  # force 0.1 N, width 0.1 mm, grip
    gripper.stop()
    assert registers(4, 1) == [0]
    gripper.zero_ft()
    assert registers(0, 1) == [1]
    with pytest.raises(ValueError):
        gripper.grip(0.2, 20.0)
