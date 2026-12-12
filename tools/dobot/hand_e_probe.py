"""A Robotiq Hand-E on a Dobot's tool connector: the questions to answer on the arm before its node runs.
Nothing moves: no motion command is sent, no register of the
gripper is written (so it isn't activated either), only its status is read.

What it changes on the controller, all of it what the robot node or the gripper's node do anyway:
- RequestControl() on its first dashboard client, as the robot node at connect (the remote control to TCP/IP; V4.6,
  refused while the arm is enabled; V4.5 doesn't have it);
- the tool's RS-485 line: SetTool485(115200,"N",1), the Hand-E's (the robot node sets it at connect);
- a Modbus master on the tool's port, made then closed, twice: ModbusCreate("127.0.0.1",60000,9,1) and with isRTU 0
  (the guide's own example passes 0 and calls it RTU), a status read (GetInRegs) on each, ModbusClose.

The steps:
1. The dashboard (29999): a first client (RobotMode, then RequestControl), then a second one at the same time: is it
   taken, and does the first still answer (the node's `via: dashboard` is a second client next to the robot node's)?
2. The tool's line (on the second client when it was taken, else the first).
3. Port 60000 (the tool's RS-485): open? Then ONE status read of the Hand-E (FC 4 at 0x07D0, 3 registers, slave 9)
   in raw Modbus RTU frames, then one in Modbus TCP frames: which one the controller speaks there.
4. The controller's own Modbus master, isRTU 1 then 0 (on the same client as 2).

It ends with the cell.yaml line to use: gripper.via rtu or modbus_tcp (port 60000: no second dashboard client), else
dashboard (with is_rtu). Run it with the cell stopped (`systemctl --user stop cell` on the Jetson), from the Jetson or
the laptop on the cell's network, from the repo's root:

    uv run python tools/dobot/hand_e_probe.py --fake                   # a dry run on the fake controller
    uv run python tools/dobot/hand_e_probe.py --host 192.168.5.1
"""

import argparse
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "robot" / "robot_sdk"))
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "gripper" / "gripper_system"))
from gripper_system.robotiq import STATUS, fields, from_registers  # noqa: E402
from gripper_system.robotiq_2f import Robotiq2F, RobotiqModbusTcp  # noqa: E402
from robot_sdk.dobot.fake import FakeDobot  # noqa: E402
from robot_sdk.dobot.protocol import Dashboard, Reply, meaning  # noqa: E402

LINE = (115200, "N", 1)


def described(values: dict[str, int]) -> str:
    return ", ".join(f"{name} {values[name]}" for name in ("ACT", "STA", "OBJ", "FLT", "POS"))


def free_port() -> int:
    """A local port nothing listens on (the fake's port 60000 closed)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--host", default="192.168.5.1", help="the robot's address (LAN1's default)"
    )
    parser.add_argument(
        "--slave", type=int, default=9, help="the Hand-E's Modbus address (Robotiq's default)"
    )
    parser.add_argument(
        "--timeout", type=float, default=1.0, help="seconds per request on port 60000"
    )
    parser.add_argument(
        "--dashboard-timeout",
        type=float,
        default=2.0,
        help="seconds per dashboard command (the node's)",
    )
    parser.add_argument("--dashboard-port", type=int, default=29999)
    parser.add_argument("--tool-port", type=int, default=60000)
    parser.add_argument(
        "--fake", action="store_true", help="the fake controller instead of the robot"
    )
    parser.add_argument(
        "--fake-framing",
        choices=("rtu", "tcp"),
        default="rtu",
        help="with --fake: what its port 60000 takes (rtu: a master's isRTU 1; tcp: isRTU 0)",
    )
    parser.add_argument(
        "--fake-closed", action="store_true", help="with --fake: its port 60000 closed to the LAN"
    )
    parser.add_argument(
        "--fake-one-client",
        action="store_true",
        help="with --fake: its dashboard takes one client only",
    )
    parser.add_argument(
        "--fake-drops-first",
        action="store_true",
        help="with --fake: a new dashboard client drops the one before",
    )
    parser.add_argument(
        "--fake-garble",
        action="append",
        default=[],
        metavar="COMMAND",
        help="with --fake: replies garbled",
    )
    return parser


def main(argv=None, fake: FakeDobot | None = None) -> int:
    args = parser().parse_args(argv)
    # the controller's ports, as named in the report (a fake serves them on other local ports)
    args.dashboard_name, args.tool_name = args.dashboard_port, args.tool_port
    own = None  # a fake made here, closed here (a test's own: the test's)
    if args.fake:
        if fake is None:
            fake = own = FakeDobot(hand_e=True, tool_framing=args.fake_framing)
        server = fake.dashboard_server(
            1 if args.fake_one_client else None, args.fake_drops_first, set(args.fake_garble)
        )
        tool = free_port() if args.fake_closed else fake.tool_port().port
        args.host, args.dashboard_port, args.tool_port = "127.0.0.1", server.port, tool
    try:
        return probe(args)
    finally:
        if own is not None:
            own.close()


def ask(client: Dashboard | None, text: str, what: str) -> Reply | None:
    """One dashboard command; None, said, when it gets no reply or a garbled one (the next steps go on)."""
    if client is None:
        return None
    try:
        return client.call(text)
    except ValueError as e:
        print(f"{what}: a garbled reply to {text} ({e})")
    except OSError as e:  # the Dashboard's ConnectionError
        print(f"{what}: no reply to {text} ({e})")
    return None


def probe(args) -> int:
    print(
        f"the Dobot at {args.host}: nothing moves, no gripper register written (so not activated); it sends "
        'RequestControl(), SetTool485(115200,"N",1), and makes then closes a Modbus master on the tool\'s port'
    )
    found: dict[str, bool] = {}

    # 1. the dashboard: a first client holding control, then a second one at the same time
    first: Dashboard | None = Dashboard(args.host, args.dashboard_port, args.dashboard_timeout)
    second: Dashboard | None = Dashboard(args.host, args.dashboard_port, args.dashboard_timeout)
    reply = ask(first, "RobotMode()", f"the dashboard ({args.dashboard_name})")
    if reply is None:
        first = None
    else:
        print(f"the dashboard ({args.dashboard_name}): RobotMode {reply.values}")
        reply = ask(first, "RequestControl()", "control")
        if reply is not None:
            said = "taken" if reply.ok else f"answered {reply.error_id} ({meaning(reply.error_id)})"
            print(f"control (RequestControl, as the robot node at connect): {said}")
    two = False
    if first is not None:
        if ask(second, "RobotMode()", f"a second client on {args.dashboard_name}") is None:
            print(f"a second client on {args.dashboard_name}: refused")
            second = None
        elif ask(first, "RobotMode()", "the first client, after the second came") is None:
            print(f"a second client on {args.dashboard_name}: accepted, but it drops the first")
            first = None
        else:
            two = True
            print(f"a second client on {args.dashboard_name}: accepted, the first still answers")
    else:
        second = None
    client = second if second is not None else first  # the gripper node's place when there are two

    # 2. the tool's line
    baud, parity, stop = LINE
    line = f'SetTool485({baud},"{parity}",{stop})'
    reply = ask(client, line, "the tool's RS-485")
    if reply is not None:
        said = "set" if reply.ok else f"answered {reply.error_id} ({meaning(reply.error_id)})"
        print(f"the tool's RS-485 to {baud} 8{parity}{stop}: {line} {said}")

    # 3. port 60000: open, then one status read in each framing
    try:
        socket.create_connection((args.host, args.tool_port), args.timeout).close()
        print(f"port {args.tool_name}: open")
        tool_port = True
    except OSError as e:
        print(f"port {args.tool_name}: closed ({e})")
        tool_port = False
    if tool_port:
        for via, kind, name in (
            ("rtu", Robotiq2F, "Modbus RTU"),
            ("modbus_tcp", RobotiqModbusTcp, "Modbus TCP"),
        ):
            gripper = kind(
                args.host,
                args.tool_port,
                args.slave,
                args.timeout,
                hint="nothing answered these frames",
            )
            try:
                values = gripper._read()  # noqa: SLF001 (one status read, no write)
                print(f"  {name}: the Hand-E answered: {described(values)}")
                found[via] = True
            except Exception as e:  # noqa: BLE001 (the probe reports whatever it got)
                print(f"  {name}: no answer ({e})")
            finally:
                gripper.close()

    # 4. the controller's own Modbus master, isRTU 1 then 0
    masters: dict[int, bool] = {}
    for is_rtu in (1, 0):
        masters[is_rtu] = master(client, args.slave, is_rtu)

    for c in (first, second):
        if c is not None:
            c.close()

    for via in ("rtu", "modbus_tcp"):
        if found.get(via):
            print(f"cell.yaml: gripper: {{model: hand_e, via: {via}}}")
            return 0
    if two and any(masters.values()):
        isrtu_0 = "" if masters[1] else ", is_rtu: false"
        print(f"cell.yaml: gripper: {{model: hand_e, via: dashboard{isrtu_0}}}")
        return 0
    print(
        "no connection works: the Hand-E on the tool connector and powered (its LED), the robot's address, the tool's "
        "RS-485 (DobotStudio Pro); a dashboard that takes one client only, or drops the first for a second, rules out "
        "via dashboard beside the robot node"
    )
    return 1


def master(client: Dashboard | None, slave: int, is_rtu: int) -> bool:
    """A master on the tool's port with this isRTU, one status read through it, the master closed: did it answer?"""
    what = f"the dashboard's Modbus master, isRTU {is_rtu}"
    create = f'ModbusCreate("127.0.0.1",60000,{slave},{is_rtu})'
    reply = ask(client, create, what)
    if reply is None:
        return False
    numbers = reply.numbers()
    if not reply.ok or len(numbers) != 1:
        print(
            f"{what}: {create} answered {reply.error_id} ({meaning(reply.error_id)}), {{{reply.values}}}: 5 masters "
            "taken? (a script or plugin in DobotStudio Pro; a controller restart frees them)"
        )
        return False
    index = int(numbers[0])
    try:
        status = ask(client, f"GetInRegs({index},{STATUS},3)", what)
        if status is None:
            return False
        values = status.numbers()
        if status.ok and len(values) == 3 and all(0 <= v <= 0xFFFF and v == int(v) for v in values):
            print(
                f"{what}: the Hand-E answered: {described(fields(from_registers([int(v) for v in values])))}"
            )
            return True
        print(
            f"{what}: no answer (GetInRegs answered {status.error_id} ({meaning(status.error_id)}), "
            f"{{{status.values}}}): is the Hand-E plugged into the tool connector and powered?"
        )
        return False
    finally:
        ask(client, f"ModbusClose({index})", what)


if __name__ == "__main__":
    sys.exit(main())
