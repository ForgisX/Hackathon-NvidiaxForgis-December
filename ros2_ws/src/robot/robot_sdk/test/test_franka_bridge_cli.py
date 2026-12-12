"""bridge.py's command line, panda-py's part aside (fake.py's Panda): the bridge and, beside it, its relay to the
Franka Hand (hand_relay.py) on the address the robot node and the hand's node reach (--bind), toward the Panda
(--robot). And panda_motion_check.py's own bridge, kept off a running cell bridge's ports."""

import importlib.util
import socket
from pathlib import Path

from robot_sdk.franka import bridge as b
from robot_sdk.franka.fake import FakeJointPosition, FakePanda

REPO = Path(__file__).resolve().parents[5]


def test_the_bridge_starts_its_hand_relay_on_its_own_address_toward_the_panda():
    args = b.arguments(
        ["--robot", "192.168.2.2", "--bind", "127.0.0.1"]
        + ["--command-port", "0", "--state-port", "0", "--hand-port", "0"]
    )
    bridge, relay = b.start(args, FakePanda(), FakeJointPosition)
    try:
        socket.create_connection(("127.0.0.1", relay.port), timeout=1.0).close()
        assert (relay.hand_host, relay.hand_port) == ("192.168.2.2", 1338)
    finally:
        relay.close()
        bridge.close()


def motion_check():
    path = REPO / "tools" / "franka" / "panda_motion_check.py"
    spec = importlib.util.spec_from_file_location("panda_motion_check", path)
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    return check


def ports_of(command: list[str]) -> dict[str, int]:
    return {arg: int(command[i + 1]) for i, arg in enumerate(command) if arg.endswith("-port")}


def test_the_motion_check_s_bridge_takes_none_of_the_cell_bridge_s_ports():
    """It starts a bridge of its own while the cell's may run (47001, 47002, and the hand's 47003)."""
    ports = set(ports_of(motion_check().bridge_command("python", "192.168.2.2")).values())
    assert len(ports) == 3 and not ports & {47001, 47002, 47003}


def test_the_motion_check_s_backend_talks_to_its_own_bridge():
    """The ports its bridge was started on, the state at the backend's own rate."""
    check = motion_check()
    ports = ports_of(check.bridge_command("python", "192.168.2.2"))
    backend = check.backend_for_its_bridge()
    assert (backend.host, backend.command_port, backend.state_port, backend.state_rate_hz) == (
        "127.0.0.1",
        ports["--command-port"],
        ports["--state-port"],
        None,
    )


def test_the_bridge_and_its_relay_listen_before_their_address_exists():
    """At boot (franka-bridge.service) the bridge may start before the cell's port has its address: it listens there
    anyway (IP_FREEBIND), instead of failing and reconnecting to the Panda until the port comes up. 192.0.2.1: a
    documentation address, on no interface."""
    args = b.arguments(
        ["--robot", "192.168.2.2", "--bind", "192.0.2.1"]
        + ["--command-port", "0", "--state-port", "0", "--hand-port", "0"]
    )
    bridge, relay = b.start(args, FakePanda(), FakeJointPosition)
    try:
        assert bridge.command_port and bridge.state_port and relay.port
    finally:
        relay.close()
        bridge.close()
