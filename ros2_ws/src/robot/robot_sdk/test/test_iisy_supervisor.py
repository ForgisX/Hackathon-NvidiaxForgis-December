"""The iisy's driver supervisor (robot_sdk.iisy.supervisor) over a fake driver: no ROS, no process started."""

import os
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path

import yaml
from robot_sdk.iisy import fake
from robot_sdk.iisy import supervisor as sup
from robot_sdk.iisy.supervisor import Supervisor


class FakeProcess:
    def __init__(self, log: list[str]) -> None:
        self.log = log
        self.running = True
        log.append("start")

    def alive(self) -> bool:
        return self.running

    def end(self) -> None:
        self.running = False
        self.log.append("end")


class FakeLifecycle:
    """robot_manager: activation succeeds at the `links_at`-th try; then `active_for` state answers of "active"."""

    def __init__(self, log: list[str], links_at: int = 3, active_for: int = 2) -> None:
        self.log, self.links_at, self.active_for = log, links_at, active_for
        self.there = True
        self.configures = True
        self.tries = 0
        self.answers = 0
        self.activate_s = (
            0.0  # how long a try lasts (the real one: up to 10 s, waiting for the robot)
        )
        self.label = "inactive"  # its state until linked
        # the controller manager's answers, one per call; the last one repeats
        self.controller_states: list[dict[str, str]] = [dict.fromkeys(sup.CONTROLLERS, "inactive")]
        # controllers() calls, counted (not in the log: other tests compare it)
        self.asks = self.asks_before_activate = 0

    def wait(self, timeout_s: float) -> bool:
        return self.there

    def configure(self) -> bool:
        self.log.append("configure")
        return self.configures

    def activate(self) -> bool:
        self.tries += 1
        self.log.append("activate")
        time.sleep(self.activate_s)
        return self.tries >= self.links_at

    def controllers(self) -> dict[str, str]:
        self.asks += 1
        if self.tries == 0:
            self.asks_before_activate += 1
        if len(self.controller_states) > 1:
            return self.controller_states.pop(0)
        return self.controller_states[0]

    def state(self) -> str:
        if self.tries < self.links_at:
            return self.label
        self.answers += 1
        return "active" if self.answers <= self.active_for else "inactive"


def supervisor(
    log: list[str], lifecycle: FakeLifecycle, port: str | None = None, **kwargs
) -> Supervisor:
    return Supervisor(
        launch=lambda: FakeProcess(log),
        lifecycle=lifecycle,
        port_issue=lambda: port,
        startup_s=0.0,
        watch_s=0.01,
        retry_s=0.01,
        **kwargs,
    )


def test_a_round_starts_configures_activates_until_linked_watches_then_ends_the_driver():
    log: list[str] = []
    lifecycle = FakeLifecycle(log)
    ended = supervisor(log, lifecycle).round()
    assert log == ["start", "configure", "activate", "activate", "activate", "end"]
    assert "the RSI link dropped (robot_manager is inactive)" in ended and lifecycle.answers == 3


def test_after_a_drop_the_next_link_is_a_fresh_driver_never_the_same_one_activated_again():
    """2026-12-11: a second activation of the same driver process ended in a torque fault on A2 and A3."""
    log: list[str] = []
    s = supervisor(log, FakeLifecycle(log, links_at=1, active_for=1))
    s.round()
    s.lifecycle = FakeLifecycle(log, links_at=1, active_for=1)
    s.round()
    assert log == ["start", "configure", "activate", "end"] * 2
    # between an "end" and the next "activate" there is always a "start"
    for i, entry in enumerate(log):
        if entry == "activate" and "end" in log[:i]:
            last_end = max(k for k in range(i) if log[k] == "end")
            assert "start" in log[last_end:i]


def test_a_taken_port_starts_no_second_driver():
    log: list[str] = []
    ended = supervisor(log, FakeLifecycle(log), port="UDP port 59152 is taken").round()
    assert log == [] and "wasn't started: UDP port 59152 is taken" in ended


def test_a_driver_that_can_t_be_reached_or_configured_is_ended():
    log: list[str] = []
    lifecycle = FakeLifecycle(log)
    lifecycle.there = False
    assert "didn't appear" in supervisor(log, lifecycle).round()
    assert log == ["start", "end"]
    log.clear()
    lifecycle = FakeLifecycle(log)
    lifecycle.configures = False
    s = supervisor(log, lifecycle)
    s.stop.wait = lambda timeout=None: False  # no real waiting between the tries
    assert "couldn't be configured" in s.round()
    assert log == ["start", *["configure"] * sup.CONFIGURE_TRIES, "end"]


def test_a_driver_whose_process_dies_while_linked_is_ended_and_reported():
    log: list[str] = []
    processes: list[FakeProcess] = []

    class Dying(FakeLifecycle):
        def state(self) -> str:
            processes[-1].running = False  # the launch ended by itself
            return "active"

    s = supervisor(log, Dying(log, links_at=1))
    s.launch = lambda: processes.append(FakeProcess(log)) or processes[-1]
    assert "the driver's process ended" in s.round()
    assert log == ["start", "configure", "activate", "end"]


def test_stop_ends_the_driver_and_the_rounds():
    log: list[str] = []
    stop = threading.Event()
    lifecycle = FakeLifecycle(log, links_at=1, active_for=10**9)
    s = supervisor(log, lifecycle, stop=stop)
    thread = threading.Thread(target=s.run)
    thread.start()
    while lifecycle.answers < 3:
        pass
    stop.set()
    thread.join(timeout=5.0)
    assert (
        not thread.is_alive() and log == ["start", "configure", "activate", "end"] and s.rounds == 1
    )


def test_tries_refused_at_once_are_paused_not_spun_and_a_driver_that_can_t_be_activated_is_ended(
    monkeypatch,
):
    """An activation answered "no" at once isn't a wait for the robot: 50 ms between the tries (RSI allows ~0.4 s),
    and a robot_manager in another state than inactive is never activated again: a fresh driver."""
    log: list[str] = []
    lifecycle = FakeLifecycle(log, links_at=4, active_for=0)
    s = supervisor(log, lifecycle)
    pauses = []
    wait = s.stop.wait
    monkeypatch.setattr(s.stop, "wait", lambda t=None: pauses.append(t) or wait(0))
    s.round()
    assert log.count("activate") == 4 and pauses.count(sup.REFUSED_PAUSE_S) == 3
    assert sup.REFUSED_PAUSE_S < 0.4
    # tries that waited for the robot: no pause between them
    log.clear()
    pauses.clear()
    lifecycle = FakeLifecycle(log, links_at=2, active_for=0)
    lifecycle.activate_s = sup.REFUSED_S + 0.05
    s.lifecycle = lifecycle
    s.round()
    assert sup.REFUSED_PAUSE_S not in pauses
    # a driver that says no because it isn't inactive (unconfigured again, finalized): ended, not tried again
    log.clear()
    lifecycle = FakeLifecycle(log, links_at=100)
    lifecycle.label = "unconfigured"
    s.lifecycle = lifecycle
    assert "robot_manager is unconfigured: it can't be activated" in s.round()
    assert log == ["start", "configure", "activate", "end"]


def test_a_signal_ends_the_driver_at_once_even_while_a_try_at_activating_waits():
    log: list[str] = []
    lifecycle = FakeLifecycle(log, links_at=10**9)
    lifecycle.activate_s = 1.0
    s = supervisor(log, lifecycle)
    thread = threading.Thread(target=s.run)
    thread.start()
    while "activate" not in log:
        time.sleep(0.01)
    began = time.monotonic()
    s.shutdown()  # what SIGINT and SIGTERM call
    assert "end" in log and time.monotonic() - began < 0.5  # ended now, not after the try
    thread.join(timeout=5.0)
    assert not thread.is_alive() and s.rounds == 1 and s.process is None


# ----- whose processes it ends: its own group's, from its file; never a process by its name
def group_of(*command: str) -> subprocess.Popen:
    """A process in a group of its own, as the driver's launch is started."""
    return subprocess.Popen(command, start_new_session=True)  # noqa: S603 (the test's own sleep)


def test_a_driver_left_by_a_supervisor_before_is_ended_by_its_group_and_nothing_else(tmp_path):
    file = tmp_path / "iisy_driver.pgid"
    assert "no driver left" in sup.end_leftover(file)  # no file
    # a group that has a driver's process in it (a sleep named as the driver's launch)
    left = group_of("bash", "-c", "exec -a kuka_rsi_driver_startup sleep 60")
    other = group_of(
        "bash", "-c", "exec -a kuka_rsi_driver_by_hand sleep 60"
    )  # the same name, not in the file
    try:
        file.write_text(f"{left.pid}\n")
        time.sleep(0.2)
        assert left.pid in sup.group_members(left.pid)
        assert f"process group {left.pid}" in sup.end_leftover(file)
        assert left.wait(timeout=5.0) == -signal.SIGINT and not file.exists()
        assert other.poll() is None  # never ended by its name
        # a number reused by something that isn't a driver: left alone
        file.write_text(f"{other.pid}\n")
        plain = group_of("sleep", "60")
        try:
            file.write_text(f"{plain.pid}\n")
            time.sleep(0.2)
            assert "no driver left" in sup.end_leftover(file)
            assert plain.poll() is None
        finally:
            plain.kill()
        # this process's own group, or nonsense: left alone
        file.write_text(f"{os.getpgid(0)}\n")
        assert "left alone" in sup.end_leftover(file)
        file.write_text("not a number\n")
        assert "no driver left" in sup.end_leftover(file)
    finally:
        for process in (left, other):
            if process.poll() is None:
                process.kill()


def test_the_driver_s_process_is_a_group_of_its_own_written_to_its_file_and_ended_whole(tmp_path):
    file = tmp_path / "state" / "iisy_driver.pgid"
    # a launch that starts a child: both in the group
    process = sup.DriverProcess(["sh", "-c", "sleep 60 | sleep 60"], file)
    try:
        time.sleep(0.3)
        assert int(file.read_text()) == process.process.pid == os.getpgid(process.process.pid)
        assert process.alive() and len(sup.group_members(process.process.pid)) == 3
        began = time.monotonic()
        process.end()
        assert (
            time.monotonic() - began < 2.0
        )  # as soon as the group is gone, not after the whole wait
        assert not process.alive() and sup.group_members(process.process.pid) == {}
        assert not file.exists()
        process.end()  # again (the signal's, then the round's): nothing left to end
    finally:
        if process.alive():
            os.killpg(process.process.pid, signal.SIGKILL)


def test_only_one_supervisor_at_a_time(tmp_path):
    path = tmp_path / "state" / "iisy_driver.lock"
    first = sup.only_supervisor(path)
    assert first is not None
    assert sup.only_supervisor(path) is None  # held
    first.close()
    second = sup.only_supervisor(path)
    assert second is not None
    second.close()


def test_the_supervisor_s_files_are_under_the_user_s_state_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    assert sup.lock_file() == tmp_path / "robot_sdk" / "iisy_driver.lock"
    assert sup.driver_file() == tmp_path / "robot_sdk" / "iisy_driver.pgid"


def test_the_controller_settings_given_to_the_driver_are_kuka_s_plus_what_the_backend_needs():
    """KUKA's joint_trajectory_controller file, with interpolate_from_desired_state (a goal starts from the
    command, not from the measured joints) and constraints (the controller aborts when the arm doesn't follow)."""
    ours = yaml.safe_load(sup.JTC_CONFIG.read_text())["/**/joint_trajectory_controller"][
        "ros__parameters"
    ]
    assert ours["interpolate_from_desired_state"] is True
    assert ours["joints"] == [f"joint_{i}" for i in range(1, 7)]
    assert ours["command_interfaces"] == ["position"] and ours["state_interfaces"] == ["position"]
    for joint in ours["joints"]:
        assert ours["constraints"][joint] == {
            "trajectory": fake.PATH_TOLERANCE_RAD,
            "goal": fake.GOAL_TOLERANCE_RAD,
        }
    assert ours["constraints"]["goal_time"] == fake.GOAL_TIME_S
    kuka = Path(
        "/opt/ros/jazzy/share/kuka_rsi_driver/config/joint_trajectory_controller_config.yaml"
    )
    if kuka.is_file():  # where KUKA's driver is installed: nothing of its file lost
        theirs = yaml.safe_load(kuka.read_text())["/**/joint_trajectory_controller"]
        assert {k: ours[k] for k in theirs["ros__parameters"]} == theirs["ros__parameters"]


def test_the_driver_s_command_is_the_one_that_linked_on_the_arm_with_our_controller_settings():
    assert sup.driver_command("lbr_iisy11_r1300", "172.32.1.20", 59152) == [
        "ros2",
        "launch",
        "kuka_rsi_driver",
        "startup.launch.py",
        "robot_family:=lbr_iisy",
        "robot_model:=lbr_iisy11_r1300",
        "driver_version:=rsi_only",
        "client_ip:=172.32.1.20",
        "client_port:=59152",
        f"jtc_config:={sup.JTC_CONFIG}",
        "lock_memory:=false",
    ]
    assert sup.JTC_CONFIG.is_file()
    environment = sup.driver_environment()
    assert (
        environment["ROS_DOMAIN_ID"] == "42"
        and environment["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"
    )


def test_the_port_check_tells_a_taken_port_from_a_missing_address():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as taken:
        taken.bind(("127.0.0.1", 0))
        port = taken.getsockname()[1]
        issue = sup.port_issue("127.0.0.1", port)
        assert "is taken: another RSI driver runs" in issue and "not this supervisor's" in issue
    assert sup.port_issue("127.0.0.1", port) is None  # free again, and left free
    assert "this computer has no address 192.0.2.7" in sup.port_issue("192.0.2.7", port)


READY = dict.fromkeys(sup.CONTROLLERS, "inactive")
LOADING = dict(READY, joint_trajectory_controller="unconfigured")


def test_the_first_activation_waits_for_kuka_s_controllers(monkeypatch):
    """On the Jetson the trajectory controller's spawner was still running when activation began; each try blocks
    the controller manager 10 s, the spawner died, and every link then ended in the driver's Stop (2026-12-11)."""
    monkeypatch.setattr(sup, "CONTROLLERS_POLL_S", 0.0)
    log: list[str] = []
    lifecycle = FakeLifecycle(log, links_at=1, active_for=0)
    lifecycle.controller_states = [{}, LOADING, LOADING, READY]
    result = supervisor(log, lifecycle).round()
    assert "activate" in log
    assert lifecycle.asks_before_activate == 4  # asked until all were inactive, then activated
    assert "LINKED" not in result  # (the fake's link drops at once)
    assert "the RSI link dropped" in result


def test_controllers_never_ready_end_the_round_with_their_states():
    log: list[str] = []
    lifecycle = FakeLifecycle(log)
    lifecycle.controller_states = [LOADING]
    result = supervisor(log, lifecycle, controllers_wait_s=0.05).round()
    assert "activate" not in log and "configure" not in log
    assert "KUKA's controllers not ready in 0.05 s" in result
    assert "joint_trajectory_controller unconfigured" in result
    assert log[-1] == "end"  # the driver ended: the next round starts a fresh one


def test_a_link_whose_controllers_can_t_be_switched_on_ends_the_round(monkeypatch):
    """A try that ends after REFUSED_S but well before the 10 s wait: the robot's packet came, the driver couldn't
    switch the controllers on (and sent RSI's Stop). Not tried again on that driver."""
    monkeypatch.setattr(sup, "REFUSED_S", 0.0)
    log: list[str] = []
    lifecycle = FakeLifecycle(log, links_at=99)
    lifecycle.controller_states = [READY, LOADING]
    result = supervisor(log, lifecycle).round()
    assert log.count("activate") == 1
    assert "linked, but the controllers couldn't be switched on" in result
