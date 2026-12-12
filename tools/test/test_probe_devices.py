"""tools/jog/probe_devices.py on a --fake file (devices and events as JSON): no evdev, no hardware."""

import json

from jog.probe_devices import main

DEVICES = [
    {
        "path": "/dev/input/event3",
        "name": "Sony PLAYSTATION(R)3 Controller",
        "id": "054c:0268",
        "readable": True,
    },
    {
        "path": "/dev/input/event4",
        "name": "3Dconnexion SpaceMouse Compact",
        "id": "256f:c635",
        "readable": True,
    },
    {"path": "/dev/input/event5", "name": "Logitech Mouse", "id": "1bcf:0005", "readable": True},
    {"path": "/dev/input/event6", "name": "Some Keyboard", "id": "1234:abcd", "readable": False},
]


def fake(tmp_path, **extra):
    path = tmp_path / "fake.json"
    path.write_text(json.dumps({"devices": DEVICES, **extra}))
    return str(path)


def device_lines(out):
    return {line.split()[0]: line for line in out.splitlines() if line.startswith("/dev/input")}


def test_lists_every_device_with_its_id_and_readability(tmp_path, capsys):
    assert main(["--fake", fake(tmp_path)]) == 0
    lines = device_lines(capsys.readouterr().out)
    assert len(lines) == 4
    assert "054c:0268" in lines["/dev/input/event3"]
    assert "Sony PLAYSTATION(R)3 Controller" in lines["/dev/input/event3"]
    assert "1234:abcd" in lines["/dev/input/event6"]


def test_flags_the_dualshock_3_and_the_spacemouse_only(tmp_path, capsys):
    main(["--fake", fake(tmp_path)])
    lines = device_lines(capsys.readouterr().out)
    assert "DualShock 3" in lines["/dev/input/event3"]
    assert "SpaceMouse" in lines["/dev/input/event4"]
    for other in ("/dev/input/event5", "/dev/input/event6"):
        assert "SpaceMouse" not in lines[other] and "DualShock" not in lines[other]


def test_an_unreadable_device_is_reported(tmp_path, capsys):
    main(["--fake", fake(tmp_path)])
    lines = device_lines(capsys.readouterr().out)
    assert "NOT readable" in lines["/dev/input/event6"]
    assert "NOT readable" not in lines["/dev/input/event3"]


EVENTS = [
    {"t": 0.0, "type": "EV_ABS", "code": "ABS_X", "value": 128},
    {"t": 0.3, "type": "EV_ABS", "code": "ABS_X", "value": 140},
    {"t": 0.5, "type": "EV_KEY", "code": "BTN_SOUTH", "value": 1},
    {"t": 0.6, "type": "EV_SYN", "code": "SYN_REPORT", "value": 0},
    {"t": 1.2, "type": "EV_ABS", "code": "ABS_X", "value": 141},
]
ABSINFO = {"ABS_X": {"min": 0, "max": 255, "value": 128}}


def test_watch_prints_absinfo_each_event_and_the_rate_per_second(tmp_path, capsys):
    assert (
        main(["--fake", fake(tmp_path, events=EVENTS, absinfo=ABSINFO), "--watch", "054c:0268"])
        == 0
    )
    out = capsys.readouterr().out
    assert "ABS_X: min 0, max 255, value 128" in out
    assert "EV_ABS ABS_X 140" in out and "EV_KEY BTN_SOUTH 1" in out
    assert "SYN_REPORT" not in out
    rates = [line for line in out.splitlines() if line.startswith("rate")]
    assert rates[0] == "rate (events/s): ABS_X 2, BTN_SOUTH 1"
    assert rates[-1] == "rate (events/s): ABS_X 1"


def test_a_second_without_events_reports_a_silent_rate(tmp_path, capsys):
    events = [
        {"t": 0.1, "type": "EV_ABS", "code": "ABS_X", "value": 1},
        {"t": 2.5, "type": "EV_ABS", "code": "ABS_X", "value": 2},
    ]
    main(["--fake", fake(tmp_path, events=events), "--watch", "054c:0268"])
    rates = [line for line in capsys.readouterr().out.splitlines() if line.startswith("rate")]
    assert rates == [
        "rate (events/s): ABS_X 1",
        "rate (events/s): none",
        "rate (events/s): ABS_X 1",
    ]


def test_watch_of_an_unknown_id_fails(tmp_path, capsys):
    assert main(["--fake", fake(tmp_path, events=EVENTS), "--watch", "dead:beef"]) == 1
    assert "dead:beef" in capsys.readouterr().out


def test_watch_of_an_unreadable_device_fails(tmp_path, capsys):
    assert main(["--fake", fake(tmp_path, events=EVENTS), "--watch", "1234:abcd"]) == 1
    assert "not readable" in capsys.readouterr().out


def test_spacemouse_ids_are_256f_or_3dconnexions_under_logitechs_046d(tmp_path, capsys):
    ids = {
        "046d:c52b": False,
        "046d:c635": True,
        "046d:c600": True,
        "046d:c6ff": True,
        "046d:c5ff": False,
        "046d:c700": False,
        "256f:c652": True,
    }
    devices = [
        {"path": f"/dev/input/event{n}", "name": "x", "id": i} for n, i in enumerate(ids, start=10)
    ]
    path = tmp_path / "f.json"
    path.write_text(json.dumps({"devices": devices}))
    main(["--fake", str(path)])
    lines = device_lines(capsys.readouterr().out)
    assert {i: "SpaceMouse" in lines[d["path"]] for i, d in zip(ids, devices, strict=True)} == ids


def test_watch_of_an_id_shared_by_several_nodes_says_which_is_watched(tmp_path, capsys):
    devices = [
        {"path": "/dev/input/event7", "name": "a", "id": "054c:0268"},
        {"path": "/dev/input/event8", "name": "a motion", "id": "054c:0268"},
    ]
    path = tmp_path / "f.json"
    path.write_text(json.dumps({"devices": devices, "events": EVENTS}))
    assert main(["--fake", str(path), "--watch", "054c:0268"]) == 0
    out = capsys.readouterr().out
    assert "2 nodes have id 054c:0268: /dev/input/event7, /dev/input/event8" in out
    assert "watching /dev/input/event7" in out


def test_watch_takes_an_event_path_too(tmp_path, capsys):
    assert main(["--fake", fake(tmp_path, events=EVENTS), "--watch", "/dev/input/event4"]) == 0
    assert "EV_ABS ABS_X 140" in capsys.readouterr().out
    assert main(["--fake", fake(tmp_path, events=EVENTS), "--watch", "/dev/input/event99"]) == 1
