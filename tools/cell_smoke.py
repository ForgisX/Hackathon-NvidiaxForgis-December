#!/usr/bin/env python3
"""Every cell checked through cell_api, the way a team reaches it, from the laptop on the event's Wi-Fi.

  uv run python tools/cell_smoke.py                    read-only: capabilities, the arm, the gripper, the cameras'
                                                       calibration (nothing moves)
  uv run python tools/cell_smoke.py --moves            also, per cell, after you confirm someone is at its e-stop:
                                                       the gripper opened and closed, the last joint turned 6 deg
                                                       slowly and back, a move stopped halfway
  uv run python tools/cell_smoke.py UR3_1 KUKA_iisy_1  only these cells

The address: cell.yaml's gateway.bind on the Wi-Fi (192.168.252.x). The token (never in the repo): the Jetson's
~/cell_data/gateway_token, read over ssh with the laptop's key (tools/prepare_jetson.py <cell> --only connect).
"""

import argparse
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml
from cell_api import Cell, CellError

REPO = Path(__file__).resolve().parents[1]
CELLS = ["UR3_1", "UR12e_1", "UR12e_2", "Fairino_FR3_1", "Dobot_Nova5_1", "Dobot_CR5A_1", "UFactory_850_1",
         "UFactory_850_2", "UFactory_850_3", "KUKA_iisy_1", "Franka_Panda_1"]
WRIST_TURN = 0.1  # rad (about 6 deg), the last joint only
WRIST_SPEED = 0.2  # rad/s


def profile(cell):
    p = yaml.safe_load((REPO / "cells" / cell / "cell.yaml").read_text())
    gw = p.get("gateway") or {}
    hosts = [h for h in gw.get("bind", []) if str(h).startswith("192.168.252.")] or list(gw.get("bind", []))
    token = None
    if hosts:  # the Jetson's own; -n: ssh never reads this script's stdin (its prompts)
        r = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", f"HostKeyAlias=jetson-{cell}",
                            f"{p['jetson']['user']}@{hosts[0]}", "cat ~/cell_data/gateway_token"],
                           capture_output=True, text=True, timeout=20)
        token = r.stdout.strip() or None
    return hosts[0] if hosts else None, gw.get("port", 5560), token, (p.get("cameras") or {}).keys()


def mm(width):
    return "nan" if width is None or (isinstance(width, float) and math.isnan(width)) else f"{width * 1000:.1f} mm"


def read_only(c, cams, out):
    caps = c.capabilities()
    out["robot"] = caps.get("robot", "?")
    s = c.state()
    out["arm"] = f"{s['mode']}, age {s['age_s'] * 1000:.0f} ms"
    g = c.gripper_state()
    out["gripper"] = mm(g.get("width"))
    try:
        cs = c.calibration_status()
        prog = cs.get("progress") or {}
        res = prog.get("result")
        out["calibration"] = ("calibrated" if res else "not calibrated") + (f" ({cs.get('state')})" if cs.get("state") else "")
    except CellError as e:
        out["calibration"] = f"no answer ({str(e)[:50]})"
    return caps, s


def ask(cell):
    a = input(f"\n  {cell}: someone at its e-stop, the gripper's path clear? Enter = go, s = skip moves, q = quit: ")
    return {"": "go", "s": "skip", "q": "quit"}.get(a.strip().lower(), "skip")


def moves(c, caps, s, out):
    if s["mode"] != "ready":
        out["moves"] = f"skipped: mode {s['mode']} (c.enable() or c.recover() first)"
        return
    t0 = time.time(); c.gripper_open(); w_open = c.gripper_state().get("width")
    c.gripper_close(); w_closed = c.gripper_state().get("width")
    out["gripper moves"] = f"open {mm(w_open)}, closed {mm(w_closed)} ({time.time() - t0:.1f} s)"

    q0 = list(s["position"])
    hi = (caps.get("joint_max") or [math.inf] * len(q0))[-1]
    step = WRIST_TURN if q0[-1] + WRIST_TURN < hi else -WRIST_TURN
    q1 = q0[:-1] + [q0[-1] + step]
    c.move_j(q1, speed=WRIST_SPEED)
    turned = math.degrees(c.state()["position"][-1] - q0[-1])
    c.move_j(q0, speed=WRIST_SPEED)
    back = math.degrees(c.state()["position"][-1] - q0[-1])
    out["wrist move"] = f"turned {turned:+.1f} deg, back within {abs(back):.2f} deg"

    result = {}
    th = threading.Thread(target=lambda: result.update(r=_try(c.move_j, q1, WRIST_SPEED)))
    th.start(); time.sleep(0.25); c.stop(); th.join(10)
    stopped_at = math.degrees(c.state()["position"][-1] - q0[-1])
    mode = c.state()["mode"]
    if mode != "ready":
        c.recover(); mode = f"{mode} -> recover -> {c.state()['mode']}"
    c.move_j(q0, speed=WRIST_SPEED)
    out["stop"] = f"stopped at {stopped_at:+.1f} of {math.degrees(step):+.1f} deg ({result.get('r', '?')}), mode {mode}"


def _try(f, *a):
    try:
        return f(*a)
    except CellError as e:
        return str(e)[:40]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cells", nargs="*", default=CELLS)
    ap.add_argument("--moves", action="store_true", help="the gripper and a small wrist move, after asking per cell")
    args = ap.parse_args()
    summary = []
    for cell in args.cells:
        out = {}
        try:
            host, port, token, cams = profile(cell)
            if not token:
                raise RuntimeError("no token: the Jetson's ~/cell_data/gateway_token over ssh (prepare_jetson --only connect)")
            c = Cell(host, token, port=port, timeout_s=10, move_timeout_s=60, connect_timeout_s=4)
            caps, s = read_only(c, cams, out)
            if args.moves:
                a = ask(cell)
                if a == "quit":
                    summary.append((cell, host, out)); break
                if a == "go":
                    moves(c, caps, s, out)
                else:
                    out["moves"] = "skipped"
        except Exception as e:  # noqa: BLE001 (each cell's own outcome)
            out["error"] = f"{type(e).__name__}: {str(e)[:90]}"
            host = locals().get("host", "?")
        summary.append((cell, host, out))
        print(f"\n== {cell} ({host})" + "".join(f"\n   {k:13} {v}" for k, v in out.items()), flush=True)
    print("\n\n######## summary")
    for cell, host, out in summary:
        bad = "error" in out or any("FAIL" in str(v) or "no answer" in str(v) for v in out.values())
        print(f"{'!!' if bad else 'ok'} {cell:15} " + " | ".join(f"{k}: {v}" for k, v in out.items()))


if __name__ == "__main__":
    sys.exit(main())
