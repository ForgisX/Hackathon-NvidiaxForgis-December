"""The connect stage: reach the Jetson at its profile's address, else over USB-C (a fresh or reflashed Jetson:
the laptop's key, then the wired address); make sure it isn't another cell's; push the code (the stage scripts
run from it); connect.sh: internet, JetPack, the user, the address."""

import os
import shutil
import time
from pathlib import Path

from prepare_jetson.results import Result
from prepare_jetson.runner import Context, jetson_script, password
from prepare_jetson.ssh import USB_HOST, Ssh

STAGE = "connect"
# the cell a Jetson was prepared for: ~/cell/CELL, else its ~/.bashrc's CELL (the line before the CELL
# file); read before any code is pushed
CURRENT_CELL = (
    r"head -1 ~/cell/CELL 2> /dev/null || "
    r"sed -n 's#^export CELL=\$HOME/cell/cells/##p' ~/.bashrc 2> /dev/null | tail -1"
)
HOST_KEY_CHANGED = "REMOTE HOST IDENTIFICATION HAS CHANGED"
PERMISSION_DENIED = "Permission denied"
ADDRESS_TRIES = 10  # 2 s apart: the wired link coming up after its address is set
# git's refusals to update the Jetson's checkout (receive.denyCurrentBranch updateInstead): ~/cell changed there
DIRTY_CHECKOUT = ("Working directory has", "would be overwritten")
# the laptop's public key, the first one found (ssh-keygen's default first), and what ssh-copy-id does with it: for
# Windows, whose OpenSSH has no ssh-copy-id
KEY_NAMES = ("id_ed25519", "id_ecdsa", "id_rsa")
AUTHORIZE = "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"


def stage(ctx: Context) -> list[Result]:
    results: list[Result] = []
    address = ctx.cell.jetson_address
    ssh = ctx.ssh
    first_contact = False
    rc, lines = ssh.run("true")
    if rc != 0 and not ctx.usb and any(PERMISSION_DENIED in line for line in lines):
        # on the cell network already, without this laptop's key: installed there, no USB-C needed
        rc, lines = install_key(ctx, ssh)
        if rc != 0:
            results.append(
                Result(
                    STAGE,
                    "FAIL",
                    "key",
                    f"{ssh.target} refuses this laptop's key: {lines[-1] if lines else ''}",
                    f"run again and type {ssh.user}'s password when ssh asks (cell.yaml jetson.user)",
                )
            )
            return results
        results.append(Result(STAGE, "PASS", "key", f"this laptop's key works ({ssh.target})"))
    if rc != 0 and ctx.wifi:
        # --wifi: a Jetson on the Wi-Fi (its first boot done), reached there only, never over USB-C
        results.append(
            Result(
                STAGE,
                "FAIL",
                "reach",
                f"{ssh.target} doesn't answer over the Wi-Fi: {lines[-1] if lines else ''}",
                "the Jetson on the Wi-Fi at that address (on it: ip -4 -br addr), or over the cable without --wifi",
            )
        )
        return results
    if rc != 0:
        if any(HOST_KEY_CHANGED in line for line in lines):
            results.append(
                Result(STAGE, "INFO", "host key", "changed (reflashed?): first contact over USB-C")
            )
        usb = ssh if ctx.usb else ssh.at(USB_HOST)
        ctx.shell.run(["ssh-keygen", "-R", ssh.alias])
        ctx.shell.run(["ssh-keygen", "-R", USB_HOST])
        rc, lines = usb.run("true")
        if rc != 0 and any(PERMISSION_DENIED in line for line in lines):
            rc, lines = install_key(ctx, usb)
        if rc != 0:
            where = f"{address}" if ctx.usb else f"{address} nor USB-C ({USB_HOST})"
            results.append(
                Result(
                    STAGE,
                    "FAIL",
                    "reach",
                    f"neither {where} answers: {lines[-1] if lines else ''}",
                    "the USB-C cable plugged (a fresh Jetson), or the Jetson's address (cell.yaml jetson.address)",
                )
            )
            return results
        results.append(Result(STAGE, "PASS", "key", f"this laptop's key works ({usb.target})"))
        first_contact = not ctx.usb
        ssh = usb
    else:
        results.append(Result(STAGE, "PASS", "reach", ssh.target))

    _, lines = ssh.run(CURRENT_CELL)
    other = lines[-1].strip() if lines else ""
    if other and other != ctx.name:
        if not ctx.reassign:
            results.append(
                Result(
                    STAGE,
                    "FAIL",
                    "cell",
                    f"this Jetson is {other}'s",
                    f"check cells/{ctx.name}/cell.yaml's jetson.address, or --reassign to prepare it as {ctx.name}",
                )
            )
            return results
        results.append(
            Result(STAGE, "INFO", "cell", f"was {other}'s, prepared as {ctx.name} (--reassign)")
        )

    pushed = push_code(ctx, ssh)
    results += pushed
    if any(r.status == "FAIL" for r in pushed):
        return results

    # over USB-C or the Wi-Fi the session isn't on the wired link: its address set (a SKIP once it is)
    args = [address, "--set-address"] if first_contact or ctx.usb or ctx.wifi else []
    if args:
        password(ctx)  # connect.sh sets the wired address as root
    script = jetson_script(ctx, STAGE, args, ssh)
    results += script
    if first_contact and not any(r.status == "FAIL" for r in script):
        rc, lines = reach(ctx.ssh)
        results.append(
            Result(STAGE, "PASS", "reach", f"at {address}")
            if rc == 0
            else Result(
                STAGE,
                "FAIL",
                "reach",
                f"not at {address} after setting it: {lines[-1] if lines else ''}",
                "the laptop on the cell network (192.168.0.x), the Jetson's cable plugged",
            )
        )
    return results


def has_ssh_copy_id() -> bool:
    return shutil.which("ssh-copy-id") is not None


def public_key(ssh_dir: Path | None = None) -> Path | None:
    """This laptop's SSH public key (~/.ssh/id_ed25519.pub, else id_ecdsa's, id_rsa's); None: it has none."""
    ssh_dir = ssh_dir or Path.home() / ".ssh"
    return next((p for p in (ssh_dir / f"{n}.pub" for n in KEY_NAMES) if p.is_file()), None)


def install_key(ctx: Context, ssh: Ssh) -> tuple[int, list[str]]:
    """The laptop's key on the Jetson, its user's password typed once in the terminal: ssh-copy-id, else (Windows)
    the same through ssh, the key on its stdin. Then ssh's answer with the key."""
    ctx.out(f"  the Jetson's password, once, to install this laptop's key ({ssh.target}):")
    typed = ssh.at(ssh.host, batch=False)
    if has_ssh_copy_id():
        ctx.shell.run(["ssh-copy-id", *typed.options(), ssh.target], interactive=True)
    else:
        key = public_key()
        if key is None:
            return 1, [
                "this laptop has no SSH key (~/.ssh/id_ed25519.pub): ssh-keygen -t ed25519, then run again"
            ]
        text = key.read_text(encoding="utf-8").strip() + "\n"  # one line, without Windows' \r
        ctx.shell.run(typed.argv(AUTHORIZE), stdin=text, interactive=True)
    return ssh.run("true")


def reach(ssh: Ssh) -> tuple[int, list[str]]:
    """ssh's answer, tried ADDRESS_TRIES times 2 s apart until it answers."""
    for _ in range(ADDRESS_TRIES - 1):
        rc, lines = ssh.run("true")
        if rc == 0:
            return rc, lines
        time.sleep(2)
    return ssh.run("true")


def push_code(ctx: Context, ssh: Ssh) -> list[Result]:
    """The laptop's committed work into the Jetson's ~/cell (a push-to-deploy repo, made if missing), never forced."""
    results = []
    rc, lines = ssh.run(
        "if git -C ~/cell rev-parse --git-dir > /dev/null 2>&1; then git -C ~/cell symbolic-ref --short HEAD; "
        "else git init -q -b jetson-cells ~/cell && git -C ~/cell config receive.denyCurrentBranch updateInstead "
        "&& echo jetson-cells; fi"
    )
    branch = lines[-1].strip() if rc == 0 and lines else ""
    if not branch:
        return [
            Result(
                STAGE,
                "FAIL",
                "code",
                f"~/cell isn't a repo and couldn't be made one: {lines[-1] if lines else ''}",
                "git installed on the Jetson? (sudo apt install git)",
            )
        ]
    _, changed = ctx.shell.run(["git", "-C", str(ctx.repo), "status", "--porcelain"])
    if changed:
        results.append(
            Result(
                STAGE,
                "INFO",
                "code",
                f"uncommitted changes on the laptop are not sent ({len(changed)} files)",
            )
        )
    env = dict(os.environ, GIT_SSH_COMMAND=ssh.git_ssh_command())
    rc, lines = ctx.shell.run(
        ["git", "-C", str(ctx.repo), "push", f"{ssh.target}:cell", f"HEAD:refs/heads/{branch}"],
        env=env,
    )
    if rc != 0:
        why = next(
            (line.strip() for line in lines if "rejected" in line), lines[-1] if lines else ""
        )
        dirty = any(sign in line for line in lines for sign in DIRTY_CHECKOUT)
        results.append(
            Result(
                STAGE,
                "FAIL",
                "code",
                f"push to ~/cell ({branch}) refused: {why}",
                "~/cell on the Jetson has changes of its own: look at them there (git -C ~/cell status, git -C "
                "~/cell diff), bring what's worth keeping to the laptop's repo, undo them there, then run again"
                if dirty
                else "the Jetson's ~/cell has commits the laptop doesn't (never forced): look at them there, "
                "then decide",
            )
        )
        return results
    _, sha = ctx.shell.run(["git", "-C", str(ctx.repo), "rev-parse", "--short", "HEAD"])
    results.append(
        Result(STAGE, "PASS", "code", f"{sha[-1] if sha else 'HEAD'} in ~/cell ({branch})")
    )
    return results
