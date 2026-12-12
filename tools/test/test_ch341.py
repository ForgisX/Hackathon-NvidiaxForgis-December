"""tools/jetson/ch341.sh builds the kernel's own ch341 for the Jetson's kernel (JetPack's is built without it: a
CH340 USB-RS485 stick, the CTAG2F90-D's, gets no /dev/ttyUSB port), and software.sh puts the cell's user in dialout."""

import subprocess
from pathlib import Path

import pytest

JETSON = Path(__file__).resolve().parents[1] / "jetson"
CH341 = JETSON / "ch341.sh"
SOFTWARE = JETSON / "software.sh"


def run_script(tmp_path, body, *, modinfo_ok=False, headers=True, curl_ok=True, make_ok=True):
    """Source ch341.sh with the system's commands replaced by functions that log their calls."""
    modules = tmp_path / "modules"
    if headers:
        (modules / "6.8.12-1021-tegra" / "build").mkdir(parents=True)
        (modules / "6.8.12-1021-tegra" / "build" / "Makefile").write_text("")
    log = tmp_path / "log"
    script = f"""
source {CH341}
CH341_MODULES_DIR={modules}
LOG={log}
uname() {{ echo 6.8.12-1021-tegra; }}
modinfo() {{ {"return 0" if modinfo_ok else "return 1"}; }}
curl() {{ echo "curl $*" >> "$LOG"; {"" if curl_ok else "return 22;"} }}
make() {{
    echo "make $*" >> "$LOG"
    {"" if make_ok else "return 2;"}
    local arg; for arg in "$@"; do [[ $arg == M=* ]] && touch "${{arg#M=}}/ch341.ko"; done; return 0
}}
as_root() {{ echo "as_root $*" >> "$LOG"; if [[ $1 == install ]]; then "$@"; fi; }}
{body}
"""
    run = subprocess.run(["bash", "-c", script], capture_output=True, text=True)  # noqa: S603, S607
    calls = log.read_text().splitlines() if log.exists() else []
    return run, calls, modules


def test_nothing_is_built_when_the_module_is_there(tmp_path):
    run, calls, _ = run_script(tmp_path, "ch341_driver", modinfo_ok=True)
    assert run.returncode == 0, run.stderr
    assert run.stdout.startswith("@@RESULT SKIP ch341"), run.stdout
    assert not any(call.startswith(("curl", "make")) for call in calls)
    assert "as_root modprobe ch341" in calls


def test_the_module_is_built_from_the_kernels_own_source_and_installed(tmp_path):
    run, calls, modules = run_script(tmp_path, "ch341_driver")
    assert run.returncode == 0, run.stderr
    assert run.stdout.startswith("@@RESULT PASS ch341"), run.stdout
    curls = [call for call in calls if call.startswith("curl")]
    assert len(curls) == 1
    assert "drivers/usb/serial/ch341.c?h=v6.8.12" in curls[0], curls
    assert any(
        call.startswith("make") and f"-C {modules}/6.8.12-1021-tegra/build" in call
        for call in calls
    )
    assert (modules / "6.8.12-1021-tegra" / "updates" / "ch341.ko").exists()
    assert calls[-2:] == ["as_root depmod -a", "as_root modprobe ch341"]


def test_missing_kernel_headers_fail_with_the_package_to_install(tmp_path):
    run, calls, _ = run_script(tmp_path, "ch341_driver", headers=False)
    assert run.returncode == 1
    assert run.stdout.startswith("@@RESULT FAIL ch341"), run.stdout
    assert "nvidia-l4t-kernel-headers" in run.stdout
    assert not any(call.startswith(("curl", "make")) for call in calls)


@pytest.mark.parametrize("failing", ["curl_ok", "make_ok"])
def test_a_failed_download_or_build_fails_with_the_reason(tmp_path, failing):
    run, _, modules = run_script(tmp_path, "ch341_driver", **{failing: False})
    assert run.returncode == 1
    assert run.stdout.startswith("@@RESULT FAIL ch341"), run.stdout
    assert not (modules / "6.8.12-1021-tegra" / "updates" / "ch341.ko").exists()


def test_software_sh_runs_the_steps():
    main = SOFTWARE.read_text()[SOFTWARE.read_text().index("main() {") :]
    assert "ch341_driver" in main and "dialout_group" in main


def dialout_group(tmp_path, groups):
    log = tmp_path / "log"
    script = f"""
source {SOFTWARE}
id() {{ if [[ $1 == -un ]]; then echo cellusr; else echo {groups}; fi; }}
as_root() {{ echo "as_root $*" >> {log}; }}
dialout_group
echo "status $?"
"""
    run = subprocess.run(["bash", "-c", script], capture_output=True, text=True)  # noqa: S603, S607
    return run, log.read_text().splitlines() if log.exists() else []


def test_the_cells_user_is_added_to_dialout_and_told_the_user_manager_must_restart(tmp_path):
    run, calls = dialout_group(tmp_path, "cellusr sudo plugdev")
    assert calls == ["as_root usermod -aG dialout cellusr"]
    assert run.stdout.startswith("@@RESULT PASS dialout group"), run.stdout
    assert "user@" in run.stdout and "reboot" in run.stdout
    assert run.stdout.splitlines()[-1] == "status 0"


def test_a_user_already_in_dialout_is_skipped(tmp_path):
    run, calls = dialout_group(tmp_path, "cellusr dialout")
    assert calls == []
    assert run.stdout.startswith("@@RESULT SKIP dialout group"), run.stdout
