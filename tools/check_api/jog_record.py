"""tools/check_api_jog_record.py --cell <cell>: only what jogging and recording add to the API check
(docs/robot/check-api.md, "Jogging and recording only"). First the setup they need, each row with its fix: the running
cell in the input group (the jog node opens the DualShock 3's or SpaceMouse's /dev/input node with it), the uploader
without an error, the cell's cloud key on the Jetson, this laptop able to read the cell's folder of the bucket. Then
check_api's own steps from the start pose: jogging (13), an episode recorded, uploaded and read back from its store
(14), a jogged one (15), back to the start pose (16). Minutes, where the whole check takes half an hour."""

from __future__ import annotations

from check_api.episode import recording_of
from check_api.run import ApiRun, client_version, store_of

CELL_SERVICE = "cell"  # the cell's systemd user service (cell.service: run_cell.sh, its nodes)
KEY = "~/cell_data/gcs_key.json"  # the cell's Google Cloud key (cell_recorder's store.KEY_FILE): mode 600
PROBE = ".check_api_probe"  # in the cell's folder of the bucket, never written: read back as missing, it is readable
# the running cell's groups (its nodes' too, the jog node's among them), the input group's id, the user's id and groups
GROUPS = (
    f"pid=$(XDG_RUNTIME_DIR=/run/user/$(id -u) systemctl --user show {CELL_SERVICE} -p MainPID --value); "
    'echo "uid $(id -u)"; echo "input $(getent group input | cut -d: -f3)"; echo "user $(id -G)"; '
    'grep "^Groups:" "/proc/${pid:-0}/status" 2>/dev/null || echo "Groups: none"'
)
GO_ON = "A FAIL above (its fix in the row): Enter to go on anyway, q to stop."


def fields(out: str) -> dict[str, str]:
    """GROUPS' output: each line's first word (its colon dropped) -> the rest of the line."""
    found: dict[str, str] = {}
    for line in out.splitlines():
        parts = line.split(None, 1)
        if parts:
            found[parts[0].rstrip(":")] = parts[1].strip() if len(parts) > 1 else ""
    return found


class JogRecordRun(ApiRun):
    """check_api's run, its jogging and recording steps only, after their setup."""

    def all(self) -> None:
        self.say("reaching the cell")
        self.first_contact()
        self.setup()
        self.ask("Stand at the e-stop for the whole run, then press Enter.")
        self.prepare()
        self.at_rest()
        self.jogging()
        self.recording()
        self.jogged_episode()
        self.back_to_start()

    def at_rest(self) -> None:
        """state() polled at rest: step 14's reference for the state while recording (check_api's step 3 measures it
        with its own checks)."""
        seconds = self.durations.state_s
        poll = self.poll_state(seconds)
        self.idle_distinct = poll.distinct_per_s
        self.report.measure(
            "state(): new samples at rest", f"{poll.distinct_per_s:.1f} /s over {seconds:g} s"
        )

    # -- the setup: what jogging and recording need, each FAIL with its fix

    def setup(self) -> None:
        """The setup's rows; with a FAIL, the tester says whether to go on (q: the run ends, nothing moved)."""
        self.say("the setup")
        oks = [self.input_group()]
        config = recording_of(self.profile)
        if config is not None:
            kind, path = store_of(config)
            oks.append(self.uploader())
            if kind == "gcs":
                oks += [self.cloud_key(), self.bucket_read(path)]
        if not all(oks) and self.ask(GO_ON) == "q":
            self.abort("the setup to fix first")

    def input_group(self) -> bool:
        """The running cell in the input group. Its user joins it at the software setup, but the cell's processes have
        the groups its user manager read when it started: a cell started before that has it only once the user manager
        restarts (docs/robot/jog-devices.md, "When it stops")."""
        name, expected = "the cell in the input group", "input among the running cell's groups"
        if not self.profile.jogs:
            self.skip(name, expected, "the cell doesn't jog")
            return True
        if self.on_jetson is None:
            self.skip(name, expected, "no Jetson to ask (a fake cell)")
            return True
        code, out, why = self.on_jetson(GROUPS)
        if code != 0:
            return self.judge(name, expected, f"ssh to the Jetson: {why or code}", False)
        got = fields(out)
        gid, uid, running = got.get("input", ""), got.get("uid", "<uid>"), got.get("Groups", "none")
        user = self.profile.jetson_user
        host = getattr(self.args, "host", None) or self.profile.jetson_address
        restart = (
            f"ssh -t {user}@{host} sudo systemctl restart user@{uid} (the cell restarts with it; or reboot "
            "the Jetson)"
        )
        if not gid:
            said = "no input group on the Jetson"
        elif running == "none":
            said = f"the cell isn't running (systemctl --user status {CELL_SERVICE})"
        elif gid in running.split():
            return self.judge(name, expected, f"input ({gid}) among them", True)
        elif gid not in got.get("user", "").split():
            said = (
                f"{user} isn't in input: the software setup adds it (prepare_jetson.py --only software), then "
                f"{restart}"
            )
        else:
            said = (
                f"the cell started before {user} joined input (its /dev/input refused): {restart}"
            )
        return self.judge(name, expected, said, False)

    def uploader(self) -> bool:
        """record_status()'s uploads: no upload error (a key refused, a bucket not writable, no network)."""
        name, expected = "the uploader", "no upload error"
        if getattr(self.cell, "record_status", None) is None:
            self.skip(
                name,
                expected,
                f"the installed client (cell_api {client_version()}) has no record_*",
            )
            return True
        status, why = self.record_status()
        if status is None:
            return self.judge(name, expected, why, False)
        uploads = status.get("uploads") or {}
        error = uploads.get("error")
        got = f"upload error: {error}" if error else f"no error (store {uploads.get('store')})"
        return self.judge(name, expected, got, not error)

    def cloud_key(self) -> bool:
        """The cell's Google Cloud key on the Jetson, mode 600: what its uploader writes to the bucket with."""
        name, expected = "the cell's cloud key", f"{KEY}, mode 600"
        if self.on_jetson is None:
            self.skip(name, expected, "no Jetson to ask (a fake cell)")
            return True
        code, out, why = self.on_jetson(f"stat -c %a {KEY}")
        if code == 0:
            mode = out.strip()
            fix = "" if mode == "600" else f": chmod 600 {KEY}"
            return self.judge(name, expected, f"mode {mode}{fix}", mode == "600")
        if "No such file" in why:
            said = "missing: the cell's own key, docs/commands.md 7 (a service account per cell)"
            return self.judge(name, expected, said, False)
        return self.judge(name, expected, f"ssh to the Jetson: {why or code}", False)

    def bucket_read(self, bucket: str) -> bool:
        """This laptop reads the cell's folder of the bucket, as step 14 reads the episode back: an object never
        written answered as missing, not refused (no credentials, no access)."""
        cell = self.profile.path.name
        name, expected = "this laptop reads the bucket", f"gs://{bucket}/{cell}/ readable"
        if self.store_reader is None:
            self.skip(name, expected, "not read by this run (a fake cell's store)")
            return True
        try:
            self.store_reader(f"{bucket}/{cell}/{PROBE}")
        except OSError as e:
            return self.judge(name, expected, str(e), False)
        return self.judge(name, expected, "readable", True)
