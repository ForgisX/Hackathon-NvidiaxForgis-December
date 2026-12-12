# Commands: the everyday ones

- **Laptop**: Windows PowerShell, in the repo folder. **Jetson**: in an SSH session on it (`ssh corentinplumet@<jetson>`).
- `<cell>`: a folder of `cells/` (e.g. `UR12e_2`). `<jetson>`: its Jetson's address, from `cells/<cell>/cell.yaml`
  (`jetson.address` = the cable's; `gateway.bind` also lists its Wi-Fi one).
- Copy only the command, not the prompt in front of it (`PS C:\...>`, `corentinplumet@...$`).

More: [recording.md](recording.md).

## 1. The laptop on a cell's cable

The laptop needs an address on the cell's subnet (e.g. `192.168.12.x` for UR12e_2), on the port the cable is in:
`Ethernet` (built-in) or `Ethernet 2` (USB adapter). In an **administrator** PowerShell
(`Start-Process powershell -Verb RunAs`):

```powershell
Set-NetIPInterface -InterfaceAlias "Ethernet" -Dhcp Disabled                              # once per port
New-NetIPAddress -InterfaceAlias "Ethernet" -IPAddress 192.168.12.51 -PrefixLength 24     # .51 on each cell's subnet
Get-NetIPAddress -InterfaceAlias "Ethernet" -AddressFamily IPv4 | Format-Table IPAddress, AddressState   # Preferred = OK
Set-NetIPInterface -InterfaceAlias "Ethernet" -Dhcp Enabled                               # undo (office, home)
```

## 2. Reaching a Jetson

```powershell
Test-NetConnection <jetson> -Port 22          # TcpTestSucceeded: True
ssh corentinplumet@<jetson>
```

A key, so no password is asked (needed by `prepare_jetson.py`). Once per laptop, then once per Jetson:

```powershell
ssh-keygen -t ed25519                         # Enter three times (no passphrase)
type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh corentinplumet@<jetson> "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
ssh -o BatchMode=yes corentinplumet@<jetson> hostname    # the Jetson's name, no password asked: the key works
```

The second line asks the Jetson's password once (Windows has no `ssh-copy-id`: this does the same). Its address can be
the cable's or the Wi-Fi's (e.g. `192.168.252.32` for UR5e_1): the key works on both after. `prepare_jetson.py` does
it by itself when the key is missing (it asks the password); a copy of the repo older than 2026-12-09 stopped with
`FileNotFoundError` instead.

## 3. The cell (Jetson)

```bash
systemctl --user is-active cell               # active / inactive
systemctl --user restart cell                 # start / stop the same way
journalctl --user -u cell -f                  # its log, live (Ctrl-C leaves)
git -C ~/cell log --oneline -1                # which code it runs
```

## 4. New code to a Jetson

Commit first: only committed work is sent. The laptop plugged in and awake (section 5).

```powershell
python tools/prepare_jetson.py <cell> --only software                        # over the cable (section 1)
python tools/prepare_jetson.py <cell> --only software --wifi                 # over the Jetson's Wi-Fi (gateway.bind's)
python tools/prepare_jetson.py <cell> --wifi                                 # a new cell: every stage, no USB-C
python tools/prepare_jetson.py <cell> --only software --wifi 192.168.252.41  # at a Wi-Fi address you give
```

It sends the code, installs the packages, builds, runs the tests and restarts the cell. Only `.py` or `.yaml` files
changed: `--only connect` (the code only), then `systemctl --user restart cell` on the Jetson.

**If the run keeps dropping** (`code 255`): send the code (`--only connect`, with or without `--wifi`), then on the
**Jetson** the install by itself, detached: a Wi-Fi drop or a closed session doesn't stop it.

```bash
read -rsp "sudo password: " P; echo
printf '%s\n' "$P" | setsid nohup bash -c 'systemctl --user stop cell; sleep 5; bash ~/cell/tools/jetson/software.sh "$(cat ~/cell/CELL)"; systemctl --user start cell; echo "cell: $(systemctl --user is-active cell)"' > ~/cell_data/software.out 2>&1 &
unset P
```

```bash
tail -f ~/cell_data/software.out                          # follow it (Ctrl-C stops watching, not the install)
grep -E "@@RESULT|^cell:" ~/cell_data/software.out        # the result, once done (about 5 min)
```

**The tests only** (Jetson, the same way, no password):

```bash
setsid nohup bash -c 'systemctl --user stop cell; sleep 5; source ~/cell/tools/jetson/software.sh; tests "$(cat ~/cell/CELL)"; systemctl --user start cell; echo "cell: $(systemctl --user is-active cell)"' > ~/cell_data/tests.out 2>&1 < /dev/null &
grep -E "@@RESULT|^cell:" ~/cell_data/tests.out          # the result, once done (about 4 min)
```

## 5. The laptop awake during a long run

A sleeping laptop, or one that turns its screen off (3 min on battery), cuts the SSH session (`code 255`).

```powershell
powercfg /change standby-timeout-ac 0; powercfg /change standby-timeout-dc 0; powercfg /change monitor-timeout-ac 0; powercfg /change monitor-timeout-dc 0
# back afterwards:
powercfg /change standby-timeout-ac 5; powercfg /change standby-timeout-dc 120; powercfg /change monitor-timeout-ac 5; powercfg /change monitor-timeout-dc 3
```

## 6. The gateway (the teams' API)

The team's token: its Jetson's own file, never in the repo (handed to the team privately).

```powershell
ssh corentinplumet@<jetson> cat cell_data/gateway_token          # the team's token
uv run python tools/check_api.py --cell <cell> --no-moves         # the API checked, no arm motion
uv run python tools/check_api.py --cell <cell> --host <jetson Wi-Fi> --no-moves
uv run python tools/check_api_jog_record.py --cell <cell> --host <jetson Wi-Fi>  # jogging, recording, the bucket only
```

A new token: on the Jetson, `rm cell_data/gateway_token` then `systemctl --user restart cell` (the gateway makes a new one).

## 7. The recording store (Google Cloud)

Once per laptop: `winget install --id Google.CloudSDK -e`, then in a
new window `gcloud auth login` and `gcloud config set project forgisprova`.

Once per cell (laptop), its account, its rights (its own folder only) and its key straight to the Jetson:

```powershell
$CELL = 'UR12e_2'; $JETSON = 'corentinplumet@192.168.252.41'
$SA = 'cell-' + $CELL.ToLower().Replace('_', '-'); $EMAIL = "$SA@forgisprova.iam.gserviceaccount.com"
gcloud iam service-accounts create $SA --display-name "${CELL}'s Jetson: its episodes"
$cond = Join-Path $env:TEMP 'condition.yaml'
"title: $CELL only`nexpression: resource.name.startsWith(`"projects/_/buckets/hackathon-nvidia/objects/$CELL/`")" | Set-Content -Encoding ascii $cond
foreach ($ROLE in 'roles/storage.objectCreator', 'roles/storage.objectViewer') {
  gcloud storage buckets add-iam-policy-binding gs://hackathon-nvidia --role $ROLE --member "serviceAccount:$EMAIL" --condition-from-file $cond --format=none
}
$key = Join-Path $env:TEMP 'gcs_key.json'
try { gcloud iam service-accounts keys create $key --iam-account $EMAIL; scp $key "${JETSON}:cell_data/gcs_key.json"; ssh $JETSON "chmod 600 ~/cell_data/gcs_key.json" }
finally { Remove-Item $key, $cond -ErrorAction SilentlyContinue }
```

Then an install (section 4): its `recording store` line PASSes once the key works.

Once per team, its read-only key: its cell's folder only (listing the bucket allowed), written outside any repo and
handed to the team privately. What the team does with it: [recording.md](recording.md), "Reading the episodes from
the bucket". In Git Bash (or on Linux):

```bash
PROJECT=forgisprova BUCKET=hackathon-nvidia CELL=UR12e_2
SA=team-$(echo "$CELL" | tr 'A-Z_' 'a-z-')   # UR12e_2 -> team-ur12e-2
KEY=$HOME/team-keys/$CELL/team_key.json      # outside any repo
gcloud iam service-accounts create "$SA" --project "$PROJECT" --display-name "$CELL's team: its episodes, read only"
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --role roles/storage.objectViewer \
  --member "serviceAccount:$SA@$PROJECT.iam.gserviceaccount.com" \
  --condition "title=$CELL only,expression=resource.name.startsWith(\"projects/_/buckets/$BUCKET/objects/$CELL/\")"
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --role roles/storage.legacyBucketReader \
  --member "serviceAccount:$SA@$PROJECT.iam.gserviceaccount.com" --condition=None
mkdir -p "$HOME/team-keys/$CELL"
gcloud iam service-accounts keys create "$KEY" --iam-account "$SA@$PROJECT.iam.gserviceaccount.com"
chmod 600 "$KEY"
```

`legacyBucketReader` lets the key list the bucket (the object role alone can't); `--condition=None` says its binding
has no condition (without it `gcloud` asks which). A project that refuses the legacy roles: a custom role instead
(`gcloud iam roles create teamLister --project forgisprova --permissions storage.objects.list,storage.buckets.get`,
then `--role projects/forgisprova/roles/teamLister`, still `--condition=None`). Check the key as the team will use it
(recording.md's `gcloud` commands): its cell's `episode.json` reads, another cell's answers 403.

## If something goes wrong

| You see | Do |
| --- | --- |
| `Connection timed out` | no cable or no address on the cell's subnet (section 1), or the Jetson off; or use its Wi-Fi address |
| `Permission denied (publickey,password)` | this laptop's key isn't on that Jetson (section 2) |
| `Access is denied` | an administrator PowerShell (section 1) |
| `AddressState Duplicate` | another machine has that address: pick another (`.51`, `.52`, ...) |
| `Unexpected token '('` | the prompt was copied with the command |
| `FileNotFoundError` (`install_key`) in `prepare_jetson.py` | an old copy of the repo (`git pull`), or the key by hand (section 2), then run it again |
| `code 255` in a run | the session dropped: section 5, or `--wifi` (section 4), or the detached install (section 4); then `systemctl --user start cell` |
| `the gateway can't listen on tcp://...` | an address of `gateway.bind` isn't on the Jetson (its Wi-Fi changed or is off) |
