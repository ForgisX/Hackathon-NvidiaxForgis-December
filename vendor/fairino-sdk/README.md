# FAIRINO's Python SDK, vendored

`fairino/Robot.py` is FAIRINO's Python SDK, **unmodified**, from
[FAIR-INNOVATION/fairino-python-sdk](https://github.com/FAIR-INNOVATION/fairino-python-sdk) (Apache-2.0, `LICENSE`
beside it). The repo's `pyproject.toml` lists it (`fairino-sdk`, a path dependency), so `uv sync` on a PC and the
Jetson's software stage install it with the other packages. It is here because FAIRINO publishes it only as a file in
its repository: not on PyPI, and its own `setup.py` compiles it with Cython through `distutils`, which Python 3.12
no longer has. It imports the standard library only. The robot_sdk backend that uses it:
`ros2_ws/src/robot/robot_sdk/robot_sdk/fairino/` (docs/robot/notes/fairino-fr3.md).

| | |
| --- | --- |
| Release | `v2.2.9_robot_v3.9.9`: for robot software v3.9.9 (Fairino_FR3_1, read with `GetSoftwareVersion` on 2026-12-05) |
| Commit | `6424f79b581cb5113f604799773314dc10dde411`, file `linux/fairino/Robot.py` |
| SHA-256 | `15eb7b2550d018b2c5bf0770e7e30b0c9627c4edc8fc8bd8eaf2f53a9028ddeb` |

**The SDK's version must match the robot's software** (each release's tag names it: `v<SDK>_robot_v<software>`).
When the robot's software changes, read its version (no SDK needed:
`xmlrpc.client.ServerProxy("http://<address>:20003").GetSoftwareVersion()`), take the release made for it, and:

    git ls-remote --tags https://github.com/FAIR-INNOVATION/fairino-python-sdk     # the release's commit
    curl -fsSL -o vendor/fairino-sdk/fairino/Robot.py \
      https://raw.githubusercontent.com/FAIR-INNOVATION/fairino-python-sdk/<commit>/linux/fairino/Robot.py
    sha256sum vendor/fairino-sdk/fairino/Robot.py

then update the table above and `version` in `pyproject.toml` here, run `uv lock && uv sync`, and check that every
state field and call the backend uses is still in the new file (docs/robot/notes/fairino-fr3.md). Don't edit `Robot.py`:
the repo's formatters and pre-commit's whitespace hooks skip `vendor/`, so it stays byte for byte FAIRINO's.
