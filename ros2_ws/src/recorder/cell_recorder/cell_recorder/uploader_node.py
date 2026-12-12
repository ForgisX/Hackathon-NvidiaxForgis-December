"""The uploader (/uploader, docs/recording.md): the finished episodes in ~/cell_data/episodes/ to the
cell's store (cell.yaml recording.store), oldest first, checked, then deleted locally (uploads.Uploads). Its own
process, under nice (the launch). An upload runs in a thread of its own, so /uploader/status (String JSON, latched)
keeps coming at 1 Hz during a long one."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import rclpy
from cell_profile import Cell, load
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

from cell_recorder.store import store_for
from cell_recorder.uploads import Uploads

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
PERIOD_S = 1.0


class UploaderNode(Node):
    def __init__(self, cell: Cell, data: Path, **kwargs):
        super().__init__("uploader", **kwargs)
        self.status_pub = self.create_publisher(String, "~/status", LATCHED)
        self.uploads: Uploads | None = None
        self.problem: str | None = None  # no store: the reason, in the status
        if cell.recording is None:
            self.problem = "this cell doesn't record (cell.yaml recording:)"
        else:
            try:
                store = store_for(cell.recording, Path(data))
                self.uploads = Uploads(Path(data) / "episodes", store, cell.path.name)
            except Exception as e:  # noqa: BLE001 (a provider not built yet, its credentials missing)
                self.problem = f"no store: {e}"
        if self.problem:
            self.get_logger().error(self.problem)
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._run, name="uploads", daemon=True)
        self._worker.start()
        self.create_timer(PERIOD_S, self._publish)
        self._publish()

    def status(self) -> dict:
        if self.uploads is None:
            return {
                "queue": None,
                "uploading": None,
                "uploaded": [],
                "error": self.problem,
                "blocked": [],
                "store": None,
            }
        return self.uploads.status()

    def _publish(self) -> None:
        self.status_pub.publish(String(data=json.dumps(self.status())))

    def _run(self) -> None:
        last_error = None
        while not self._stop.wait(PERIOD_S):
            if self.uploads is None:
                continue
            before = len(self.uploads.uploaded) and self.uploads.uploaded[-1]
            status = self.uploads.step()
            if status["uploaded"] and status["uploaded"][-1] != before:
                done = status["uploaded"][-1]
                self.get_logger().info(f"{done['episode']}: uploaded to {done['path']}")
            if status["error"] != last_error and status["error"]:
                self.get_logger().warning(f"upload: {status['error']}")
            last_error = status["error"]

    def destroy_node(self):
        self._stop.set()
        self._worker.join(timeout=2.0)
        super().destroy_node()


def main() -> None:
    rclpy.init()
    node = None
    try:
        node = UploaderNode(load(), Path.home() / "cell_data")
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
