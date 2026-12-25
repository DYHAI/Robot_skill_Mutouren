from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import queue
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from urllib import error
from urllib import request


ROOT = Path(__file__).resolve().parents[1]
BRIDGE_PATH = ROOT / "deploy" / "robot" / "face_audio_bridge.py"
spec = importlib.util.spec_from_file_location("mutouren_face_audio_bridge", BRIDGE_PATH)
assert spec is not None and spec.loader is not None
bridge = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bridge
spec.loader.exec_module(bridge)


class BridgeProtocolTests(unittest.TestCase):
  def setUp(self) -> None:
    self.temp_dir = tempfile.TemporaryDirectory(prefix="mutouren_bridge_")
    self.root = Path(self.temp_dir.name)
    self.face = self.root / "mudren.mp4"
    self.idle = self.root / "idle.png"
    self.audio = self.root / "mudren.wav"
    self.face.write_bytes(b"mp4")
    self.idle.write_bytes(b"png")
    self.audio.write_bytes(b"wav")
    self.requests: queue.Queue = queue.Queue()
    self.health = {"ros_ready": True}
    self.server = bridge.create_http_server(
      "127.0.0.1",
      0,
      request_queue=self.requests,
      health_state=self.health,
    )
    self.port = self.server.server_address[1]
    self.thread = threading.Thread(
      target=self.server.serve_forever,
      daemon=True,
    )
    self.thread.start()

  def tearDown(self) -> None:
    self.server.shutdown()
    self.server.server_close()
    self.thread.join(timeout=2.0)
    self.temp_dir.cleanup()

  def post(self, path: str, payload: dict) -> tuple[int, dict]:
    req = request.Request(
      f"http://127.0.0.1:{self.port}{path}",
      data=json.dumps(payload).encode("utf-8"),
      headers={"Content-Type": "application/json"},
      method="POST",
    )
    try:
      with request.urlopen(req, timeout=2.0) as response:
        return response.status, json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
      return exc.code, json.loads(exc.read().decode("utf-8"))

  def test_file_image_and_audio_protocol(self) -> None:
    def worker() -> None:
      for _ in range(3):
        pending = self.requests.get(timeout=2.0)
        pending.status = 200
        pending.result = {
          "ok": True,
          "kind": pending.kind,
          "service_type": pending.payload.get("service_type", "file"),
        }
        pending.done.set()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    status, body = self.post(
      "/v1/face",
      {
        "path": str(self.face),
        "service_type": "file",
        "loop_count": 0,
      },
    )
    self.assertEqual(status, 200)
    self.assertEqual(body["service_type"], "file")
    status, body = self.post(
      "/v1/face",
      {
        "path": str(self.idle),
        "service_type": "image",
        "loop_count": 0,
      },
    )
    self.assertEqual(status, 200)
    self.assertEqual(body["service_type"], "image")
    status, _ = self.post("/v1/audio", {"path": str(self.audio)})
    self.assertEqual(status, 200)

  def test_rejects_wrong_suffix_and_relative_path(self) -> None:
    status, body = self.post("/v1/face", {"path": "mudren.mp4"})
    self.assertEqual(status, 400)
    self.assertEqual(body["error"], "absolute_path_required")
    status, body = self.post("/v1/face", {"path": str(self.audio)})
    self.assertEqual(status, 400)
    self.assertIn("face_requires", body["error"])
    status, body = self.post(
      "/v1/face",
      {"path": str(self.face), "service_type": "emotion"},
    )
    self.assertEqual(status, 400)
    self.assertIn("service_type", body["error"])

  def test_ros2_request_fields_match_mutouren_contract(self) -> None:
    class CommonRequest:
      def __init__(self) -> None:
        self.header = SimpleNamespace(stamp=None)

    class FaceRequest:
      def __init__(self) -> None:
        self.header = None
        self.type = ""
        self.emotion_ids = []
        self.file_paths = []
        self.priority = 0
        self.loop_count = 1

    class AudioInfo:
      def __init__(self) -> None:
        self.channels = 0
        self.sample_rate = 0
        self.size = 0
        self.sample_format = ""
        self.coding_format = ""

    class AudioFile:
      def __init__(self) -> None:
        self.pkg_name = ""
        self.file_name = ""
        self.file_path = ""
        self.info = AudioInfo()
        self.priority = 0
        self.priority_weight = 0
        self.media_role = ""

    class AudioRequest:
      def __init__(self) -> None:
        self.request = None
        self.file = AudioFile()

    class DoneFuture:
      def __init__(self, response) -> None:
        self._response = response

      def done(self) -> bool:
        return True

      def result(self):
        return self._response

    class FakeClient:
      def __init__(self, response) -> None:
        self.response = response
        self.requests = []

      def wait_for_service(self, timeout_sec: float = 1.0) -> bool:
        del timeout_sec
        return True

      def call_async(self, request):
        self.requests.append(request)
        return DoneFuture(self.response)

    class FakeRclpy:
      @staticmethod
      def spin_until_future_complete(node, future, timeout_sec: float) -> None:
        del node, future, timeout_sec

    face_response = SimpleNamespace(
      header=SimpleNamespace(
        header=SimpleNamespace(code=0),
        status=SimpleNamespace(value=1),
        message="",
      )
    )
    audio_response = SimpleNamespace(
      response=SimpleNamespace(
        header=SimpleNamespace(code=0),
        status=SimpleNamespace(value=1),
        message="",
      )
    )
    dispatcher = bridge.Ros2Dispatcher.__new__(bridge.Ros2Dispatcher)
    dispatcher.rclpy = FakeRclpy
    dispatcher.CommonRequest = CommonRequest
    dispatcher.PlayEmotion = SimpleNamespace(Request=FaceRequest)
    dispatcher.PlayAudioFile = SimpleNamespace(Request=AudioRequest)
    dispatcher.node = SimpleNamespace(
      get_clock=lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(to_msg=lambda: "stamp")
      )
    )
    dispatcher.face_client = FakeClient(face_response)
    dispatcher.audio_client = FakeClient(audio_response)

    dispatcher.play_face(
      self.face,
      loop_count=0,
      priority=20,
      timeout_s=1.0,
      service_type="file",
    )
    face_req = dispatcher.face_client.requests[0]
    self.assertEqual(face_req.type, "file")
    self.assertEqual(face_req.file_paths, [str(self.face.resolve())])
    self.assertEqual(face_req.loop_count, 0)
    self.assertEqual(face_req.priority, 20)
    self.assertEqual(face_req.header.header.stamp, "stamp")

    dispatcher.play_face(
      self.idle,
      loop_count=0,
      priority=20,
      timeout_s=1.0,
      service_type="image",
    )
    idle_req = dispatcher.face_client.requests[1]
    self.assertEqual(idle_req.type, "image")
    self.assertEqual(idle_req.file_paths, [str(self.idle.resolve())])

    dispatcher.play_audio(self.audio, priority=60, timeout_s=1.0)
    audio_req = dispatcher.audio_client.requests[0]
    self.assertEqual(audio_req.request.header.stamp, "stamp")
    self.assertEqual(audio_req.file.pkg_name, "robot_skill_mutouren")
    self.assertEqual(audio_req.file.file_name, "mudren.wav")
    self.assertEqual(audio_req.file.file_path, str(self.root.resolve()))
    self.assertEqual(audio_req.file.info.channels, 1)
    self.assertEqual(audio_req.file.info.sample_rate, 24000)
    self.assertEqual(audio_req.file.info.sample_format, "S16_LE")
    self.assertEqual(audio_req.file.info.coding_format, "wave")
    self.assertEqual(audio_req.file.priority, 10)
    self.assertEqual(audio_req.file.media_role, "Communication")
    dispatcher.play_audio(self.audio, priority=6, timeout_s=1.0)
    self.assertEqual(dispatcher.audio_client.requests[1].file.priority, 6)


if __name__ == "__main__":
  unittest.main()
