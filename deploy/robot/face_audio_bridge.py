#!/usr/bin/env python3
"""Local HTTP bridge to Q1 ROS 2 PlayEmotion and PlayAudioFile services."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any


@dataclass
class PendingRequest:
  kind: str
  payload: dict[str, Any]
  done: threading.Event = field(default_factory=threading.Event)
  status: int = 500
  result: dict[str, Any] = field(default_factory=dict)


class BridgeHTTPServer(ThreadingHTTPServer):
  daemon_threads = True
  allow_reuse_address = True

  def __init__(
    self,
    address: tuple[str, int],
    request_queue: queue.Queue[PendingRequest],
    health_state: dict[str, Any],
  ) -> None:
    self.request_queue = request_queue
    self.health_state = health_state
    super().__init__(address, BridgeRequestHandler)


class BridgeRequestHandler(BaseHTTPRequestHandler):
  server: BridgeHTTPServer

  def log_message(self, format: str, *args: Any) -> None:
    del format, args

  def _send_json(self, status: int, body: dict[str, Any]) -> None:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    self.send_response(status)
    self.send_header("Content-Type", "application/json; charset=utf-8")
    self.send_header("Content-Length", str(len(data)))
    self.end_headers()
    self.wfile.write(data)

  def do_GET(self) -> None:
    if self.path == "/health":
      self._send_json(
        200,
        {
          "ok": True,
          "bridge": "q1_face_audio_rps",
          **self.server.health_state,
        },
      )
      return
    self._send_json(404, {"ok": False, "error": "not_found"})

  def do_POST(self) -> None:
    if self.path not in ("/v1/face", "/v1/audio"):
      self._send_json(404, {"ok": False, "error": "not_found"})
      return
    try:
      length = int(self.headers.get("Content-Length", "0"))
      raw = self.rfile.read(length) if length > 0 else b"{}"
      payload = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
      self._send_json(400, {"ok": False, "error": f"bad_json: {error}"})
      return
    if not isinstance(payload, dict):
      self._send_json(400, {"ok": False, "error": "json_object_required"})
      return

    kind = "face" if self.path == "/v1/face" else "audio"
    try:
      path = Path(str(payload["path"])).expanduser()
    except KeyError:
      self._send_json(400, {"ok": False, "error": "path_required"})
      return
    if not path.is_absolute():
      self._send_json(400, {"ok": False, "error": "absolute_path_required"})
      return
    service_type = str(payload.get("service_type", "file"))
    if kind == "face":
      if service_type not in ("file", "image"):
        self._send_json(
          400,
          {"ok": False, "error": "face_service_type_must_be_file_or_image"},
        )
        return
      valid_suffixes = (
        (".mp4",)
        if service_type == "file"
        else (".png", ".jpg", ".jpeg", ".webp", ".bmp")
      )
    else:
      valid_suffixes = (".wav",)
    if path.suffix.lower() not in valid_suffixes:
      self._send_json(
        400,
        {
          "ok": False,
          "error": f"{kind}_requires_{'_or_'.join(valid_suffixes)}",
        },
      )
      return
    if not path.is_file():
      self._send_json(404, {"ok": False, "error": "file_not_found"})
      return

    pending = PendingRequest(kind=kind, payload=payload)
    self.server.request_queue.put_nowait(pending)
    if not pending.done.wait(timeout=8.0):
      self._send_json(504, {"ok": False, "error": "ros_dispatch_timeout"})
      return
    self._send_json(pending.status, pending.result)


def create_http_server(
  host: str,
  port: int,
  *,
  request_queue: queue.Queue[PendingRequest],
  health_state: dict[str, Any],
) -> BridgeHTTPServer:
  return BridgeHTTPServer((host, port), request_queue, health_state)


class Ros2Dispatcher:
  """Calls the official Q1 target-engine services from a ROS 2 node."""

  def __init__(self) -> None:
    import rclpy
    from aimdk_msgs.msg import CommonRequest
    from aimdk_msgs.srv import PlayAudioFile, PlayEmotion
    from rclpy.node import Node

    self.rclpy = rclpy
    self.CommonRequest = CommonRequest
    self.PlayAudioFile = PlayAudioFile
    self.PlayEmotion = PlayEmotion
    self.node = Node("q1_face_audio_rps_bridge")
    self.face_client = self.node.create_client(
      PlayEmotion,
      "/aimdk_5Fmsgs/srv/PlayEmotion",
    )
    self.audio_client = self.node.create_client(
      PlayAudioFile,
      "/aimdk_5Fmsgs/srv/PlayAudioFile",
    )

  def service_state(self) -> dict[str, Any]:
    return {
      "play_emotion_ready": bool(self.face_client.service_is_ready()),
      "play_audio_ready": bool(self.audio_client.service_is_ready()),
    }

  def _stamp(self) -> Any:
    return self.node.get_clock().now().to_msg()

  def _call(
    self,
    client,
    request,
    *,
    timeout_s: float,
  ):
    if not client.wait_for_service(timeout_sec=min(timeout_s, 1.0)):
      raise RuntimeError("service_unavailable")
    future = client.call_async(request)
    self.rclpy.spin_until_future_complete(
      self.node,
      future,
      timeout_sec=timeout_s,
    )
    if not future.done() or future.result() is None:
      raise TimeoutError("service_call_timeout")
    return future.result()

  def play_face(
    self,
    path: Path,
    *,
    loop_count: int,
    priority: int,
    timeout_s: float,
    service_type: str = "file",
  ) -> dict[str, Any]:
    request = self.PlayEmotion.Request()
    request.header = self.CommonRequest()
    request.header.header.stamp = self._stamp()
    request.type = service_type
    request.emotion_ids = []
    request.file_paths = [str(path.resolve())]
    request.priority = int(priority)
    request.loop_count = int(loop_count)
    response = self._call(
      self.face_client,
      request,
      timeout_s=timeout_s,
    )
    code = int(response.header.header.code)
    status = int(response.header.status.value)
    if code != 0 and status != 1:
      raise RuntimeError(
        f"PlayEmotion rejected code={code} status={status} "
        f"message={response.header.message}"
      )
    return {
      "ok": True,
      "service": "PlayEmotion",
      "path": str(path.resolve()),
      "loop_count": int(loop_count),
      "code": code,
      "status": status,
    }

  def play_audio(
    self,
    path: Path,
    *,
    priority: int,
    timeout_s: float,
  ) -> dict[str, Any]:
    priority = min(max(int(priority), 1), 10)
    request = self.PlayAudioFile.Request()
    request.request = self.CommonRequest()
    request.request.header.stamp = self._stamp()
    request.file.pkg_name = "robot_skill_mutouren"
    request.file.file_name = path.name
    request.file.file_path = str(path.parent.resolve())
    request.file.info.channels = 1
    request.file.info.sample_rate = 24000
    request.file.info.size = 0
    request.file.info.sample_format = "S16_LE"
    request.file.info.coding_format = "wave"
    request.file.priority = priority
    request.file.priority_weight = 0
    request.file.media_role = "Communication"
    response = self._call(
      self.audio_client,
      request,
      timeout_s=timeout_s,
    )
    code = int(response.response.header.code)
    status = int(response.response.status.value)
    if code != 0 and status != 1:
      raise RuntimeError(
        f"PlayAudioFile rejected code={code} status={status} "
        f"message={response.response.message}"
      )
    return {
      "ok": True,
      "service": "PlayAudioFile",
      "path": str(path.resolve()),
      "code": code,
      "status": status,
    }


def dispatch_request(
  dispatcher: Ros2Dispatcher,
  pending: PendingRequest,
  *,
  face_priority: int,
  audio_priority: int,
  timeout_s: float,
) -> tuple[int, dict[str, Any]]:
  path = Path(str(pending.payload["path"])).expanduser().resolve()
  try:
    if pending.kind == "face":
      loop_count = int(pending.payload.get("loop_count", 1))
      result = dispatcher.play_face(
        path,
        loop_count=loop_count,
        priority=int(pending.payload.get("priority", face_priority)),
        timeout_s=timeout_s,
        service_type=str(pending.payload.get("service_type", "file")),
      )
    elif pending.kind == "audio":
      result = dispatcher.play_audio(
        path,
        priority=int(pending.payload.get("priority", audio_priority)),
        timeout_s=timeout_s,
      )
    else:
      return 400, {"ok": False, "error": "unknown_kind"}
  except TimeoutError as error:
    return 504, {"ok": False, "error": str(error)}
  except Exception as error:  # noqa: BLE001
    return 503, {"ok": False, "error": str(error)}
  return 200, result


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Q1 ROS 2 PlayEmotion/PlayAudioFile HTTP bridge."
  )
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", type=int, default=58122)
  parser.add_argument("--face-priority", type=int, default=20)
  parser.add_argument("--audio-priority", type=int, default=6)
  parser.add_argument("--service-timeout", type=float, default=3.0)
  return parser.parse_args()


def main() -> int:
  args = parse_args()
  try:
    import rclpy
  except ImportError as error:
    print(
      "ROS 2 Python environment is required. Source /opt/ros/humble/setup.bash "
      f"and the Qyro SDK install/setup.bash first: {error}",
      flush=True,
    )
    return 1

  rclpy.init()
  dispatcher = Ros2Dispatcher()
  request_queue: queue.Queue[PendingRequest] = queue.Queue()
  health_state = {
    "ros_ready": True,
    "dispatch": dispatcher.service_state(),
  }
  server = create_http_server(
    args.host,
    args.port,
    request_queue=request_queue,
    health_state=health_state,
  )
  server_thread = threading.Thread(
    target=server.serve_forever,
    name="bridge-http",
    daemon=True,
  )
  server_thread.start()
  print(
    f"Q1 face/audio bridge listening on http://{args.host}:{args.port}",
    flush=True,
  )
  try:
    while rclpy.ok():
      health_state["dispatch"] = dispatcher.service_state()
      try:
        pending = request_queue.get(timeout=0.02)
      except queue.Empty:
        rclpy.spin_once(dispatcher.node, timeout_sec=0.0)
        continue
      status, result = dispatch_request(
        dispatcher,
        pending,
        face_priority=args.face_priority,
        audio_priority=args.audio_priority,
        timeout_s=args.service_timeout,
      )
      pending.status = status
      pending.result = result
      pending.done.set()
  except KeyboardInterrupt:
    pass
  finally:
    server.shutdown()
    server.server_close()
    dispatcher.node.destroy_node()
    if rclpy.ok():
      rclpy.shutdown()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
