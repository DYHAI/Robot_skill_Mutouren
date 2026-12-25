from __future__ import annotations

import importlib.util
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import unittest


ROOT = Path(__file__).resolve().parents[1]
MAIN_PATH = ROOT / "deploy" / "rpk" / "src" / "main.py"


def load_rpk_main():
  spec = importlib.util.spec_from_file_location("rpk_main_test", MAIN_PATH)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


class RPKMainTests(unittest.TestCase):
  def _serve(self, responses: list[tuple[int, dict]]) -> tuple[str, type, list[int]]:
    attempts: list[int] = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
      def log_message(self, format, *args):
        del format, args

      def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length:
          self.rfile.read(length)
        with lock:
          index = min(len(attempts), len(responses) - 1)
          attempts.append(index)
          code, payload = responses[index]
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def stop() -> None:
      server.shutdown()
      server.server_close()
      thread.join(timeout=2.0)

    self.addCleanup(stop)
    return f"http://127.0.0.1:{server.server_address[1]}", Handler, attempts

  def test_start_retries_while_previous_session_is_stopping(self) -> None:
    module = load_rpk_main()
    base_url, _, attempts = self._serve(
      [
        (
          503,
          {
            "ok": False,
            "error": "Robot is still stopping; wait for stand_hold",
          },
        ),
        (
          503,
          {
            "ok": False,
            "error": "Robot is still stopping; wait for stand_hold",
          },
        ),
        (200, {"ok": True, "session_id": "abc"}),
      ]
    )
    result = module.start_game_with_retry(
      base_url,
      rounds=2,
      package_root=Path("/tmp/rpk"),
      retry_seconds=2.0,
      retry_interval_s=0.01,
    )
    self.assertEqual(result["session_id"], "abc")
    self.assertEqual(len(attempts), 3)

  def test_non_retryable_http_error_exposes_detail(self) -> None:
    module = load_rpk_main()
    base_url, _, attempts = self._serve(
      [
        (
          503,
          {"ok": False, "error": "Runner is shutting down"},
        )
      ]
    )
    with self.assertRaises(module.BridgeError) as context:
      module.start_game_with_retry(
        base_url,
        rounds=1,
        package_root=Path("/tmp/rpk"),
        retry_seconds=2.0,
        retry_interval_s=0.01,
      )
    self.assertEqual(context.exception.status_code, 503)
    self.assertIn("shutting down", str(context.exception))
    self.assertEqual(len(attempts), 1)


if __name__ == "__main__":
  unittest.main()
