#!/usr/bin/env python3
"""RPK entry point for the self-timed wooden-man game.

The standard Q1 Skill runtime cannot run ONNX or send 50 Hz joint commands.
This skill therefore starts the companion motion Runner through a local HTTP
bridge. The Runner owns the random timing, audio cue, and atomic
``freeze_cmd=1`` transition in the same 50 Hz control tick.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
import sys
from urllib import error
from urllib import request


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PACKAGE_ROOT / "config" / "game.json"


class BridgeError(RuntimeError):
  pass


def _request_json(
  base_url: str,
  path: str,
  payload: dict | None = None,
  *,
  timeout_s: float = 0.8,
) -> dict:
  data = None
  headers = {"Accept": "application/json"}
  method = "GET"
  if payload is not None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers["Content-Type"] = "application/json"
    method = "POST"
  req = request.Request(
    base_url.rstrip("/") + path,
    data=data,
    headers=headers,
    method=method,
  )
  try:
    with request.urlopen(req, timeout=timeout_s) as response:
      raw = response.read().decode("utf-8")
  except (error.URLError, TimeoutError, OSError) as exc:
    raise BridgeError(str(exc)) from exc
  try:
    result = json.loads(raw)
  except json.JSONDecodeError as exc:
    raise BridgeError(f"invalid JSON response: {raw[:200]!r}") from exc
  if not isinstance(result, dict):
    raise BridgeError(f"unexpected response type: {type(result).__name__}")
  return result


def main() -> int:
  config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
  base_url = os.environ.get(
    "Q1_FREEZE_BRIDGE_URL",
    str(config["bridge_url_default"]),
  )
  heartbeat_interval_s = float(config["heartbeat_interval_s"])
  timeout_s = float(config["skill_timeout_s"])
  rounds = int(config["rounds"])

  try:
    started = _request_json(
      base_url,
      "/v1/game/start",
      {
        "rounds": rounds,
        "package_root": str(PACKAGE_ROOT),
      },
      timeout_s=1.0,
    )
  except BridgeError as exc:
    print(
      "MUTOUREN_RUNNER_UNAVAILABLE: deploy the companion ONNX motion "
      f"Runner and local bridge at {base_url}: {exc}",
      flush=True,
    )
    return 2

  session_id = started.get("session_id")
  if not session_id:
    print(f"MUTOUREN_BAD_BRIDGE_RESPONSE: {started!r}", flush=True)
    return 2
  print(
    f"MUTOUREN_STARTED session={session_id} rounds={rounds} "
    f"timing_source=runner_same_control_tick",
    flush=True,
  )

  deadline = time.monotonic() + timeout_s
  last_status = None
  try:
    while time.monotonic() < deadline:
      try:
        status = _request_json(
          base_url,
          "/v1/game/heartbeat",
          {"session_id": session_id},
          timeout_s=0.8,
        )
      except BridgeError as exc:
        print(f"MUTOUREN_BRIDGE_LOST: {exc}", flush=True)
        return 3

      state = status.get("state")
      if state == "idle":
        print(
          f"MUTOUREN_DONE rounds={status.get('completed_rounds', rounds)}",
          flush=True,
        )
        return 0
      if state == "error":
        print(f"MUTOUREN_RUNNER_ERROR: {status!r}", flush=True)
        return 4

      compact = {
        "state": state,
        "round": status.get("round"),
        "phase": status.get("phase"),
        "freeze_cmd": status.get("freeze_cmd"),
      }
      if compact != last_status:
        print(f"MUTOUREN_STATUS {compact}", flush=True)
        last_status = compact
      time.sleep(heartbeat_interval_s)

    print("MUTOUREN_TIMEOUT", flush=True)
    return 5
  finally:
    try:
      _request_json(
        base_url,
        "/v1/game/stop",
        {"session_id": session_id},
        timeout_s=0.5,
      )
    except BridgeError:
      pass


if __name__ == "__main__":
  raise SystemExit(main())
