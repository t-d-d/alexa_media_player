"""Local measurement of voice-history lag. Not for upstream.

Logs every push and every update_last_called call, then reads the voice
history every few seconds for a short window and logs when each record is
first seen. It never changes last_called and never touches the probe queue.

Output is one JSON object per line in the Home Assistant config folder.
No transcripts are written: only whether a record has text.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any

from alexapy import AlexaAPI

_LOGGER = logging.getLogger(__name__)

# Kept beside the component, with a .py name, so it can be read back through
# an authenticated file tool. It holds JSON lines and is never imported.
MEASURE_FILE = "_measure_log.py"
SAMPLE_INTERVAL_S = 2.0
SAMPLE_WINDOW_S = 20.0
LOOKBACK_MS = 5 * 60 * 1000
ERROR_PAUSE_S = 300.0
MAX_READS_PER_HOUR = 400
WINDOW_COMMANDS = frozenset({"PUSH_VOLUME_CHANGE", "PUSH_EQUALIZER_STATE_CHANGE"})
OWN_REPLY_SUMMARY = "open rubber duck"

_VALUE_KEYS = {
    "PUSH_VOLUME_CHANGE": ("volumeSetting", "isMuted"),
    "PUSH_EQUALIZER_STATE_CHANGE": ("bass", "midrange", "treble"),
}


def _now_ms() -> int:
    return int(time.time() * 1000)


class LastCalledMeasure:
    """Samples the voice history after each signal and logs what it sees."""

    def __init__(self, hass, account: dict) -> None:
        self._hass = hass
        self._account = account
        self._path = os.path.join(os.path.dirname(__file__), MEASURE_FILE)
        self._deadline = 0.0
        self._paused_until = 0.0
        self._task: asyncio.Task | None = None
        self._seen: set[tuple] = set()
        self._baselined = False
        self._last_values: dict[tuple[str, str], tuple] = {}
        self._read_times: list[float] = []

    # ---- signals -------------------------------------------------------

    def push(self, command: str, serial: str | None, payload: Any) -> None:
        """Log a push. Volume and equalizer pushes open a sampling window."""
        try:
            entry: dict[str, Any] = {
                "e": "push",
                "cmd": command,
                "dev": self._name(serial),
            }
            keys = _VALUE_KEYS.get(command)
            if keys and serial and isinstance(payload, dict):
                values = tuple(payload.get(k) for k in keys)
                previous = self._last_values.get((command, serial))
                entry["changed"] = None if previous is None else previous != values
                self._last_values[(command, serial)] = values
            self._write(entry)
            if command in WINDOW_COMMANDS:
                self._extend()
        except Exception:  # pylint: disable=broad-except
            _LOGGER.debug("last_called measure: push failed", exc_info=True)

    def service(self) -> None:
        """Log an update_last_called call and open a sampling window."""
        try:
            self._write({"e": "service"})
            self._extend()
        except Exception:  # pylint: disable=broad-except
            _LOGGER.debug("last_called measure: service failed", exc_info=True)

    def note(self, event: str, **fields: Any) -> None:
        """Log something the activity worker did."""
        try:
            if "serial" in fields:
                fields["dev"] = self._name(fields.pop("serial"))
            self._write({"e": event, **fields})
        except Exception:  # pylint: disable=broad-except
            _LOGGER.debug("last_called measure: note failed", exc_info=True)

    # ---- sampling ------------------------------------------------------

    def _extend(self) -> None:
        self._deadline = max(self._deadline, time.monotonic() + SAMPLE_WINDOW_S)
        if self._task is None or self._task.done():
            self._task = self._hass.async_create_background_task(
                self._run(), "alexa_media.last_called_measure"
            )

    async def _run(self) -> None:
        try:
            while time.monotonic() < self._deadline:
                if time.monotonic() >= self._paused_until and self._budget_ok():
                    await self._read()
                await asyncio.sleep(SAMPLE_INTERVAL_S)
        except asyncio.CancelledError:
            raise
        except Exception:  # pylint: disable=broad-except
            _LOGGER.debug("last_called measure: sampler stopped", exc_info=True)

    def _budget_ok(self) -> bool:
        cutoff = time.monotonic() - 3600
        self._read_times = [t for t in self._read_times if t > cutoff]
        if len(self._read_times) >= MAX_READS_PER_HOUR:
            self._write({"e": "budget"})
            self._paused_until = time.monotonic() + ERROR_PAUSE_S
            return False
        return True

    async def _read(self) -> None:
        login = self._account.get("login_obj")
        if login is None:
            return
        lock = self._account.get("last_called_api_lock")
        now = _now_ms()
        self._read_times.append(time.monotonic())
        started = time.monotonic()
        try:
            if lock is not None:
                async with lock:
                    records = await self._fetch(login, now)
            else:
                records = await self._fetch(login, now)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pylint: disable=broad-except
            self._paused_until = time.monotonic() + ERROR_PAUSE_S
            self._write(
                {
                    "e": "error",
                    "type": type(exc).__name__,
                    "took_ms": int((time.monotonic() - started) * 1000),
                }
            )
            return

        took_ms = int((time.monotonic() - started) * 1000)
        if not isinstance(records, list):
            self._write({"e": "read", "took_ms": took_ms, "n": None})
            return
        self._write({"e": "read", "took_ms": took_ms, "n": len(records)})

        seen_at = _now_ms()
        for record in records:
            if not isinstance(record, dict):
                continue
            summary = str((record.get("description") or {}).get("summary") or "")
            summary = summary.strip()
            key = (
                record.get("recordKey"),
                record.get("utteranceType"),
                bool(summary),
            )
            if key in self._seen:
                continue
            self._seen.add(key)
            try:
                spoken_at = int(record.get("creationTimestamp") or 0)
            except (TypeError, ValueError):
                spoken_at = 0
            self._write(
                {
                    "e": "record",
                    "dev": self._name(record.get("deviceSerialNumber")),
                    "spoken_at": spoken_at,
                    "age_ms": seen_at - spoken_at if spoken_at else None,
                    "type": record.get("utteranceType"),
                    "intent": record.get("intent"),
                    "domain": record.get("domain"),
                    "has_text": bool(summary),
                    "own_reply": summary.lower() == OWN_REPLY_SUMMARY,
                    # Records already there on the first read have no lag to measure.
                    "baseline": not self._baselined,
                },
                at=seen_at,
            )
        self._baselined = True

    @staticmethod
    async def _fetch(login, now: int):
        return await AlexaAPI.get_customer_history_records(
            login,
            start_time=now - LOOKBACK_MS,
            end_time=now + LOOKBACK_MS,
            max_record_size=10,
        )

    # ---- output --------------------------------------------------------

    def _name(self, serial: str | None) -> str | None:
        if not serial:
            return None
        devices = (self._account.get("devices") or {}).get("media_player") or {}
        device = devices.get(serial)
        if isinstance(device, dict) and device.get("accountName"):
            return str(device["accountName"])
        return f"unknown-{str(serial)[-4:]}"

    def _write(self, entry: dict[str, Any], at: int | None = None) -> None:
        line = json.dumps({"t": at if at is not None else _now_ms(), **entry})
        self._hass.async_add_executor_job(_append, self._path, line)


def _append(path: str, line: str) -> None:
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        _LOGGER.debug("last_called measure: cannot write %s", path, exc_info=True)
