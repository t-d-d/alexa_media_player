"""Acquire account activity from Alexa's recent voice history."""

import asyncio
from asyncio import timeout
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import random
import time

from alexapy import AlexaAPI, AlexapyConnectionError, AlexapyLoginError, hide_email
from alexapy.errors import AlexapyTooManyRequestsError

from .const import (
    LAST_CALLED_429_BACKOFF_INITIAL_S,
    LAST_CALLED_429_BACKOFF_MAX_S,
    LAST_CALLED_COALESCE_WINDOW_MS,
    LAST_CALLED_CONN_BACKOFF_S,
    LAST_CALLED_DEBOUNCE_S,
    LAST_CALLED_ITEMS,
    LAST_CALLED_LOGIN_BACKOFF_S,
    LAST_CALLED_LOOKBACK_MS,
    LAST_CALLED_RETRY_DELAY_S,
    LAST_CALLED_RETRY_LIMIT,
    LAST_CALLED_SUCCESS_PACE_S,  # noqa: F401  (tests patch it)
)
from .activity_plan import (
    Plan,
    add_hint,
    begin_read,
    next_read,
    read_failed,
    read_succeeded,
)
from .helpers import report_relogin_required

_LOGGER = logging.getLogger(__name__)
_HISTORY_REQUEST_TIMEOUT = 10.0
_MISSING = object()
# A late read, as a multiple of the retry delay after the first read. Measured
# on one household, a record became readable up to 10.4 s after its push, so the
# third read at 11.5 s has little margin.
_LATE_READ_FACTOR = 4
# A read also serves times that fall due this soon after it was sent, so that
# an equalizer and volume pair from one device share their reads.
_READ_SLACK_MS = 1000


def read_offsets_ms() -> tuple[int, ...]:
    """Read times after a hint: 3.5, 7.5, 11.5 and 19.5 s with the defaults."""
    steps = [*range(LAST_CALLED_RETRY_LIMIT + 1), _LATE_READ_FACTOR]
    return tuple(
        int((LAST_CALLED_DEBOUNCE_S + step * LAST_CALLED_RETRY_DELAY_S) * 1000)
        for step in steps
    )


def _now_ms() -> int:
    return int(time.monotonic() * 1000)


def _same_push_settings(previous: tuple, current: tuple) -> bool:
    """Compare JSON settings with JavaScript strict equality."""
    for before, after in zip(previous, current, strict=True):
        if type(before) in (int, float) and type(after) in (int, float):
            if before != after:
                return False
        elif isinstance(before, (bool, str)) and type(before) is type(after):
            if before != after:
                return False
        elif before is not after:
            return False
    return True


def network_allowed(login) -> bool:
    """Check that the Alexa session can still make requests."""
    return (
        not login.close_requested
        and not login.session.closed
        and login.status.get("login_successful", False)
    )


@asynccontextmanager
async def history_request(hass, account, login) -> AsyncIterator[bool]:
    """Serialize history reads and set the cooldown before releasing the lock."""
    lock = account.setdefault("last_called_api_lock", asyncio.Lock())
    if lock.locked():
        _LOGGER.debug(
            "%s: Waiting for Alexa history request lock", hide_email(login.email)
        )
    async with lock:
        allowed = (
            not account.get("last_called_unloading")
            and account.get("login_obj", login) is login
            and network_allowed(login)
            and time.monotonic() >= account.get("activity_backoff_until", 0)
        )
        try:
            if allowed:
                async with timeout(_HISTORY_REQUEST_TIMEOUT):
                    yield True
            else:
                yield False
        except AlexapyTooManyRequestsError:
            previous = account.get("activity_429_backoff", 0)
            backoff = min(
                max(
                    previous * 2,
                    LAST_CALLED_429_BACKOFF_INITIAL_S,
                    random.uniform(30, 63),  # nosec B311
                ),
                LAST_CALLED_429_BACKOFF_MAX_S,
            )
            account["activity_429_backoff"] = backoff
            account["activity_backoff_until"] = (
                time.monotonic()
                + backoff
                + random.uniform(0, min(5, backoff * 0.1))  # nosec B311
            )
            raise
        except AlexapyLoginError:
            account["activity_backoff_until"] = (
                time.monotonic() + LAST_CALLED_LOGIN_BACKOFF_S
            )
            report_relogin_required(hass, login, login.email)
            raise
        except (AlexapyConnectionError, TimeoutError) as error:
            account["activity_backoff_until"] = (
                time.monotonic() + LAST_CALLED_CONN_BACKOFF_S
            )
            if isinstance(error, TimeoutError):
                _LOGGER.debug(
                    "%s: Alexa history request timed out", hide_email(login.email)
                )
                raise AlexapyConnectionError(
                    "Alexa history request timed out"
                ) from error
            raise
        else:
            if allowed:
                account.pop("activity_429_backoff", None)


class ActivityWorker:
    """Turn account hints into a plan of history reads and work through it.

    Every hint adds its read times to one plan. Hints that overlap share
    reads. A read publishes whatever is new and never ends the plan early.
    """

    def __init__(self, hass, account, login, publish):
        self.hass = hass
        self.account = account
        self.login = login
        self.publish = publish
        self.pending: int | None = None
        self.plan = Plan()
        self.wake = asyncio.Event()
        self.failures = 0
        self.newest = 0
        self.hint_count = 0
        self.email = hide_email(login.email)
        self.stopped = False
        self.task: asyncio.Task | None = None
        self.volumes: dict[str, tuple[tuple, int]] = {}
        self.equalizers: dict[str, tuple[tuple, int]] = {}
        _LOGGER.debug("%s: Created account activity worker", self.email)

    def stop(self) -> None:
        """Retire a replaced worker and cancel its outstanding request."""
        self.stopped = True
        if self.task is not None:
            self.task.cancel()

    def observe_volume(self, serial: str, payload: dict, timestamp: int | None) -> None:
        """Recognize first or unchanged volume state, or a nearby equalizer push."""
        now = int(time.monotonic() * 1000)
        settings = (
            payload.get("volumeSetting", _MISSING),
            payload.get("isMuted", _MISSING),
        )
        previous = self.volumes.get(serial)
        equalizer = self.equalizers.get(serial)
        if previous is None:
            self.hint(timestamp, "first volume")
        elif _same_push_settings(previous[0], settings):
            self.hint(timestamp, "repeated volume")
        elif equalizer and now - equalizer[1] < LAST_CALLED_COALESCE_WINDOW_MS:
            self.hint(timestamp, "volume after equalizer")
        else:
            _LOGGER.debug("%s: Activity hint rejected: isolated volume", self.email)
        self.volumes[serial] = (settings, now)

    def observe_equalizer(
        self, serial: str, payload: dict, timestamp: int | None
    ) -> None:
        """Recognize first or unchanged equalizer state, or a nearby volume push."""
        now = int(time.monotonic() * 1000)
        settings = tuple(
            payload.get(key, _MISSING) for key in ("bass", "treble", "midrange")
        )
        previous = self.equalizers.get(serial)
        volume = self.volumes.get(serial)
        if previous is None:
            self.hint(timestamp, "first equalizer")
        elif _same_push_settings(previous[0], settings):
            self.hint(timestamp, "repeated equalizer")
        elif volume and now - volume[1] < LAST_CALLED_COALESCE_WINDOW_MS:
            self.hint(timestamp, "equalizer after volume")
        else:
            _LOGGER.debug("%s: Activity hint rejected: isolated equalizer", self.email)
        self.equalizers[serial] = (settings, now)

    def hint(self, timestamp: int | None, reason: str = "explicit") -> None:
        """Schedule a probe for the earliest pending hint in this burst."""
        if self.stopped or self.account.get("last_called_unloading"):
            _LOGGER.debug("%s: Activity hint rejected: worker stopping", self.email)
            return
        timestamp = timestamp or int(time.time() * 1000)
        self.pending = (
            timestamp if self.pending is None else min(self.pending, timestamp)
        )
        self.newest = max(self.newest, timestamp)
        self.hint_count += 1
        _LOGGER.debug(
            "%s: Activity hint accepted (%s): pending=%d oldest_ms=%d newest_ms=%d",
            self.email,
            reason,
            self.hint_count,
            self.pending,
            self.newest,
        )
        self.plan = add_hint(self.plan, _now_ms(), read_offsets_ms())
        self._note("hint", why=reason)
        self.wake.set()
        if self.task is None or self.task.done():
            _LOGGER.debug("%s: Scheduling activity worker", self.email)
            self.task = self.hass.async_create_background_task(
                self.run(), f"alexa_media.activity.{self.email}"
            )

    async def run(self) -> None:
        """Send each read the plan asks for, until nothing is owed."""
        _LOGGER.debug("%s: Activity worker started", self.email)
        gap = int(LAST_CALLED_RETRY_DELAY_S * 1000)
        try:
            while (due := next_read(self.plan, gap)) is not None:
                self.wake.clear()
                delay = (due - _now_ms()) / 1000
                if delay > 0:
                    # A new hint can ask for an earlier read than the one awaited.
                    try:
                        async with timeout(delay):
                            await self.wake.wait()
                        continue
                    except TimeoutError:
                        pass
                start = max(0, self.pending - LAST_CALLED_LOOKBACK_MS)
                count, self.hint_count = self.hint_count, 0
                self.plan = begin_read(self.plan, _now_ms())
                try:
                    outcome = await self.read(start)
                except Exception as error:
                    _LOGGER.debug(
                        "%s: Unexpected activity read error (%s)",
                        self.email,
                        type(error).__name__,
                    )
                    outcome = "exception"
                if outcome in ("published", "nothing new"):
                    self.failures = 0
                    self.plan = read_succeeded(self.plan, _READ_SLACK_MS)
                elif outcome == "read failed":
                    self.failures += 1
                    cooldown = self.account.get("activity_backoff_until", 0)
                    backoff = max(0, int((cooldown - time.monotonic()) * 1000))
                    self.plan = read_failed(self.plan, _now_ms(), backoff)
                    if self.failures > LAST_CALLED_RETRY_LIMIT:
                        outcome = "retry budget exhausted"
                if outcome not in ("published", "nothing new", "read failed"):
                    # No session, no login, or too many failures: drop what is owed.
                    self.plan = replace_plan_keep_gap(self.plan)
                    self.failures = 0
                self._note("worker_read", outcome=outcome, owed=len(self.plan.due))
                _LOGGER.debug(
                    "%s: Activity read after %d hints (%s), %d reads still owed",
                    self.email,
                    count,
                    outcome,
                    len(self.plan.due),
                )
                if not self.plan.due:
                    self.pending = None
                    self.newest = 0
            _LOGGER.debug("%s: Activity worker idle", self.email)
        except asyncio.CancelledError:
            _LOGGER.debug("%s: Activity worker cancelled", self.email)
            raise
        finally:
            _LOGGER.debug("%s: Activity worker stopped", self.email)

    def _note(self, event: str, **fields) -> None:
        """Local measurement only."""
        measure = self.account.get("last_called_measure")
        if measure is not None:
            measure.note(event, **fields)

    async def read(self, start: int) -> str:
        """Make one history read and publish what is new."""
        try:
            async with history_request(self.hass, self.account, self.login) as allowed:
                if not allowed:
                    if self.account.get("activity_backoff_until", 0) > time.monotonic():
                        return "read failed"
                    return "session unavailable"
                _LOGGER.debug(
                    "%s: Activity read: start_ms=%d "
                    "end=AlexaPy default (now + 24h) max_records=%d",
                    self.email,
                    start,
                    LAST_CALLED_ITEMS,
                )
                records = await AlexaAPI.get_customer_history_records(
                    self.login,
                    start_time=start,
                    max_record_size=LAST_CALLED_ITEMS,
                )
        except (AlexapyTooManyRequestsError, AlexapyConnectionError) as error:
            _LOGGER.debug(
                "%s: Activity history read failed (%s)",
                self.email,
                type(error).__name__,
            )
            return "read failed"
        except AlexapyLoginError:
            return "authentication required"

        _LOGGER.debug(
            "%s: Activity read returned %s normalized records",
            self.email,
            len(records) if isinstance(records, list) else "unavailable",
        )
        if not isinstance(records, list):
            return "read failed"
        return "published" if await self.publish(records, start) else "nothing new"


def replace_plan_keep_gap(plan: Plan) -> Plan:
    """Drop every owed read but remember when the last request was sent."""
    return Plan(last_read=plan.last_read, not_before=plan.not_before)
