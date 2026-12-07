"""When to read Alexa's voice history. Pure functions: no I/O, no clock.

A hint asks for reads at fixed offsets from the moment it arrives. The plan is
the set of read times still owed. Times that fall close together are merged
as they are added. A read serves every time that was due when
it was sent. Nothing a read returns removes a time, so every hint's last read
always happens, and a record that turns up late is still found.

Times are integer milliseconds on one clock, supplied by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Plan:
    due: tuple[int, ...] = ()  # sorted, unique read times still owed
    last_read: int | None = None  # last request sent, whether or not it worked
    not_before: int = 0  # back-off after a failed request
    in_flight: int | None = None  # when the request now in progress was sent


def add_hint(plan: Plan, now: int, offsets: tuple[int, ...], merge: int = 0) -> Plan:
    """Add one read time per offset.

    A time within `merge` of one already owed is not added: the read already
    planned serves both. An Echo sends its equalizer and volume pushes a few
    milliseconds apart, and two devices that hear one request push within a
    second. Without merging, each such hint costs reads of its own.

    A time is never merged into one that the read in progress is already
    serving: that read was sent before this hint arrived.
    """
    due = list(plan.due)
    serving = plan.in_flight if plan.in_flight is not None else -1
    for time in sorted(now + offset for offset in offsets):
        if not any(owed > serving and abs(time - owed) <= merge for owed in due):
            due.append(time)
    return replace(plan, due=tuple(sorted(set(due))))


def next_read(plan: Plan, min_gap: int) -> int | None:
    """When to send the next read. None when nothing is owed or one is in progress."""
    if not plan.due or plan.in_flight is not None:
        return None
    earliest = max(plan.due[0], plan.not_before)
    if plan.last_read is None:
        return earliest
    return max(earliest, plan.last_read + min_gap)


def begin_read(plan: Plan, at: int) -> Plan:
    """A read was sent at `at`. No other read starts until it ends."""
    return replace(plan, last_read=at, in_flight=at)


def read_succeeded(plan: Plan) -> Plan:
    """The read in progress returned. It serves the times due when it was sent."""
    sent = plan.in_flight
    return replace(plan, due=tuple(t for t in plan.due if t > sent), in_flight=None)


def read_failed(plan: Plan, at: int, backoff: int = 0) -> Plan:
    """The read in progress failed at `at`. Nothing is served.

    The request still counts against the gap. `backoff` is how long to stay
    away, for example the cooldown after a 429.
    """
    return replace(plan, not_before=max(plan.not_before, at + backoff), in_flight=None)
