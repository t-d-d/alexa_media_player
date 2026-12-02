"""Tests for settling the last_called queue after a hint has been resolved."""

from custom_components.alexa_media import (
    _queue_last_called_activity,
    _settle_resolved_last_called_activity,
    _snapshot_last_called_activity_queue,
)
from custom_components.alexa_media.const import LAST_CALLED_STALE_FUDGE_MS as FUDGE

ECHO_A = ("ECHO_A", "CUSTOMER")
RESOLVED_TS = 1_000_500
ECHO_B = ("ECHO_B", "CUSTOMER")


def _push(account, serial, ts):
    _queue_last_called_activity(
        account,
        device_serial=serial,
        customer_id="CUSTOMER",
        activity_ts=ts,
        command="PUSH_VOLUME_CHANGE",
    )


def _serials(account):
    return [item["serial"] for item in account["last_called_activity_queue"]]


def test_resolved_entry_is_removed_and_nothing_else_is_pending():
    """With no push since the snapshot there is nothing more to probe."""
    account: dict = {}
    _push(account, "ECHO_A", 1_000_000)
    snapshot = _snapshot_last_called_activity_queue(account)

    arrived = _settle_resolved_last_called_activity(
        account, snapshot, {ECHO_A}, RESOLVED_TS
    )

    assert arrived is False
    assert account["last_called_activity_queue"] == []


def test_resolved_entry_pushed_again_is_cut_back_to_the_newer_push():
    """The resolved burst is dropped; the later push stays as a fresh hint."""
    account: dict = {}
    _push(account, "ECHO_A", 1_000_000)
    _push(account, "ECHO_A", 1_000_200)
    snapshot = _snapshot_last_called_activity_queue(account)
    _push(account, "ECHO_A", 1_120_000)

    arrived = _settle_resolved_last_called_activity(
        account, snapshot, {ECHO_A}, RESOLVED_TS
    )

    assert arrived is True
    assert account["last_called_activity_queue"] == [
        {
            "serial": "ECHO_A",
            "customer_id": "CUSTOMER",
            "activity_ts": 1_120_000,
            "latest_activity_ts": 1_120_000,
            "pushes": 1,
            "command": "PUSH_VOLUME_CHANGE",
        }
    ]


def test_resolved_entry_pushed_again_without_a_timestamp_is_kept():
    """A later push with no timestamp is still a hint that needs a probe."""
    account: dict = {}
    _push(account, "ECHO_A", 1_000_000)
    snapshot = _snapshot_last_called_activity_queue(account)
    _push(account, "ECHO_A", None)

    arrived = _settle_resolved_last_called_activity(
        account, snapshot, {ECHO_A}, RESOLVED_TS
    )

    assert arrived is True
    assert account["last_called_activity_queue"][0]["activity_ts"] == 0
    assert account["last_called_activity_queue"][0]["pushes"] == 1


def test_new_device_since_the_snapshot_is_pending():
    """A hint for a device the snapshot never saw needs its own probe."""
    account: dict = {}
    _push(account, "ECHO_A", 1_000_000)
    snapshot = _snapshot_last_called_activity_queue(account)
    _push(account, "ECHO_B", 1_010_000)

    arrived = _settle_resolved_last_called_activity(
        account, snapshot, {ECHO_A}, RESOLVED_TS
    )

    assert arrived is True
    assert _serials(account) == ["ECHO_B"]


def test_unresolved_entry_pushed_again_is_pending_and_unchanged():
    """A renewed hint that was not resolved keeps its whole burst."""
    account: dict = {}
    _push(account, "ECHO_A", 1_000_000)
    _push(account, "ECHO_B", 1_000_100)
    snapshot = _snapshot_last_called_activity_queue(account)
    _push(account, "ECHO_B", 1_120_000)

    arrived = _settle_resolved_last_called_activity(
        account, snapshot, {ECHO_A}, RESOLVED_TS
    )

    assert arrived is True
    assert account["last_called_activity_queue"] == [
        {
            "serial": "ECHO_B",
            "customer_id": "CUSTOMER",
            "activity_ts": 1_000_100,
            "latest_activity_ts": 1_120_000,
            "pushes": 2,
            "command": "PUSH_VOLUME_CHANGE",
        }
    ]


def test_unresolved_entry_from_the_snapshot_is_kept_but_not_pending():
    """An old unresolved hint stays queued without asking for another probe."""
    account: dict = {}
    _push(account, "ECHO_A", 1_000_000)
    _push(account, "ECHO_B", 1_000_100)
    snapshot = _snapshot_last_called_activity_queue(account)

    arrived = _settle_resolved_last_called_activity(
        account, snapshot, {ECHO_A}, RESOLVED_TS
    )

    assert arrived is False
    assert _serials(account) == ["ECHO_B"]


def test_empty_queue_and_snapshot():
    """Nothing queued means nothing pending."""
    account: dict = {}

    assert _settle_resolved_last_called_activity(account, [], set(), 0) is False
    assert _settle_resolved_last_called_activity(account, None, {ECHO_A}, 0) is False
    assert account["last_called_activity_queue"] == []


def test_later_push_the_resolved_record_already_covers_is_removed():
    """A trailing push of the same burst must not cost another probe.

    The record that resolved the hint would also have matched a push up to the
    fudge after it, so such a push is not a new hint.
    """
    account: dict = {}
    _push(account, "ECHO_A", 1_000_000)
    snapshot = _snapshot_last_called_activity_queue(account)
    _push(account, "ECHO_A", RESOLVED_TS + FUDGE)

    arrived = _settle_resolved_last_called_activity(
        account, snapshot, {ECHO_A}, RESOLVED_TS
    )

    assert arrived is False
    assert account["last_called_activity_queue"] == []


def test_later_push_just_past_the_fudge_is_a_new_hint():
    """One millisecond beyond the tolerance, the push needs its own probe."""
    account: dict = {}
    _push(account, "ECHO_A", 1_000_000)
    snapshot = _snapshot_last_called_activity_queue(account)
    _push(account, "ECHO_A", RESOLVED_TS + FUDGE + 1)

    arrived = _settle_resolved_last_called_activity(
        account, snapshot, {ECHO_A}, RESOLVED_TS
    )

    assert arrived is True
    assert _serials(account) == ["ECHO_A"]
