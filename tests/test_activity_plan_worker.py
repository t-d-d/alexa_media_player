"""The activity worker driven by a read plan: what changes from one burst at a time."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from alexapy.errors import AlexapyConnectionError
import pytest

from custom_components.alexa_media import activity
from custom_components.alexa_media.activity import ActivityWorker
from custom_components.alexa_media.const import DATA_ALEXAMEDIA
from custom_components.alexa_media.last_called import publish_activity

EMAIL = "test@example.com"
NOW = 1_790_000_000_000
ECHO, SONOS = "ECHO", "SONOS"
STEP = 0.02  # seconds between reads on the curve in these tests


def record(serial, ts, summary):
    return {
        "deviceSerialNumber": serial,
        "creationTimestamp": ts,
        "description": {"summary": summary},
        "utteranceType": "GENERAL",
        "alexaResponse": None,
    }


@pytest.fixture
def runtime(monkeypatch):
    login = SimpleNamespace(
        email=EMAIL,
        status={"login_successful": True},
        close_requested=False,
        session=SimpleNamespace(closed=False),
    )
    account = {"login_obj": login}
    hass = Mock(data={DATA_ALEXAMEDIA: {"accounts": {EMAIL: account}}})
    hass.async_create_background_task.side_effect = (
        lambda coro, name: asyncio.create_task(coro, name=name)
    )
    monkeypatch.setattr(
        "custom_components.alexa_media.last_called.async_dispatcher_send", Mock()
    )
    history = AsyncMock(return_value=[])
    monkeypatch.setattr(activity.AlexaAPI, "get_customer_history_records", history)
    # Reads at 0, 1, 2 and 4 steps after a hint, at least one step apart.
    monkeypatch.setattr(activity, "LAST_CALLED_DEBOUNCE_S", 0)
    monkeypatch.setattr(activity, "LAST_CALLED_RETRY_DELAY_S", STEP)
    monkeypatch.setattr(activity, "LAST_CALLED_CONN_BACKOFF_S", STEP)
    monkeypatch.setattr(activity, "_READ_SLACK_MS", 8)

    async def publish(records, start):
        return await publish_activity(hass, account, login, records, start, {ECHO, SONOS})

    worker = ActivityWorker(hass, account, login, AsyncMock(side_effect=publish))
    return SimpleNamespace(account=account, hass=hass, history=history, worker=worker)


def voice(runtime):
    return [
        call.args[1]["summary"]
        for call in runtime.hass.bus.async_fire.call_args_list
        if call.args[0] == "alexa_media_voice_command"
    ]


async def test_a_hit_does_not_end_the_curve(runtime):
    """The record is published at the first read and the later reads still happen."""
    runtime.history.return_value = [record(ECHO, NOW, "first")]
    runtime.worker.hint(NOW)
    await runtime.worker.task
    assert voice(runtime) == ["first"]
    assert runtime.history.await_count == 4
    assert runtime.worker.pending is None and not runtime.worker.plan.due


async def test_an_equalizer_and_volume_pair_costs_one_curve(runtime):
    """Two hints a few milliseconds apart, as an Echo sends them."""
    runtime.worker.hint(NOW)
    await asyncio.sleep(0.005)
    runtime.worker.hint(NOW + 5)
    await runtime.worker.task
    assert runtime.history.await_count == 4


async def test_two_requests_in_one_burst_are_both_found(runtime):
    """Kitchen and family room within a second. The second record is readable
    only at a later read. Stopping at the first hit would leave last-called on
    the kitchen."""
    kitchen = record(ECHO, NOW, "kitchen")
    family = record(SONOS, NOW + 1_000, "family room")
    runtime.history.side_effect = [[kitchen], [kitchen], [family, kitchen], [family, kitchen]]
    runtime.worker.hint(NOW)
    runtime.worker.hint(NOW + 1_000)
    await runtime.worker.task
    assert voice(runtime) == ["kitchen", "family room"]
    assert runtime.account["last_called"]["serialNumber"] == SONOS


async def test_a_false_hint_runs_the_curve_and_goes_idle(runtime):
    runtime.worker.hint(NOW)
    await runtime.worker.task
    assert runtime.history.await_count == 4
    assert not voice(runtime) and "last_called" not in runtime.account
    assert runtime.worker.pending is None


async def test_a_hint_during_the_curve_shares_its_reads(runtime):
    """A second hint two steps into the first adds two reads, not four."""
    runtime.worker.hint(NOW)
    await asyncio.sleep(STEP * 2.5)
    runtime.worker.hint(NOW + 50)
    await runtime.worker.task
    assert 5 <= runtime.history.await_count <= 7
    assert not runtime.worker.plan.due


async def test_a_failed_read_is_retried_after_the_backoff(runtime):
    runtime.history.side_effect = [
        AlexapyConnectionError,
        [record(SONOS, NOW, "recovered")],
        [], [], [],
    ]
    runtime.worker.hint(NOW)
    await runtime.worker.task
    assert voice(runtime) == ["recovered"]
    assert runtime.account["last_called"]["serialNumber"] == SONOS


async def test_reads_never_overlap(runtime):
    active = peak = 0

    async def slow(*args, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(STEP * 1.5)
        active -= 1
        return []

    runtime.history.side_effect = slow
    for offset in range(3):
        runtime.worker.hint(NOW + offset)
        await asyncio.sleep(STEP)
    await runtime.worker.task
    assert peak == 1
