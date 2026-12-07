"""Property tests for the read plan. Skipped when Hypothesis is not installed."""

import pytest

pytest.importorskip("hypothesis")

from hypothesis import given, settings, strategies as st  # noqa: E402

from custom_components.alexa_media.activity_plan import (  # noqa: E402
    Plan,
    add_hint as add_signal,
    begin_read,
    next_read,
    read_failed,
    read_succeeded,
)


def record_read(plan, at):
    return read_succeeded(begin_read(plan, at))


def record_failure(plan, at, backoff=0):
    return read_failed(begin_read(plan, at), at, backoff)


curves = st.lists(st.integers(0, 60_000), min_size=1, max_size=5).map(tuple)
signals = st.lists(st.tuples(st.integers(0, 300_000), curves), max_size=30)
gaps = st.integers(1, 10_000)


def run0(sigs, gap):
    """Drive the plan with an ideal clock: every read happens when it is due."""
    sigs = sorted(sigs)
    plan, reads, i = Plan(), [], 0
    while True:
        read_at = next_read(plan, gap)
        signal_at = sigs[i][0] if i < len(sigs) else None
        if read_at is None and signal_at is None:
            return reads, plan
        if signal_at is not None and (read_at is None or signal_at <= read_at):
            plan = add_signal(plan, signal_at, sigs[i][1])
            i += 1
        else:
            reads.append(read_at)
            plan = record_read(plan, read_at)


def asked(sigs):
    return sorted({t + off for t, curve in sigs for off in curve})


@settings(max_examples=2000)
@given(signals, gaps)
def test_rate_limit_is_never_broken(sigs, gap):
    reads, _ = run0(sigs, gap)
    assert all(b - a >= gap for a, b in zip(reads, reads[1:]))


@settings(max_examples=2000)
@given(signals, gaps)
def test_every_asked_time_gets_a_read_within_one_gap(sigs, gap):
    reads, _ = run0(sigs, gap)
    for t in asked(sigs):
        assert any(t <= r <= t + gap for r in reads)


@settings(max_examples=2000)
@given(signals, gaps)
def test_no_read_without_a_reason(sigs, gap):
    reads, _ = run0(sigs, gap)
    times = asked(sigs)
    previous = None
    for r in reads:
        assert any((previous is None or t > previous) and t <= r for t in times)
        previous = r
    assert len(reads) <= len(times)


@settings(max_examples=2000)
@given(signals, gaps)
def test_plan_empties_and_goes_idle(sigs, gap):
    reads, plan = run0(sigs, gap)
    assert plan.due == ()
    assert next_read(plan, gap) is None
    if reads:
        assert reads[-1] <= max(asked(sigs)) + gap


@given(signals, st.integers(0, 300_000), curves, st.integers(0, 300_000), curves)
def test_signals_combine_in_any_order(sigs, t1, c1, t2, c2):
    plan = Plan()
    for t, c in sigs:
        plan = add_signal(plan, t, c)
    a = add_signal(add_signal(plan, t1, c1), t2, c2)
    b = add_signal(add_signal(plan, t2, c2), t1, c1)
    assert a == b
    assert add_signal(a, t1, c1) == a  # the same signal twice adds nothing


@given(signals, st.integers(0, 400_000))
def test_a_read_only_removes_what_was_due(sigs, at):
    plan = Plan()
    for t, c in sigs:
        plan = add_signal(plan, t, c)
    after = record_read(plan, at)
    assert set(after.due) == {t for t in plan.due if t > at}


curves = st.lists(st.integers(0, 60_000), min_size=1, max_size=5).map(tuple)
signals = st.lists(st.tuples(st.integers(0, 300_000), curves), max_size=30)
gaps = st.integers(1, 10_000)
lateness = st.lists(st.integers(0, 120_000), max_size=40)
# None = success, a number = failure with that back-off
outcomes = st.lists(st.one_of(st.none(), st.integers(0, 60_000)), max_size=20)


def run1(sigs, gap, late, results):
    sigs = sorted(sigs)
    plan, attempts, i, n = Plan(), [], 0, 0
    while True:
        due_at = next_read(plan, gap)
        signal_at = sigs[i][0] if i < len(sigs) else None
        if due_at is None and signal_at is None:
            return attempts, plan
        # the driver wakes late; signals that arrive meanwhile are added first
        wake = None if due_at is None else due_at + (late[n] if n < len(late) else 0)
        if signal_at is not None and (wake is None or signal_at <= wake):
            plan = add_signal(plan, signal_at, sigs[i][1])
            i += 1
            continue
        # a new signal can only pull the next read earlier, never push it later
        assert next_read(plan, gap) <= wake
        assert plan.due[0] <= wake  # something is owed at the moment of the read
        result = results[n] if n < len(results) else None
        attempts.append((wake, result))
        plan = record_read(plan, wake) if result is None else record_failure(plan, wake, result)
        n += 1


def asked(sigs):
    return sorted({t + off for t, curve in sigs for off in curve})


args1 = (signals, gaps, lateness, outcomes)


@settings(max_examples=2000, deadline=None)
@given(*args1)
def test_rate_limit_holds_for_every_request_sent(sigs, gap, late, results):
    attempts, _ = run1(sigs, gap, late, results)
    times = [t for t, _ in attempts]
    assert all(b - a >= gap for a, b in zip(times, times[1:]))


@settings(max_examples=2000, deadline=None)
@given(*args1)
def test_back_off_is_respected(sigs, gap, late, results):
    attempts, _ = run1(sigs, gap, late, results)
    for k, (t, result) in enumerate(attempts):
        if result is not None:
            assert all(later >= t + result for later, _ in attempts[k + 1 :])


@settings(max_examples=2000, deadline=None)
@given(*args1)
def test_every_asked_time_gets_a_successful_read(sigs, gap, late, results):
    attempts, plan = run1(sigs, gap, late, results)
    good = [t for t, result in attempts if result is None]
    assert plan.due == ()
    for t in asked(sigs):
        assert any(r >= t for r in good)


@settings(max_examples=2000, deadline=None)
@given(*args1)
def test_delay_is_bounded_by_the_trouble_met(sigs, gap, late, results):
    attempts, _ = run1(sigs, gap, late, results)
    good = [t for t, result in attempts if result is None]
    worst_late = max(late, default=0)
    for t in asked(sigs):
        served = min(r for r in good if r >= t)
        failed = [b for at, b in attempts if b is not None and at <= served]
        allowed = (len(failed) + 1) * (gap + worst_late) + sum(failed)
        assert served <= t + allowed


@settings(max_examples=2000, deadline=None)
@given(signals, gaps, lateness)
def test_without_failures_delay_is_one_gap_plus_lateness(sigs, gap, late):
    attempts, _ = run1(sigs, gap, late, [])
    good = [t for t, _ in attempts]
    for t in asked(sigs):
        assert min(r for r in good if r >= t) <= t + gap + max(late, default=0)


@settings(max_examples=2000, deadline=None)
@given(*args1)
def test_no_more_successful_reads_than_times_asked(sigs, gap, late, results):
    attempts, _ = run1(sigs, gap, late, results)
    assert sum(1 for _, r in attempts if r is None) <= len(asked(sigs))


@given(signals, st.integers(0, 400_000), st.integers(0, 60_000))
def test_a_failed_read_serves_nothing(sigs, at, backoff):
    plan = Plan()
    for t, c in sigs:
        plan = add_signal(plan, t, c)
    after = record_failure(plan, at, backoff)
    assert after.due == plan.due
    if plan.due:
        assert next_read(after, 1) >= at + backoff

curves = st.lists(st.integers(0, 60_000), min_size=1, max_size=5).map(tuple)
signals = st.lists(st.tuples(st.integers(0, 300_000), curves), max_size=30)
gaps = st.integers(1, 10_000)
lateness = st.lists(st.integers(0, 120_000), max_size=40)
durations = st.lists(st.integers(0, 30_000), max_size=40)
outcomes = st.lists(st.one_of(st.none(), st.integers(0, 60_000)), max_size=20)


def run2(sigs, gap, late, took, results):
    """Returns (sent, ended, result) for every read."""
    sigs = sorted(sigs)
    plan, reads, i, n = Plan(), [], 0, 0
    ends, now = None, 0
    while True:
        signal_at = sigs[i][0] if i < len(sigs) else None
        if ends is None:
            due_at = next_read(plan, gap)
            # the driver cannot send in the past
            step = None if due_at is None else max(due_at, now) + (late[n] if n < len(late) else 0)
        else:
            assert next_read(plan, gap) is None  # never a second read
            step = ends
        if step is None and signal_at is None:
            return reads, plan
        if signal_at is not None and (step is None or signal_at <= step):
            plan = add_signal(plan, signal_at, sigs[i][1])
            now, i = max(now, signal_at), i + 1
        elif ends is None:
            plan = begin_read(plan, step)
            now = step
            sent, ends = step, step + (took[n] if n < len(took) else 0)
        else:
            result = results[n] if n < len(results) else None
            plan = read_succeeded(plan) if result is None else read_failed(plan, ends, result)
            reads.append((sent, ends, result))
            now, ends, n = ends, None, n + 1


def asked(sigs):
    return sorted({t + off for t, curve in sigs for off in curve})


args2 = (signals, gaps, lateness, durations, outcomes)


@settings(max_examples=2000, deadline=None)
@given(*args2)
def test_reads_never_overlap(sigs, gap, late, took, results):
    reads, _ = run2(sigs, gap, late, took, results)
    assert all(b[0] >= a[1] for a, b in zip(reads, reads[1:]))


@settings(max_examples=2000, deadline=None)
@given(*args2)
def test_rate_limit_holds_between_sends(sigs, gap, late, took, results):
    reads, _ = run2(sigs, gap, late, took, results)
    assert all(b[0] - a[0] >= gap for a, b in zip(reads, reads[1:]))


@settings(max_examples=2000, deadline=None)
@given(*args2)
def test_back_off_counts_from_when_the_failure_was_known(sigs, gap, late, took, results):
    reads, _ = run2(sigs, gap, late, took, results)
    for k, (_, ended, result) in enumerate(reads):
        if result is not None:
            assert all(sent >= ended + result for sent, _, _ in reads[k + 1 :])


@settings(max_examples=2000, deadline=None)
@given(*args2)
def test_every_asked_time_gets_a_good_read_sent_at_or_after_it(sigs, gap, late, took, results):
    reads, plan = run2(sigs, gap, late, took, results)
    good = [sent for sent, _, result in reads if result is None]
    assert plan.due == () and plan.in_flight is None
    for t in asked(sigs):
        assert any(sent >= t for sent in good)


@settings(max_examples=2000, deadline=None)
@given(signals, gaps, durations)
def test_on_a_good_day_delay_is_one_gap_plus_one_read(sigs, gap, took):
    reads, _ = run2(sigs, gap, [], took, [])
    longest = max(took, default=0)
    for t in asked(sigs):
        assert min(sent for sent, _, _ in reads if sent >= t) <= t + max(gap, longest)


merges = st.integers(0, 5_000)


@settings(max_examples=2000, deadline=None)
@given(signals, gaps, merges)
def test_merging_moves_a_read_by_no_more_than_the_merge_window(sigs, gap, merge):
    """Every time asked for gets a read no earlier than `merge` before it."""
    plan, reads, i = Plan(), [], 0
    sigs = sorted(sigs)
    while True:
        read_at = next_read(plan, gap)
        signal_at = sigs[i][0] if i < len(sigs) else None
        if read_at is None and signal_at is None:
            break
        if signal_at is not None and (read_at is None or signal_at <= read_at):
            plan = add_signal(plan, signal_at, sigs[i][1], merge)
            i += 1
        else:
            reads.append(read_at)
            plan = record_read(plan, read_at)
    assert all(b - a >= gap for a, b in zip(reads, reads[1:]))
    for t in sorted({s + o for s, c in sigs for o in c}):
        assert any(t - merge <= r <= t + merge + gap for r in reads)


@given(signals, merges)
def test_no_two_owed_times_from_one_hint_burst_sit_inside_the_merge_window(sigs, merge):
    plan = Plan()
    for t, curve in sorted(sigs):
        plan = add_signal(plan, t, curve, merge)
    assert all(b - a > merge for a, b in zip(plan.due, plan.due[1:]))


@given(st.integers(0, 100_000), st.integers(1, 5_000), merges)
def test_a_hint_during_a_read_is_not_merged_into_that_read(sent, later, merge):
    """The read in progress was sent before the hint, so it cannot serve it."""
    plan = begin_read(add_signal(Plan(), sent, (0,)), sent)
    plan = add_signal(plan, sent + later, (0,), merge)
    plan = read_succeeded(plan)
    assert next_read(plan, 0) is not None
