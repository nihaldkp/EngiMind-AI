import multiprocessing

import pytest

from src.ai.request_limiter import (
    GeminiRequestLimitError,
    SQLiteGeminiRequestLimiter,
    claim_duplicate_request,
    countdown_seconds,
    request_fingerprint,
)


def _reserve_in_process(database_path, barrier, result_queue):
    limiter = SQLiteGeminiRequestLimiter(database_path)
    barrier.wait(timeout=15)
    try:
        limiter.acquire()
    except GeminiRequestLimitError:
        result_queue.put(False)
    else:
        result_queue.put(True)


def test_sqlite_limiter_allows_four_requests_in_rolling_minute(tmp_path):
    limiter = SQLiteGeminiRequestLimiter(tmp_path / "rate-limit.sqlite")

    for timestamp in (1000.0, 1001.0, 1002.0, 1003.0):
        limiter.acquire(now=timestamp)

    with pytest.raises(GeminiRequestLimitError) as error:
        limiter.acquire(now=1004.0)
    assert error.value.wait_seconds == 56.0

    limiter.acquire(now=1060.0)


def test_sqlite_limiter_enforces_shared_retry_after_cooldown(tmp_path):
    limiter = SQLiteGeminiRequestLimiter(tmp_path / "rate-limit.sqlite")
    limiter.set_cooldown(20.0, now=100.0)

    with pytest.raises(GeminiRequestLimitError) as error:
        limiter.acquire(now=105.0)
    assert error.value.wait_seconds == 15.0

    limiter.acquire(now=120.0)


def test_sqlite_limiter_serializes_concurrent_process_reservations(tmp_path):
    database_path = tmp_path / "shared-rate-limit.sqlite"
    SQLiteGeminiRequestLimiter(database_path)
    context = multiprocessing.get_context("spawn")
    worker_count = 8
    barrier = context.Barrier(worker_count)
    result_queue = context.Queue()
    workers = [
        context.Process(
            target=_reserve_in_process,
            args=(str(database_path), barrier, result_queue),
        )
        for _ in range(worker_count)
    ]

    for worker in workers:
        worker.start()
    results = [result_queue.get(timeout=30) for _ in workers]
    for worker in workers:
        worker.join(timeout=30)

    assert all(worker.exitcode == 0 for worker in workers)
    assert sum(results) == SQLiteGeminiRequestLimiter.REQUESTS_PER_MINUTE


def test_duplicate_request_guard_only_blocks_same_recent_action():
    recent_requests = {}
    fingerprint = request_fingerprint("study", "Explain sampling")

    assert (
        claim_duplicate_request(recent_requests, "study_chat", fingerprint, 10.0, 15.0)
        is None
    )
    assert (
        claim_duplicate_request(recent_requests, "study_chat", fingerprint, 12.0, 15.0)
        == 13.0
    )
    assert (
        claim_duplicate_request(
            recent_requests,
            "study_chat",
            request_fingerprint("study", "Explain aliasing"),
            12.0,
            15.0,
        )
        is None
    )
    assert (
        claim_duplicate_request(recent_requests, "study_chat", fingerprint, 28.0, 15.0)
        is None
    )


@pytest.mark.parametrize(
    ("deadline", "now", "expected"),
    [(110.1, 109.2, 1), (110.0, 110.0, 0), (109.0, 110.0, 0)],
)
def test_countdown_seconds_rounds_up_and_never_goes_negative(
    deadline, now, expected
):
    assert countdown_seconds(deadline, now) == expected


def test_request_fingerprint_is_stable_and_distinguishes_inputs():
    assert request_fingerprint("question") == request_fingerprint("question")
    assert request_fingerprint("question") != request_fingerprint("different")
