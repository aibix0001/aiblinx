"""APScheduler setup. Jobs are coroutine functions run on the asyncio loop."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from .config import Settings, get_settings
from .db import connection, get_meta, set_meta
from .linkviews import send_link_views
from .pipeline.cycle import run_cycle, run_poll

log = logging.getLogger(__name__)

# The fire time of the cycle that was last made up after a start.
_CATCHUP_KEY = "cycle_catchup_for"


def missed_cycle(settings: Settings, now: datetime | None = None) -> datetime | None:
    """The latest scheduled cycle that built no feed, or None.

    The scheduler keeps no state: a cycle is lost when the app is down at its
    time, and when the app dies while it runs. So a start compares the cycle
    schedule with the time of the last feed. Without a feed there is nothing
    to make up (the setup page builds the first one). A missed cycle is
    reported once: if the run that makes it up kills the app too, the next
    start must not run it again, or a crash that repeats would run the cycle
    and its model calls in a loop.
    """
    now = now or datetime.now(UTC)
    with connection(settings) as conn:
        last = get_meta(conn, "last_cycle_ts")
        tried = get_meta(conn, _CATCHUP_KEY)
    if last is None:
        return None
    trigger = CronTrigger.from_crontab(settings.cycle_cron, timezone="UTC")
    missed = None
    due = trigger.get_next_fire_time(None, datetime.fromisoformat(last))
    while due is not None and due <= now:
        missed = due
        due = trigger.get_next_fire_time(due, now)
    if missed is None or missed.isoformat() == tried:
        return None
    return missed


def build_scheduler(settings: Settings | None = None) -> AsyncIOScheduler:
    settings = settings or get_settings()
    scheduler = AsyncIOScheduler(timezone="UTC")
    scheduler.add_job(
        run_poll,
        CronTrigger.from_crontab(settings.poll_cron),
        id="poll",
        max_instances=1,
        coalesce=True,
    )
    scheduler.add_job(
        run_cycle,
        CronTrigger.from_crontab(settings.cycle_cron),
        id="cycle",
        max_instances=1,
        coalesce=True,
    )
    try:
        missed = missed_cycle(settings)
    except Exception:
        # the check must never keep the app from starting
        log.exception("could not tell whether a cycle was missed")
        missed = None
    if missed is not None:
        with connection(settings) as conn:
            set_meta(conn, _CATCHUP_KEY, missed.isoformat())
        log.warning("the cycle of %s built no feed: running it now", missed.isoformat())
        # no trigger = once, as soon as the scheduler starts; it shares the
        # pipeline lock with the cron jobs, so the two never overlap
        scheduler.add_job(run_cycle, id="cycle_catchup", misfire_grace_time=None)
    if settings.transcribix_push_enabled:
        scheduler.add_job(
            send_link_views,
            IntervalTrigger(minutes=1),
            id="link_views",
            max_instances=1,
            coalesce=True,
        )
    return scheduler
