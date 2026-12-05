"""EOD pipeline orchestration: collect -> validate, stage-isolated failures.

run_eod is the testable core with injected dependencies; run_eod_live wires
the real session, database, and calendar for the CLI and CI. A stage failure
is recorded and the remaining stages still run — a broken news page must not
cost us the day's prices. The quality score decides usability downstream.
"""
from datetime import date, datetime, time, timedelta
from pathlib import Path

from vectora import calendar as cal
from vectora import db as vdb
from vectora.collect import runner
from vectora.http import PoliteSession
from vectora.settings import DB_PATH, RAW_DIR
from vectora.validate import checks


def run_eod(con, session, run_date: date, raw_dir: Path = RAW_DIR,
            holidays: set[date] | None = None,
            today: date | None = None) -> dict:
    summary: dict = {
        "date": run_date.isoformat(), "skipped": None,
        "eod_rows": None, "news_items": None, "index_rows": None,
        "quality_score": None,
    }
    if not cal.is_trading_day(run_date, holidays):
        summary["skipped"] = "not a trading day"
        return summary

    errors: list[str] = []

    def _stage(name: str, fn):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - stage isolation is the point
            errors.append(f"{name}: {exc}")
            return None

    summary["eod_rows"] = _stage(
        "eod", lambda: runner.collect_eod(con, session, run_date, raw_dir=raw_dir))
    summary["news_items"] = _stage(
        "news", lambda: runner.collect_news(con, session, run_date, raw_dir=raw_dir))
    # the homepage shows only the current session: collecting it while
    # gap-filling an older date would file today's values under that date
    if run_date == (today or date.today()):
        summary["index_rows"] = _stage(
            "indices", lambda: runner.collect_indices(con, session, run_date, raw_dir=raw_dir))

    prev = cal.previous_trading_day(run_date, holidays)
    result = _stage("validate", lambda: checks.validate_day(con, run_date, prev=prev))
    if result is not None:
        summary["quality_score"] = result["score"]

    if errors:
        summary["errors"] = errors
    return summary


def _dates_to_run(watermark: str | None, target: date,
                  holidays: set[date], explicit: bool) -> list[date]:
    """Trading days needing collection: (watermark, target], oldest first.

    An explicit --date always runs exactly that date; scheduled runs
    gap-fill so a missed CI day self-heals on the next run (spec §24.7).
    """
    if explicit or not watermark:
        return [target]
    d = date.fromisoformat(watermark) + timedelta(days=1)
    out = []
    while d <= target:
        if cal.is_trading_day(d, holidays):
            out.append(d)
        d += timedelta(days=1)
    return out


def _resume_watermark(con) -> str | None:
    """Where gap-fill resumes: the older of the price and news watermarks.

    Each advances only when its own page landed, so a day whose prices came in
    but whose news page failed is collected again (idempotently) next run.
    """
    marks = [w for w in (vdb.get_watermark(con, "collect", k) for k in ("eod", "news"))
             if w is not None]
    return min(marks) if marks else None


# the scheduled run's slot (15:30 Dhaka): the day-end archive exists by then
EOD_READY = time(15, 30)


def _default_target(now: datetime) -> date:
    """Latest date whose session can have published at `now` (local time).

    GitHub starts the 15:30 cron up to a day late (13:08 and 04:48 the next
    day on 2026-12-02 and 2026-12-01). Gap-filling through today then
    collected a session that had not published yet and failed the run.
    """
    return now.date() if now.time() >= EOD_READY else now.date() - timedelta(days=1)


def run_eod_live(date_str: str | None) -> list[dict]:
    """Wire real dependencies and run pending EOD cycles (used by CLI/CI)."""
    holidays = cal.load_holidays()
    target = (date.fromisoformat(date_str) if date_str
              else _default_target(datetime.now()))
    con = vdb.connect(DB_PATH)
    try:
        vdb.init_schema(con)
        watermark = _resume_watermark(con)
        dates = _dates_to_run(watermark, target, holidays, explicit=bool(date_str))
        if not dates:
            return [{"date": target.isoformat(),
                     "skipped": f"nothing new since watermark {watermark}"}]
        session = PoliteSession()
        return [run_eod(con, session, d, holidays=holidays) for d in dates]
    finally:
        con.close()
