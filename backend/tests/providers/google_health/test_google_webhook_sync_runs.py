"""A Google Health notification is a sync run of its own, stored with what it wrote.

Runs real notifications through the handler against the test DB with live runs stored;
only the HTTP calls to Google are replaced.
"""

from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import create_autospec, patch

import pytest
from pytest_mock import MockerFixture
from sqlalchemy.orm import Session

from app.config import settings
from app.models import SyncRun, User
from app.repositories.user_connection_repository import UserConnectionRepository
from app.schemas.sync_status import DataTypeKind, SyncScope, SyncSource, SyncStatus
from app.services.providers.google_health.data_247 import GoogleHealth247Data
from app.services.providers.google_health.oauth import GoogleOAuth
from app.services.providers.google_health.webhook_handler import GoogleWebhookHandler
from app.services.providers.google_health.workouts import GoogleHealthApiWorkouts
from tests.factories import UserConnectionFactory, UserFactory

START = datetime(2026, 9, 10, 8, 0, tzinfo=timezone.utc)
END = START + timedelta(hours=1)


def _rfc3339(at: datetime) -> str:
    return f"{at:%Y-%m-%dT%H:%M:%SZ}"


def _notification(data_type: str) -> dict[str, Any]:
    interval = {"physicalTimeInterval": {"startTime": _rfc3339(START), "endTime": _rfc3339(END)}}
    return {"data": {"healthUserId": "hu1", "operation": "UPSERT", "dataType": data_type, "intervals": [interval]}}


def _steps(minute: int, count: int) -> dict[str, Any]:
    start = START + timedelta(minutes=minute)
    interval = {"startTime": _rfc3339(start), "endTime": _rfc3339(start + timedelta(minutes=5))}
    return {"steps": {"interval": interval, "count": str(count)}}


@pytest.fixture
def user(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, db: Session) -> User:
    """A user connected to Google Health, on an instance that stores live runs."""
    monkeypatch.setattr(settings, "persist_live_sync_runs", True)
    session_local = mocker.patch("app.services.sync_status_service.SessionLocal", autospec=True)
    session_local.return_value.__enter__.return_value = db
    user = UserFactory()
    UserConnectionFactory(user=user, provider="google_health", provider_user_id="hu1")
    return user


@pytest.fixture
def handler() -> GoogleWebhookHandler:
    data_247 = GoogleHealth247Data(
        oauth=create_autospec(GoogleOAuth, instance=True),
        connection_repo=create_autospec(UserConnectionRepository, instance=True),
        api_base_url="https://health.googleapis.com",
    )
    return GoogleWebhookHandler(data_247=data_247, workouts=create_autospec(GoogleHealthApiWorkouts, instance=True))


def _deliver(handler: GoogleWebhookHandler, db: Session, data_type: str, points: list[dict[str, Any]]) -> dict:
    with (
        patch(
            "app.services.providers.google_health.data_247.make_authenticated_request",
            autospec=True,
            return_value={"dataPoints": points},
        ),
        patch("app.services.providers.google_health.data_247.store_raw_payload", autospec=True),
    ):
        return handler.process_payload(db, [_notification(data_type)], "trace")["results"][0]


def _run(db: Session, user: User) -> SyncRun:
    return db.query(SyncRun).filter(SyncRun.user_id == user.id).one()


def test_a_data_notification_stores_the_series_it_wrote(handler: GoogleWebhookHandler, db: Session, user: User) -> None:
    result = _deliver(handler, db, "steps", [_steps(0, 37), _steps(10, 12)])

    assert (result["status"], result["records_saved"]) == ("processed", 2)
    run = _run(db, user)
    assert run.run_key.startswith("google_webhook_")
    assert (run.provider, run.source, run.scope) == ("google_health", SyncSource.WEBHOOK, SyncScope.LIVE)
    assert (run.status, run.window_start, run.window_end) == (SyncStatus.SUCCESS, START, END)
    (steps,) = run.data_types
    assert (steps.data_type, steps.kind, steps.native_type) == ("steps", DataTypeKind.SERIES, "steps")
    assert (steps.status, steps.items_inserted) == (SyncStatus.SUCCESS, 2)
    assert (steps.covered_start, steps.covered_end) == (START, START + timedelta(minutes=10))


def test_a_notification_that_writes_nothing_is_a_run_without_data_types(
    handler: GoogleWebhookHandler, db: Session, user: User
) -> None:
    result = _deliver(handler, db, "steps", [])

    assert (result["status"], result["records_saved"]) == ("processed", 0)
    assert _run(db, user).data_types == []


def test_a_sleep_notification_is_a_run_without_data_types(
    handler: GoogleWebhookHandler, db: Session, user: User
) -> None:
    with patch.object(handler.data_247.sleep, "load_and_save", autospec=True, return_value=1):
        result = handler.process_payload(db, [_notification("sleep")], "trace")["results"][0]

    assert (result["status"], result["records_saved"]) == ("processed", 1)
    run = _run(db, user)
    assert run.status == SyncStatus.SUCCESS
    assert run.data_types == []
