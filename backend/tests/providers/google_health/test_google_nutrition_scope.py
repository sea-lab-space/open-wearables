"""SeaCollect does not ask for the nutrition scope, so a sync must not read what needs it."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, create_autospec, patch
from uuid import uuid4

from sqlalchemy.orm import Session

from app.repositories.user_connection_repository import UserConnectionRepository
from app.services.providers.google_health.data_247 import GoogleHealth247Data
from app.services.providers.google_health.oauth import GoogleOAuth
from app.services.providers.google_health.webhook_service import GOOGLE_WEBHOOK_DATA_TYPES

NUTRITION_SCOPE_DATA_TYPES = ("hydration-log", "nutrition-log")


def test_a_sync_requests_nothing_that_needs_the_nutrition_scope() -> None:
    data_247 = GoogleHealth247Data(
        oauth=create_autospec(GoogleOAuth, instance=True),
        connection_repo=create_autospec(UserConnectionRepository, instance=True),
        api_base_url="https://health.googleapis.com",
    )
    endpoints: list[str] = []

    def fake_request(*args: object, **kwargs: object) -> object:
        endpoints.append(str(kwargs["endpoint"]))
        return {"dataPoints": []}

    with (
        patch(
            "app.services.providers.google_health.data_247.make_authenticated_request",
            autospec=True,
            side_effect=fake_request,
        ),
        patch(
            "app.services.providers.google_health.nutrition.make_authenticated_request",
            autospec=True,
            side_effect=fake_request,
        ),
        patch.object(data_247.sleep, "load_and_save", autospec=True, return_value=0),
        patch.object(data_247.settings_repo, "get_data_granularity", autospec=True, return_value=None),
        patch("app.services.providers.google_health.data_247.store_raw_payload", autospec=True),
        patch("app.services.providers.google_health.nutrition.store_raw_payload", autospec=True),
    ):
        result = data_247.load_and_save_all(
            MagicMock(spec=Session),
            uuid4(),
            datetime(2026, 9, 1, tzinfo=timezone.utc),
            datetime(2026, 9, 3, tzinfo=timezone.utc),
        )

    assert any("/steps/" in endpoint for endpoint in endpoints)
    for data_type in NUTRITION_SCOPE_DATA_TYPES:
        assert not any(f"/{data_type}/" in endpoint for endpoint in endpoints)
        assert data_type not in result.outcomes
        assert data_type not in GOOGLE_WEBHOOK_DATA_TYPES
