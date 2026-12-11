"""Tests for SDK authentication utilities."""

from unittest.mock import patch

import pytest
from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.repositories.refresh_token_repository import refresh_token_repository
from app.schemas.auth import SDKAuthContext, SDKTokenOrigin
from app.services import refresh_token_service
from app.utils.auth import get_combined_auth, get_current_developer, get_sdk_auth
from app.utils.security import create_access_token
from tests.factories import ApiKeyFactory, DeveloperFactory, UserFactory


class TestGetSDKAuth:
    """Tests for SDK authentication dependency."""

    @pytest.mark.asyncio
    async def test_sdk_token_returns_context(self, db: Session) -> None:
        """Valid SDK token should return SDKAuthContext, its pairing checked on a session closed before return."""
        user_id = "123e4567-e89b-12d3-a456-426614174000"
        token = create_access_token(subject=user_id, scope="sdk", app_id="app_123")

        with patch("app.utils.auth.SessionLocal", autospec=True) as mock_session_local:
            mock_session_local.return_value.__enter__.return_value = db
            result = get_sdk_auth(token=token, x_open_wearables_api_key=None)

        assert result.auth_type == "sdk_token"
        assert str(result.user_id) == user_id
        assert result.app_id == "app_123"
        mock_session_local.return_value.__exit__.assert_called_once()

    @pytest.mark.asyncio
    async def test_api_key_returns_context(self, db: Session) -> None:
        """Valid API key should return SDKAuthContext, validated on a session closed before return."""
        api_key = ApiKeyFactory()

        with patch("app.utils.auth.SessionLocal", autospec=True) as mock_session_local:
            mock_session_local.return_value.__enter__.return_value = db
            result = get_sdk_auth(token=None, x_open_wearables_api_key=api_key.plain_key)

        assert result.auth_type == "api_key"
        assert result.api_key_id == str(api_key.id)
        mock_session_local.return_value.__exit__.assert_called_once()

    @pytest.mark.asyncio
    async def test_no_auth_raises_401(self, db: Session) -> None:
        """Missing auth should raise 401."""
        with patch("app.utils.auth.SessionLocal", autospec=True) as mock_session_local:
            mock_session_local.return_value.__enter__.return_value = db
            with pytest.raises(HTTPException) as exc_info:
                get_sdk_auth(token=None, x_open_wearables_api_key=None)

        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_invalid_api_key_raises_401(self, db: Session) -> None:
        """Invalid API key should raise 401."""
        with patch("app.utils.auth.SessionLocal", autospec=True) as mock_session_local:
            mock_session_local.return_value.__enter__.return_value = db
            with pytest.raises(HTTPException) as exc_info:
                get_sdk_auth(token=None, x_open_wearables_api_key="invalid_key")

        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_sdk_token_preferred_over_api_key(self, db: Session) -> None:
        """SDK token should be used even if API key is also provided."""
        api_key = ApiKeyFactory()
        user_id = "123e4567-e89b-12d3-a456-426614174001"
        token = create_access_token(subject=user_id, scope="sdk", app_id="app_123")

        with patch("app.utils.auth.SessionLocal", autospec=True) as mock_session_local:
            mock_session_local.return_value.__enter__.return_value = db
            result = get_sdk_auth(token=token, x_open_wearables_api_key=api_key.plain_key)

        assert result.auth_type == "sdk_token"
        assert str(result.user_id) == user_id


def _sdk_auth(db: Session, token: str) -> SDKAuthContext:
    with patch("app.utils.auth.SessionLocal", autospec=True) as mock_session_local:
        mock_session_local.return_value.__enter__.return_value = db
        return get_sdk_auth(token=token, x_open_wearables_api_key=None)


class TestSDKTokenAfterRevokingPairings:
    """Revoking every pairing stops the user's unexpired SDK access tokens too."""

    @pytest.mark.asyncio
    async def test_live_pairing_accepts_token(self, db: Session) -> None:
        user = UserFactory()
        refresh_token_service.create_sdk_refresh_token(db, user.id, SDKTokenOrigin.ADMIN)
        token = create_access_token(subject=str(user.id), scope="sdk", app_id="app_123")

        result = _sdk_auth(db, token)

        assert result.user_id == user.id

    @pytest.mark.asyncio
    async def test_revoked_pairings_refuse_unexpired_token(self, db: Session) -> None:
        user = UserFactory()
        refresh_token_service.create_sdk_refresh_token(db, user.id, SDKTokenOrigin.ADMIN)
        token = create_access_token(subject=str(user.id), scope="sdk", app_id="app_123")
        refresh_token_repository.revoke_all_for_user(db, user.id)

        with pytest.raises(HTTPException) as exc_info:
            _sdk_auth(db, token)

        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_revoked_pairings_refuse_token_on_combined_auth(self, db: Session) -> None:
        user = UserFactory()
        refresh_token_service.create_sdk_refresh_token(db, user.id, SDKTokenOrigin.ADMIN)
        token = create_access_token(subject=str(user.id), scope="sdk", app_id="app_123")
        refresh_token_repository.revoke_all_for_user(db, user.id)

        with pytest.raises(HTTPException) as exc_info:
            await get_combined_auth(db=db, token=token, x_open_wearables_api_key=None)

        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_pairing_again_accepts_token(self, db: Session) -> None:
        user = UserFactory()
        refresh_token_service.create_sdk_refresh_token(db, user.id, SDKTokenOrigin.ADMIN)
        refresh_token_repository.revoke_all_for_user(db, user.id)
        refresh_token_service.create_sdk_refresh_token(db, user.id, SDKTokenOrigin.ADMIN)
        token = create_access_token(subject=str(user.id), scope="sdk", app_id="app_123")

        result = _sdk_auth(db, token)

        assert result.user_id == user.id

    @pytest.mark.asyncio
    async def test_refreshing_keeps_the_pairing(self, db: Session) -> None:
        """Rotation revokes the old refresh token but leaves the new one live."""
        user = UserFactory()
        first = refresh_token_service.create_sdk_refresh_token(db, user.id, SDKTokenOrigin.ADMIN)
        rotated = refresh_token_service.refresh_token(db, first)

        result = _sdk_auth(db, rotated.access_token)

        assert result.user_id == user.id


class TestSDKTokenBlockedFromDeveloperEndpoints:
    """Tests for blocking SDK tokens from non-SDK endpoints."""

    @pytest.mark.asyncio
    async def test_sdk_token_rejected_by_get_current_developer(self, db: Session) -> None:
        """SDK tokens should be rejected by get_current_developer."""
        # Create a real developer for the DB (but token is SDK-scoped)
        DeveloperFactory()
        user_id = "123e4567-e89b-12d3-a456-426614174001"
        sdk_token = create_access_token(subject=user_id, scope="sdk", app_id="app_123")

        with pytest.raises(HTTPException) as exc_info:
            await get_current_developer(db=db, token=sdk_token)

        assert exc_info.value.status_code == 401
        assert "SDK tokens cannot access this endpoint" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_developer_token_accepted_by_get_current_developer(self, db: Session) -> None:
        """Developer tokens should still work with get_current_developer."""
        from app.utils.security import create_access_token

        developer = DeveloperFactory()
        dev_token = create_access_token(subject=str(developer.id))

        result = await get_current_developer(db=db, token=dev_token)

        assert result.id == developer.id

    @pytest.mark.asyncio
    async def test_no_token_raises_401(self, db: Session) -> None:
        """No token should raise 401."""
        with pytest.raises(HTTPException) as exc_info:
            await get_current_developer(db=db, token=None)

        assert exc_info.value.status_code == 401
