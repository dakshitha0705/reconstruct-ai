"""Supabase access tokens (T016): verified with the project's public signing keys (JWKS).

Supabase signs user tokens with an asymmetric key (ES256 on this project) and publishes the
public half at ``<project>/auth/v1/.well-known/jwks.json``, so the backend needs no shared secret.
"""

from __future__ import annotations

from typing import Any

import jwt

ALGORITHMS = ["ES256", "RS256"]
AUDIENCE = "authenticated"


class AuthError(Exception):
    """Missing, malformed, expired or untrusted token (HTTP 401)."""


class Verifier:
    def __init__(self, supabase_base_url: str, jwks_client: jwt.PyJWKClient | None = None):
        self.issuer = f"{supabase_base_url}/auth/v1"
        # PyJWKClient caches the keys and refetches on an unknown key id (key rotation).
        self.jwks = jwks_client or jwt.PyJWKClient(f"{self.issuer}/.well-known/jwks.json",
                                                   cache_keys=True, lifespan=3600)

    def verify(self, token: str) -> dict[str, Any]:
        try:
            key = self.jwks.get_signing_key_from_jwt(token).key
            claims = jwt.decode(token, key, algorithms=ALGORITHMS, audience=AUDIENCE,
                                issuer=self.issuer, options={"require": ["exp", "sub"]})
        except (jwt.PyJWTError, jwt.PyJWKClientError) as exc:
            raise AuthError(str(exc)) from exc
        if claims.get("role") != "authenticated":
            raise AuthError("token is not a signed-in user's")
        return claims
