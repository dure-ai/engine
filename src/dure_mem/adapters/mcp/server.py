"""FastAPI host app (E02a). The MCP Streamable HTTP app is mounted here in a later change."""

from __future__ import annotations

from fastapi import FastAPI

from dure_mem.adapters.mcp.auth import BearerAuthMiddleware, TokenVerifier

PUBLIC_PATHS = frozenset({"/healthz"})


def create_app(verifier: TokenVerifier) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)  # no unauthenticated schema pages

    @app.get("/healthz")
    def healthz() -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        return {"status": "ok"}

    app.add_middleware(BearerAuthMiddleware, verifier=verifier, public_paths=PUBLIC_PATHS)
    return app
