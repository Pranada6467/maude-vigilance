"""A private copy of the public site in `modal_app.py`, to try a change before it goes live.

Every request needs the password `SITE_PASSWORD` from the secret `maude-vigilance-full-test`. The
database comes from the volume of the same name.
"""

from __future__ import annotations

import base64
import os
import secrets
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

import modal
import modal_app

NAME = "maude-vigilance-full-test"

Scope = MutableMapping[str, Any]
Asgi = Callable[[Scope, Callable[..., Any], Callable[..., Any]], Awaitable[None]]

app = modal.App(NAME)


def require_password(inner: Asgi, password: str) -> Asgi:
    """Let a request through only with this password. The user name does not matter."""
    if not password:
        raise ValueError("The site needs a password.")

    async def guarded(scope: Scope, receive: Callable[..., Any], send: Callable[..., Any]) -> None:
        if scope["type"] == "lifespan" or secrets.compare_digest(
            _password(scope), password.encode()
        ):
            await inner(scope, receive, send)
        elif scope["type"] == "http":
            headers = [(b"www-authenticate", b'Basic realm="Private test"')]
            await send({"type": "http.response.start", "status": 401, "headers": headers})
            await send({"type": "http.response.body", "body": b"This test site is private."})

    return guarded


def _password(scope: Scope) -> bytes:
    given = dict(scope.get("headers", ())).get(b"authorization", b"")
    kind, _, encoded = given.partition(b" ")
    if kind.lower() != b"basic":
        return b""
    try:
        return base64.b64decode(encoded, validate=True).partition(b":")[2]
    except ValueError:
        return b""


@app.function(
    image=modal_app.image.add_local_python_source("modal_app"),
    volumes=modal_app.stored_database(NAME),
    secrets=[modal.Secret.from_name(NAME)],
    **modal_app.SIZE,
)
@modal.concurrent(max_inputs=16)
@modal.asgi_app()
def web() -> Asgi:
    return require_password(modal_app.build_site(), os.environ["SITE_PASSWORD"])
