"""Shared HTTP client for Google Drive, Dropbox, and OneDrive.

Some networks publish AAAA records for these APIs but never complete the IPv6
TCP handshake. Python's HTTP stack then stays in SYN_SENT, and a client timeout
does not reliably abort that connect. Document Sources keeps showing the
loading skeleton because the browse request never returns.

Binding the socket to IPv4 uses the A records these APIs already serve.
"""
from __future__ import annotations

from typing import Mapping, Optional

import httpx


def cloud_http_client(
    *,
    timeout: float = 60.0,
    headers: Optional[Mapping[str, str]] = None,
) -> httpx.Client:
    connect_timeout = min(10.0, float(timeout))
    return httpx.Client(
        timeout=httpx.Timeout(timeout, connect=connect_timeout),
        follow_redirects=True,
        headers=dict(headers or {}),
        transport=httpx.HTTPTransport(local_address="0.0.0.0", retries=1),
    )
