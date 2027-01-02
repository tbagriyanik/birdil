"""Resolve the address used to rate-limit a request."""

import ipaddress


def client_ip(peer: str, headers, trusted_header: str = "") -> str:
    """Return the client address.

    ``trusted_header`` names a header that the reverse proxy in front of the
    app always overwrites (``CF-Connecting-IP`` on Render). Without it, or
    when its value is not an IP address, the socket peer is used, so clients
    cannot pick their own rate-limit bucket.
    """
    if trusted_header:
        value = (headers.get(trusted_header) or "").strip()
        for candidate in value.split(","):
            try:
                return str(ipaddress.ip_address(candidate.strip()))
            except ValueError:
                continue
    return peer
