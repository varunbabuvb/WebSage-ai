import ipaddress
import socket
from urllib.parse import urlparse


class URLValidationError(ValueError):
    """Raised when a URL is malformed or uses an unsupported scheme."""


class SSRFBlockedError(URLValidationError):
    """Raised when a URL resolves to a private, loopback, or restricted network address."""


_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
}


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only when an IP address (including IPv4-mapped IPv6) is globally routable."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return _is_public_ip(ip.ipv4_mapped)

    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    ):
        return False
    return True


def validate_public_url(url: str) -> str:
    """
    Validate that `url` is a syntactically valid public HTTP/HTTPS URL
    whose resolved IP addresses are all globally routable (SSRF guard).
    Returns the normalized URL string.
    """
    cleaned = url.strip()
    if not cleaned:
        raise URLValidationError("URL must not be empty.")

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise URLValidationError(f"Unsupported URL scheme '{parsed.scheme}'. Only HTTP and HTTPS are allowed.")

    if not parsed.netloc or not parsed.hostname:
        raise URLValidationError("URL must include a valid hostname.")

    if parsed.username or parsed.password:
        raise URLValidationError("URLs containing embedded credentials are not allowed.")

    hostname = parsed.hostname.rstrip(".").lower()
    if (
        hostname in _BLOCKED_HOSTNAMES
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise SSRFBlockedError(f"Access to internal or restricted host '{hostname}' is blocked.")

    # Direct IP literal check before DNS resolution
    try:
        literal_ip = ipaddress.ip_address(hostname)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if not _is_public_ip(literal_ip):
            raise SSRFBlockedError(f"Access to non-public IP address '{literal_ip}' is blocked.")
        return cleaned

    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        addr_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise URLValidationError(f"Could not resolve hostname '{hostname}': {exc}") from exc

    if not addr_info:
        raise URLValidationError(f"Hostname '{hostname}' resolved to no addresses.")

    for _, _, _, _, sockaddr in addr_info:
        resolved_ip_str = sockaddr[0].split("%", 1)[0]
        resolved_ip = ipaddress.ip_address(resolved_ip_str)
        if not _is_public_ip(resolved_ip):
            raise SSRFBlockedError(
                f"Hostname '{hostname}' resolved to non-public IP '{resolved_ip}', which is blocked."
            )

    return cleaned
