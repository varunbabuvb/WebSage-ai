import socket

import pytest

from app.services.url_security import SSRFBlockedError, URLValidationError, validate_public_url


def test_rejects_non_http_schemes():
    with pytest.raises(URLValidationError, match="Unsupported URL scheme"):
        validate_public_url("file:///etc/passwd")
    with pytest.raises(URLValidationError, match="Unsupported URL scheme"):
        validate_public_url("ftp://example.com/file")


def test_rejects_empty_and_credentials():
    with pytest.raises(URLValidationError):
        validate_public_url("   ")
    with pytest.raises(URLValidationError, match="credentials"):
        validate_public_url("https://user:pass@example.com/")


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://localhost:8000",
        "http://sub.localhost/test",
        "http://127.0.0.1/admin",
        "http://10.0.0.5/internal",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]:8000/",
        "http://[::ffff:127.0.0.1]/",
        "http://metadata.google.internal/computeMetadata/v1/",
    ],
)
def test_blocks_ssrf_targets(blocked_url):
    with pytest.raises(SSRFBlockedError):
        validate_public_url(blocked_url)


def test_blocks_domain_resolving_to_private_ip(monkeypatch):
    def fake_getaddrinfo(_host, _port, type=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(SSRFBlockedError, match="non-public IP"):
        validate_public_url("https://evil-rebind.example.com/page")


def test_allows_public_domain_resolving_to_public_ip(monkeypatch):
    def fake_getaddrinfo(_host, _port, type=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    assert validate_public_url("  https://example.com/docs  ") == "https://example.com/docs"
