import ipaddress
import socket
from urllib.parse import urlsplit


class UnsafeURLError(ValueError):
    """Raised when a submitted URL does not target a public web host."""


def validate_public_url(value: str) -> str:
    candidate = value.strip()
    try:
        parsed = urlsplit(candidate)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            raise UnsafeURLError("URL must use http or https and include a hostname.")
        if parsed.username or parsed.password:
            raise UnsafeURLError("URLs containing credentials are not accepted.")
        hostname = parsed.hostname.rstrip(".").lower()
        if hostname == "localhost" or hostname.endswith(".localhost") or hostname.endswith(".local"):
            raise UnsafeURLError("Local network destinations are not accepted.")
        try:
            literal_ip = ipaddress.ip_address(hostname)
        except ValueError:
            literal_ip = None
        if literal_ip and (not literal_ip.is_global or literal_ip.is_reserved):
            raise UnsafeURLError("Private and reserved network destinations are not accepted.")
        if not literal_ip:
            try:
                resolved = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
            except (socket.gaierror, OSError):
                raise UnsafeURLError("The URL hostname could not be resolved.") from None
            for result in resolved:
                address = ipaddress.ip_address(result[4][0].split("%", 1)[0])
                if not address.is_global or address.is_reserved:
                    raise UnsafeURLError("Private and reserved network destinations are not accepted.")
        return candidate
    except (ValueError, UnicodeError) as exc:
        if isinstance(exc, UnsafeURLError):
            raise
        raise UnsafeURLError("Enter a valid public http or https URL.") from None
