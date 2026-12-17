import logging
import math
import ipaddress
import time
from collections.abc import Callable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import ValidationError

from app.schemas.research import ResearchSourceType, SearchSource

logger = logging.getLogger(__name__)


class TavilyProviderError(RuntimeError):
    """Safe Tavily failure without raw provider response or credential details."""


class TavilyNotConfigured(TavilyProviderError):
    pass


class TavilyRateLimited(TavilyProviderError):
    pass


class TavilyUnavailable(TavilyProviderError):
    pass


class TavilyInvalidResponse(TavilyProviderError):
    pass


class TavilyProvider:
    name = "tavily"

    def __init__(
        self,
        api_key: str | None,
        search_depth: str = "basic",
        max_results: int = 5,
        timeout_seconds: float = 20,
        retry_attempts: int = 3,
        client=None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if search_depth not in {"basic", "advanced", "fast", "ultra-fast"}:
            raise ValueError("Unsupported Tavily search depth")
        if not 1 <= max_results <= 10:
            raise ValueError("max_results must be between 1 and 10")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if not 1 <= retry_attempts <= 5:
            raise ValueError("retry_attempts must be between 1 and 5")
        self._api_key = api_key.strip() if api_key else None
        self.search_depth = search_depth
        self.max_results = max_results
        self.timeout_seconds = timeout_seconds
        self.retry_attempts = retry_attempts
        self._client = client
        self._sleep = sleep

    def search(self, query: str) -> list[SearchSource]:
        query = query.strip()
        if not query or len(query) > 200:
            raise ValueError("Search queries must be between 1 and 200 characters")
        if not self._api_key:
            raise TavilyNotConfigured("Tavily is not configured. Set TAVILY_API_KEY in the backend environment.")
        if self._client is None:
            try:
                from tavily import TavilyClient

                self._client = TavilyClient(api_key=self._api_key)
            except Exception as exc:
                logger.warning("Tavily client initialization failed with %s", type(exc).__name__)
                raise TavilyUnavailable("Tavily search could not be initialized. Install the configured Tavily SDK dependency.") from None

        response = None
        for attempt in range(1, self.retry_attempts + 1):
            try:
                response = self._client.search(
                    query=query,
                    search_depth=self.search_depth,
                    max_results=self.max_results,
                    timeout=self.timeout_seconds,
                    include_answer=False,
                    include_raw_content=False,
                )
                break
            except Exception as exc:
                status_code = self._status_code(exc)
                name = type(exc).__name__.lower()
                is_rate_limit = status_code == 429 or "ratelimit" in name or "rate_limit" in name or "usagelimit" in name or "keylesslimit" in name
                is_auth_error = status_code in {401, 403} or "invalidapikey" in name or "forbidden" in name or "missingapikey" in name
                is_bad_request = status_code == 400 or "badrequest" in name
                if is_auth_error:
                    raise TavilyNotConfigured("Tavily rejected the configured API key or access. Check Tavily API access.") from None
                if is_bad_request:
                    raise TavilyInvalidResponse("Tavily rejected the search request.") from None
                if attempt < self.retry_attempts:
                    self._sleep(min(0.25 * (2 ** (attempt - 1)), 1.0))
                    continue
                logger.warning("Tavily search failed after %s attempts with %s", attempt, type(exc).__name__)
                if is_rate_limit:
                    raise TavilyRateLimited("Tavily usage or rate limit was reached. Check Tavily usage or retry later.") from None
                raise TavilyUnavailable("Tavily search could not be reached. Check the connection and retry later.") from None

        return self._normalize_response(response, query)[: self.max_results]

    @staticmethod
    def _status_code(exc: Exception) -> int | None:
        for candidate in (getattr(exc, "status_code", None), getattr(exc, "status", None), getattr(getattr(exc, "response", None), "status_code", None)):
            try:
                return int(candidate) if candidate is not None else None
            except (TypeError, ValueError):
                continue
        return None

    @classmethod
    def _normalize_response(cls, response, query: str) -> list[SearchSource]:
        if not isinstance(response, dict) or not isinstance(response.get("results"), list):
            raise TavilyInvalidResponse("Tavily returned an invalid search response.")
        normalized: list[SearchSource] = []
        seen: set[str] = set()
        try:
            for result in response["results"]:
                if not isinstance(result, dict):
                    raise TavilyInvalidResponse("Tavily returned an invalid search result.")
                title = result.get("title")
                original_url = result.get("url")
                excerpt = result.get("content")
                if not isinstance(title, str) or not title.strip() or not isinstance(original_url, str) or not isinstance(excerpt, str):
                    raise TavilyInvalidResponse("Tavily returned a search result with missing fields.")
                if len(original_url.strip()) > 2048:
                    continue
                url_parts = urlsplit(original_url.strip())
                if url_parts.scheme.lower() not in {"http", "https"} or not url_parts.hostname or url_parts.username or url_parts.password:
                    continue
                domain = url_parts.hostname.lower().rstrip(".")
                if len(domain) > 253:
                    continue
                try:
                    address = ipaddress.ip_address(domain)
                except ValueError:
                    if domain in {"localhost", "localhost.localdomain"} or domain.endswith((".localhost", ".local", ".internal")):
                        continue
                else:
                    if not address.is_global:
                        continue
                normalized_url = cls._normalize_url(url_parts)
                if len(normalized_url) > 2048:
                    continue
                if normalized_url in seen:
                    continue
                seen.add(normalized_url)
                score = result.get("score")
                score = float(score) if isinstance(score, (int, float)) and math.isfinite(float(score)) and 0 <= float(score) <= 1 else None
                published = result.get("published_date")
                normalized.append(SearchSource(
                    title=title.strip()[:500],
                    original_url=original_url.strip(),
                    normalized_url=normalized_url,
                    domain=domain[:253],
                    source_type=cls._source_type(domain),
                    search_query=query,
                    discovered_by_queries=[query],
                    content_excerpt=excerpt.strip()[:5000],
                    publication_date=published[:100] if isinstance(published, str) and published.strip() else None,
                    relevance_score=score,
                ))
        except (ValidationError, ValueError) as exc:
            if isinstance(exc, TavilyProviderError):
                raise
            logger.warning("Tavily response normalization failed with %s", type(exc).__name__)
            raise TavilyInvalidResponse("Tavily returned an invalid search response.") from None
        return normalized

    @staticmethod
    def _normalize_url(parts) -> str:
        host = (parts.hostname or "").lower().rstrip(".")
        port = parts.port
        netloc = host if port is None or (parts.scheme.lower(), port) in {("http", 80), ("https", 443)} else f"{host}:{port}"
        path = parts.path.rstrip("/") or "/"
        query = urlencode([(key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True) if not key.lower().startswith("utm_") and key.lower() not in {"gclid", "fbclid"}], doseq=True)
        return urlunsplit((parts.scheme.lower(), netloc, path, query, ""))

    @staticmethod
    def _source_type(domain: str) -> ResearchSourceType:
        domain = domain.lower()
        if any(domain == item or domain.endswith(f".{item}") for item in {"linkedin.com", "facebook.com", "instagram.com", "x.com", "twitter.com"}):
            return ResearchSourceType.SOCIAL_PROFILE
        if any(domain == item or domain.endswith(f".{item}") for item in {"indeed.com", "glassdoor.com", "wellfound.com", "naukri.com", "internships.com"}):
            return ResearchSourceType.JOB_BOARD
        if any(domain == item or domain.endswith(f".{item}") for item in {"reuters.com", "apnews.com", "bbc.com", "theguardian.com", "nytimes.com"}):
            return ResearchSourceType.NEWS
        return ResearchSourceType.UNKNOWN
