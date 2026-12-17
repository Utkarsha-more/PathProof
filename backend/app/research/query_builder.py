import re

from app.schemas.extraction import ExtractionResult
from app.schemas.research import ResearchQuery


class ResearchQueryBuilder:
    """Build a small, deterministic set of focused searches from extracted facts."""

    def __init__(self, max_queries: int = 5, max_query_length: int = 200):
        if not 1 <= max_queries <= 10:
            raise ValueError("max_queries must be between 1 and 10")
        if not 20 <= max_query_length <= 200:
            raise ValueError("max_query_length must be between 20 and 200")
        self.max_queries = max_queries
        self.max_query_length = max_query_length

    def generate(self, extraction: ExtractionResult) -> list[ResearchQuery]:
        organization = self._clean(extraction.organization_name)
        opportunity = self._clean(extraction.opportunity_title)
        category = extraction.opportunity_category.value.replace("_", " ")
        queries: list[ResearchQuery] = []

        if organization:
            queries.append(ResearchQuery(query=f'"{organization}" official website'))
            queries.append(ResearchQuery(query=f'"{organization}" company registration public information'))
            queries.append(ResearchQuery(query=f'"{organization}" LinkedIn company profile'))

        if opportunity and organization:
            queries.append(ResearchQuery(query=f'"{opportunity}" "{organization}" {category} announcement'))
        elif opportunity:
            queries.append(ResearchQuery(query=f'"{opportunity}" {category}'))
        elif organization:
            queries.append(ResearchQuery(query=f'"{organization}" {category} recruitment announcement'))

        for claim in extraction.important_claims:
            if claim.claim_category.value not in {"compensation", "fees", "duration", "eligibility"}:
                continue
            subject = " ".join(part for part in (opportunity, organization) if part)
            if subject:
                queries.append(ResearchQuery(query=f'"{subject}" {claim.claim_text}', related_claim_ids=[claim.claim_id]))

        deduplicated: list[ResearchQuery] = []
        positions: dict[str, int] = {}
        for candidate in queries:
            query = re.sub(r"\s+", " ", candidate.query).strip()
            query = query[: self.max_query_length].rstrip()
            key = re.sub(r"[^a-z0-9]+", " ", query.lower()).strip()
            if not query:
                continue
            if key in positions:
                index = positions[key]
                existing = deduplicated[index]
                deduplicated[index] = existing.model_copy(update={
                    "related_claim_ids": list(dict.fromkeys(existing.related_claim_ids + candidate.related_claim_ids))
                })
                continue
            positions[key] = len(deduplicated)
            deduplicated.append(candidate.model_copy(update={"query": query}))
            if len(deduplicated) >= self.max_queries:
                break
        return deduplicated

    @staticmethod
    def _clean(value: str | None) -> str:
        if not value:
            return ""
        return re.sub(r"\s+", " ", value).strip()[:120]
