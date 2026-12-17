import re
import time
from typing import Protocol

from app.research.query_builder import ResearchQueryBuilder
from app.schemas.extraction import ExtractionResult
from app.schemas.research import (
    EvidenceItem,
    ResearchProcessingMetadata,
    ResearchReport,
    ResearchStatus,
    SearchSource,
)
from app.providers.tavily import TavilyNotConfigured, TavilyProviderError


class SearchProvider(Protocol):
    name: str

    def search(self, query: str) -> list[SearchSource]: ...


class ResearcherAgent:
    """Collects public search-result evidence without judging authenticity."""

    def __init__(self, provider: SearchProvider, query_builder: ResearchQueryBuilder | None = None):
        self.provider = provider
        self.query_builder = query_builder or ResearchQueryBuilder()

    def research(
        self,
        investigation_id: str,
        extraction: ExtractionResult,
        submitted_url: str | None = None,
    ) -> ResearchReport:
        started = time.perf_counter()
        generated_queries = self.query_builder.generate(extraction)
        sources_by_url: dict[str, SearchSource] = {}
        evidence_by_excerpt: dict[tuple[str, str], EvidenceItem] = {}
        executed_queries: list[str] = []
        results_seen = 0
        failures: list[TavilyProviderError] = []

        for generated in generated_queries:
            executed_queries.append(generated.query)
            try:
                results = self.provider.search(generated.query)
            except TavilyNotConfigured:
                raise
            except TavilyProviderError as exc:
                failures.append(exc)
                if not sources_by_url:
                    raise
                break

            results_seen += len(results)
            for result in results:
                source = sources_by_url.get(result.normalized_url)
                if source is None:
                    source = result
                    sources_by_url[result.normalized_url] = source
                else:
                    discovered = list(dict.fromkeys(source.discovered_by_queries + result.discovered_by_queries + [generated.query]))
                    if len(result.content_excerpt) > len(source.content_excerpt):
                        source = source.model_copy(update={
                            "content_excerpt": result.content_excerpt,
                            "discovered_by_queries": discovered,
                        })
                    else:
                        source = source.model_copy(update={"discovered_by_queries": discovered})
                    sources_by_url[result.normalized_url] = source

                excerpt = re.sub(r"\s+", " ", result.content_excerpt).strip()
                if not excerpt:
                    continue
                claim_ids = list(dict.fromkeys(generated.related_claim_ids + self._matching_claim_ids(excerpt, result.title, extraction)))
                evidence_key = (result.normalized_url, excerpt.casefold())
                context = f"Excerpt returned by public search for: {generated.query}. It has not been independently verified."
                previous = evidence_by_excerpt.get(evidence_key)
                if previous:
                    previous.related_claim_ids = list(dict.fromkeys(previous.related_claim_ids + claim_ids))
                else:
                    evidence_by_excerpt[evidence_key] = EvidenceItem(
                        source_id=source.id,
                        excerpt=excerpt[:5000],
                        related_claim_ids=claim_ids,
                        evidence_context=context[:500],
                        retrieved_at=result.retrieved_at,
                    )

        sources = list(sources_by_url.values())
        evidence_items = list(evidence_by_excerpt.values())
        limitations = [
            "Search-result excerpts are external, untrusted content; ProofPath did not fetch or execute source pages.",
            "Search ranking and relevance scores are not credibility assessments. No authenticity or fraud conclusion was made.",
        ]
        if submitted_url:
            limitations.append("The submitted URL was not fetched or analyzed; this report reflects separate public search results only.")
        if not generated_queries:
            limitations.append("No searches were run because the extraction did not contain an identifiable organization or opportunity title.")
        if failures:
            limitations.append("Research stopped before all planned searches completed because the search provider was unavailable or rate limited.")

        status = (
            ResearchStatus.INSUFFICIENT_INFORMATION if not generated_queries
            else ResearchStatus.PARTIAL if failures
            else ResearchStatus.COMPLETED
        )
        if generated_queries and not sources and not failures:
            limitations.append("The completed searches returned no usable source records. This does not establish that the organization or opportunity is absent.")

        information_not_found = self._information_not_found(extraction, evidence_items)
        duration_ms = max(0, round((time.perf_counter() - started) * 1000))
        if not generated_queries:
            coverage = "No public searches were run because the extracted information was insufficient to form a focused query."
        elif not sources:
            coverage = f"Attempted {len(executed_queries)} focused public searches and found no usable source records."
        else:
            coverage = (
                f"Attempted {len(executed_queries)} focused public searches and collected {len(sources)} unique sources "
                f"with {len(evidence_items)} excerpts. Results are discovery leads, not independent verification."
            )

        return ResearchReport(
            investigation_id=investigation_id,
            status=status,
            organization_researched=extraction.organization_name,
            opportunity_researched=extraction.opportunity_title,
            queries_executed=executed_queries,
            sources=sources,
            evidence_items=evidence_items,
            coverage_summary=coverage,
            information_not_found=information_not_found,
            limitations=limitations,
            processing_metadata=ResearchProcessingMetadata(
                provider=self.provider.name,
                duration_ms=duration_ms,
                queries_attempted=len(executed_queries),
                results_seen=results_seen,
            ),
        )

    @staticmethod
    def _matching_claim_ids(excerpt: str, title: str, extraction: ExtractionResult) -> list[str]:
        searchable = ResearcherAgent._tokens(f"{title} {excerpt}")
        matches: list[str] = []
        for claim in extraction.important_claims:
            terms = ResearcherAgent._tokens(claim.claim_text)
            overlap = terms & searchable
            if len(overlap) >= 2 and len(overlap) / max(len(terms), 1) >= 0.3:
                matches.append(claim.claim_id)
        return matches

    @staticmethod
    def _tokens(value: str) -> set[str]:
        stop_words = {"the", "and", "for", "with", "from", "that", "this", "are", "was", "will", "per", "its", "their", "into", "has", "have"}
        return {word for word in re.findall(r"[a-z0-9₹]+", value.casefold()) if len(word) >= 3 and word not in stop_words}

    @staticmethod
    def _information_not_found(extraction: ExtractionResult, evidence: list[EvidenceItem]) -> list[str]:
        searchable = " ".join(item.excerpt.casefold() for item in evidence)
        topics = {
            "compensation": ("stipend", "salary", "compensation", "paid", "₹", "inr"),
            "fees": ("fee", "fees", "payment", "deposit", "charge"),
            "duration": ("duration", "month", "months", "week", "weeks", "duration"),
            "eligibility": ("eligibility", "eligible", "qualification", "students", "graduates"),
        }
        relevant = {claim.claim_category.value for claim in extraction.important_claims}
        if extraction.stipend_or_salary:
            relevant.add("compensation")
        if extraction.fees_or_payment_requirements:
            relevant.add("fees")
        if extraction.duration:
            relevant.add("duration")
        if extraction.eligibility_criteria:
            relevant.add("eligibility")
        not_found = []
        for topic in ("compensation", "fees", "duration", "eligibility"):
            if topic in relevant and not any(term in searchable for term in topics[topic]):
                not_found.append(f"Returned search excerpts did not mention the submitted {topic} information.")
        return not_found
