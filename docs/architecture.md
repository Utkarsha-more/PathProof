# ProofPath AI foundation architecture

## Scope

The application accepts opportunity descriptions, public URLs, and PDF advertisements; stores investigations in SQLite; extracts readable PDF text using PyMuPDF; and presents saved investigations in a responsive React dashboard. Task 03 adds an explicit Extractor Agent, Task 04 adds a separate Tavily-backed Researcher Agent, Task 05 adds evidence-scoped claim verification, and Task 06 adds evidence-based risk analysis. LangGraph orchestration remains deferred.

## Component boundaries

- `frontend/src/app`: dashboard, investigation intake, and investigation detail experience.
- `frontend/src/api/client.ts`: typed API boundary; backend base URL comes from `VITE_API_BASE_URL`.
- `backend/app/api/v1`: HTTP request/response handling, input validation, database operations, and upload coordination.
- `backend/app/core`: environment-backed configuration.
- `backend/app/db` and `backend/app/models`: SQLAlchemy engine/session and persistence models.
- `backend/app/schemas`: Pydantic contracts.
- `backend/app/services`: reusable domain validation, including URL destination checks.
- `backend/app/providers/gemini.py`: Google GenAI SDK adapter for structured generation, bounded retries, timeout, and safe provider errors.
- `backend/app/providers/tavily.py`: official Tavily SDK adapter for bounded search, normalization, URL de-duplication, timeout/retries, and safe provider errors.
- `backend/app/agents/extractor.py`: provider-independent extraction prompt, schema validation, source-context checks, and one controlled response repair attempt.
- `backend/app/agents/researcher.py`: deterministic research execution, source de-duplication, evidence excerpts, and conservative claim associations.
- `backend/app/research/query_builder.py`: bounded deterministic queries using only extracted organization, opportunity, and claim fields.
- `backend/app/api/v1/extractions.py`: explicit extraction and latest-result endpoints.
- `backend/app/api/v1/research.py`: explicit research action plus report, source-registry, and evidence retrieval.
- `backend/app/api/v1/verifications.py`: explicit verification, latest-result, and history endpoints.
- `backend/app/api/v1/risk_analysis.py`: prerequisite-aware risk analysis, latest-result, and history endpoints.
- `backend/app/workflows`: LangGraph orchestration remains deferred.

## Data model

`Investigation` contains a UUID, status, input type, and created/updated timestamps. It has a one-to-many relationship with `Submission`. A submission can retain text content, source URL, original filename, file hash, and creation time. Indices support creation ordering and investigation lookup. SQLite is the default, while `DATABASE_URL` can be set to another SQLAlchemy-compatible database.

`ExtractionRun` stores an append-only JSON result with investigation and source-submission foreign keys, model-created time, and a composite lookup index. Existing records are preserved; SQLAlchemy `create_all` adds the new table when the app starts, without destructive migration.

`ResearchRun` stores an append-only report for each explicit research request. `ResearchSource` stores one source per investigation and normalized URL, including its original URL, domain, discovery queries, excerpt, provider relevance, publication date when returned, and processing status. `ResearchEvidence` associates a run and source with a verbatim search-result excerpt and any matched extraction claim IDs. Research report JSON preserves the complete per-run snapshot; research tables are additive and are created alongside existing tables.

`VerificationRun` stores an append-only report linked to the research run it evaluated. `ClaimAssessmentRecord` stores each validated claim assessment and its evidence references. `RiskAnalysisRun` stores an append-only status and report snapshot linked to the exact extraction, research, and verification runs used. `RiskFindingRecord` stores each individual finding under its analysis run. Failed model runs retain a `failed` status and safe error message but have no completed report or finding rows. SQLAlchemy `create_all` creates these tables additively; existing records are not rewritten.

## API

- `GET /api/v1/health` — application health and version.
- `POST /api/v1/investigations` — create an investigation from text, a URL, or initialize a PDF investigation before upload.
- `POST /api/v1/investigations/{id}/uploads` — validate, extract, and store a PDF submission.
- `GET /api/v1/investigations` — list saved investigations.
- `GET /api/v1/investigations/{id}` — return investigation and submission details.
- `POST /api/v1/investigations/{id}/extract` — explicitly run extraction from the latest submission with readable text and persist the validated result.
- `GET /api/v1/investigations/{id}/extraction` — return the latest extraction, or `null` when none exists.
- `POST /api/v1/investigations/{id}/research` — explicitly run public search from the latest saved extraction and append a report.
- `GET /api/v1/investigations/{id}/research` — return the latest report, or `null` when research has not run.
- `GET /api/v1/investigations/{id}/sources` — return the de-duplicated source registry for the investigation.
- `GET /api/v1/investigations/{id}/evidence` — return evidence excerpts across saved research runs.
- `POST /api/v1/investigations/{id}/verify` — compare saved claims with evidence from the latest research run and append a verification report.
- `GET /api/v1/investigations/{id}/verification` — return the latest saved verification report.
- `GET /api/v1/investigations/{id}/verifications` — return verification history.
- `POST /api/v1/investigations/{id}/risk-analysis` — analyze the latest matching extraction, research, and verification results.
- `GET /api/v1/investigations/{id}/risk-analysis` — return the latest risk-analysis run and missing prerequisites without calling a provider.
- `GET /api/v1/investigations/{id}/risk-analyses` — return risk-analysis history, including failed runs.

The API does not return upload storage paths. Error responses avoid internal exception details; application logs avoid submitted content and keys.

URL-only investigations return HTTP 409 from the extraction action with an explanation that page content has not been fetched. The service does not use a URL as a substitute for retrieved page text.

Local CORS settings must include the exact Vite origin in use. The default origins cover `localhost:5173` and `127.0.0.1:5173`; if Vite selects another port, add that port to `BACKEND_CORS_ORIGINS` and restart the backend.

## Gemini extraction

`GEMINI_API_KEY` is read from backend settings. `GEMINI_MODEL` defaults to `gemini-3.8-flash`; timeout and retry attempts are configurable. The official `google-genai` SDK uses JSON response mode with the `ExtractorOutput` Pydantic schema. The provider is behind a small structured-generation protocol so another provider can be added without changing the agent contract.

The agent extracts opportunity fields, nulls for unavailable values, missing/ambiguous items, warnings, and important claims. Claims have a unique ID, category, explicit/inferred label, and source excerpt. The agent checks that each excerpt occurs in the submitted text (allowing whitespace differences) and makes one bounded repair attempt for malformed or unsupported-context output. Provider failures and missing credentials map to safe HTTP errors. SDK retries cover transient network and quota/server statuses; permanent auth/configuration failures are not retried.

Extraction only runs on the explicit POST action. The frontend tells the user that submitted text is sent to Google Gemini. The stored result includes provider/model, source type, processing time, input length, and validation-attempt count. No confidence score or authenticity assessment is produced. These extracted claims are source-linked to the submitted text but have not been independently verified.

## Public research

`TAVILY_API_KEY` is loaded from backend settings. The Tavily SDK adapter uses the configured search depth, per-query result limit, timeout, and bounded retries. Query generation is deterministic and limited by `RESEARCH_MAX_QUERIES`; it uses extracted names and relevant compensation/fee claims without another Gemini call. Tavily responses are normalized into application-owned Pydantic models. URLs are normalized and private/reserved literal addresses and local hostnames are excluded; ProofPath does not fetch result pages.

Each run executes its bounded query list, preserves those exact queries, de-duplicates results within the run, stores source provenance once per investigation URL, and saves excerpts in run-specific evidence rows. Matching extraction claim IDs use conservative lexical overlap; an association is only a navigation aid, not verification. External excerpts are untrusted data and are never executed as instructions. The researcher itself does not send them to an LLM; the explicit Risk Analysis stage may send bounded saved excerpts to the existing structured-provider service as untrusted data. Search ranks are not credibility ratings. Reports identify information not found in returned excerpts and explicitly state when a submitted URL was not fetched. No genuine/fraudulent verdict or authenticity score is emitted.

Set `TAVILY_API_KEY` in the project-root `.env` and install `backend/requirements.txt` to enable live search. Automated tests inject a mock client and do not contact Tavily.

## Claim Verification and Risk Analysis

Claim verification uses the latest extraction and the latest research run for that extraction. Risk analysis requires a valid extraction, a research run for that extraction, and a verification run for that research run. Both services load persisted records only; risk analysis never runs extraction, research, or verification again. Missing prerequisites return an actionable conflict. Invalid or cross-investigation references stop the analysis before the model is called.

The independently testable `RiskAnalysisAgent` combines deterministic checks for absent submitted fields and saved verification statuses with structured reasoning through the existing shared provider service. It adds no provider or API-key handling. Raw submission text is used only for deterministic phrase checks; bounded extracted fields, claims, and saved research excerpts are untrusted prompt data. The agent rejects unknown claim, evidence, source, submission, or run IDs and prohibited verdict language.

Findings use `evidence_backed_concern`, `missing_information_gap`, or `contextual_observation`. Severity is one of `INFORMATIONAL`, `LOW`, `MODERATE`, `HIGH`, or `CRITICAL`; every finding explains why that level of follow-up is appropriate. Severity is investigation priority, not a fraud or authenticity probability. Unverified claims remain unverified, and missing terms are not converted into negative facts. Reports include uncertainty and neutral next steps.

Successful runs save a report snapshot and individual finding rows. Provider failure or invalid output saves a failed status without a completed report. The details page reads status/history on open and calls the POST endpoint only after the user selects **Run Risk Analysis**. Tests mock structured-provider responses and do not need live API usage.

## Input and upload safety

URL submissions accept HTTP(S), reject embedded credentials, localhost/local names, and private or reserved literal/resolved IP addresses. DNS resolution is used only for validation. The application does not fetch submitted URLs; actual retrieval must later revalidate redirects and DNS at connection time to address SSRF and DNS rebinding.

PDF uploads are limited by `MAX_UPLOAD_SIZE_MB`, checked for `.pdf` extension, `application/pdf` MIME type, and the `%PDF-` signature, parsed from memory, then stored using a generated filename. The original filename is metadata only. Text extraction is best-effort and OCR is deferred. User upload deletion and retention policies must be decided before production.

## Workflow readiness

Tavily research, claim verification, and risk analysis run synchronously only after explicit actions and saved prerequisites. LangGraph is not used yet. Future workflow nodes should preserve source locators and communicate through persisted state. Claim status distinguishes supported, contradicted, partially supported, and unverified; model confidence must never be presented as proof.

## Current limitations

This remains a local MVP: no authentication or per-user access controls, background queue, OCR, independent evidence verification, human approval, production object storage, or database migration framework. Extraction and research run synchronously in API requests. Do not expose the local service publicly until authentication, retention, deployment, and retrieval safeguards are implemented.
