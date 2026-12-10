# rag-document-parser

RAG-ready document parser for producing source-preserving evidence units,
structured evidence payloads, and final retrieval chunks from HTML, HWP, HWPX,
XLS, XLSX, and PDF documents.

The parser is not a Markdown converter. Its primary output is a typed evidence
contract that downstream systems can use for indexing, retrieval, LLM grounding,
manual inspection, and user-facing evidence display.

## Pipeline

```text
raw document
  -> EvidenceUnit extraction
  -> optional asset upload and asset_ref resolution
  -> optional agentic chunking
  -> RagChunk enrichment
  -> optional HTML rendering for inspection
```

The public `RagDocumentParser` handles extraction plus optional asset upload.
`S3Config` is adapted to the `AssetStore` port for compatibility; applications
can inject their own `AssetStore` implementation with `asset_store=`. Asset-free
documents do not require a store. Format backends can also be used directly when
you want raw `ParsedDocument` output before asset upload.

```python
import os

from rag_document_parser import (
    EvidenceUnitAgenticChunker,
    LlmConfig,
    RagDocumentParser,
    S3Config,
)

parser = RagDocumentParser(
    object_storage=S3Config(
        endpoint=os.environ["S3_ENDPOINT"],
        bucket=os.environ["S3_BUCKET"],
        access_key=os.environ["S3_ACCESS_KEY"],
        secret_key=os.environ["S3_SECRET_KEY"],
        prefix="rag-document-parser",
    ),
)

result = parser.parse(
    raw_bytes,
    suffix=".pdf",
    source_name="notice.pdf",
)

for unit in result.units:
    store_evidence_unit(unit.to_dict())

for asset in result.assets:
    register_asset(asset.uri)

chunker = EvidenceUnitAgenticChunker(
    llm=LlmConfig(
        url=os.environ["LLM_URL"],
        api_key=os.environ["LLM_API_KEY"],
        model=os.environ["LLM_MODEL"],
    ),
    max_concurrency=4,
    enrichment_batch_token_budget=24000,
)

chunks = chunker.chunk(result.units)

for chunk in chunks:
    index_chunk(
        source=chunk.source.text,
        evidence=chunk.evidence.to_dict(),
        summary=chunk.summary,
        keywords=chunk.keywords,
        questions=chunk.questions,
    )
```

`enrichment_batch_token_budget` enables final chunk enrichment batching by an
estimated prompt/output token budget, not by a fixed chunk count. Leave it unset
to enrich one chunk per LLM call. For Gemini Flash-Lite, `24000` is a practical
fast default; lower it for stricter latency/error isolation and raise it only
after checking provider rate limits and JSON response stability.

Set `max_plan_input_tokens=64000` on `EvidenceUnitAgenticChunker` to bound
planning inputs. This optional limit splits unit windows and then oversized
tables into row ranges before calling the planner. Leaving it unset preserves
the existing `window_size` behavior. Table views retain original unit IDs, row
indexes, headers and spanning-cell context; final evidence is materialized
from the original table without truncating cell text or nested content.

The budget counts a canonical JSON serialization of the system/user messages
and response schema. It uses `cl100k_base` when available, otherwise a local
estimate. It is not an exact provider token count: choose a limit with headroom
for the model's tokenizer, framing and output. `plan_token_counter(text)` can
override this counting function; it receives that complete serialized input
and must return a nonnegative integer. The same budget guards boundary-merge
requests. Final enrichment has its own independent budget.

Custom `plan_fn(window, cfg, max_units)` callbacks receive the bounded, typed
views. `unit.metadata["plan_row_ranges"]` identifies a partial table; original
IDs can occur in several successive windows, so checkpoint/cache keys must
include the row ranges or view content. Callbacks that add prompt material
must account for that extra input themselves. Plans should include a provided
table range as a whole rather than enumerate one plan item per row; final
token-budget chunking subdivides it as needed. If even one row or indivisible
unit cannot fit, the planner is skipped and local fallback preserves its
evidence with an `agentic_plan_input_budget_exceeded` warning.

When a table is split into planning row windows, consecutive text units directly
before it in the same section remain context for every row window and final
table fragment. A section change, another table, or a non-text unit ends that
association. The explanation is included in each fragment's source (and final
enrichment input), while its primary evidence is emitted only once.
`context_unit_ids` records references not already present as primary evidence;
table items retain their own `table_context_unit_ids` through merges and splits.
These references do not expand planning requests. Repeated text is counted
toward final chunk sizes; context that cannot fit is preserved with a size
warning.

When evidence units share a section, the chunk source keeps the generated
`section: ...` prefix at the start and at section transitions, without repeating
it for every paragraph. Each new chunk retains its initial context. Literal
`section:` lines in the body and the original evidence units remain unchanged.

The chunker targets 800 source tokens and uses a maximum of 2,048 by default
(`target_tokens_per_chunk` / `max_tokens_per_chunk`). Counts use `cl100k_base`
when `tiktoken` is available, otherwise a local estimate; they are not the
provider's full request token count. Tables prefer row and rowspan boundaries.
An oversized single row can split its cell text at paragraph, sentence, or word
boundaries, falling back to character boundaries when needed. Headers and
fitting short keys remain as context; the original `EvidenceUnit` stays intact.

Such fragments keep the original row index and column IDs. The evidence item's
`metadata.table_fragment` records `row_index`, `part`, and `count`; each cell's
`metadata.cell_fragment` records its `role` (`content`, `context`, or `omitted`),
`text_range`, and `children_range`. Ranges use zero-based, exclusive-end offsets
in the original cell's Python string and child list. Reassemble only `content`
pieces; repeated context is not new primary evidence. Multiple long columns
are continued independently, with omitted cells explicitly marked. Atomic
children occur once. Headers, context, or child objects that cannot fit are
preserved with a size warning instead of being truncated.

## Model Contract

The canonical contract lives in `rag_document_parser.models`. Models are
Pydantic v2 models with explicit fields, runtime validation, JSON schema
introspection, attribute access, mapping-compatible access, and stable
`to_dict()` serialization.

Use model attributes inside Python code:

```python
if unit.format == "structured_table":
    first_column = unit.content.columns[0].text
```

Use `to_dict()` at storage, API, JSON, or renderer boundaries:

```python
payload = result.to_dict()
schema = RagChunk.model_json_schema()
```

Primary output models:

- `ParseResult`: public parser output with `source`, resolved `units`,
  uploaded `assets`, and `quality_warnings`.
- `ParsedDocument`: backend output before S3 upload and asset URI resolution.
- `EvidenceUnit`: extracted unit with `id`, `type`, `format`, `source`,
  structured `content`, and `metadata`.
- `RagChunk`: retrieval chunk with `source`, composite `evidence`, `summary`,
  `keywords`, `questions`, and chunk metadata.
- `Evidence` and `EvidenceItem`: composite chunk evidence. The JSON field is
  `items`; the Python attribute `chunk.evidence.items` is preserved.
- `PendingAsset` and `DocumentAsset`: pre-upload and uploaded asset records.
- `SourceInfo` and `SourceEvidence`: source metadata and source-grounding text.

Structured evidence content models:

- `AssetRefContent`: `{asset_id, caption}` references to uploaded assets.
- `StructuredTableContent`: table `caption`, `columns`, `rows`,
  `header_rows`, and optional compact metadata.
- `TableColumn`, `TableRow`, `TableCell`, `EvidenceChild`: table internals and
  nested evidence inside cells.
- `StructuredDiagramContent`: diagram `caption`, `nodes`, `edges`,
  `connectors`, optional Mermaid text, and optional asset/confidence metadata.
- `DiagramNode`, `DiagramEdge`, `DiagramConnector`, `BoundingBox`,
  `DiagramPoint`: diagram internals.
- `CommonMetadata` and `CommonMetadataPayload`: common metadata envelope used by
  extractors and chunkers.

`TypedDict` schema aliases are not part of the current implementation. Schema
helpers under `evidence_unit_extraction/schema/` construct these Pydantic model
objects directly.

## Supported Inputs

Built-in parser suffixes:

- `.html`, `.htm`: HTML backend.
- `.hwpx`: HWPX backend.
- `.hwp`: HWP5 backend.
- `.xls`: legacy Excel OLE2 BIFF5/BIFF8 workbook backend.
- `.xlsx`: Excel workbook backend.
- `.pdf`: PDF backend.

Markdown/text suffixes (`.md`, `.markdown`, `.txt`) are not registered by
default while their extraction quality is reworked. The internal Markdown
backend can still be registered explicitly by applications that accept its
current behavior.

Current extraction behavior by format:

| Format | Text | Structured tables | Nested tables | Images/assets | Structured diagrams | OCR |
| --- | --- | --- | --- | --- | --- | --- |
| HTML | yes | yes | yes | embedded data URI images | no | no |
| HWPX | yes | yes | yes | yes | yes | optional `ocr_fn` fallback |
| HWP5 | yes | yes | yes | yes | yes | optional `ocr_fn` fallback |
| XLS | yes | yes | no | no | no | no |
| XLSX | yes | yes | no | no | no | no |
| PDF | yes | yes | yes | yes | vector/fallback diagrams | local or vision OCR |

Notes:

- Parser backends produce `EvidenceUnit` objects. Chunking and
  summary/keyword/question generation are intentionally separate from parsing.
- HWP5/HWPX 1×1 layout tables containing nested tables are unwrapped into
  ordered body blocks before chunking. Nested tables inside multi-cell data
  tables remain cell evidence; plain text-only boxes keep their existing behavior.
- HWPX paragraphs preserve text alongside tables, pictures and grouped drawings
  in document order. Within table cells, text after a nested object is stored as
  a `text` child so it follows that object in evidence and source text.
- HWP5/HWPX header inference requires actual subdivisions of merged header
  groups. Repeated merged data rows and populated cells outside those groups
  remain in the table body.
- Binary assets are uploaded to S3-compatible object storage by
  `RagDocumentParser` and represented as `asset_ref` evidence instead of being
  embedded into text or content payloads.
- Backend classes such as `HwpxBackend`, `Hwp5Backend`, `XlsxBackend`, and
  `PdfBackend` return `ParsedDocument` directly and do not upload assets by
  themselves.

## Package Layout

```text
src/rag_document_parser/
  models.py
  llm.py
  storage.py
  evidence_unit_extraction/
    backend.py
    registry.py
    assets.py
    ocr.py
    table_source.py
    schema/
      asset_ref.py
      common.py
      structured_diagram.py
      structured_table.py
    formats/
      html/
        backend.py
        document_parser.py
        repair.py
        text.py
        state.py
        assets.py
        table_extraction.py
        source_projection.py
      markdown/  # internal, not registered by default
      hwpx/
        backend.py
        package_reader.py
        xml_utils.py
        table_extraction.py
        diagram.py
        source_projection.py
        document_assembly.py
      hwp5/
        backend.py
        binary_reader.py
        section_parser.py
        blocks.py
        parsed.py
        table_extraction.py
        diagram.py
        text.py
        source_projection.py
        document_assembly.py
      xls/
        backend.py
        workbook_validation.py
        worksheet.py
      xlsx/
        backend.py
        package_validation.py
        worksheet_parser.py
        regions.py
        source_projection.py
      pdf/
        backend.py
        models.py
        geometry.py
        embedded_images.py
        diagram.py
        ocr.py
        ocr_text.py
        segment_processing.py
        table_extraction.py
        source_projection.py
        table_normalization.py
  chunk/
    backend.py
    agentic.py
    contracts.py
    enrichment.py
    materialization.py
    evidence_projection.py
    planning_prompt.py
    table_fragmentation.py
    tokens.py
  ports/
    asset_store.py
    llm.py
  pipeline/
    parser.py
  renderer/
    evidence_unit_render.py
    rag_chunk_render.py
```

Key boundaries:

- `models.py`: canonical Pydantic contract.
- `evidence_unit_extraction/`: extraction backends, schema construction
  helpers, table source text helpers, and asset upload/resolve support.
- `pipeline/parser.py`: public parser orchestration.
- `ports/`: application-facing `AssetStore` and `LlmGateway` protocols.
- `chunk/`: `EvidenceUnitAgenticChunker`, typed LLM response contracts,
  prompt construction, `ChunkPlanMaterializer`, shared token accounting, and
  final `RagChunkEnricher`.
- `evidence_unit_extraction/formats/html/`: unsafe-source repair, DOM text
  interpretation, nested table and embedded image extraction, source
  projection, and document traversal behind a thin backend.
- `evidence_unit_extraction/formats/hwpx/`: package/BinData reading, XML text,
  table and diagram construction, source projection, and document/OCR assembly
  behind a thin backend.
- `evidence_unit_extraction/formats/xls/`: OLE/BIFF validation and an `xlrd`
  worksheet adapter that reuses Excel region detection and evidence building.
- `evidence_unit_extraction/formats/xlsx/`: workbook orchestration separated
  from package validation, worksheet parsing, region detection, and table
  source-text projection.
- `evidence_unit_extraction/formats/hwp5/`: OLE/BinData reading, section-record
  parsing, intermediate blocks, table and diagram construction, source-text
  projection, and final document/OCR assembly behind a thin backend.
- `evidence_unit_extraction/formats/pdf/`: page orchestration separated from
  embedded images, vector diagrams, OCR text parsing, segment processing, raw
  table reconstruction, semantic table normalization, and source projection.
- `renderer/`: HTML rendering for extracted evidence units and final chunks.
- `llm.py`: OpenAI-compatible `LlmGateway` adapter plus provider-specific Qwen,
  Gemini, and Gemma config classes for chunking and PDF vision OCR.

See [`docs/architecture.md`](docs/architecture.md) for the dependency rules,
backend responsibilities, and extension guidance that keep these boundaries
intact.

## Rendering

HTML renderers are inspection tools. They accept canonical model objects or
serialized dictionaries and preserve plain-text newlines, structured tables,
asset references, and structured diagrams.

```python
from pathlib import Path

from rag_document_parser.renderer import (
    render_evidence_units_html,
    render_rag_chunks_html,
)

Path("evidence-units.html").write_text(
    render_evidence_units_html(
        result.units,
        title="Extracted evidence",
        assets=result.assets,
    ),
    encoding="utf-8",
)

Path("rag-chunks.html").write_text(
    render_rag_chunks_html(
        chunks,
        title="Final chunks",
        assets=result.assets,
    ),
    encoding="utf-8",
)
```

## Optional Dependencies

Install only the format dependencies you need:

```bash
uv sync --extra hwp5
uv sync --extra xls
uv sync --extra xlsx
uv sync --extra pdf
uv sync --extra pdf-ocr
```

For development and the full test suite:

```bash
uv sync --extra dev
uv run pytest -q
```

`pdf-ocr` installs Python bindings for local OCR fallback. The host still needs
the local Tesseract binary, Korean language data, and Poppler when
pytesseract/pdf2image OCR fallback is used.

`xlsx` installs `openpyxl` for workbook reading, `defusedxml` for hardened XML
parsing, and Pillow so embedded images can be detected and reported as
unsupported instead of being silently dropped by the workbook reader.

## XLS

Install `pip install "rag-document-parser[xls]"` for the optional `xlrd` and
`olefile` readers. This extra does not require `openpyxl` or the `xlsx` extra.
Use the public parser with `suffix=".xls"` (case-insensitive), or the backend:

```python
from pathlib import Path

from rag_document_parser import XlsBackend

document = XlsBackend().parse(Path("workbook.xls").read_bytes(), ".xls")
```

OLE2 BIFF5/BIFF8 workbooks use the same sheet-region detection, header
heuristics, structured table schema, and source projection as XLSX. Sheet
names, cell/range coordinates, merged spans, multi-row headers, and hidden
sheet/row/column metadata are preserved. Hidden content is included by default;
set `include_hidden_sheets=False` to skip hidden sheets with a quality warning.
Numeric, boolean, error, date/time, percentage, and zero-padded values use the
same display conversion as XLSX. This is not a complete Excel display renderer.

Formulas are never evaluated. Only saved results are read, which may be stale;
formula expressions are unavailable in this backend. An empty or unavailable
result produces `xls_formula_cache_empty` (including a count and up to 20 cell
addresses per sheet); a legitimate empty result cannot be distinguished from a
missing cache. No replacement value or expression is invented.

Before loading sheets, OLE stream checks distinguish `Workbook`/`Book` from
HWP's `FileHeader`; BIFF preflight bounds sheet counts, stored cells, ragged-row
allocation, merges, and hyperlink expansion, including hidden sheets.
`XlsBackend` exposes `max_file_bytes` (256 MiB), `max_worksheets` (256), and
`max_cells` (1,000,000). The cell limit also applies to the total area of
represented regions. Limit violations and malformed files raise `ValueError`.

Charts, images/drawing objects, and macros are not extracted or executed and
produce `xls_*_unsupported` quality warnings when identified. Encrypted
workbooks return no units and a high-severity `xls_encrypted_unsupported`
warning. HTML or SpreadsheetML XML renamed to `.xls`, raw BIFF streams, BIFF2–4,
`.xlsb`, and `.xlsm` are unsupported; use the format's proper backend or convert
the file first. File size/cell limits can be tightened for public uploads and
combined with process memory/time limits.

## XLSX

Install the optional extra in a consuming project with
`pip install "rag-document-parser[xlsx]"`. Parse workbook bytes through the
normal public parser with `suffix=".xlsx"`, or use `XlsxBackend` directly when
asset upload is not needed:

```python
from pathlib import Path

from rag_document_parser import XlsxBackend

document = XlsxBackend().parse(Path("workbook.xlsx").read_bytes(), ".xlsx")
```

The backend emits sheet prose as text units and detected data regions as
structured tables. Table detection uses declared Excel tables/filters plus
header heuristics; one-row, one-column, or ambiguous regions remain text. It
keeps adjacent and headerless declared tables distinct, and prevents surrounding
inferred regions from duplicating their cells. It preserves sheet/range
coordinates, multi-row headers, merged-cell spans, cached formula values,
formula expressions, hyperlinks, and hidden state. Formulas are never
recalculated: cached values are the workbook's last saved results and may be
stale, while a missing cache falls back to the expression with a quality
warning. Hidden sheets, rows, and columns are included by default, which should
be considered when indexing sensitive workbooks.

Before normal workbook loading, ZIP size/member checks and streaming XML
preflight require one standard `/xl/workbook.xml` part, reject ambiguous package
relationships, and cap sheets, relationships, physical cells, merged
footprints, hyperlink ranges, and comment-linked cells.
`XlsxBackend` exposes `max_uncompressed_bytes`, `max_archive_members`,
`max_cells`, and `max_worksheets` for deployment-specific limits. For hostile
public uploads, combine conservative values with process memory/time limits.

Use `XlsBackend` and the `xls` extra for legacy `.xls`. Binary `.xlsb`,
macro-enabled `.xlsm`, charts, drawings, and
images are not extracted by this backend. Charts/images that the reader can
identify are reported through quality warnings.

## OCR

HWPX and HWP5 backends accept an optional `ocr_fn` callback for image fallback
OCR. PDF supports `ocr_fn`, OpenAI-compatible vision OCR, and local OCR
fallback.

The backends intentionally use different OCR trigger policies. HWP5 invokes an
explicitly configured `ocr_fn` for every embedded image, even when native text
exists, so that text carried only by diagrams or screenshots is preserved. OCR
text that duplicates native evidence is discarded. HWPX invokes `ocr_fn` only
when no native text, table, or diagram evidence exists. PDF applies OCR to pages
identified as scanned.

For HWP5 and HWPX, an OCR callback that returns `None`, an empty string, or only
whitespace emits a low-severity `hwp5_ocr_empty` or `hwpx_ocr_empty` warning.
Callback exceptions remain medium-severity `hwp5_ocr_failed` or
`hwpx_ocr_failed` warnings. This distinction lets consumers treat images with
no readable text separately from OCR service failures.

OCR callbacks may also return the structured `OcrResult` model. Only an
`extracted` result can become evidence; `no_text` and `uncertain` results are
excluded and reported as quality warnings. The `VisionOcr` callback requests
this model with a strict JSON schema, sends OCR instructions as a system message,
and sends only the image in the user message. Existing string callbacks remain
supported for compatibility. `PdfBackend(ocr_gateway=...)` accepts any
implementation of the `OcrGateway` protocol.

PDF OCR pipe tables are structured only when headers, separator, and body rows
have matching column counts and the header is unambiguous. Empty body cells keep
their column positions, escaped pipes stay inside their cells, and separate
tables on one page retain separate headers. If a table cannot be safely
structured, its OCR text is returned as plain evidence with
`metadata.pdf.table_fallback = true` and a medium-severity
`pdf_ocr_table_unstructured` warning. The warning includes the page, reason, and
`line_column_counts` (header and separator included). Ambiguous contiguous table
blocks are preserved together; merged or nested relationships are not guessed.
This preserves the OCR text, but does not verify its accuracy against the image.

PDF OCR configuration is independent from chunk enrichment configuration.
Passing `LlmConfig` to `EvidenceUnitAgenticChunker(llm=...)` does not enable PDF
vision OCR in `RagDocumentParser`. The parser's default backend registry uses
`PdfBackend()` without `ocr_llm`, so vision OCR is off unless you explicitly
install a PDF backend configured with `ocr_llm`.

```python
import os

from rag_document_parser import (
    EvidenceUnitAgenticChunker,
    GeminiLlmConfig,
    PdfBackend,
    RagDocumentParser,
    S3Config,
)

llm = GeminiLlmConfig(
    url=os.environ["LLM_URL"],
    api_key=os.environ["LLM_API_KEY"],
    model=os.environ["LLM_MODEL"],
    thinking="disabled",
)
storage = S3Config(
    endpoint=os.environ["S3_ENDPOINT"],
    bucket=os.environ["S3_BUCKET"],
    access_key=os.environ["S3_ACCESS_KEY"],
    secret_key=os.environ["S3_SECRET_KEY"],
)

parser = RagDocumentParser(
    object_storage=storage,
    backends={
        ".pdf": PdfBackend(ocr_llm=llm),
    },
)

chunker = EvidenceUnitAgenticChunker(
    llm=llm,
    max_concurrency=4,
    enrichment_batch_token_budget=24000,
)
```

These two call sites may share the same `LlmConfig`-compatible object, but they
are not wired together automatically. If both `ocr_fn` and `ocr_llm` are omitted,
`PdfBackend` can still try local OCR for scanned pages when local OCR
dependencies are installed; it will not call a vision model.

`LlmConfig` retries transient provider failures by default. `max_retries=2`,
`retry_backoff_seconds=0.5`, and `retry_status_codes=(429, 500, 502, 503, 504)`
cover temporary rate-limit and 5xx responses. Authentication, request-shape, and
JSON parsing failures are not retried.

`PdfBackend` can call an OpenAI-compatible vision model before local OCR:

```python
import os

from rag_document_parser import PdfBackend, QwenLlmConfig

backend = PdfBackend(
    ocr_llm=QwenLlmConfig(
        url=os.environ.get("RDP_PDF_OCR_BASE_URL", "http://localhost:10080/v1"),
        api_key=os.environ["RDP_PDF_OCR_API_KEY"],
        model=os.environ.get("RDP_PDF_OCR_MODEL", "qwen3-vl-30b-a3b"),
        thinking="disabled",
        timeout=240.0,
    ),
)

parsed = backend.parse(raw_pdf_bytes, ".pdf")
```

For Gemini Flash-Lite OCR through Google's OpenAI-compatible endpoint:

```python
from rag_document_parser import GeminiLlmConfig, PdfBackend

backend = PdfBackend(
    ocr_llm=GeminiLlmConfig(
        url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        api_key=os.environ["GEMINI_API_KEY"],
        model="gemini-2.5-flash-lite",
        thinking="disabled",
        timeout=240.0,
    ),
)
```

`QwenLlmConfig(thinking="disabled")` uses Qwen's local OpenAI-compatible hard
switch shape, `chat_template_kwargs.enable_thinking = false`. For DashScope's
OpenAI-compatible endpoint, set `thinking_parameter="enable_thinking"` to send
top-level `enable_thinking`.

When both `ocr_fn` and `ocr_llm` are configured, `ocr_fn` takes precedence. If
vision OCR fails or returns empty text, the backend falls back to the local OCR
path when local OCR dependencies are available.

## Validation Scripts

The repository includes corpus-oriented scripts for local MinIO validation:

- `scripts/validate_hwpx_clic_minio.py`: validate one HWPX file, upload
  evidence JSON/HTML, metrics, and assets.
- `scripts/validate_hwp5_clic_minio.py`: validate one HWP file, upload evidence
  JSON/HTML, metrics, and assets.
- `scripts/scan_hwp5_clic_minio.py`: scan HWP5 corpus extraction outliers.
- `scripts/scan_hwpx_clic_minio_size_samples.py`: scan and report HWPX size
  samples from the CLIC MinIO corpus.
- `scripts/validate_pdf_clic_size_samples.py`: sample PDF corpus by size band,
  validate extraction, upload HTML/JSON reports, and emit summary indexes.

Example local MinIO setup:

```bash
docker exec clic-minio sh -lc \
  '/usr/bin/mc mb --ignore-existing local/rag-document-parser-test'

docker exec clic-minio sh -lc \
  '/usr/bin/mc anonymous set download local/rag-document-parser-test'
```

Validate a single HWPX file:

```bash
uv run python scripts/validate_hwpx_clic_minio.py /path/to/sample.hwpx \
  --source-name "sample.hwpx" \
  --public-asset-endpoint "http://<browser-reachable-server>:10190"
```

`--public-asset-endpoint` must point to the S3 API endpoint reachable from the
browser opening the generated HTML. Evidence JSON keeps canonical
`s3://bucket/key` URIs; generated HTML uses public URLs only for display.

Scan HWP5 corpus outliers:

```bash
uv run python scripts/scan_hwp5_clic_minio.py \
  --max-documents 300 \
  --top 30 \
  --output /tmp/hwp5-scan-300.json
```

## Current Scope

- Source-preserving evidence extraction for text, tables, images, diagrams, and
  scanned PDF OCR text.
- Strong Pydantic object contracts for evidence units, chunk evidence, assets,
  structured tables, structured diagrams, and shared LLM configuration.
- Agentic chunk planning with table row splitting, omitted-row repair,
  boundary merging, and final chunk enrichment.
- HTML inspection output for extracted evidence units and final chunks.
- S3-compatible asset upload and browser-resolvable asset rendering support.

## Known Follow-Up Areas

- Tune production chunking prompts against broader retrieval-quality metrics.
- Continue improving complex table fidelity, especially PDF header inference,
  fragmentation, and continuation handling.
- Add source locators only if product UX needs page/region jump behavior.
