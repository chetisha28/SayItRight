"""FastAPI route definitions for SayItRight API."""

from __future__ import annotations

import requests
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from backend.config import Settings
from backend.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    CustomPronunciationRequest,
    CustomPronunciationResponse,
    DocumentExtractResponse,
    DocumentProcessRequest,
    DocumentProcessResponse,
    ExamplesResponse,
    ExtractedSectionSchema,
    GlossaryListResponse,
    HealthResponse,
    RunSummarySchema,
    RunsListResponse,
    SynthesizeRequest,
    SynthesizeResponse,
)
from backend.services.documents import (
    DocumentExtractionError,
    DocumentNotFoundError,
    DocumentService,
    DocumentValidationError,
)
from backend.services.documents.document_service import StoredDocumentRecord
from backend.services.gradium_service import (
    GradiumNotConfiguredError,
    GradiumService,
    InvalidAudioResponseError,
)
from backend.services.pipeline_service import (
    BuiltInEntryProtectedError,
    DuplicateCustomPronunciationError,
    PipelineService,
)

router = APIRouter(prefix="/api", tags=["sayitright"])


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _pipeline_svc(request: Request) -> PipelineService:
    svc = getattr(request.app.state, "pipeline_service", None)
    if svc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Pipeline service is not initialized.",
        )
    return svc


def _gradium_svc(request: Request) -> GradiumService:
    svc = getattr(request.app.state, "gradium_service", None)
    if svc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gradium service is not initialized.",
        )
    return svc


def _doc_svc(request: Request) -> DocumentService:
    svc = getattr(request.app.state, "document_service", None)
    if svc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document service is not initialized.",
        )
    return svc


def _doc_record_to_response(
    rec: StoredDocumentRecord, max_pdf_pages: int
) -> DocumentExtractResponse:
    return DocumentExtractResponse(
        document_id=rec.document_id,
        filename=rec.filename,
        file_type=rec.file_type,
        status=rec.status,
        extracted_text=rec.extracted_text,
        sections=[
            ExtractedSectionSchema(
                index=sec.index,
                label=sec.label,
                text=sec.text,
                extraction_method=sec.extraction_method,
                confidence=sec.confidence,
                warnings=list(sec.warnings),
                preview_url=(
                    f"/api/documents/{rec.document_id}/preview/{sec.index}"
                    if sec.preview_filename
                    else None
                ),
            )
            for sec in rec.sections
        ],
        warnings=list(rec.warnings),
        file_url=f"/api/documents/{rec.document_id}/file" if rec.original_files else None,
        max_pdf_pages=max_pdf_pages,
    )


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    settings = _settings(request)
    pipeline_svc = getattr(request.app.state, "pipeline_service", None)
    stats = pipeline_svc.stats() if pipeline_svc is not None else {
        "glossary_entries_count": 0,
        "custom_entries_count": 0,
        "available_domains": [],
    }
    return HealthResponse(
        status="ok",
        pipeline_ready=pipeline_svc is not None,
        gradium_configured=settings.gradium_configured,
        glossary_entries_count=int(stats["glossary_entries_count"]),
        custom_entries_count=int(stats["custom_entries_count"]),
        available_domains=list(stats["available_domains"]),  # type: ignore[arg-type]
    )


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(payload: AnalyzeRequest, request: Request) -> AnalyzeResponse:
    svc = _pipeline_svc(request)
    return await run_in_threadpool(
        svc.analyze,
        text=payload.text,
        locale=payload.locale,
        domain_override=payload.domain_override,
        save_history=payload.save_history,
    )


@router.get("/examples", response_model=ExamplesResponse)
async def get_examples(request: Request) -> ExamplesResponse:
    svc = _pipeline_svc(request)
    return await run_in_threadpool(svc.load_examples)


@router.get("/glossary", response_model=GlossaryListResponse)
async def get_glossary(
    request: Request,
    domain: str | None = Query(default=None),
    source: str | None = Query(default=None),
    q: str | None = Query(default=None),
) -> GlossaryListResponse:
    svc = _pipeline_svc(request)
    entries = await run_in_threadpool(
        svc.list_glossary,
        domain=domain,
        source=source,
        query=q,
    )
    return GlossaryListResponse(total=len(entries), entries=entries)


@router.post(
    "/glossary",
    response_model=CustomPronunciationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_custom_pronunciation(
    payload: CustomPronunciationRequest,
    request: Request,
) -> CustomPronunciationResponse:
    svc = _pipeline_svc(request)
    try:
        entry, total = await run_in_threadpool(svc.add_custom_pronunciation, payload)
    except DuplicateCustomPronunciationError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return CustomPronunciationResponse(entry=entry, total_glossary_entries=total)


@router.put("/glossary/{entry_id}", response_model=CustomPronunciationResponse)
async def edit_custom_pronunciation(
    entry_id: str,
    payload: CustomPronunciationRequest,
    request: Request,
) -> CustomPronunciationResponse:
    svc = _pipeline_svc(request)
    try:
        updated = await run_in_threadpool(svc.update_custom_pronunciation, entry_id, payload)
    except BuiltInEntryProtectedError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except DuplicateCustomPronunciationError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Custom glossary entry {entry_id!r} not found.",
        )
    entry, total = updated
    return CustomPronunciationResponse(entry=entry, total_glossary_entries=total)


@router.delete("/glossary/{entry_id}", status_code=status.HTTP_200_OK)
async def remove_custom_pronunciation(entry_id: str, request: Request) -> dict[str, object]:
    svc = _pipeline_svc(request)
    try:
        deleted = await run_in_threadpool(svc.delete_custom_pronunciation, entry_id)
    except BuiltInEntryProtectedError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Custom glossary entry {entry_id!r} not found.",
        )
    return {"deleted": True, "id": entry_id}


@router.post("/synthesize", response_model=SynthesizeResponse)
async def synthesize(payload: SynthesizeRequest, request: Request) -> SynthesizeResponse:
    svc = _gradium_svc(request)
    try:
        return await run_in_threadpool(svc.synthesize_and_verify, payload)
    except GradiumNotConfiguredError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except InvalidAudioResponseError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except requests.Timeout as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Gradium API request timed out. Please try again.",
        ) from exc
    except requests.HTTPError as exc:
        code = exc.response.status_code if exc.response is not None else 502
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Gradium upstream HTTP error (status={code}).",
        ) from exc
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Gradium upstream request failed: {type(exc).__name__}",
        ) from exc


@router.get("/runs", response_model=RunsListResponse)
async def list_runs(
    request: Request,
    limit: int = Query(default=25, ge=1, le=100),
    mode: str | None = Query(default=None),
) -> RunsListResponse:
    svc = _gradium_svc(request)
    runs = await run_in_threadpool(svc.list_runs, limit=limit, mode=mode)
    return RunsListResponse(total=len(runs), runs=runs)


@router.get("/history", response_model=RunsListResponse)
async def list_history(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    mode: str | None = Query(default=None),
) -> RunsListResponse:
    svc = _gradium_svc(request)
    runs = await run_in_threadpool(svc.list_runs, limit=limit, mode=mode)
    return RunsListResponse(total=len(runs), runs=runs)


@router.get("/history/{run_id}", response_model=RunSummarySchema)
async def get_history_entry(run_id: str, request: Request) -> RunSummarySchema:
    svc = _gradium_svc(request)
    run = await run_in_threadpool(svc.get_run, run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"History entry {run_id!r} not found.",
        )
    return run


@router.delete("/history/{run_id}", status_code=status.HTTP_200_OK)
async def delete_history_entry(run_id: str, request: Request) -> dict[str, object]:
    svc = _gradium_svc(request)
    deleted = await run_in_threadpool(svc.delete_run, run_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"History entry {run_id!r} not found.",
        )
    return {"deleted": True, "id": run_id}


@router.get("/audio/{run_id}/{kind}")
async def stream_audio(run_id: str, kind: str, request: Request) -> FileResponse:
    if kind not in {"raw", "enhanced"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Audio kind must be 'raw' or 'enhanced'.",
        )
    svc = _gradium_svc(request)
    path = await run_in_threadpool(svc.get_audio_path, run_id, kind)
    if path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Audio file for run {run_id!r} ({kind}) not found.",
        )
    return FileResponse(
        path=path,
        media_type="audio/wav",
        filename=path.name,
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.post("/documents/extract", response_model=DocumentExtractResponse)
async def extract_document(
    request: Request,
    files: list[UploadFile] | None = File(default=None),
    file: UploadFile | None = File(default=None),
) -> DocumentExtractResponse:
    svc = _doc_svc(request)
    settings = _settings(request)
    uploads = [*(files or []), *([file] if file is not None else [])]
    if not uploads:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please choose at least one file to upload.",
        )

    payloads: list[tuple[str | None, bytes]] = []
    for up in uploads:
        try:
            raw = await up.read()
        finally:
            await up.close()
        payloads.append((up.filename, raw))

    try:
        rec = await run_in_threadpool(svc.extract_uploads, payloads)
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DocumentExtractionError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    return _doc_record_to_response(rec, max_pdf_pages=settings.max_pdf_pages)


@router.post("/documents/process", response_model=DocumentProcessResponse)
async def process_document(
    payload: DocumentProcessRequest,
    request: Request,
) -> DocumentProcessResponse:
    svc = _doc_svc(request)
    try:
        result = await run_in_threadpool(
            svc.process_document,
            document_id=payload.document_id,
            sections_payload=[(s.index, s.label, s.text) for s in payload.sections],
            selected_indices=payload.selected_indices,
            override_text=payload.override_text,
            locale=payload.locale,
            domain_override=payload.domain_override,
            save_history=payload.save_history,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Uploaded document session expired or was removed. Please upload the file again.",
        ) from exc
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    return DocumentProcessResponse(**result)  # type: ignore[arg-type]


@router.get("/documents/{document_id}", response_model=DocumentExtractResponse)
async def get_document(document_id: str, request: Request) -> DocumentExtractResponse:
    svc = _doc_svc(request)
    settings = _settings(request)
    try:
        rec = await run_in_threadpool(svc.get_document, document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found or expired.",
        ) from exc
    return _doc_record_to_response(rec, max_pdf_pages=settings.max_pdf_pages)


@router.delete("/documents/{document_id}", status_code=status.HTTP_200_OK)
async def delete_document(document_id: str, request: Request) -> dict[str, object]:
    svc = _doc_svc(request)
    deleted = await run_in_threadpool(svc.delete_document, document_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found or already deleted.",
        )
    return {"deleted": True, "document_id": document_id}


@router.get("/documents/{document_id}/preview/{section_index}")
async def get_document_preview(
    document_id: str, section_index: int, request: Request
) -> FileResponse:
    svc = _doc_svc(request)
    try:
        path, media_type = await run_in_threadpool(
            svc.get_preview_file, document_id, section_index
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Preview not available for this section.",
        ) from exc
    return FileResponse(
        path=path,
        media_type=media_type,
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.get("/documents/{document_id}/file")
async def get_original_document_file(
    document_id: str,
    request: Request,
    index: int = Query(default=1, ge=1, le=20),
) -> FileResponse:
    svc = _doc_svc(request)
    try:
        path, media_type, display_name = await run_in_threadpool(
            svc.get_original_file, document_id, index
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Original file not found or expired.",
        ) from exc
    return FileResponse(
        path=path,
        media_type=media_type,
        filename=display_name,
        headers={"X-Content-Type-Options": "nosniff"},
    )
