"""Unified local document extractor: PDF (text & scanned), DOCX, TXT, and Images.

Security & privacy guarantees:
- 100% local execution (no external cloud API).
- Validates file extension AND binary magic signature.
- Rejects legacy binary `.doc` and macro-enabled `.docm` explicitly (zero macro execution).
- Enforces file size and page count caps.
- Processes all files in memory (zero temporary files left on disk).
- Sanitizes embedded prompt injections before returning preview text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import os
from pathlib import Path
from time import perf_counter
from typing import Any
import zipfile

from pydantic import BaseModel, ConfigDict

from src.assistant.documents.context_manager import (
    DocumentType,
    estimate_tokens,
    sanitize_document_text,
)
from src.assistant.vision import (
    ImageValidationError,
    LocalImageOCR,
    OCREngineUnavailableError,
)


ALLOWED_DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg", ".webp"}
REJECTED_LEGACY_EXTENSIONS = {".doc": "Format .doc (Word binaire 97-2003) non supporté localement. Veuillez enregistrer le fichier en .docx ou .pdf.", ".docm": "Format .docm contenant des macros interdit pour des raisons de sécurité. Veuillez convertir en .docx ou .pdf."}


class DocumentValidationError(ValueError):
    """Raised when an uploaded document fails format, signature, size, or page limits."""


class DocumentEngineUnavailableError(RuntimeError):
    """Raised when a required local extraction engine is unavailable."""


@dataclass(frozen=True)
class DocumentExtractorConfig:
    max_file_bytes: int = field(
        default_factory=lambda: int(os.getenv("DOC_MAX_BYTES", str(10 * 1024 * 1024)))
    )
    max_pdf_pages: int = field(
        default_factory=lambda: int(os.getenv("DOC_MAX_PDF_PAGES", "20"))
    )
    max_extracted_chars: int = field(
        default_factory=lambda: int(os.getenv("DOC_MAX_EXTRACTED_CHARS", "60000"))
    )
    scanned_page_min_chars: int = 30
    max_ocr_pages: int = 5


class DocumentExtractionResult(BaseModel):
    """Structured extraction output returned for recruiter preview & confirmation."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    document_type: DocumentType
    extracted_text: str
    sanitized_text: str
    page_count: int = 1
    ocr_pages_count: int = 0
    table_count: int = 0
    size_bytes: int
    char_count: int
    estimated_tokens: int
    latency_seconds: float
    extraction_method: str
    injection_patterns_sanitized: int = 0
    warnings: list[str] = []
    requires_confirmation: bool = True


def _validate_extension_and_signature(data: bytes, filename: str) -> str:
    if not data:
        raise DocumentValidationError("Le fichier est vide.")

    ext = Path(filename or "").suffix.lower()
    if ext in REJECTED_LEGACY_EXTENSIONS:
        raise DocumentValidationError(REJECTED_LEGACY_EXTENSIONS[ext])
    if ext not in ALLOWED_DOCUMENT_EXTENSIONS:
        raise DocumentValidationError(
            f"Format '{ext}' non supporté. Formats autorisés : {sorted(ALLOWED_DOCUMENT_EXTENSIONS)}."
        )

    if ext == ".pdf":
        if not data[:5] == b"%PDF-":
            raise DocumentValidationError("Signature binaire invalide pour un fichier PDF.")
    elif ext == ".docx":
        if not data[:4] in {b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"}:
            raise DocumentValidationError("Signature binaire invalide pour un fichier DOCX.")
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                names = set(zf.namelist())
                if "word/document.xml" not in names:
                    raise DocumentValidationError("Archive DOCX invalide (word/document.xml absent).")
                if any(n.lower().endswith("vbaproject.bin") for n in names):
                    raise DocumentValidationError("Document DOCX contenant des macros VBA interdit.")
        except zipfile.BadZipFile as exc:
            raise DocumentValidationError("Fichier DOCX corrompu ou invalide.") from exc
    elif ext == ".txt":
        # Reject clearly binary payloads disguised as .txt
        if b"\x00" in data[:1024]:
            raise DocumentValidationError("Fichier TXT invalide (données binaires détectées).")
    elif ext == ".png":
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            raise DocumentValidationError("Signature binaire PNG invalide.")
    elif ext in {".jpg", ".jpeg"}:
        if data[:3] != b"\xff\xd8\xff":
            raise DocumentValidationError("Signature binaire JPEG invalide.")
    elif ext == ".webp":
        if not (len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"):
            raise DocumentValidationError("Signature binaire WEBP invalide.")

    return ext


class LocalDocumentExtractor:
    """In-memory extractor supporting PDF (text + scanned OCR), DOCX, TXT, and images."""

    def __init__(
        self,
        config: DocumentExtractorConfig | None = None,
        image_ocr: LocalImageOCR | None = None,
    ) -> None:
        self.config = config or DocumentExtractorConfig()
        self.image_ocr = image_ocr or LocalImageOCR()

    def extract_bytes(
        self,
        data: bytes,
        filename: str = "document.pdf",
    ) -> DocumentExtractionResult:
        if len(data) > self.config.max_file_bytes:
            raise DocumentValidationError(
                f"Le fichier dépasse la taille maximale autorisée ({self.config.max_file_bytes} octets)."
            )

        ext = _validate_extension_and_signature(data, filename)
        start = perf_counter()
        warnings: list[str] = []
        ocr_pages = 0
        table_count = 0
        page_count = 1
        doc_type: DocumentType
        method: str

        if ext == ".txt":
            raw_text = self._extract_txt(data)
            doc_type = "txt"
            method = "text-utf8"
        elif ext == ".docx":
            raw_text, table_count = self._extract_docx(data)
            doc_type = "docx"
            method = "python-docx"
        elif ext == ".pdf":
            raw_text, page_count, ocr_pages, doc_type, method, pdf_warnings = (
                self._extract_pdf(data)
            )
            warnings.extend(pdf_warnings)
        else:
            try:
                ocr_res = self.image_ocr.extract_bytes(data=data, filename=filename)
            except ImageValidationError as exc:
                raise DocumentValidationError(str(exc)) from exc
            except OCREngineUnavailableError as exc:
                raise DocumentEngineUnavailableError(str(exc)) from exc
            raw_text = ocr_res.extracted_text
            doc_type = "image"
            method = f"{ocr_res.engine_name}:{ocr_res.languages_used}"
            ocr_pages = 1

        sanitized, redacted = sanitize_document_text(raw_text)
        if len(sanitized) > self.config.max_extracted_chars:
            sanitized = sanitized[: self.config.max_extracted_chars - 3] + "..."
            warnings.append(
                f"Texte tronqué à {self.config.max_extracted_chars} caractères pour protéger la mémoire."
            )

        latency = round(perf_counter() - start, 3)
        return DocumentExtractionResult(
            filename=Path(filename or "document").name,
            document_type=doc_type,
            extracted_text=raw_text.strip()[: self.config.max_extracted_chars],
            sanitized_text=sanitized,
            page_count=page_count,
            ocr_pages_count=ocr_pages,
            table_count=table_count,
            size_bytes=len(data),
            char_count=len(sanitized),
            estimated_tokens=estimate_tokens(sanitized),
            latency_seconds=latency,
            extraction_method=method,
            injection_patterns_sanitized=redacted,
            warnings=warnings,
            requires_confirmation=True,
        )

    def _extract_txt(self, data: bytes) -> str:
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise DocumentValidationError("Impossible de décoder le fichier texte.")

    def _extract_docx(self, data: bytes) -> tuple[str, int]:
        try:
            import docx
        except ImportError as exc:
            raise DocumentEngineUnavailableError(
                "python-docx n'est pas installé dans l'environnement Python."
            ) from exc

        try:
            document = docx.Document(io.BytesIO(data))
        except Exception as exc:
            raise DocumentValidationError(f"Fichier DOCX illisible : {exc}") from exc

        parts: list[str] = []
        for para in document.paragraphs:
            text = (para.text or "").strip()
            if text:
                parts.append(text)

        table_count = 0
        for table in document.tables:
            table_count += 1
            rows_text: list[str] = []
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    rows_text.append(" | ".join(cells))
            if rows_text:
                parts.append(f"[Tableau {table_count}]\n" + "\n".join(rows_text))

        return "\n\n".join(parts), table_count

    def _extract_pdf(
        self, data: bytes
    ) -> tuple[str, int, int, DocumentType, str, list[str]]:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise DocumentEngineUnavailableError(
                "pypdf n'est pas installé dans l'environnement Python."
            ) from exc

        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise DocumentValidationError(
                    "Le PDF est protégé par mot de passe et ne peut pas être lu."
                )
        except DocumentValidationError:
            raise
        except Exception as exc:
            raise DocumentValidationError(f"Fichier PDF corrompu ou illisible : {exc}") from exc

        total_pages = len(reader.pages)
        if total_pages == 0:
            raise DocumentValidationError("Le PDF ne contient aucune page.")
        if total_pages > self.config.max_pdf_pages:
            raise DocumentValidationError(
                f"Le PDF contient {total_pages} pages (maximum autorisé : {self.config.max_pdf_pages})."
            )

        page_blocks: list[str] = []
        ocr_pages = 0
        warnings: list[str] = []

        for idx, page in enumerate(reader.pages, start=1):
            text = ""
            try:
                text = (page.extract_text() or "").strip()
            except Exception:
                text = ""

            if len(text) >= self.config.scanned_page_min_chars:
                page_blocks.append(f"[Page {idx}]\n{text}")
                continue

            # Page has little/no text -> attempt OCR on embedded page images
            if ocr_pages < self.config.max_ocr_pages:
                ocr_texts: list[str] = []
                try:
                    images = list(getattr(page, "images", []) or [])
                except Exception:
                    images = []
                for img_file in images[:3]:
                    img_name = getattr(img_file, "name", "page.png") or "page.png"
                    img_ext = Path(img_name).suffix.lower()
                    if img_ext not in {".png", ".jpg", ".jpeg", ".webp"}:
                        img_name = "page.png"
                    img_bytes = getattr(img_file, "data", b"") or b""
                    if not img_bytes:
                        continue
                    try:
                        ocr_res = self.image_ocr.extract_bytes(
                            data=img_bytes, filename=img_name
                        )
                        if ocr_res.extracted_text.strip():
                            ocr_texts.append(ocr_res.extracted_text.strip())
                    except Exception:
                        continue

                if ocr_texts:
                    ocr_pages += 1
                    merged = "\n".join(ocr_texts)
                    page_blocks.append(f"[Page {idx} — OCR]\n{merged}")
                    continue

            if text:
                page_blocks.append(f"[Page {idx}]\n{text}")
            else:
                warnings.append(f"Page {idx} sans texte extractible (image non reconnue ou page vide).")

        if ocr_pages > 0 and ocr_pages == total_pages:
            doc_type: DocumentType = "pdf_scanned"
            method = "pypdf+tesseract-ocr"
        elif ocr_pages > 0:
            doc_type = "pdf_scanned"
            method = "pypdf+hybrid-ocr"
        else:
            doc_type = "pdf"
            method = "pypdf"

        return "\n\n".join(page_blocks), total_pages, ocr_pages, doc_type, method, warnings
