"""Phases 2A, 2B, 2F, 3A, 4: Resume cleaning, PII anonymization, integration & normalization."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import ftfy
import pandas as pd
from bs4 import BeautifulSoup

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(r"(?:https?://\S+|www\.\S+|linkedin\.com/\S+|github\.com/\S+)", re.IGNORECASE)
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s\-\.]?)?(?:\(?\d{1,4}\)?[\s\-\.])(?:\d{2,4}[\s\-\.]){1,3}\d{2,4}(?!\d)"
)
LABELED_NAME_RE = re.compile(r"(?im)^(?:name|full\s*name|candidate\s*name)\s*:\s*[^\n]+")
LABELED_ADDR_RE = re.compile(r"(?im)^(?:address|location|residence)\s*:\s*[^\n]+")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def clean_text_preserve_tech(text: str) -> str:
    """Repair encoding, strip control chars, and normalize whitespace without losing tech tokens."""
    if not isinstance(text, str):
        return ""
    text = ftfy.fix_text(text)
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = CONTROL_CHARS_RE.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse horizontal spaces/tabs per line, preserve line breaks
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    # Collapse 3+ consecutive blank lines into max 2
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return cleaned


def extract_html_text(html: str) -> str:
    """Fallback HTML text extraction using BeautifulSoup when plain text is missing."""
    if not isinstance(html, str) or not html.strip():
        return ""
    soup = BeautifulSoup(html, "html.parser")
    return clean_text_preserve_tech(soup.get_text("\n", strip=True))


def normalize_category(cat: str) -> str:
    """Standardize category labels to UPPER_SNAKE_CASE."""
    if not isinstance(cat, str):
        return "UNKNOWN"
    s = ftfy.fix_text(cat).strip().upper()
    s = re.sub(r"[\s\-]+", "_", s)
    s = re.sub(r"[^A-Z0-9_]", "", s)
    return s or "UNKNOWN"


def anonymize_resume_text(text: str) -> tuple[str, dict[str, int]]:
    """Mask emails, URLs, phones, and labeled name/address lines."""
    counts = {
        "emails_masked": len(EMAIL_RE.findall(text)),
        "urls_masked": len(URL_RE.findall(text)),
        "phones_masked": len(PHONE_RE.findall(text)),
        "labeled_names_masked": len(LABELED_NAME_RE.findall(text)),
        "labeled_addresses_masked": len(LABELED_ADDR_RE.findall(text)),
    }
    out = EMAIL_RE.sub("[EMAIL]", text)
    out = URL_RE.sub("[URL]", out)
    out = PHONE_RE.sub("[PHONE]", out)
    out = LABELED_NAME_RE.sub("Name: [NAME]", out)
    out = LABELED_ADDR_RE.sub("Address: [ADDRESS]", out)
    return out, counts


def _process_resume_csv(path: Path, min_length: int = 50) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = pd.read_csv(path, encoding="utf-8")
    initial_rows = len(df)

    texts = []
    recovered_from_html = 0
    for _, row in df.iterrows():
        txt = clean_text_preserve_tech(str(row["Resume_str"]) if pd.notna(row["Resume_str"]) else "")
        if len(txt) < min_length and pd.notna(row.get("Resume_html")):
            html_txt = extract_html_text(str(row["Resume_html"]))
            if len(html_txt) >= min_length:
                txt = html_txt
                recovered_from_html += 1
        texts.append(txt)

    out = pd.DataFrame(
        {
            "source_id": df["ID"].astype(str),
            "source_dataset": "Resume.csv",
            "resume_text": texts,
            "category": df["Category"].astype(str).map(normalize_category),
        }
    )

    short_mask = out["resume_text"].str.len() < min_length
    dropped_short = int(short_mask.sum())
    out = out[~short_mask].copy()

    before_dedup = len(out)
    out = out.drop_duplicates(subset=["resume_text"], keep="first").reset_index(drop=True)
    dropped_dups = before_dedup - len(out)

    stats = {
        "source": "Resume.csv",
        "initial_rows": initial_rows,
        "recovered_from_html": recovered_from_html,
        "dropped_empty_or_short": dropped_short,
        "dropped_duplicates": dropped_dups,
        "rows_after_clean": len(out),
    }
    return out, stats


def _process_updated_resumes(path: Path, min_length: int = 50) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = pd.read_csv(path, encoding="utf-8")
    initial_rows = len(df)

    out = pd.DataFrame(
        {
            "source_id": [f"upd_{i}" for i in range(len(df))],
            "source_dataset": "UpdatedResumeDataSet.txt",
            "resume_text": df["Resume"].astype(str).map(clean_text_preserve_tech),
            "category": df["Category"].astype(str).map(normalize_category),
        }
    )

    short_mask = out["resume_text"].str.len() < min_length
    dropped_short = int(short_mask.sum())
    out = out[~short_mask].copy()

    before_dedup = len(out)
    out = out.drop_duplicates(subset=["resume_text"], keep="first").reset_index(drop=True)
    dropped_dups = before_dedup - len(out)

    stats = {
        "source": "UpdatedResumeDataSet.txt",
        "initial_rows": initial_rows,
        "dropped_empty_or_short": dropped_short,
        "dropped_duplicates": dropped_dups,
        "rows_after_clean": len(out),
    }
    return out, stats


def run_clean_resumes(root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean, anonymize, integrate, and normalize both resume datasets."""
    raw_dir = root / "data" / "raw" / "resumes"
    out_path = root / "data" / "processed" / "resumes" / "resumes_clean.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df1, stats1 = _process_resume_csv(raw_dir / "Resume.csv")
    df2, stats2 = _process_updated_resumes(raw_dir / "UpdatedResumeDataSet.txt")

    combined = pd.concat([df1, df2], ignore_index=True)
    before_cross_dedup = len(combined)
    combined = combined.drop_duplicates(subset=["resume_text"], keep="first").reset_index(drop=True)
    cross_dups_removed = before_cross_dedup - len(combined)

    # Phase 2F: PII Anonymization
    anon_totals = {
        "emails_masked": 0,
        "urls_masked": 0,
        "phones_masked": 0,
        "labeled_names_masked": 0,
        "labeled_addresses_masked": 0,
    }
    anon_texts = []
    for txt in combined["resume_text"]:
        masked, counts = anonymize_resume_text(txt)
        anon_texts.append(masked)
        for k, v in counts.items():
            anon_totals[k] += v
    combined["resume_text"] = anon_texts

    # Post-anonymization residual checks
    residual_emails = int(combined["resume_text"].str.contains(EMAIL_RE, na=False).sum())
    residual_urls = int(combined["resume_text"].str.contains(URL_RE, na=False).sum())
    residual_phones = int(combined["resume_text"].str.contains(PHONE_RE, na=False).sum())

    # Assign stable technical candidate_id
    combined.insert(0, "candidate_id", [f"cand_{i + 1:05d}" for i in range(len(combined))])
    combined = combined[["candidate_id", "source_id", "source_dataset", "resume_text", "category"]]

    combined.to_csv(out_path, index=False, encoding="utf-8")

    summary = {
        "output_path": str(out_path),
        "sources": [stats1, stats2],
        "cross_dataset_duplicates_removed": cross_dups_removed,
        "final_rows": int(len(combined)),
        "final_categories": int(combined["category"].nunique()),
        "anonymization_masked_counts": anon_totals,
        "post_anonymization_residual": {
            "emails": residual_emails,
            "urls": residual_urls,
            "phones": residual_phones,
        },
        "anonymization_limitation": (
            "Regex-based anonymization masks emails, URLs, phone numbers, and labeled "
            "Name/Address lines, but cannot guarantee 100% removal of unstructured person "
            "names or street addresses in free text. Manual/NER review is required before external sharing."
        ),
    }
    return combined, summary
