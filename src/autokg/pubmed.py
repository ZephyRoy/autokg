from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import Any

from Bio import Entrez

from autokg.config import validate_pubmed_email
from autokg.models import Paper


def _stringify(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _extract_abstract(article_data: dict[str, Any]) -> str:
    abstract = article_data.get("Abstract", {})
    parts = abstract.get("AbstractText", []) if isinstance(abstract, dict) else []
    return " ".join(_stringify(part) for part in parts if _stringify(part))


def _extract_year(article_data: dict[str, Any]) -> int | None:
    journal = article_data.get("Journal", {})
    issue = journal.get("JournalIssue", {}) if isinstance(journal, dict) else {}
    pub_date = issue.get("PubDate", {}) if isinstance(issue, dict) else {}
    year = pub_date.get("Year") if isinstance(pub_date, dict) else None
    if year and str(year).isdigit():
        return int(year)
    return None


def _extract_authors(article_data: dict[str, Any]) -> list[str]:
    authors: list[str] = []
    for item in article_data.get("AuthorList", []) or []:
        if "CollectiveName" in item:
            authors.append(_stringify(item["CollectiveName"]))
        else:
            fore = _stringify(item.get("ForeName"))
            last = _stringify(item.get("LastName"))
            name = " ".join(part for part in [fore, last] if part)
            if name:
                authors.append(name)
    return authors


def _extract_doi(article_data: dict[str, Any]) -> str | None:
    for value in article_data.get("ELocationID", []) or []:
        text = _stringify(value)
        if text.startswith("10."):
            return text
    return None


def _extract_mesh(citation: dict[str, Any]) -> list[str]:
    terms: list[str] = []
    for heading in citation.get("MeshHeadingList", []) or []:
        descriptor = heading.get("DescriptorName")
        text = _stringify(descriptor)
        if text:
            terms.append(text)
    return terms


def article_to_paper(article: dict[str, Any], source_query: str) -> Paper:
    citation = article.get("MedlineCitation", {})
    article_data = citation.get("Article", {})
    journal = article_data.get("Journal", {}) if isinstance(article_data, dict) else {}
    return Paper(
        pmid=_stringify(citation.get("PMID")),
        title=_stringify(article_data.get("ArticleTitle")),
        abstract=_extract_abstract(article_data),
        journal=_stringify(journal.get("Title")) if isinstance(journal, dict) else None,
        publication_year=_extract_year(article_data),
        authors=_extract_authors(article_data),
        doi=_extract_doi(article_data),
        mesh_terms=_extract_mesh(citation),
        source_query=source_query,
    )


class PubMedClient:
    def __init__(
        self,
        email: str | None,
        tool: str = "autokg",
        api_key: str | None = None,
        sleep_seconds: float | None = None,
        max_retries: int = 2,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        Entrez.email = email
        Entrez.tool = tool
        Entrez.api_key = api_key
        self.api_key = api_key
        self.sleep_seconds = sleep_seconds if sleep_seconds is not None else (0.11 if api_key else 0.34)
        self.max_retries = max_retries

    def _entrez_call(self, call: Callable[..., Any], **kwargs: Any) -> Any:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                if self.sleep_seconds > 0:
                    time.sleep(self.sleep_seconds)
                return call(**kwargs)
            except Exception as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
                time.sleep(min(2**attempt, 8) * 0.25)
        if last_error is not None:
            raise last_error
        raise RuntimeError("Entrez call failed")

    def search(self, query: str, max_results: int) -> list[str]:
        with self._entrez_call(
            Entrez.esearch,
            db="pubmed",
            term=query,
            retmax=max_results,
            sort="relevance",
        ) as handle:
            record = Entrez.read(handle)
        return [str(pmid) for pmid in record.get("IdList", [])]

    def fetch(self, pmids: Iterable[str], source_query: str) -> list[Paper]:
        pmid_list = list(pmids)
        if not pmid_list:
            return []
        with self._entrez_call(
            Entrez.efetch,
            db="pubmed",
            id=",".join(pmid_list),
            retmode="xml",
        ) as handle:
            record = Entrez.read(handle)
        return [article_to_paper(article, source_query) for article in record.get("PubmedArticle", [])]
