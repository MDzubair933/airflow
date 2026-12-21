# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""
SEC EDGAR as a source of documents: which filings to fetch, and how EDGAR's fields fill their metadata.

Nothing here is specific to one form type: an :class:`EdgarSource` says which forms to fetch and
how EDGAR's fields fill each filing's metadata, and :data:`FORM_10K` is the one the 10-K examples
use. Each filing is saved as a file for ``DocumentLoaderOperator`` to parse, and its documents are
checked against a document spec afterwards, which describes the document, not where it comes
from. The 10-K examples import this module, which has no Dag, and pass it the ``User-Agent`` for
SEC's requests: SEC requires a contact name and email on every EDGAR request.
"""

from __future__ import annotations

import json
import logging
import urllib.request
import uuid
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel

from airflow.providers.common.ai.document_spec import Fact
from airflow.providers.common.compat.sdk import AirflowFailException, ObjectStoragePath

log = logging.getLogger(__name__)


class EdgarSource(BaseModel, extra="forbid", frozen=True):
    """Which SEC EDGAR filings to fetch, and how EDGAR's fields fill each filing's metadata."""

    # Form types to fetch, such as "10-K"; a company's latest filings of any of them are taken.
    forms: list[str]
    # Metadata key: field in EDGAR's list of a company's filings, such as "reportDate".
    metadata: dict[str, str] = {}


# The 10-K examples' source: each company's latest 10-Ks, with the fields the 10-K spec asks for.
# Every filing also gets its company's CIK, ticker and name, and ``fiscal_year_end``, the month and
# day the company's fiscal year ends, such as "0927".
FORM_10K = EdgarSource(
    forms=["10-K"],
    metadata={
        "form_type": "form",
        "fiscal_period_end": "reportDate",
        "filing_date": "filingDate",
        "accession_number": "accessionNumber",
    },
)


def _edgar_get_json(url: str, user_agent: str) -> Any:
    """GET a JSON endpoint from SEC EDGAR (public, no auth)."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": user_agent, "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def _edgar_get_bytes(url: str, user_agent: str) -> bytes:
    """GET a document from SEC EDGAR, such as a filing's HTML, whole."""
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _resolve_ticker(ticker: str, user_agent: str) -> tuple[int, str]:
    """Look up a company's CIK number and name from its stock ticker.

    Returns (cik, company_name).
    """
    data = _edgar_get_json("https://www.sec.gov/files/company_tickers.json", user_agent)
    for entry in data.values():
        if entry["ticker"].upper() == ticker.upper():
            return int(entry["cik_str"]), entry["title"]
    raise ValueError(f"Ticker {ticker!r} not found in SEC EDGAR. Check the ticker symbol and try again.")


def _find_filings(cik: int, source: EdgarSource, user_agent: str, count: int) -> list[dict[str, Any]]:
    """
    Find a company's latest ``count`` filings of the forms the source names, newest first.

    Returns each filing's URL, accession number, document name and form, and the metadata the
    source maps from EDGAR's fields. Only EDGAR's list of recent filings is read: at least the
    last year's, or the last 1,000, so it can hold fewer than ``count``.
    """
    padded = f"{cik:010d}"
    submissions = _edgar_get_json(f"https://data.sec.gov/submissions/CIK{padded}.json", user_agent)
    recent = submissions["filings"]["recent"]
    company = {"fiscal_year_end": submissions["fiscalYearEnd"]} if submissions.get("fiscalYearEnd") else {}
    filings = []
    for i, form in enumerate(recent["form"]):
        if form not in source.forms:
            continue
        accession = recent["accessionNumber"][i].replace("-", "")
        primary_doc = recent["primaryDocument"][i]
        filings.append(
            {
                "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{primary_doc}",
                "accession": accession,
                "file_name": primary_doc,
                "form": form,
                "metadata": {**company, **{key: recent[field][i] for key, field in source.metadata.items()}},
            }
        )
        if len(filings) == count:
            return filings
    if not filings:
        raise ValueError(f"No {' or '.join(source.forms)} filing found for CIK {padded}")
    log.warning(
        "Found %d %s filings for CIK %s in EDGAR's recent filings, fewer than the %d asked for",
        len(filings),
        " or ".join(source.forms),
        padded,
        count,
    )
    return filings


def download_filing(ticker: str, folder: str, source: EdgarSource, user_agent: str) -> dict[str, Any]:
    """
    Save a company's latest filing of the forms ``source`` names under ``folder``, unless it is there.

    Each filing has a path of its own, ``<cik>/<accession number>/<document>``, so a filing saved by
    an earlier run is not downloaded again. ``user_agent`` is sent with every request to SEC, and
    must give a name and contact email. Returns the loader's arguments for the filing: the file,
    and the metadata ``source`` maps from EDGAR's fields.
    """
    return download_recent_filings(ticker, folder, source, user_agent, count=1)[0]


def download_recent_filings(
    ticker: str, folder: str, source: EdgarSource, user_agent: str, count: int
) -> list[dict[str, Any]]:
    """
    Save a company's latest ``count`` filings of the forms ``source`` names, newest first.

    Like :func:`download_filing`, for each of the filings: each is saved under its own path,
    once, and the loader's arguments are returned for each. A company with fewer such filings in
    EDGAR's recent filings gets the ones it has, and a warning in the log.
    """
    if count < 1:
        # A setting to fix, which a retry would read the same way.
        raise AirflowFailException(f"count must be at least 1, got {count}")
    cik, company_name = _resolve_ticker(ticker, user_agent)
    return [
        _save_filing(cik, ticker, company_name, filing, folder, user_agent)
        for filing in _find_filings(cik, source, user_agent, count)
    ]


def _save_filing(
    cik: int, ticker: str, company_name: str, filing: dict[str, Any], folder: str, user_agent: str
) -> dict[str, Any]:
    """Save one filing under ``<cik>/<accession number>/<document>``, unless it is there."""
    path = ObjectStoragePath(folder) / str(cik) / filing["accession"] / filing["file_name"]
    if not path.exists():
        content = _edgar_get_bytes(filing["url"], user_agent)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Written under a name of its own and then moved into place, so a task killed while
        # writing, or a full disk, never leaves a partial file that a later run takes as saved.
        partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}.part")
        partial.write_bytes(content)
        partial.move(path)
    return {
        "source_path": str(path),
        "metadata_fields": {
            "cik": f"{cik:010d}",
            "ticker": ticker,
            "company": company_name,
            **filing["metadata"],
        },
    }


def filing_facts(filings: Iterable[dict[str, Any]], user_agent: str) -> dict[str, list[Fact]]:
    """
    Fetch the numbers each filing reported, from SEC's company facts: one request per company.

    ``filings`` are the filings' metadata, each with its ``cik`` and ``accession_number``, as
    :func:`download_filing` gives them. Returns each filing's facts by its accession number: every
    value it reported, for its own period and for the periods it compares it with, so a spec picks
    the one that ends on the filing's period end.
    """
    accessions: dict[str, set[str]] = {}
    for metadata in filings:
        # A filing without these gets no facts, and the spec check says what it is missing.
        if metadata.get("cik") and metadata.get("accession_number"):
            accessions.setdefault(metadata["cik"], set()).add(metadata["accession_number"])
    facts: dict[str, list[Fact]] = {accession: [] for wanted in accessions.values() for accession in wanted}
    for cik, wanted in accessions.items():
        company = _edgar_get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", user_agent)
        for accession, fact in company_facts(company, wanted):
            facts[accession].append(fact)
    return facts


def company_facts(company: dict[str, Any], accessions: set[str]) -> Iterable[tuple[str, Fact]]:
    """Yield each value SEC's company facts list under one of ``accessions``, with its accession number."""
    for taxonomy, concepts in company.get("facts", {}).items():
        for name, concept in concepts.items():
            for unit, rows in concept.get("units", {}).items():
                for row in rows:
                    if row.get("accn") in accessions:
                        yield (
                            row["accn"],
                            Fact(
                                concept=f"{taxonomy}:{name}",
                                value=row["val"],
                                unit=unit,
                                start=row.get("start"),
                                end=row["end"],
                            ),
                        )
