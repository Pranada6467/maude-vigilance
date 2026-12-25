"""Work out who reported a device, and who probably holds its clearance, from several fields.

These are two questions. The *reporting manufacturer* is the firm that filed the report. The
*clearance holder* is the applicant of the 510(k), which may since have been bought or may only
supply the firm that files. With a valid clearance number the holder is a fact. This module serves
the reports without one.

`linkage.json` holds what the lookups need. `scripts/fit_linkage.py` fits it from public FDA reports
received in 2019-2022, never from the reports it is scored on. docs/BENCHMARK.md has the scores.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, NamedTuple

from revamp.ingest.entity_resolution import canonicalize_oem_name

TABLE_PATH = Path(__file__).with_name("linkage.json")
# A site or brand speaks for a report only if it was seen this often.
MIN_REPORTS = 3
# A site names a manufacturer only if most of its reports do.
SITE_SHARE = 0.8
# One in ten may differ before a clearance holder is offered as a choice instead of an answer.
SURE_SHARE = 0.9
MAX_CANDIDATES = 3

_NOT_ALNUM = re.compile(r"[^A-Z0-9]+")
# A 510(k), PMA or De Novo number. Holders are only guessed for reports without one.
_PREMARKET_NUMBER = re.compile(r"(?:K|P|DEN)\d{6}(?:/S\d+)?", re.IGNORECASE)
_SITE = re.compile(r"0*(\d{5,10})-\d{4}-\d+")


class DeviceFields(NamedTuple):
    """The fields of a report that say who made the device. None of them is a clearance number."""

    manufacturer: str = ""
    report_number: str = ""
    product_code: str = ""
    brand: str = ""
    model: str = ""


@dataclass(frozen=True, slots=True)
class ReportingManufacturer:
    name: str
    basis: Literal["filed name", "reporting site", "unconfirmed"]


@dataclass(frozen=True, slots=True)
class HolderCandidate:
    name: str
    share: float


@dataclass(frozen=True, slots=True)
class ClearanceHolder:
    """`candidates` are ranked. `sure` is False when they are a choice and not an answer."""

    candidates: tuple[HolderCandidate, ...]
    basis: str
    sure: bool


def reporting_site(report_number: str) -> str:
    """Return the FDA registration number that a manufacturer's report number starts with."""
    found = _SITE.fullmatch(report_number.strip())
    return found[1] if found else ""


def _key(*parts: str) -> str:
    cleaned = [_NOT_ALNUM.sub(" ", part.upper()).strip() for part in parts]
    return "|".join(cleaned) if all(cleaned) else ""


def _holder_keys(fields: DeviceFields) -> dict[str, str]:
    """Lookup keys from the most to the least specific."""
    code = fields.product_code
    return {
        "brand": _key(fields.brand, code),
        "model": _key(fields.model, code),
        "site": _key(reporting_site(fields.report_number), code),
        "name": _key(canonicalize_oem_name(fields.manufacturer), code),
    }


class ManufacturerLinker:
    def __init__(self, table: Mapping[str, Any]) -> None:
        self.firms = frozenset(table["firms"])
        self.sites: Mapping[str, str] = table["sites"]
        self.holders: Mapping[str, Mapping[str, list[list[Any]]]] = table["holders"]

    def reporting(self, manufacturer: str, report_number: str) -> ReportingManufacturer:
        """Trust a filed name that belongs to a known firm, then the site, and otherwise say so."""
        name = canonicalize_oem_name(manufacturer)
        if name in self.firms:
            return ReportingManufacturer(name, "filed name")
        if site_name := self.sites.get(reporting_site(report_number)):
            return ReportingManufacturer(site_name, "reporting site")
        return ReportingManufacturer(name, "unconfirmed")

    def clearance_holder(self, fields: DeviceFields) -> ClearanceHolder:
        """Rank the firms whose clearances similar reports cite."""
        for basis, key in _holder_keys(fields).items():
            if ranked := self.holders.get(basis, {}).get(key):
                candidates = tuple(HolderCandidate(name, share) for name, share in ranked)
                return ClearanceHolder(candidates, basis, candidates[0].share >= SURE_SHARE)
        reporter = self.reporting(fields.manufacturer, fields.report_number)
        if reporter.basis == "unconfirmed":
            return ClearanceHolder((), "", False)
        return ClearanceHolder((HolderCandidate(reporter.name, 0.0),), "reporter", False)

    def describe(self, fields: DeviceFields, *, cited_number: str, canonical_oem: str) -> str:
        """Say in words what a reader could otherwise get wrong, or '' when nothing is unclear."""
        reporter = self.reporting(fields.manufacturer, fields.report_number)
        filed = fields.manufacturer.strip()
        who = f"Reported by {reporter.name}."
        if reporter.basis == "reporting site":
            wrote = f"the name was filed as “{filed}”" if filed else "no name was filed"
            who = f"Reported by {reporter.name}, judging by its reporting site; {wrote}."
        if _PREMARKET_NUMBER.fullmatch(cited_number.strip()):
            if not reporter.name or reporter.name == canonical_oem:
                return ""
            if reporter.basis == "unconfirmed":
                who = f"Filed as “{filed}”."
            return f"{who} The clearance was granted to {canonical_oem}."
        notes = ["No valid clearance number."]
        if reporter.basis == "reporting site":
            notes.append(who)
        elif reporter.basis == "unconfirmed":
            notes.append("The manufacturer could not be confirmed.")
        holder = self.clearance_holder(fields)
        if holder.candidates and holder.sure:
            notes.append(f"Similar reports cite clearances granted to {holder.candidates[0].name}.")
        elif holder.candidates:
            names = " or ".join(candidate.name for candidate in holder.candidates)
            notes.append(f"The clearance holder is uncertain: possibly {names}.")
        return " ".join(notes)


def fit_table(
    rows: Iterable[tuple[DeviceFields, str]], firms: Collection[str]
) -> dict[str, Any]:
    """Count, over `(fields, holder or "")` rows, which names go with each site, brand and model.

    `firms` are the canonical names of known manufacturers. Other filed names, such as a city, are
    never learned as the name of a site.
    """
    names_by_site: dict[str, Counter[str]] = defaultdict(Counter)
    holders: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    for fields, holder in rows:
        site = reporting_site(fields.report_number)
        name = canonicalize_oem_name(fields.manufacturer)
        if site and name in firms:
            names_by_site[site][name] += 1
        if holder:
            for basis, key in _holder_keys(fields).items():
                if key:
                    holders[basis][key][holder] += 1
    sites = {}
    for site, names in names_by_site.items():
        name, count = names.most_common(1)[0]
        if count >= MIN_REPORTS and count >= SITE_SHARE * names.total():
            sites[site] = name
    return {
        "firms": sorted(firms),
        "sites": dict(sorted(sites.items())),
        "holders": {
            basis: {
                key: [
                    [name, round(count / counts.total(), 3)]
                    for name, count in counts.most_common(MAX_CANDIDATES)
                ]
                for key, counts in sorted(by_key.items())
                if counts.total() >= MIN_REPORTS
            }
            for basis, by_key in holders.items()
        },
    }


@lru_cache(maxsize=1)
def get_linker() -> ManufacturerLinker:
    return ManufacturerLinker(json.loads(TABLE_PATH.read_text(encoding="utf-8")))
