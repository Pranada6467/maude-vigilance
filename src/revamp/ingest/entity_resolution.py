"""Deterministic zero-LLM OEM canonicalization and 510(k) K-number spine resolution."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from revamp.models import (
    DeviceEntityRecord,
    Fda510kRecord,
    MaudeEventRecord,
    OemAliasRecord,
)

# German / European transliterations applied before Unicode accent stripping
# so DRÄGERWERK -> DRAEGERWERK (not DRAGERWERK).
_TRANSLITERATIONS: dict[str, str] = {
    "Ä": "AE",
    "Ö": "OE",
    "Ü": "UE",
    "ä": "ae",
    "ö": "oe",
    "ü": "ue",
    "ß": "SS",
}

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_PUNCT_TO_SPACE_RE = re.compile(r"[^A-Z0-9\s]+")
_WHITESPACE_RE = re.compile(r"\s+")

# Strip trailing street addresses / PO boxes embedded in raw FDA firm fields
# e.g. "BAXTER 25212 W. IL. ROUTE 120 ROUND LAKE IL 60073" -> "BAXTER"
_STREET_ADDRESS_RE = re.compile(
    r"\s+(?:P\s*O\s*BOX\b.*|\d{2,6}\s+(?:[NESW]\s+)?(?:[A-Z]{2}\s+)?(?:ROUTE|RT|RD|ROAD|ST|STREET|AVE|AVENUE|BLVD|BOULEVARD|DR|DRIVE|LN|LANE|WAY|PKWY|PARKWAY|HWY|HIGHWAY|PLAZA|CIRCLE|CT|COURT|INDUSTRIAL|TECHNOLOGY|CORPORATE|BUSINESS)\b.*|\d{4,6}\s+[A-Z0-9].*)$"
)

# Common typos observed in live FDA MAUDE / 510(k) manufacturer strings
_TYPO_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bHAMILTON\s+MEDCIAL\b"), "HAMILTON MEDICAL"),
    (re.compile(r"\bMEDTRNOIC\b|\bMEDTONIC\b"), "MEDTRONIC"),
    (re.compile(r"\bCAREFUISON\b"), "CAREFUSION"),
    (re.compile(r"\bFRESENIUS\s+KABBI\b"), "FRESENIUS KABI"),
    (re.compile(r"\bSMITH\s+MEDICAL\b"), "SMITHS MEDICAL"),
    (re.compile(r"\bRESPIRONIC\b"), "RESPIRONICS"),
    (re.compile(r"\bDRAGERWERK\b"), "DRAEGERWERK"),
    (re.compile(r"\bDRAGER\b"), "DRAEGER"),
)

# Legal / corporate suffixes stripped iteratively from the right
_CORP_SUFFIX_RE = re.compile(
    r"(?:\s+(?:"
    r"INCORPORATED|INC|CORPORATION|CORP|LIMITED|LTD|LLC|LLP|LP|L\s+L\s+C|"
    r"GMBH\s+AND\s+CO\s+KG|GMBH|AG\s+AND\s+CO\s+KGAA|AG\s+AND\s+CO\s+KG|KGAA|KG|OHG|AG|SE|"
    r"S\s+A\s+S|SAS|S\s+A|SA|S\s+R\s+L|SRL|B\s+V|BV|N\s+V|NV|PLC|PTY|CO|COMPANY|"
    r"HOLDINGS|HOLDING|U\s+S\s+A|USA|NORTH\s+AMERICA|AMERICAS|AMERICA|INTERNATIONAL|INTL|GLOBAL"
    r"))+$"
)

# Deterministic MedTech M&A and corporate division parent mappings.
# Evaluated against the punctuation-normalized, suffix-stripped uppercase string.
_PARENT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Becton Dickinson (CareFusion / Alaris / Pyxis)
    (
        re.compile(
            r"\b(?:BECTON\s+DICKINSON|CAREFUSION|ALARIS|PYXIS|BD\s+MEDICAL|BD\s+ALARIS)\b|^BD$"
        ),
        "BECTON DICKINSON",
    ),
    # Philips (Respironics / Philips Healthcare / Philips Medical Systems)
    (
        re.compile(r"\b(?:RESPIRONICS|PHILIPS)\b"),
        "PHILIPS",
    ),
    # Smiths Medical (ASD / Deltec / Medex / CADD)
    (
        re.compile(r"\b(?:SMITHS\s+MEDICAL|DELTEC|MEDEX|LEVEL\s+1\s+TECHNOLOGIES)\b"),
        "SMITHS MEDICAL",
    ),
    # Ventec Life Systems / React Health
    (
        re.compile(r"\b(?:VENTEC\s+LIFE\s+SYSTEMS|VENTEC|REACT\s+HEALTH)\b"),
        "VENTEC LIFE SYSTEMS",
    ),
    # Eitan Medical (formerly Q Core Medical)
    (
        re.compile(r"\b(?:EITAN\s+MEDICAL|Q\s*CORE\s+MEDICAL)\b"),
        "EITAN MEDICAL",
    ),
    # Zyno Medical
    (
        re.compile(r"\bZYNO\s+MEDICAL\b|\bZYNO\b"),
        "ZYNO MEDICAL",
    ),
    # B. Braun
    (
        re.compile(r"\b(?:B\s+BRAUN|BRAUN\s+MELSUNGEN)\b"),
        "B BRAUN",
    ),
    # GE HealthCare (GE Medical Systems / OEC / Datex-Ohmeda)
    (
        re.compile(
            r"\b(?:GE\s+HEALTHCARE|GE\s+MEDICAL\s+SYSTEMS|GE\s+OEC|GENERAL\s+ELECTRIC|OEC\s+MEDICAL|DATEX\s+OHMEDA|OHMEDA)\b"
        ),
        "GE HEALTHCARE",
    ),
    # Siemens Healthineers (Siemens Medical Solutions / Siemens Healthcare)
    (
        re.compile(r"\bSIEMENS\b"),
        "SIEMENS HEALTHINEERS",
    ),
    # Draegerwerk / Draeger Medical
    (
        re.compile(r"\b(?:DRAEGERWERK|DRAEGER)\b"),
        "DRAEGERWERK",
    ),
    # Baxter (Baxter Healthcare / Sigma)
    (
        re.compile(r"\b(?:BAXTER|SIGMA\s+INTERNATIONAL)\b"),
        "BAXTER",
    ),
    # ICU Medical (Hospira / Plum / LifeCare)
    (
        re.compile(r"\b(?:ICU\s+MEDICAL|HOSPIRA)\b"),
        "ICU MEDICAL",
    ),
    # Fresenius Kabi (Fresenius Vial / Ivenix)
    (
        re.compile(r"\bFRESENIUS\b|\bIVENIX\b"),
        "FRESENIUS KABI",
    ),
    # Hamilton Medical
    (
        re.compile(r"\bHAMILTON\s+MEDICAL\b"),
        "HAMILTON MEDICAL",
    ),
    # Medtronic (Covidien / Puritan Bennett / Nellcor)
    (
        re.compile(r"\b(?:MEDTRONIC|COVIDIEN|PURITAN\s+BENNETT|NELLCOR)\b"),
        "MEDTRONIC",
    ),
    # Getinge / Maquet
    (
        re.compile(r"\b(?:GETINGE|MAQUET)\b"),
        "GETINGE",
    ),
    # ResMed
    (
        re.compile(r"\bRESMED\b"),
        "RESMED",
    ),
    # Canon Medical (formerly Toshiba Medical)
    (
        re.compile(r"\b(?:CANON\s+MEDICAL|TOSHIBA\s+MEDICAL)\b"),
        "CANON MEDICAL",
    ),
    # Shimadzu
    (
        re.compile(r"\bSHIMADZU\b"),
        "SHIMADZU",
    ),
    # Ziehm Imaging
    (
        re.compile(r"\bZIEHM\b"),
        "ZIEHM IMAGING",
    ),
    # Moog / Curlin
    (
        re.compile(r"\b(?:MOOG|CURLIN\s+MEDICAL)\b"),
        "MOOG",
    ),
    # Mindray
    (
        re.compile(r"\bMINDRAY\b"),
        "MINDRAY",
    ),
    # ZOLL Medical
    (
        re.compile(r"\bZOLL\b"),
        "ZOLL MEDICAL",
    ),
    # Terumo
    (
        re.compile(r"\bTERUMO\b"),
        "TERUMO",
    ),
)


def _fold_diacritics(text: str) -> str:
    for src, dst in _TRANSLITERATIONS.items():
        if src in text:
            text = text.replace(src, dst)
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_alias_key(raw_name: str) -> str:
    """Return lowercased, diacritic-folded, punctuation-normalized OEM alias key."""
    if not raw_name:
        return ""
    folded = _fold_diacritics(raw_name)
    return _NON_ALNUM_RE.sub(" ", folded.lower()).strip()


# Trailing "doing business as" / "formerly" / "a division of" text, after punctuation removal.
_QUALIFIER_TAIL_RE = re.compile(
    r"\s+(?:D\s+B\s+A|DBA|F\s+K\s+A|FKA|FORMERLY|AN?\s+(?:DIVISION|SUBSIDIARY)\s+OF)\b.*$"
)


def canonicalize_oem_name(raw_name: str) -> str:
    """Deterministically canonicalize a raw FDA manufacturer/applicant name without an LLM."""
    if not raw_name:
        return ""

    text = _fold_diacritics(raw_name).upper()
    text = text.replace("&", " AND ")
    text = _PUNCT_TO_SPACE_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if not text:
        return ""

    # Strip trailing street addresses / PO boxes before typo & suffix normalization
    text = _STREET_ADDRESS_RE.sub("", text).strip()

    # Singular and plural spellings of the same firm.
    text = re.sub(r"^NEWPORT MEDICAL INSTRUMENT\b", "NEWPORT MEDICAL INSTRUMENTS", text)

    # Apply deterministic spelling typo fixes
    for pattern, repl in _TYPO_REPLACEMENTS:
        text = pattern.sub(repl, text)
    text = _WHITESPACE_RE.sub(" ", text).strip()

    # Check M&A / division parent mappings before & after suffix stripping
    for pattern, canonical in _PARENT_RULES:
        if pattern.search(text):
            return canonical

    text = _QUALIFIER_TAIL_RE.sub("", text).strip() or text
    stripped = _CORP_SUFFIX_RE.sub("", text).strip()
    if stripped:
        text = stripped

    for pattern, canonical in _PARENT_RULES:
        if pattern.search(text):
            return canonical

    return text


@dataclass(frozen=True)
class OemResolutionResult:
    """Outcome of resolving a device's canonical OEM via the 510(k) K-number spine."""

    canonical_oem: str
    provenance: str
    confidence: float
    matched_k_number: str | None = None
    fda_applicant: str = ""
    alias_record: OemAliasRecord | None = None


def resolve_oem_for_event(
    pma_pmn_number: str,
    raw_manufacturer: str,
    k_lookup: Mapping[str, Fda510kRecord] | None = None,
) -> OemResolutionResult:
    """Resolve canonical OEM with explicit provenance.

    Primary path: exact `pma_pmn_number` -> `fda_510k_clearances.applicant` ->
    `canonicalize_oem_name(applicant)` (``provenance="fda_510k_k_number"``).
    Fallback path: `canonicalize_oem_name(raw_manufacturer)`
    (``provenance="normalized_manufacturer_name"``).
    """
    k_clean = pma_pmn_number.strip().upper()
    raw_clean = raw_manufacturer.strip()
    alias_norm = normalize_alias_key(raw_clean)

    if k_clean and k_lookup and k_clean in k_lookup:
        rec = k_lookup[k_clean]
        canonical = rec.canonical_oem or canonicalize_oem_name(rec.applicant)
        alias_rec = (
            OemAliasRecord(
                alias_norm=alias_norm,
                raw_name=raw_clean,
                canonical_oem=canonical,
                source="fda_510k_k_number",
                confidence=1.0,
            )
            if alias_norm and canonical
            else None
        )
        return OemResolutionResult(
            canonical_oem=canonical,
            provenance="fda_510k_k_number",
            confidence=1.0,
            matched_k_number=k_clean,
            fda_applicant=rec.applicant,
            alias_record=alias_rec,
        )

    canonical = canonicalize_oem_name(raw_clean)
    alias_rec = (
        OemAliasRecord(
            alias_norm=alias_norm,
            raw_name=raw_clean,
            canonical_oem=canonical,
            source="normalized_manufacturer_name",
            confidence=0.85,
        )
        if alias_norm and canonical
        else None
    )
    return OemResolutionResult(
        canonical_oem=canonical,
        provenance="normalized_manufacturer_name",
        confidence=0.85 if canonical else 0.0,
        matched_k_number=None,
        fda_applicant="",
        alias_record=alias_rec,
    )


def resolve_device_and_oem(
    pma_pmn_number: str,
    product_code: str,
    raw_manufacturer: str,
    k_lookup: Mapping[str, Fda510kRecord] | None = None,
    brand_name: str = "",
    model_number: str = "",
    catalog_number: str = "",
) -> tuple[DeviceEntityRecord, OemAliasRecord | None]:
    """Resolve one device/OEM pair into a `DeviceEntityRecord` and optional `OemAliasRecord`."""
    res = resolve_oem_for_event(pma_pmn_number, raw_manufacturer, k_lookup=k_lookup)
    k_clean = pma_pmn_number.strip().upper() or None
    pc_clean = product_code.strip().upper()
    entity_id = k_clean or f"{pc_clean}:{res.canonical_oem or 'UNKNOWN'}"

    device_name = ""
    provenance: list[dict[str, str]] = []
    oem_aliases: list[str] = []

    if k_clean and k_lookup and k_clean in k_lookup:
        rec = k_lookup[k_clean]
        device_name = rec.device_name
        if rec.applicant:
            oem_aliases.append(rec.applicant)
        provenance.append(
            {
                "source": "fda_510k_k_number",
                "ref": k_clean,
                "detail": f"{rec.applicant} -> {res.canonical_oem}",
            }
        )
    else:
        provenance.append(
            {
                "source": "normalized_manufacturer_name",
                "ref": raw_manufacturer.strip(),
                "detail": f"Canonicalized to {res.canonical_oem}",
            }
        )

    if raw_manufacturer.strip() and raw_manufacturer.strip() not in oem_aliases:
        oem_aliases.append(raw_manufacturer.strip())

    entity = DeviceEntityRecord(
        entity_id=entity_id,
        k_number=k_clean,
        product_code=pc_clean,
        canonical_oem=res.canonical_oem,
        device_name=device_name or brand_name.strip(),
        brand_names=[brand_name.strip()] if brand_name.strip() else [],
        model_numbers=[model_number.strip()] if model_number.strip() else [],
        catalog_numbers=[catalog_number.strip()] if catalog_number.strip() else [],
        oem_aliases=oem_aliases,
        provenance=provenance,
        mdr_count=1,
    )
    return entity, res.alias_record


def _dedupe_capped(values: Sequence[str], cap: int = 50) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for val in values:
        clean = val.strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
            if len(out) >= cap:
                break
    return out


def build_device_entities_and_aliases(
    events: Sequence[MaudeEventRecord],
    k_lookup: Mapping[str, Fda510kRecord] | None = None,
) -> tuple[list[DeviceEntityRecord], list[OemAliasRecord]]:
    """Aggregate clean MAUDE events into resolved `DeviceEntityRecord`s and `OemAliasRecord`s."""
    groups: dict[str, list[MaudeEventRecord]] = defaultdict(list)
    aliases_by_key: dict[str, OemAliasRecord] = {}

    # Seed aliases from 510(k) spine records first (high confidence)
    if k_lookup:
        for rec in k_lookup.values():
            norm = normalize_alias_key(rec.applicant)
            canonical = rec.canonical_oem or canonicalize_oem_name(rec.applicant)
            if norm and canonical and norm not in aliases_by_key:
                aliases_by_key[norm] = OemAliasRecord(
                    alias_norm=norm,
                    raw_name=rec.applicant,
                    canonical_oem=canonical,
                    source="fda_510k_k_number",
                    confidence=1.0,
                )

    for ev in events:
        k_clean = ev.pma_pmn_number.strip().upper()
        pc_clean = ev.product_code.strip().upper()
        oem = ev.canonical_oem or canonicalize_oem_name(ev.raw_manufacturer)
        entity_id = k_clean if k_clean else f"{pc_clean}:{oem or 'UNKNOWN'}"
        groups[entity_id].append(ev)

        res = resolve_oem_for_event(k_clean, ev.raw_manufacturer, k_lookup=k_lookup)
        if res.alias_record is not None:
            existing = aliases_by_key.get(res.alias_record.alias_norm)
            if existing is None or res.alias_record.confidence > existing.confidence:
                aliases_by_key[res.alias_record.alias_norm] = res.alias_record

    entities: list[DeviceEntityRecord] = []
    for entity_id, evs in sorted(groups.items()):
        first = evs[0]
        k_clean = first.pma_pmn_number.strip().upper() or None
        pc_clean = first.product_code.strip().upper()
        f510 = k_lookup.get(k_clean) if (k_clean and k_lookup) else None

        canonical_oem = (
            (f510.canonical_oem if f510 else "")
            or first.canonical_oem
            or canonicalize_oem_name(first.raw_manufacturer)
        )
        brands = _dedupe_capped([e.brand_name for e in evs])
        models = _dedupe_capped([e.model_number for e in evs])
        catalogs = _dedupe_capped([e.catalog_number for e in evs])
        raw_oems = _dedupe_capped(
            ([f510.applicant] if f510 and f510.applicant else [])
            + [e.raw_manufacturer for e in evs]
        )

        provenance: list[dict[str, str]] = []
        if f510 is not None:
            provenance.append(
                {
                    "source": "fda_510k_k_number",
                    "ref": f510.k_number,
                    "detail": f"{f510.applicant} ({f510.product_code})",
                }
            )
        else:
            provenance.append(
                {
                    "source": "normalized_manufacturer_name",
                    "ref": entity_id,
                    "detail": f"Resolved {len(evs)} MDRs to {canonical_oem}",
                }
            )

        device_name = (f510.device_name if f510 and f510.device_name else "") or (
            brands[0] if brands else first.generic_name
        )

        entities.append(
            DeviceEntityRecord(
                entity_id=entity_id,
                k_number=k_clean,
                product_code=pc_clean,
                canonical_oem=canonical_oem,
                device_name=device_name,
                brand_names=brands,
                model_numbers=models,
                catalog_numbers=catalogs,
                oem_aliases=raw_oems,
                provenance=provenance,
                mdr_count=len(evs),
            )
        )

    return entities, list(aliases_by_key.values())
