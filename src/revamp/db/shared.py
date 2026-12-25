"""Result shaping used by both repositories, so SQLite and Postgres cannot drift apart."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from revamp.ingest.entity_resolution import canonicalize_oem_name
from revamp.models import LinkedRecallSummary, TimelineBucket

# Words that say what a product is or does, not which one it is.
GENERIC_WORDS = frozenset({
    "an", "and", "assembly", "batteries", "battery", "care", "compatible", "critical", "device",
    "devices", "filter", "fluoroscopic", "for", "home", "imaging", "infuser", "infusion",
    "invasive", "kit", "med", "medical", "mednet", "microbore", "micron", "model", "module",
    "non", "of", "plunger", "pump", "pumps", "ray", "replacement", "safety", "set", "sets",
    "software", "syringe", "system", "systems", "the", "unit", "unknown", "used", "ventilation",
    "ventilator", "ventilators", "with",
})
# Tubing sets fit a pump but are not one: a recall of "Plum Microbore Infusion Sets" is no recall of
# the Plum 360.
_ACCESSORY_WORDS = frozenset({"microbore", "set", "sets"})
_MODEL_LIST_RE = re.compile(r"([A-Za-z]{4,})[ -](\w*\d\w*)((?:/\w*\d\w*)+)")


def build_timeline(rows: Iterable[Mapping[str, Any]]) -> list[TimelineBucket]:
    """Turn `(period, event_type, cnt)` rows into monthly buckets.

    Months without a report between the first and last one are returned with a count of zero. A
    chart that skips them draws distant months side by side and hides how patchy the sample is.
    """
    months: dict[str, dict[str, int]] = {}
    for row in rows:
        types = months.setdefault(row["period"], {})
        label = row["event_type"] or "Unknown"
        types[label] = types.get(label, 0) + int(row["cnt"])
    if not months:
        return []
    year, month = map(int, min(months).split("-"))
    last = max(months)
    buckets: list[TimelineBucket] = []
    while (period := f"{year:04d}-{month:02d}") <= last:
        types = months.get(period, {})
        buckets.append(
            TimelineBucket(period=period, count=sum(types.values()), event_types=types)
        )
        year, month = (year, month + 1) if month < 12 else (year + 1, 1)
    return buckets


@dataclass(frozen=True, slots=True)
class RecallScope:
    """What links a recall to the device on a page. Any one of these is enough."""

    k_numbers: Sequence[str] = ()
    manufacturer: str = ""
    # Each device name with the maker its reports are credited to, and the name searched for. They
    # only count for a recall that lists no clearance.
    devices: Sequence[tuple[str, str]] = ()
    typed: str = ""
    # The model and catalog numbers of a searched device, each with a product code and maker.
    numbers: Sequence[tuple[str, str, str]] = ()


def match_linked_recalls(
    rows: Iterable[Mapping[str, Any]], scope: RecallScope | None
) -> list[LinkedRecallSummary]:
    """Keep the recalls that `scope` links to a device, or all of them without a scope.

    Sharing a manufacturer is not enough on a page about one model: Philips recalled other
    ventilators than the Trilogy 100.
    """
    matched: list[LinkedRecallSummary] = []
    for row in rows:
        reason = _link_reason(row, scope) if scope else "Same product code"
        if not reason:
            continue
        matched.append(
            LinkedRecallSummary(
                res_event_number=row["res_event_number"],
                recall_number=row["recall_number"],
                classification=row["classification"],
                initiation_date=row["recall_initiation_date"] or row["event_date_initiated"],
                reason_for_recall=row["reason_for_recall"],
                root_cause_description=row["root_cause_description"],
                k_numbers=[k.strip().upper() for k in row["k_numbers"]],
                link_reason=reason,
            )
        )
    return matched


def _link_reason(row: Mapping[str, Any], scope: RecallScope) -> str:
    wanted = {k.strip().upper() for k in scope.k_numbers if k.strip()}
    listed = [k.strip().upper() for k in row["k_numbers"]]
    if shared := [k for k in listed if k in wanted]:
        return f"Names clearance {', '.join(shared)}"
    maker = row["canonical_oem"].strip().lower()
    # A firm can recall a device another firm cleared, as Baxter did with SIGMA's pumps.
    if scope.manufacturer and scope.manufacturer in (
        row["canonical_oem"], canonicalize_oem_name(row["recalling_firm"])
    ):
        return f"Recalled by {row['recalling_firm'].strip() or scope.manufacturer}"
    for number, product_code, owner in scope.numbers:
        if product_code != row["product_code"]:
            continue
        # A short number such as 8100 could be a quantity or another firm's model.
        short = sum(map(str.isalnum, number)) < 5
        if short and owner.strip().lower() != maker:
            continue
        for text in (row["product_description"], "" if short else row["code_info"]):
            if found := _number_pattern(number).search(text or ""):
                return f"Lists the number {found[0]}"
    if not listed:
        names = [name for name, owner in scope.devices if owner.strip().lower() == maker]
        about = row["product_description"]
        for family, first, more in _MODEL_LIST_RE.findall(about):  # "Hamilton C1/T1/MR1"
            about += "".join(f"; {family} {model}" for model in [first, *more[1:].split("/")])
        text = _words(about)
        # The searched name first, so the reason repeats the visitor's own word.
        for name in sorted(names, key=lambda name: name != scope.typed):
            if found := _device_named(_words(name), text, _words(maker), name == scope.typed):
                shown = re.search("[^a-z0-9]+".join(found.split()) + r"s?\+?", about, re.I)
                return f"Names {shown[0] if shown else found}, with no clearance listed"
    return ""


def _number_pattern(number: str) -> re.Pattern[str]:
    """Match a whole part number, however it is spaced, but not a longer number.

    "AZURION 5M20" is also "Azurion 5 M20", "BI70002000" is also "BI-700-02000", and in
    "Azurion 3M12 -722063" the hyphen is a dash.
    """
    parts = re.findall(r"[A-Za-z]+|\d+", number)
    groups = "[^A-Za-z0-9,;]{0,3}".join("-?".join(part) for part in parts)
    before = r"(?<![A-Za-z0-9])(?<![A-Za-z0-9]-)"
    return re.compile(rf"{before}{groups}(?![A-Za-z0-9]|[-.]\d|-[A-Za-z])", re.IGNORECASE)


def _device_named(name: list[str], text: list[str], maker: list[str], typed: bool) -> str:
    """Return the words by which `text` names the device `name`, or "".

    FDA's brand names carry extra words, such as "PLUM 360 INFUSER COMPATIBLE WITH ...", so a
    family and its model are enough: "plum 360". A family alone counts when the text gives no
    other model after it: "Medfusion plunger", but not "Evita V600" for an Evita V300.
    """
    distinct = any(len(word) > 2 for word in set(name) - GENERIC_WORDS)
    if typed and distinct and tuple(name) in _pairs(text, len(name)):
        return " ".join(name)
    in_text = _pairs(text, 2)
    for family, model in zip(name, [*name[1:], ""], strict=False):
        if len(family) < 4 or not family.isalpha() or family in GENERIC_WORDS:
            continue
        if (family, model) in in_text and model not in GENERIC_WORDS and (
            family not in maker or any(char.isdigit() for char in model)
        ):
            return f"{family} {model}"
        after = {word for before, word in in_text if before == family}
        if family not in maker and after and after <= GENERIC_WORDS - _ACCESSORY_WORDS:
            return family
    return ""


def _pairs(words: list[str], size: int) -> set[tuple[str, ...]]:
    return set(zip(*(words[start:] for start in range(size)), strict=False))


def _words(text: str) -> list[str]:
    """Split into words, reading a plural such as "Solos" as its singular."""
    return [
        word[:-1] if re.fullmatch(r"[a-z]{3,}[^siu]s", word) else word
        for word in re.findall(r"[a-z0-9]+", text.lower())
    ]


def rank_scores(scores: Iterable[tuple[str, float]], limit: int) -> list[tuple[str, float]]:
    """Order `(key, score)` rows best first, breaking ties by key so that no order is left open.

    Rounding drops floating-point noise below the sixth decimal. It cannot make two machines agree
    when their embeddings differ by more than that.
    """
    rounded = ((key, round(float(score), 6)) for key, score in scores)
    return sorted(rounded, key=lambda row: (-row[1], row[0]))[:limit]
