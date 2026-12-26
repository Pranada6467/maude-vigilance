"""Combine keyword and meaning scores, and let similar reports support each other.

The constants were chosen on development recalls only. docs/BENCHMARK.md lists what else was tried.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import numpy as np

KEYWORD_WEIGHT, MEANING_WEIGHT = 1.0, 2.0
# How much of a report's final score comes from its neighbours, how sharply near ones count for
# more than far ones, and how many steps the support travels.
NEIGHBOR_SHARE, NEIGHBOR_SHARPNESS, NEIGHBOR_STEPS = 0.7, 8.0, 3
# Only the evaluation ranks more reports than this at once. The app weighs up 4,500 at most.
_WHOLE_MATRIX = 6_000
_BLOCK = 2_000

_SENTENCE = re.compile(r"(?<=[.;])\s+")
_DEVICE_DESCRIPTION = re.compile(
    r"\b(?:is|are) (?:intended|indicated)|provides? |designed to|prescription|"
    r"indications? for use",
    re.IGNORECASE,
)
_CONSEQUENCE = re.compile(
    r"\b(?:which |that |and )?(?:may |could |can |might )?(?:potentially )?"
    r"(?:lead(?:s|ing)? to|result(?:s|ing)? in)\b[^.;]*",
    re.IGNORECASE,
)
_HEDGE = re.compile(
    r"\b(?:there is a |the )?(?:potential|possibility|risk)(?: for| of| that)?\b|"
    r"\b(?:may|could|affected|certain|firm)\b",
    re.IGNORECASE,
)


def failure_wording(query: str) -> str:
    """Strip a recall notice down to the failure, which is all that a report would describe.

    Removes sentences about what the device is for, feared consequences, and hedging. An ordinary
    short query comes back unchanged, and so does one that would lose almost everything.
    """
    sentences = _SENTENCE.split(query)
    kept = [s for s in sentences if not _DEVICE_DESCRIPTION.search(s)] or sentences
    text = _HEDGE.sub("", _CONSEQUENCE.sub("", " ".join(kept)))
    text = " ".join(text.split())
    return text if len(text.split()) >= 3 else " ".join(query.split())


def standardize(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / (values.std() + 1e-9)


def combine(channels: Mapping[str, Mapping[str, float]], keys: Sequence[str]) -> np.ndarray:
    """Add up the standardized channel scores. A report that a channel missed gets its lowest."""
    total = np.zeros(len(keys))
    for name, weight in (("bm25", KEYWORD_WEIGHT), ("dense", MEANING_WEIGHT)):
        scores = channels.get(name)
        if scores:
            missing = 0.0 if name == "bm25" else min(scores.values())
            total += weight * standardize(np.array([scores.get(key, missing) for key in keys]))
    return total


def share_with_neighbors(
    scores: np.ndarray, vectors: np.ndarray, texts: Sequence[str]
) -> np.ndarray:
    """Pull each score toward the scores of the reports that read most like it.

    One vague report that happens to match falls, and a report whose near neighbours all match
    rises. Similarity is measured after removing what every candidate has in common, or reports on
    one device would all look alike.

    `texts` says which reports share a narrative. Each narrative counts once however often it was
    filed, and its copies do not support each other, or a much-copied one would vote itself up.
    """
    _, narrative, copies = np.unique(texts, return_inverse=True, return_counts=True)
    if len(copies) < 3:
        return scores
    weight = 1.0 / copies[narrative]
    centred = vectors - np.average(vectors, axis=0, weights=weight)
    centred /= np.linalg.norm(centred, axis=1, keepdims=True) + 1e-9
    if len(scores) > _WHOLE_MATRIX:
        return _share_in_blocks(scores, centred, narrative, copies)
    support = np.exp(NEIGHBOR_SHARPNESS * (centred @ centred.T)) * weight
    support[narrative[:, None] == narrative] = 0.0
    support /= support.sum(axis=1, keepdims=True)
    own = shared = standardize(scores)
    for _ in range(NEIGHBOR_STEPS):
        shared = (1 - NEIGHBOR_SHARE) * own + NEIGHBOR_SHARE * (support @ shared)
    return shared


def _share_in_blocks(
    scores: np.ndarray, centred: np.ndarray, narrative: np.ndarray, copies: np.ndarray
) -> np.ndarray:
    """Do the same sum one block of narratives at a time, as the whole table would not fit.

    Copies of a narrative have the same neighbours, so each narrative needs only one row, and its
    copies count together as their average.
    """
    first = np.unique(narrative, return_index=True)[1]
    distinct = centred[first].astype(np.float32)
    own = shared = standardize(scores)
    for _ in range(NEIGHBOR_STEPS):
        average = np.bincount(narrative, weights=shared) / copies
        support = np.empty(len(copies))
        for start in range(0, len(copies), _BLOCK):
            near = np.exp(NEIGHBOR_SHARPNESS * (distinct[start : start + _BLOCK] @ distinct.T))
            rows = np.arange(len(near))
            near[rows, start + rows] = 0.0
            support[start : start + _BLOCK] = (near @ average) / near.sum(axis=1, dtype=np.float64)
        shared = (1 - NEIGHBOR_SHARE) * own + NEIGHBOR_SHARE * support[narrative]
    return shared
