"""The text the PRM reads: one format for training and for scoring."""

from __future__ import annotations

# Stored in every checkpoint. Change it whenever ``prm_text`` or the descriptions
# given to it change, so that a head trained on other text is refused.
TEXT_FORMAT = "point-then-element-description"

# CLIP accepts at most 77 tokens.
MAX_TEXT_TOKENS = 64


def prm_text(description: str, point: str) -> str:
    """Return the text for ``point`` as an answer to "where is ``description``?".

    The point comes first because the text is cut at ``MAX_TEXT_TOKENS``: a long
    description loses its end, and the point is never lost.
    """
    return f"{point} {description}"
