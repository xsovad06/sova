"""Import path the ``/review-pr`` command uses; the code lives in ``sova.core.review.comments``."""

from sova.core.review.comments import build_review_payload_from_json

__all__ = ["build_review_payload_from_json"]
