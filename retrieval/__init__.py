"""M6/M10: retrieval methods and input validation."""
from retrieval.index import RetrievalIndex, get_default_index, search
from retrieval.validator import (
    SearchRequest,
    ValidationResult,
    check_similarity,
    validate_query,
    validate_search,
)

__all__ = [
    "RetrievalIndex", "search", "get_default_index",
    "SearchRequest", "ValidationResult", "validate_query",
    "validate_search", "check_similarity",
]