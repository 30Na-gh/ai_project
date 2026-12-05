"""CLI entry: python -m data_gen  (generates all datasets into data/)."""
from __future__ import annotations

from config import get_logger
from data_gen.generator import generate_all

logger = get_logger(__name__)


def main() -> None:
    results = generate_all()
    for name, data in results.items():
        meta = data["meta"]
        logger.info(
            "dataset=%s docs=%d clauses=%d edges=%d queries=%d",
            name, meta["doc_count"], meta["clause_count"],
            meta["edge_count"], meta["query_count"],
        )
        counts = meta["scenario_counts"]
        logger.info("scenario coverage: %s", counts)


if __name__ == "__main__":
    main()