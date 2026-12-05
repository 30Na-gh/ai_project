"""Centralized configuration sanity (M0)."""
import config
from schema import STATUS_STATES, validate_jalali_date


def test_seed_fixed():
    assert config.SEED == 1404
    assert isinstance(config.SEED, int)


def test_directories_exist():
    for path in (config.DATA_DIR, config.CACHE_EXTRACT_DIR,
                 config.CACHE_EMBEDDINGS_DIR, config.EVAL_RESULTS_DIR,
                 config.UI_STATIC_DIR, config.DOCS_DIR):
        assert path.is_dir(), path
    for name, directory in config.DATASET_DIRS.items():
        assert directory.is_dir(), name


def test_default_as_of_valid():
    assert validate_jalali_date(config.DEFAULT_AS_OF) == config.DEFAULT_AS_OF


def test_status_labels_cover_all_states():
    assert set(config.STATUS_LABELS_FA) == set(STATUS_STATES)
    assert all(label for label in config.STATUS_LABELS_FA.values())


def test_scenario_tags_complete():
    assert config.SCENARIO_TAGS == [f"S{i}" for i in range(1, 15)]


def test_revival_default_off():
    assert config.ALLOW_REVIVAL_DEFAULT is False


def test_logger():
    logger = config.get_logger("test_module")
    assert logger.name == "test_module"
    assert config.get_logger("test_module") is logger