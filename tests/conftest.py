import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DataConfig
from src.data.pipeline import prepare_dataset
from src.data.sample import generate_sample_data


@pytest.fixture(scope="session")
def data_cfg(tmp_path_factory):
    folder = generate_sample_data(tmp_path_factory.mktemp("data"), n_transactions=3000)
    return DataConfig(data_dir=str(folder))


@pytest.fixture(scope="session")
def dataset(data_cfg):
    return prepare_dataset(data_cfg)
