import pytest
from testing_utils import make_dataset


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    return str(make_dataset(tmp_path_factory.mktemp("data")/"fake.h5"))
