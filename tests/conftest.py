"""Keep package and model caches local. No external OGGM data downloads."""

import os

import pytest

from paths import BUILD

os.environ.setdefault("OGGM_USE_MULTIPROCESSING", "0")
os.environ.setdefault("OGGM_USE_INTERNET", "0")
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OGGM_DOWNLOAD_CACHE", str(BUILD / "oggm-downloads"))


@pytest.fixture(scope="session")
def sb():
    from model import Model

    return Model(1)


@pytest.fixture(scope="session")
def atmosphere():
    from invert import prior

    return prior()
