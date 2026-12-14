import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lpt import model as M  # noqa: E402


@pytest.fixture(scope='session')
def params():
    return M.load(os.path.join(ROOT, 'weights', 'model_k8.pkl'))
