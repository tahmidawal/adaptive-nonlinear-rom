"""Locate a stored reference by case name."""
import json
from pathlib import Path
import numpy as np
from .util import digest


def load(refs, case, nu=None):
    """(arrays, row) for the first case whose name contains `case` in any of the reference folders."""
    for root in map(Path, refs if isinstance(refs, (list, tuple)) else [refs]):
        for r in json.loads((root/'result.json').read_text())['rows']:
            if case in r['case'] and (nu is None or abs(r['nu']-nu) < 1e-12):
                assert digest(root/r['file']) == r['sha256'], 'reference file does not match its recorded hash'
                return np.load(root/r['file']), r
    raise FileNotFoundError(f'no reference for {case} in {refs}')
