# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2", "pyhomogeneity==1.1"]
# ///
"""
Reference values for ``modverif.flow.pettitt`` from pyhomogeneity (MIT), frozen into ``pettitt_pyhomogeneity.json``.

    uv run modverif/tests/reference/make_pettitt_reference.py

``test_flow.test_pettitt_matches_pyhomogeneity`` reads only the JSON, so it never skips and does not depend on
pyhomogeneity still installing (``docs/development.md``, "Adding a verification method"). Rerun this script only to
regenerate or recheck the values. A changed file is a changed reference and goes in the changelog.
"""

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyhomogeneity as pyh

OUT = Path(__file__).with_name('pettitt_pyhomogeneity.json')
N_CASES = 50
N = 34


def main():
    rng = np.random.default_rng(5)
    cases = []
    for _ in range(N_CASES):
        x = rng.normal(size=N)
        x[rng.integers(5, N - 5) :] += rng.normal(0, 1)
        r = pyh.pettitt_test(x)
        cases.append({'x': x.tolist(), 'U': float(r.U), 'cp': int(r.cp)})
    ref = {
        'source': f'pyhomogeneity {version("pyhomogeneity")}',
        'generator': Path(__file__).name,
        'note': "cp is pyhomogeneity's first index after the change",
        'cases': cases,
    }
    OUT.write_text(json.dumps(ref, indent=1) + '\n')
    print(f'{len(cases)} cases -> {OUT}')


if __name__ == '__main__':
    main()
