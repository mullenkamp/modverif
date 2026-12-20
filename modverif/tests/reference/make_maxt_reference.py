# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2"]
# ///
"""
Reference values for ``modverif.stats.maxt_adjust`` from the R package GET (GPL-3), frozen into ``maxt_get.json``.

    uv run modverif/tests/reference/make_maxt_reference.py [<Rscript>]

Needs base R only: GET's source files are downloaded from CRAN at a pinned version, checked against a SHA-256, and
sourced, because installing GET would pull in ggplot2. None of GET's code is kept here.

``test_stats`` reads only the JSON, so its GET tests never skip (``docs/development.md``, "Adding a verification
method"). Rerun this script only to regenerate or recheck the values. A changed file is a changed reference and goes in
the changelog.

What is called is GET's exported ``deviation_test(scaling='st', measure='max')``: the studentised maximum deviation test
of Myllymaki et al. (2017, eq. 21), with the mean and SD taken over every curve, the observed one included.

- Two-sided, GET centres the curves itself. This is the published form.
- One-sided, GET takes the expected curve to be 0 and does not centre, so the curves are centred here before the call.

GET returns the global p and each curve's maximum deviation over the tests. A test's p is counted here from GET's
values alone: the share of those maxima that reach the observed curve's deviation in that test, which GET returns when
called on that test's column by itself (Ge, Dudoit and Speed 2003, eq. 11).
"""

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name('maxt_get.json')
VERSION = '1.0-9'
SHA256 = '31d326f1754932d9f0e4230f93eac9692c27ddaafbe71f2d68eae8f1fb5361dc'
URLS = [  # CRAN moves a superseded version to Archive/
    f'https://cran.r-project.org/src/contrib/GET_{VERSION}.tar.gz',
    f'https://cran.r-project.org/src/contrib/Archive/GET/GET_{VERSION}.tar.gz',
]
FILES = ['util.r', 'curve-set.r', 'crop.r', 'residual.r', 'scaling.r', 'deviation.r', 'p-value.r', 'deviation_test.r']
R_CODE = """
a <- commandArgs(TRUE)
for (f in strsplit(a[1], ",")[[1]]) source(f)
m <- as.matrix(read.csv(a[2], header = FALSE))
curves <- function(x) create_curve_set(list(r = seq_len(ncol(x)), obs = x[1, ], sim_m = t(x[-1, , drop = FALSE])))
run <- function(x, side) deviation_test(curves(x), scaling = "st", measure = "max", alternative = side, savedevs = TRUE)
centred <- sweep(m, 2, colMeans(m))
# the observed curve's deviation in each test alone: GET on that one column
own <- function(x, side) sapply(seq_len(ncol(x)), function(k) run(x[, k, drop = FALSE], side)$devs[1])
out <- function(...) cat(sprintf("%.17g", c(...)), "\\n")
for (s in list(list(m, "two.sided"), list(centred, "greater"), list(centred, "less"))) {
  d <- run(s[[1]], s[[2]])
  out(d$p); out(sapply(own(s[[1]], s[[2]]), function(t) mean(d$devs >= t)))
}
cat(R.version.string, "\\n")
"""


def get_source(folder):
    for url in URLS:
        try:
            data = urllib.request.urlopen(url, timeout=120).read()  # noqa: S310
            break
        except urllib.error.URLError:
            continue
    else:
        raise SystemExit(f'GET {VERSION} is at neither CRAN address')
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise SystemExit(f'GET {VERSION}: SHA-256 {digest}, expected {SHA256}')
    paths = []
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for name in FILES:
            path = Path(folder) / name
            path.write_bytes(tar.extractfile(f'GET/R/{name}').read())
            paths.append(str(path))
    return paths


def make_cases():
    """(name, sets): row 0 is the observed set. Values are rounded, so the JSON holds exactly what GET was given."""
    rng = np.random.default_rng(20261221)

    def noise(b, k, common=0.7):
        return rng.normal(size=(b + 1, k)) + common * rng.normal(size=(b + 1, 1))

    correlated = noise(199, 6) + np.array([0.3, 0.9, 5.0, 100.0, -2.0, 0.0])
    correlated[0, 1] += 2.5
    scales = noise(199, 6) * np.array([1e-3, 1.0, 1.0, 1e3, 1.0, 1e-3]) + np.array([0.0, 5.0, -5.0, 0.0, 1.0, 0.01])
    scales[0, 0] = 4e-3
    skewed = np.exp(noise(199, 5))
    skewed[0, 2] = 9.0
    ties = np.round(noise(99, 5), 0)
    ties[0] = [2.0, 0.0, 1.0, 3.0, -1.0]
    few = noise(19, 4)
    few[0, 3] += 4.0
    lower = noise(199, 6) + 10.0
    lower[0, 4] -= 3.5
    cases = {'correlated': correlated, 'scales': scales, 'skewed': skewed, 'rounded_ties': ties, 'nineteen_draws': few,
             'lower': lower}  # fmt: skip
    return {name: np.round(x, 6) for name, x in cases.items()}


def main():
    rscript = sys.argv[1] if len(sys.argv) > 1 else 'Rscript'
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        source = ','.join(get_source(tmp))
        code = Path(tmp) / 'run.R'
        code.write_text(R_CODE)
        for name, sets in make_cases().items():
            csv = Path(tmp) / f'{name}.csv'
            np.savetxt(csv, sets, delimiter=',', fmt='%.17g')
            command = [rscript, '--vanilla', str(code), source, str(csv)]
            r = subprocess.run(command, check=True, capture_output=True, text=True)  # noqa: S603
            *lines, r_version = r.stdout.strip().splitlines()
            v = [[float(x) for x in line.split()] for line in lines]
            names = ('two-sided', 'greater', 'less')
            sides = {side: {'global_p': v[2 * i][0], 'p': v[2 * i + 1]} for i, side in enumerate(names)}
            for side, d in sides.items():
                if abs(min(d['p']) - d['global_p']) > 1e-12:
                    raise SystemExit(f'{name}, {side}: smallest cell p {min(d["p"])}, GET global p {d["global_p"]}')
            cases.append({'name': name, 'sets': sets.tolist(), **sides})
            print(name, sets.shape, {s: d['global_p'] for s, d in sides.items()})
    ref = {
        'source': f'GET {VERSION} (CRAN, GPL-3), deviation_test(scaling="st", measure="max")',
        'sha256': SHA256,
        'r': r_version.strip(),
        'generator': Path(__file__).name,
        'note': 'sets: row 0 is the observed set, the rest are draws; one-sided calls were given centred sets',
        'cases': cases,
    }
    OUT.write_text(json.dumps(ref) + '\n')
    print(f'{len(cases)} cases -> {OUT}, {OUT.stat().st_size / 1024:.0f} KiB')


if __name__ == '__main__':
    main()
