# Development

## Setup environment

We use [UV](https://docs.astral.sh/uv/) to manage the development environment and production build.

```bash
uv sync
```

## Run tests

```bash
uv run pytest modverif/tests/
```

## Lint and format

```bash
uv run ruff check .
uv run black --check --diff .
```

To auto-format:

```bash
uv run black .
uv run ruff check --fix .
```

## Adding a verification method

modverif collects published verification methods and a few of its own. Three questions decide how a method comes in.

### What it is called

Use the literature's name whenever modverif computes the same quantity by the same fundamental method. A different
implementation does not change the name. The method counts as the same when three things hold:

- the function agrees with a reference to rounding wherever the two follow the same conventions;
- the docstring names each convention that differs (tie-breaking, missing values, binning, padding at a domain edge), and a
  test pins each case where one changes the answer;
- the name comes from a source someone has read, not from memory or a citation in another paper.

When a convention changes the answer materially on typical data, the docstring's summary line says so. Random and shared
tie-breaking, for example, give different rank histograms for rain, where many members and gauges are dry. An extension that
the original paper describes or recommends keeps the name. Ferro and Stephenson (2011) advise recalibrating forecasts before
computing EDI, so EDI computed from recalibrated forecasts is still EDI.

A method that answers a different question from anything published gets a plain descriptive name. Its docstring names the
nearest published method, says how and why it departs, and points to the evidence that it works.

### A published name is earned by a test

A function with a published name reproduces a reference in its tests. The reference is the paper's worked example, or another
implementation on cases where the conventions agree. If the function cannot reproduce one, the name is wrong.

A reference test must never skip. Freeze the reference values into the tests as a fixture, and keep beside it the script that
generated them. The script pins the outside package's version itself. The outside package is then not a dependency
of modverif, not even a test-only one, and the values can be regenerated or rechecked when needed.
`modverif/tests/reference/` holds the precedent: `make_pettitt_reference.py` freezes pyhomogeneity's values for
`modverif.flow.pettitt`.

A method with no reference anywhere is tested on its behaviour instead: a significance test on its false-positive rate over
pure noise and its power against a planted signal, and a deterministic score on a case worked by hand. Behaviour shows that a
procedure is valid, not which procedure it is, so such a function's docstring says its name was not checked against another
implementation.

### Whose code runs

Own the code when it is small and checkable against a reference. Most verification scores are. Depend on an outside
package only when its code is substantial or numerically delicate, it is maintained, and it meets modverif's requirements:

- numpy arrays in and out, and no xarray;
- installable on modverif's Python floor (3.10);
- a permissive licence (Apache, BSD, or MIT).

A runtime dependency's update can also change modverif's numbers without an entry in modverif's changelog. So wrap it only
where modverif adds something, set a version floor, and pin a few of its numbers in a test: an upstream change then fails the
suite instead of moving results. numpy and scipy, the numerical base everything stands on, need only a floor at the version
that provides what modverif uses.

When modverif would add nothing but a new name, do not wrap at all: point to the outside function in the docs.
False-discovery-rate control, for example, is `scipy.stats.false_discovery_control`.

Every outside package used, as a dependency or as a frozen reference, needs a licence that allows commercial use.

## Build docs locally

```bash
uv run mkdocs serve
```
