# Working on SLAMkit

For anyone, agent or person, who changes this repository. To _use_ the library, read [skills/slamkit/SKILL.md](skills/slamkit/SKILL.md) instead.

SLAMkit is a strongly typed, object-oriented Python library for landmark SLAM in 2D and 3D. Estimators, sensors, motion models and associators are strategies that combine freely. Read [Architecture](docs/architecture.md) first, then the [decisions](docs/decisions/index.md) that touch your change.

## Layout

| Path                         | Content                                                                        |
| ---------------------------- | ------------------------------------------------------------------------------ |
| `src/slamkit/core`           | Typed arrays, frame and space tags, ids                                        |
| `src/slamkit/geometry`       | `Manifold`, poses, points, `NumericalJacobian`                                 |
| `src/slamkit/probability`    | Gaussians, χ², unscented transform                                             |
| `src/slamkit/sensing`, `motion` | Sensor and motion models                                                    |
| `src/slamkit/association`, `initialization` | Which landmark was seen; where a new one goes                   |
| `src/slamkit/estimation`     | The estimators: `gaussian/`, `particle/`, `graph/`; map managers in `management/` |
| `src/slamkit/pipeline`, `simulation`, `evaluation`, `datasets` | Running, making, scoring and loading data    |
| `src/slamkit/visualization`  | Figures as data, and the renderers                                             |
| `tests/`                     | pytest; `test_typing.py` pins what the type checkers accept and reject         |
| `examples/`                  | Scripts; `suites.py` has the robots and worlds of the benchmark                |
| `docs/`                      | Concepts, guides, decisions, results                                           |

Imports go in one direction only; the diagram is in [Architecture](docs/architecture.md#layers).

## Commands

```sh
uv sync --all-groups --all-extras

uv run ruff check .
uv run ruff format --check .
uv run mypy --strict src tests examples
uv run basedpyright          # 0 errors and 0 warnings
uv run pytest                # about four minutes
```

All five must pass on every commit. While working, run the tests of what you touched: `uv run pytest tests/test_sensing.py -k bearing`.

To read the docs as a site, run `uv run zensical serve`. A push to `main` publishes them through `.github/workflows/docs.yml`.

## Rules

**Structure**

- Behaviour lives on classes. No free functions in `src/`; static and class methods are fine. What belongs to no object goes on a `Namespace`.
- Every variation is a strategy behind an abstract class, so that alternatives sit side by side. No flags or `if` chains that pick an algorithm.
- Write each thing once. If two backends need the same code, it belongs in the abstraction they share.
- Keep algorithms generic in the space `S`. If you write `SE2` in an estimator, something is in the wrong place.

**Types**

- PEP 695 generics (`class Foo[S: Space]`).
- No `type: ignore`, `pyright: ignore` or `cast` in `src/`. If the checker objects, change the design.
- No `Any` in public interfaces, except in the bounds `Manifold[Any]` and `Measurement[Any]`.
- Values are `@dataclass(frozen=True, slots=True)`.

**Style**

- A module starts with a docstring with an underlined title, then a comment with its path, then imports and `__all__`. Copy the form from a neighbour.
- Docstrings say _why_, and what the reader could get wrong. British spelling.
- Wrap array expressions in their typed alias, `Matrix(...)`, `Vec3(...)`, where they cross a function boundary.
- Tangent vectors: translation first, then rotation. Perturbations on the right.

**Tests**

- Check every analytic Jacobian against `NumericalJacobian`.
- Never loosen a test, a tolerance, a seed or a checker setting to get a pass. If a test fails, find out why.
- Python blocks in the documentation are run by `tests/test_docs.py`. If one prints something, show the real output below it.

## Adding things

[Extending](docs/guides/extending.md) says what to implement for each kind of part, with worked examples. In the library itself also:

1. Put the class next to its siblings and export it from the package's `__init__.py`.
2. Test it alone, and in one end-to-end run (`tests/test_estimators.py`, `tests/test_estimators_3d.py`).
3. Add it to the table on its page in `docs/concepts/`.
4. If you made a choice that someone will ask about later, record it as `docs/decisions/NNNN-title.md` (Context, Decision, Consequences) and list it in the index there. Say what it costs.

If a change affects accuracy, run `examples/benchmark.py` before and after, over several seeds. Tune on seeds from 100 upwards and report 0 to 9. Report what got worse, too.

## Commits

- `type(optional scope): brief description`, in lower case and as short as it can be. Semicolons separate further points, `!` marks a breaking change. No body, no trailers.
- One logical change per commit, and every commit passes the checks.
- Images are in Git LFS, and every version is kept. Commit only figures that really changed, once, at the end of a piece of work.
- Example: `feat(geometry): add SE3; add Point3`
- Work on `develop` or a branch from it. `main` is the default branch.

## Do not

- commit datasets, recordings or scratch files. Downloaded datasets go into `data/`, which git ignores. Figures in `docs/assets/` come from `examples/visualize.py`; do not edit them by hand;
- add a dependency to the core. Optional ones go into an extra, and no `__init__.py` imports them;
- start long benchmark sweeps unasked. The full 2D suite takes two to three minutes per seed;
- write claims into the documentation that no code or result supports.
