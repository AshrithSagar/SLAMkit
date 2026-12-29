# 5. Figures are data, renderers draw them

**Status:** accepted

## Context

We want pictures of every backend, in 2D and 3D, in a paper, on a web page and as a film. An EKF has a joint Gaussian, FastSLAM has particles and GraphSLAM has a graph. Written directly against a plotting library, each combination would be its own script, with its own colours.

A run also has to be drawn after it has ended. `RunResult` keeps the point estimates, but the covariances, particles and factors of earlier steps are gone by then.

## Decision

Three steps, each unaware of how the others work:

1. **Record.** `SlamRunner` takes `RunObserver`s and tells them about each step. A `BeliefRecorder` is one. It asks a `BeliefSource` for an immutable `Belief` after every step. There is one source per kind of estimator, and it holds the estimator with its concrete type, so nothing is cast or looked up by class.
2. **Describe.** A `Figure` is a value: columns of panels, each a `Scene[S]` or a `Chart`. A scene is made of elements such as `Path`, `Region` and `Links`. An element has a `Role` (truth, estimate, landmark), never a colour. `Region` is generic in the space, so a 95% ellipse and a 95% ellipsoid are the same class.
3. **Render.** A `Renderer` draws a figure in a `Theme`, which gives each role its look. Elements call the method of `Painter` that belongs to them, so a painter that forgets a new kind of element is a type error.

**Space is drawn through a `View`.** A parallel projection is a matrix with two rows. It takes a point `p` to `B p` and a covariance `Σ` to `B Σ Bᵀ`, and the outline of an ellipsoid is exactly the ellipse of that covariance. The Matplotlib painter therefore draws space and the plane with the same code.

**Matplotlib** makes the static figures and films, **Plotly** the interactive pages. Both are in the optional extra `viz`, and importing `slamkit` or `slamkit.visualization` loads neither.

## Alternatives

| Alternative                                                    | Why not                                                                                                                                                                 |
| -------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `plot()` methods on the estimators                             | Estimators would depend on a plotting library, and each would settle colours and layout again.                                                                          |
| Matplotlib's 3D axes                                           | A second painter. It also draws each artist entirely in front of or behind the next, and its module has no type annotations.                                             |
| Rerun as the interactive backend                               | It is best at live streams of sensor data. We mostly need a page that works by itself in the documentation. It would be another `Renderer`.                              |
| Turning the type checker's rules off for the renderers         | That would hide real mistakes too. The Matplotlib methods we call are listed as protocols with full types. For Plotly we write the JSON document, which is easy to type. |

## Consequences

- A new backend needs a `BeliefSource`, and a `Belief` subclass if it has something new to show. A new look needs a `Theme`. A new library needs a `Renderer`.
- Figures can be tested as plain data, without drawing anything.
- A recording copies every belief it keeps. For long runs, `every` thins it out.
- The projection has no hidden surfaces: elements are painted in the order given. Stems down to a floor grid show depth instead. For anything crowded, use the interactive page.
- A particle's own landmark covariances take its path for granted and are much too small to be drawn as confidence regions. For FastSLAM we draw the particles' disagreement itself, as clouds.
