# 4. g2o edges are between-factors

**Status:** accepted

## Context

g2o and SLAMkit measure the error of a relative pose differently. With `E = Z⁻¹ Xᵢ⁻¹ Xⱼ`, g2o takes the translation of `E` and its angle (2D) or the vector part of its quaternion (3D). `BetweenFactor` takes `Log(E)`. An information matrix from a file is stated for g2o's error.

## Decision

A g2o edge is an ordinary `BetweenFactor`. Its information matrix is converted with `Ω_ours = D Ω_g2o D`, where `D` is the identity in 2D and `diag(1, 1, 1, ½, ½, ½)` in 3D, because `(qx, qy, qz) ≈ φ/2`. Writing a file applies the inverse.

## Alternatives

| Alternative                          | Why not                                                                                                                                                   |
| ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A factor that computes g2o's error   | A second kind of relative-pose factor, with its own Jacobians, that everything handling `BetweenFactor` would have to know about. It can still be added. |
| Use the file's information unchanged | Wrong by a factor of four on rotation in 3D.                                                                                                              |

## Consequences

- The costs agree to first order. At large residuals they differ, so errors are not directly comparable with g2o's `χ²`, and the two optima differ slightly when the data disagrees.
- Round trips through `G2oFile` keep the information matrices to round-off.
