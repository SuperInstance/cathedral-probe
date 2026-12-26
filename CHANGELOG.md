# Changelog

## 0.3.0

### Breaking
- `CathedralProbe::connect` and `DirectedCathedralProbe::add_edge` return `Result`. An unknown name was dropped without a word.
- Negative and non-finite weights are rejected (`from_matrix` returns an error).

### Fixed
- Sparse Fiedler value was far off on long paths, and 3 instead of 0 for two separate triangles. Its `converged` now reports the eigenpair residual.
- Cheeger upper bound now includes the maximum degree. It could be below the lower bound.
- Effective resistance and Kirchhoff index are infinite across components. A bad index gives NaN.
- Spectral clustering kept no zero eigenvectors and mixed separate pieces.
- Component counts no longer depend on an eigenvalue threshold.

### Added
- `try_from_edge_list`.
