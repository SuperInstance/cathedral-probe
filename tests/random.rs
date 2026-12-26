//! Against a plain Jacobi eigensolver, Gaussian elimination and every cut.
use cathedral_probe::{CathedralProbe, SparseCathedralProbe};

type Edges = Vec<(usize, usize, f64)>;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n) as usize
    }
    /// Sparse enough that many graphs fall into several pieces.
    fn graph(&mut self, max: u64) -> (usize, Edges) {
        let n = 2 + self.below(max - 1);
        let m = self.below(2 * n as u64);
        let edges = (0..m)
            .map(|_| {
                let (i, j) = (self.below(n as u64), self.below(n as u64));
                (i, j, 1.0 + self.below(3) as f64)
            })
            .filter(|e| e.0 != e.1)
            .collect();
        (n, edges)
    }
}

fn laplacian(n: usize, edges: &Edges) -> Vec<Vec<f64>> {
    let mut l = vec![vec![0.0; n]; n];
    for &(i, j, w) in edges {
        l[i][i] += w;
        l[j][j] += w;
        l[i][j] -= w;
        l[j][i] -= w;
    }
    l
}

/// Eigenvalues by repeated Jacobi rotations.
#[allow(clippy::needless_range_loop)]
fn jacobi(mut a: Vec<Vec<f64>>) -> Vec<f64> {
    let n = a.len();
    for _ in 0..60 {
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].abs() < 1e-14 {
                    continue;
                }
                let t = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
                let (s, c) = t.sin_cos();
                for k in 0..n {
                    let (x, y) = (a[k][p], a[k][q]);
                    a[k][p] = c * x - s * y;
                    a[k][q] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (a[p][k], a[q][k]);
                    a[p][k] = c * x - s * y;
                    a[q][k] = s * x + c * y;
                }
            }
        }
    }
    let mut values: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
    values.sort_by(f64::total_cmp);
    values
}

fn close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-7)
}

#[test]
fn spectra_match_jacobi() {
    let mut r = Rng(41);
    for _ in 0..400 {
        let (n, edges) = r.graph(12);
        let want = jacobi(laplacian(n, &edges));
        let dense = CathedralProbe::from_edge_list(n, &edges).spectrum_result();
        assert!(dense.converged, "{n} {edges:?}");
        assert!(close(&dense.eigenvalues, &want), "{n} {edges:?}");
        let k = 1 + r.below(n as u64);
        let sparse = SparseCathedralProbe::from_edges(n, &edges)
            .spectrum_top_k(k)
            .unwrap();
        assert!(sparse.converged, "{n} {k} {edges:?}");
        assert!(
            close(&sparse.eigenvalues, &want[..k]),
            "{n} {k} {edges:?} {:?} {want:?}",
            sparse.eigenvalues
        );
    }
}

/// Unit current in at `i`, out at `j`, node `j` held at 0: solve for the voltage.
#[allow(clippy::needless_range_loop)]
fn resistance(n: usize, edges: &Edges, i: usize, j: usize) -> f64 {
    let mut a = laplacian(n, edges);
    let mut b = vec![0.0; n];
    b[i] = 1.0;
    a[j] = vec![0.0; n];
    a[j][j] = 1.0;
    let mut row_of = vec![None; n];
    let mut used = 0;
    for col in 0..n {
        let Some(pivot) = (used..n).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))
        else {
            break;
        };
        if a[pivot][col].abs() < 1e-9 {
            continue;
        }
        a.swap(used, pivot);
        b.swap(used, pivot);
        for row in 0..n {
            if row != used {
                let f = a[row][col] / a[used][col];
                for k in 0..n {
                    a[row][k] -= f * a[used][k];
                }
                b[row] -= f * b[used];
            }
        }
        row_of[col] = Some(used);
        used += 1;
    }
    // A row with no unknown left but current in it: no path to `j`.
    if (used..n).any(|row| b[row].abs() > 1e-9) {
        return f64::INFINITY;
    }
    match row_of[i] {
        Some(row) => b[row] / a[row][i],
        None => f64::INFINITY,
    }
}

#[test]
fn resistance_matches_elimination() {
    let mut r = Rng(42);
    for _ in 0..300 {
        let (n, edges) = r.graph(8);
        let probe = CathedralProbe::from_edge_list(n, &edges);
        let (i, j) = (r.below(n as u64), r.below(n as u64));
        let got = probe.effective_resistance(i, j);
        let want = if i == j {
            0.0
        } else {
            resistance(n, &edges, i, j)
        };
        assert!(
            got == want || (got - want).abs() < 1e-7,
            "{n} {edges:?} {i} {j}: {got} {want}"
        );
    }
}

#[test]
fn cheeger_bounds_hold_over_every_cut() {
    let mut r = Rng(43);
    for _ in 0..300 {
        let (n, edges) = r.graph(8);
        let probe = CathedralProbe::from_edge_list(n, &edges);
        // Edge expansion: cut weight over the size of the smaller side.
        let mut h = f64::INFINITY;
        for mask in 1u32..(1 << n) - 1 {
            let size = mask.count_ones() as usize;
            if size <= n / 2 {
                let cut: f64 = edges
                    .iter()
                    .filter(|e| (mask >> e.0 ^ mask >> e.1) & 1 == 1)
                    .map(|e| e.2)
                    .sum();
                h = h.min(cut / size as f64);
            }
        }
        assert!(probe.cheeger_lower_bound() <= h + 1e-9, "{n} {edges:?}");
        assert!(probe.cheeger_upper_bound() >= h - 1e-9, "{n} {edges:?}");
    }
}

#[test]
fn bad_edges_are_errors() {
    let mut p = CathedralProbe::new(vec!["a", "b"]);
    assert!(p.connect("a", "bee", 1.0).is_err());
    assert!(p.connect("a", "b", f64::NAN).is_err());
    assert!(p.connect("a", "b", -1.0).is_err());
    assert_eq!(p.edge_count(), 0);
    assert!(CathedralProbe::try_from_edge_list(2, &[(0, 2, 1.0)]).is_err());
}
