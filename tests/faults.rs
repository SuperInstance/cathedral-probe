use cathedral_probe::{CathedralProbe, SparseCathedralProbe};

fn triangles() -> CathedralProbe {
    CathedralProbe::from_edge_list(
        6,
        &[
            (0, 1, 1.0),
            (1, 2, 1.0),
            (0, 2, 1.0),
            (3, 4, 1.0),
            (4, 5, 1.0),
            (3, 5, 1.0),
        ],
    )
}

#[test]
fn sparse_fiedler_of_a_long_path() {
    let edges: Vec<_> = (0..199).map(|i| (i, i + 1, 1.0)).collect();
    let got = SparseCathedralProbe::from_edges(200, &edges).fiedler_value();
    let want = 2.0 - 2.0 * (std::f64::consts::PI / 200.0).cos();
    assert!((got - want).abs() < 1e-8, "{got} {want}");
}

#[test]
fn sparse_fiedler_of_two_triangles_is_zero() {
    let sparse = SparseCathedralProbe::from(&triangles());
    assert_eq!(sparse.fiedler_value(), 0.0);
}

#[test]
fn cheeger_bounds_are_in_order() {
    let p = CathedralProbe::from_edge_list(2, &[(0, 1, 10.0)]);
    assert!(p.cheeger_upper_bound() >= p.cheeger_lower_bound());
}

#[test]
fn resistance_between_components_is_infinite() {
    assert_eq!(triangles().effective_resistance(0, 3), f64::INFINITY);
}

#[test]
fn two_triangles_make_two_clusters() {
    let c = triangles().spectral_cluster(2);
    assert!(
        c[0] == c[1] && c[1] == c[2] && c[3] == c[4] && c[4] == c[5] && c[0] != c[3],
        "{c:?}"
    );
}
