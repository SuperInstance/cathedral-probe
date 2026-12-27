// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use cathedral_probe::CathedralProbe;
    let mut probe = CathedralProbe::new(vec!["web", "api", "db"]);
    probe.connect("web", "api", 1.0).unwrap();
    probe.connect("api", "db", 1.0).unwrap();
    assert!(probe.fiedler_value() > 0.0);
}
