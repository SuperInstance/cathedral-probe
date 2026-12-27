//! Basic example for `cathedral-probe`, from the README quick-start (verified as a doctest where the crate includes it).
#![allow(unused_variables, unused_mut)]

use cathedral_probe::CathedralProbe;

fn main() {
    let mut probe = CathedralProbe::new(vec!["web", "api", "db", "cache"]);
    probe.connect("web", "api", 1.0).unwrap();
    probe.connect("api", "db", 1.0).unwrap();
    probe.connect("api", "cache", 0.5).unwrap();

    println!("Fiedler value: {:.3}", probe.fiedler_value());
    println!("Is healthy: {}", probe.is_healthy(0.1));
    println!("Cheeger upper bound: {:.3}", probe.cheeger_upper_bound());
}
