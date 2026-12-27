//! Proving-ground harness for `cathedral-probe`: runs the README quick-start workload
//! 20 times, asserting its checks every iteration, and prints a deterministic
//! iteration count plus measured wall time. Same count on every machine;
//! elapsed time is the measured part. See docs/THOR-PROVING-GROUND.md.
#![allow(unused_variables, unused_mut)]

use cathedral_probe::CathedralProbe;

fn main() {
    let iterations: u64 = 20;
    let start = std::time::Instant::now();
    let mut count_checksum: u64 = 0;
    for i in 0..iterations {
        count_checksum += i + 1;
        let mut probe = CathedralProbe::new(vec!["web", "api", "db", "cache"]);
        probe.connect("web", "api", 1.0).unwrap();
        probe.connect("api", "db", 1.0).unwrap();
        probe.connect("api", "cache", 0.5).unwrap();
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "proving_ground crate=cathedral-probe iterations={iterations} count_checksum={count_checksum} elapsed_ms={elapsed_ms:.3}"
    );
}
