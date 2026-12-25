//! Temporary: prints where the time goes.
#![allow(warnings, clippy::all, clippy::pedantic, clippy::nursery, clippy::restriction)]
use num_complex::Complex;
use wgridrs::{Options, Real, WTerm};
use wgridrs_testkit::{Array, DEVICE};
fn show<T: Real>(one: T, size: usize, times: usize, epsilon: f64) {
    let array = Array { stations: 64, radius: 4.0e3, latitude: -0.536, seed: 0 };
    let o = array.observe(-0.8, times, (0..64).map(|i| 1.1e9 + 4e6 * f64::from(i)).collect());
    let v = vec![Complex::new(one, one); o.baselines().visibilities()];
    for i in 0..if std::env::args().nth(1).is_some_and(|a| a != "many") { 2 } else { 5 } {
        let options: Options<'_, T> = Options { w_term: WTerm::Correct { divide_by_n: false }, epsilon, device: DEVICE, ..Options::default() };
        eprintln!("== {} {size} grid {i}", std::any::type_name::<T>());
        let t = std::time::Instant::now();
        let p = wgridrs::plan(o.baselines(), &o.geometry(size), options.clone()).unwrap();
        let image = wgridrs::grid(&p, &v);
        eprintln!("T total {:.1?}", t.elapsed());
        eprintln!("== {} {size} degrid {i}", std::any::type_name::<T>());
        let t = std::time::Instant::now();
        let p = wgridrs::plan(o.baselines(), &o.geometry(size), options).unwrap();
        let v = wgridrs::degrid(&p, &image);
        eprintln!("T total {:.1?} {}", t.elapsed(), v.len());
    }
}
fn main() {
    let small = std::env::args().nth(1).is_some_and(|a| a == "small");
    if std::env::args().nth(1).is_some_and(|a| a == "many") {
        show(1.0_f32, 2048, 10, 1e-4);
        show(1.0_f32, 1024, 128, 1e-4);
        return;
    }
    let s = if small { 4 } else { 1 };
    show(1.0_f64, 2048 / s, 10, 1e-10);
    show(1.0_f32, 2048 / s, 10, 1e-4);
    show(1.0_f32, 4096 / s, 20, 1e-4);
    show(1.0_f64, 2048 / s, 10, 1e-10);
}
