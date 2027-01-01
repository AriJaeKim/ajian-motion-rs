//! Five-knot control window and 12-component style residual.
use super::weights::table;
pub fn condition(speed: f64, cadence: f64, running: f64, turn: f64, stats: [f64; 8]) -> [f64; 21] {
    let x = [
        speed / 2.,
        speed.max(0.).sqrt(),
        cadence / 142.,
        speed * 120. / cadence.max(60.) / 1.8,
        running,
        0.,
        turn.clamp(-0.3, 0.3),
        0.,
        1.,
        0.,
        0.,
        0.,
        0.,
    ];
    let mut c = [0.; 21];
    let (cm, cs, em, es) = (
        table("predict/cm"),
        table("predict/cs"),
        table("predict/em"),
        table("predict/es"),
    );
    for i in 0..13 {
        c[i] = (x[i] - cm.at(i)) / cs.at(i)
    }
    for (i, j) in [2, 3, 4].into_iter().enumerate() {
        c[i + 13] = (stats[j] - em.at(i)) / es.at(i);
        c[i + 17] = 1.;
    }
    c
}
fn dense<const N: usize>(x: &[f64], weights: &str, bias: &str, act: bool) -> [f64; N] {
    let w = table(weights);
    let b = table(bias);
    assert_eq!(w.shape, [N, x.len()]);
    std::array::from_fn(|i| {
        let z = x
            .iter()
            .enumerate()
            .map(|(j, v)| v * w.at(i * x.len() + j))
            .sum::<f64>()
            + b.at(i);
        if act {
            z / (1. + (-z.clamp(-40., 40.)).exp())
        } else {
            z
        }
    })
}
pub fn forward(context: &[[f64; 21]; 5], style: &[f64; 12]) -> [f64; 750] {
    macro_rules! layer {
        ($x:expr,$name:literal,$n:literal,$act:expr) => {
            dense::<$n>(
                $x,
                concat!("predict/", $name, ".weight"),
                concat!("predict/", $name, ".bias"),
                $act,
            )
        };
    }
    let mut flat = [0.; 320];
    for (chunk, c) in flat.as_chunks_mut::<64>().0.iter_mut().zip(context) {
        let e = layer!(c, "control.0", 96, true);
        chunk.copy_from_slice(&layer!(&e, "control.2", 64, true));
    }
    let a = layer!(&flat, "middle.0", 192, true);
    let b = layer!(&a, "middle.2", 192, true);
    let mut u = layer!(&b, "baseline", 750, false);
    let mut latent = [0.; 204];
    latent[..192].copy_from_slice(&b);
    latent[192..].copy_from_slice(style);
    let y = layer!(&latent, "detail.0", 192, true);
    let y = layer!(&y, "detail.2", 192, true);
    let detail = layer!(&y, "detail.4", 750, false);
    for (v, d) in u.iter_mut().zip(detail) {
        *v += d;
    }
    u
}
