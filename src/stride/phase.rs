//! Interpolation on fitted speed tables and harmonic reconstruction.
use super::weights::{Table, table};
use std::f64::consts::TAU;
pub(super) fn ease(x: f64, a: f64, b: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}
pub(super) fn smoother(x: f64, a: f64, b: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * t * (10. - 15. * t + 6. * t * t)
}
pub(super) fn mix(a: f64, b: f64, u: f64) -> f64 {
    a + (b - a) * u
}
pub(super) fn limit(v: f64, lo: f64, hi: f64, s: f64) -> f64 {
    let soft = |x: f64| x.max(0.) + s * (-x.abs() / s).exp().ln_1p();
    hi - soft(hi - lo - soft(v - lo))
}
pub(super) fn pchip(n: usize, point: impl Fn(usize) -> (f64, f64), x: f64) -> f64 {
    let mut i = 0;
    while i + 2 < n && point(i + 1).0 < x {
        i += 1
    }
    let segment = |k| {
        let (a, b) = point(k);
        let (c, d) = point(k + 1);
        (c - a, (d - b) / (c - a))
    };
    let slope = |k: usize| {
        if n == 2 {
            return segment(0).1;
        }
        if k == 0 || k == n - 1 {
            let (h, m) = segment(if k == 0 { 0 } else { n - 2 });
            let (g, l) = segment(if k == 0 { 1 } else { n - 3 });
            let d = ((2. * h + g) * m - h * l) / (h + g);
            if d * m <= 0. {
                0.
            } else if l * m <= 0. && d.abs() > 3. * m.abs() {
                3. * m
            } else {
                d
            }
        } else {
            let (h, m) = segment(k - 1);
            let (g, l) = segment(k);
            if m * l <= 0. {
                0.
            } else {
                3. * (h + g) / ((2. * g + h) / m + (g + 2. * h) / l)
            }
        }
    };
    let (a, y) = point(i);
    let h = segment(i).0;
    let t = ((x - a) / h).clamp(0., 1.);
    mix(y, point(i + 1).1, t * t * (3. - 2. * t))
        + h * t * (1. - t) * ((1. - t) * slope(i) - t * slope(i + 1))
}
/// Interpolation is linear in the ordinates. Solve once for all channels.
pub(super) fn spline(grid: Table, x: f64) -> [f64; 16] {
    let n = grid.shape[0];
    assert!(n <= 16);
    let (i, t) = grid.bracket(x);
    let a = 1. - t;
    let step = |j| grid.at(j + 1) - grid.at(j);
    let h = step(i);
    let mut c = [0.; 16];
    let mut r = [0.; 16];
    let mut weights = [0.; 16];
    weights[i] = a;
    weights[i + 1] = t;
    r[i] = (a * a * a - a) * h * h / 6.;
    r[i + 1] = (t * t * t - t) * h * h / 6.;
    r[0] = 0.;
    r[n - 1] = 0.;
    for j in 1..n - 1 {
        let l = step(j - 1);
        let u = step(j);
        let diag = 2. * (l + u) - l * c[j - 1];
        c[j] = u / diag;
        r[j] = (r[j] - l * r[j - 1]) / diag;
    }
    for j in (1..n - 1).rev() {
        r[j] -= c[j] * r[j + 1];
        let left = 6. * r[j] / step(j - 1);
        let right = 6. * r[j] / step(j);
        weights[j - 1] += left;
        weights[j] -= left + right;
        weights[j + 1] += right;
    }
    weights
}
pub fn harmonics(phase: f64) -> [f64; 15] {
    let mut v = [1.; 15];
    for k in 1..=7 {
        (v[k + 7], v[k]) = (phase * TAU * k as f64).sin_cos();
    }
    v
}
pub fn stats(speed: f64, run: bool) -> [f64; 8] {
    let (grid, data) = if run {
        (table("run/velocity"), table("run/natural"))
    } else {
        (table("walk/velocity"), table("walk/natural"))
    };
    std::array::from_fn(|k| pchip(grid.shape[0], |i| (grid.at(i), data.at(i * 8 + k)), speed))
}
pub fn mean(speed: f64, phase: f64, run: bool) -> [f64; 50] {
    let (grid, data) = if run {
        (table("run/velocity"), table("run/coeff"))
    } else {
        (table("walk/velocity"), table("walk/coeff"))
    };
    let mut y = [0.; 50];
    let basis = harmonics(phase);
    for (i, w) in spline(grid, speed)
        .into_iter()
        .take(grid.shape[0])
        .enumerate()
    {
        for (k, b) in basis.iter().enumerate() {
            for (j, v) in y.iter_mut().enumerate() {
                *v += w * b * data.at((i * 15 + k) * 50 + j)
            }
        }
    }
    y
}
fn field<const N: usize>(
    v: f64,
    effort: f64,
    phase: f64,
    grid: Table,
    drive: Table,
    data: Table,
) -> [f64; N] {
    let a = spline(grid, v);
    let b = spline(drive, effort);
    let basis = harmonics(phase);
    let mut y = [0.; N];
    let m = data.shape[2];
    for (i, x) in a.iter().take(grid.shape[0]).enumerate() {
        for (j, z) in b.iter().take(drive.shape[0]).enumerate() {
            for k in 0..m {
                let f = x * z * basis[if k > m / 2 { k + 7 - m / 2 } else { k }];
                let off = ((i * drive.shape[0] + j) * m + k) * N;
                for (l, p) in y.iter_mut().enumerate() {
                    *p += f * data.at(off + l)
                }
            }
        }
    }
    y
}
pub fn running(speed: f64, effort: f64, phase: f64) -> [f64; 36] {
    field(
        speed,
        effort,
        phase,
        table("drive/vel"),
        table("drive/drive"),
        table("drive/coeff"),
    )
}
pub fn sprint(speed: f64, effort: f64, phase: f64) -> [f64; 79] {
    field(
        speed,
        effort,
        phase,
        table("sprint/speed"),
        table("sprint/drive"),
        table("sprint/data"),
    )
}

/// Cardinal weights on the small nonuniform release and digit grids.
/// Solve the transposed spline equations once per query.
pub(super) fn not_a_knot<const N: usize>(grid: Table, x: f64) -> [f64; N] {
    assert_eq!(grid.shape, [N]);
    let n = grid.shape[0];
    let (i, t) = grid.bracket(x);
    let h = |j| grid.at(j + 1) - grid.at(j);
    let mut a = [[0.; 11]; 10];
    let mut w = [0.; N];
    let u = 1. - t;
    w[i] = u;
    w[i + 1] = t;
    a[i][n] = (u * u * u - u) * h(i).powi(2) / 6.;
    a[i + 1][n] = (t * t * t - t) * h(i).powi(2) / 6.;
    for k in 1..n - 1 {
        a[k - 1][k] = h(k - 1);
        a[k][k] = 2. * (h(k - 1) + h(k));
        a[k + 1][k] = h(k);
    }
    for (j, k) in [(0, 0), (n - 1, n - 3)] {
        a[k][j] = h(k + 1);
        a[k + 1][j] = -h(k) - h(k + 1);
        a[k + 2][j] = h(k);
    }
    for j in 0..n {
        let d = a[j][j];
        for v in &mut a[j][j..=n] {
            *v /= d;
        }
        let pivot = a[j];
        for (k, row) in a.iter_mut().enumerate().take(n) {
            if j != k {
                let z = row[j];
                for l in j..=n {
                    row[l] -= pivot[l] * z;
                }
            }
        }
    }
    for j in 1..n - 1 {
        let l = 6. * a[j][n] / h(j - 1);
        let r = 6. * a[j][n] / h(j);
        w[j - 1] += l;
        w[j] -= l + r;
        w[j + 1] += r;
    }
    w
}
