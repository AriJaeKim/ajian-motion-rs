//! Banded regularized least squares for simultaneous knee and support constraints.
use super::{
    course::{HZ, smooth},
    feet::{Foot, rocker, soft},
    phase::*,
    pose::ry,
    timeline::Step,
};
use crate::digits::{Pose51, bone};
use crate::types::Detail;
use glam::{DQuat as Q, DVec3 as V};
/// Symmetric positive definite lower band, stored by column.
fn cholesky<const B: usize>(a: &mut [[f64; B]], b: &mut [f64]) {
    let n = b.len();
    for i in 0..n {
        let width = B.min(n - i);
        let d = a[i][0].sqrt();
        a[i][0] = d;
        b[i] /= d;
        for j in 1..width {
            a[i][j] /= d;
            b[i + j] -= a[i][j] * b[i];
        }
        for j in 1..width {
            for k in j..width {
                a[i + j][k - j] -= a[i][j] * a[i][k];
            }
        }
    }
    for i in (0..n).rev() {
        for j in 1..B.min(n - i) {
            b[i] -= a[i][j] * b[i + j];
        }
        b[i] /= a[i][0];
    }
}
fn regularizer(n: usize) -> Vec<[f64; 21]> {
    let mut m = vec![[0.; 21]; 10 * n];
    for (i, row) in m.iter_mut().enumerate() {
        row[0] = 1.;
        for (order, weights) in [
            [
                0.051, 0.064, 0.047, 0.047, 0.034, 0.034, 0.044, 0.044, 0.050, 0.050,
            ],
            [
                0.038, 0.052, 0.038, 0.038, 0.029, 0.029, 0.031, 0.031, 0.049, 0.049,
            ],
        ]
        .into_iter()
        .enumerate()
        {
            let coeff: &[f64] = if order == 0 {
                &[1., -1.]
            } else {
                &[1., -2., 1.]
            };
            let weight = (weights[i % 10] * HZ).powi(2 + 2 * order as i32);
            for (k, x) in coeff.iter().enumerate() {
                if i / 10 < k || i / 10 - k + coeff.len() > n {
                    continue;
                }
                for (j, y) in coeff.iter().skip(k).enumerate() {
                    row[j * 10] += weight * x * y;
                }
            }
        }
    }
    m
}
struct Contact {
    f: Foot,
    hip: V,
    da: f64,
    db: f64,
    dy: f64,
    dz: f64,
    dk: f64,
    forward: V,
}
impl Contact {
    fn new(f: Foot, r: f64, hip: V) -> Self {
        let release = ease(f.phase, 0.37 - 0.12 * r, 0.535 - 0.205 * r);
        let loose = 1. - f.lock;
        let flex = ease(f.pitch, 0.007, 0.205) * release;
        let da = (0.26 * loose + 0.97 * flex) * (0.126 + 0.047 * r)
            + ease(-f.pitch, 0.01, 0.229) * 0.049;
        let hinge = 1.
            - release
                * (1. - ease(f.phase, 0.543 - 0.184 * r, 0.678 - 0.161 * r))
                * ease(f.pitch, 0.05, 0.265)
                * (1. - r);
        Self {
            f,
            hip,
            da,
            db: da * hinge,
            dy: (0.014 + 0.044 * r) * (0.20 * loose + 0.80 * ease(f.lift, 0.002, 0.045)),
            dz: (0.016 + 0.055 * r) * loose,
            dk: (0.050 + 0.022 * r) * (0.76 + 0.35 * loose),
            forward: ry(f.yaw) * V::Z,
        }
    }
    fn patch(&self, x: &[f64], k: usize) -> Foot {
        let mut f = self.f;
        let (h, z) = rocker(f.pitch, f.toe);
        f.pitch += self.da * x[2 + k];
        f.toe += self.db * x[2 + k];
        let (h1, z1) = rocker(f.pitch, f.toe);
        f.ank +=
            V::Y * (h1 - h + self.dy * x[4 + k]) + self.forward * (z1 - z + self.dz * x[6 + k]);
        f.bend += self.dk * x[8 + k];
        f
    }
}
pub(super) fn solve(a: &mut [Step], feet: &mut [Vec<Foot>; 2], world: &[[Q; 51]]) {
    let n = a.len();
    let l = bone(44).1.length();
    let m = bone(45).1.length();
    let reach = |b: f64| l * l + m * m + 2. * l * m * b.cos();
    let mut rest = vec![0.; n];
    let mut weight = vec![0.; n];
    let contacts: Vec<[Contact; 2]> = a
        .iter()
        .enumerate()
        .map(|(i, s)| {
            std::array::from_fn(|k| {
                let f = feet[k][i];
                let hip = world[i][0] * bone(43 + k * 4).1;
                let diff = f.ank - s.root - hip;
                let y = diff.y
                    + (reach(f.bend) - diff.x * diff.x - diff.z * diff.z)
                        .max(0.078)
                        .sqrt();
                let w = (-(f.lift / 0.025).powi(2)).exp() * f.lock.clamp(0.005, 1.);
                rest[i] += (y - s.vertical) * w;
                weight[i] += w;
                let mut u = Contact::new(f, s.run, hip);
                if s.change.route {
                    let free = smooth(i, n, 0.047 * HZ, |j| {
                        feet[k][j].explicit * ease(feet[k][j].lift, 0.002, 0.024)
                    });
                    u.dy *= 1. - 0.624 * free;
                    u.dk *= 1. + 0.73 * free;
                    u.dz *= 1. - 0.33 * free;
                }
                u
            })
        })
        .collect();
    let sigma = (0.29 - 0.119 * a.iter().map(|s| s.run).sum::<f64>() / n as f64) * HZ;
    for (i, s) in a.iter_mut().enumerate() {
        s.root.y += smooth(i, n, sigma, |j| rest[j])
            / smooth(i, n, sigma, |j| weight[j]).max(0.0001)
            + s.vertical
            + s.bias;
    }
    if a[0].change.route {
        let base: Vec<_> = a.iter().map(|s| s.root.y).collect();
        for (i, s) in a.iter_mut().enumerate() {
            let mean = smooth(i, n, 0.108 * HZ, |j| base[j]);
            s.root.y +=
                s.change.weight * limit(0.885 - s.change.low - mean, -0.089, 0.082, 0.016) * 0.63;
        }
    }
    let bands = regularizer(n);
    let mut x = vec![0.; 10 * n];
    let axes = |s: &Step| {
        (
            V::Y * (0.0075 + 0.005 * s.run),
            ry(s.h) * V::Z * (0.0065 + 0.008 * s.run),
        )
    };
    for iter in 0..5 {
        let mut lhs = bands.clone();
        let mut rhs = vec![0.; 10 * n];
        for (i, s) in a.iter().enumerate() {
            let (dy, dz) = axes(s);
            let row = &x[i * 10..i * 10 + 10];
            let root = s.root + dy * row[0] + dz * row[1];
            let tol = 0.00073 + 0.0006 * s.run;
            for (k, c) in contacts[i].iter().enumerate() {
                let f = c.patch(row, k);
                let limb = f.ank - root - c.hip;
                let dir = limb.normalize();
                let dist = reach(f.bend).sqrt();
                let forward = dir.dot(c.forward);
                let mut jac = [0.; 10];
                jac[0] = -dir.dot(dy);
                jac[1] = -dir.dot(dz);
                let eps = 0.00025;
                let (h1, z1) = rocker(f.pitch + c.da * eps, f.toe + c.db * eps);
                let (h0, z0) = rocker(f.pitch - c.da * eps, f.toe - c.db * eps);
                jac[2 + k] = ((h1 - h0) * dir.y + (z1 - z0) * forward) / (2. * eps);
                jac[4 + k] = c.dy * dir.y;
                jac[6 + k] = c.dz * forward;
                jac[8 + k] = l * m * f.bend.sin() / dist * c.dk;
                let b = (jac.iter().zip(row).map(|(p, q)| p * q).sum::<f64>()
                    - (limb.length() - dist))
                    / tol;
                for (j, v) in jac.iter().enumerate() {
                    let idx = i * 10 + j;
                    rhs[idx] += v / tol * b;
                    for (p, u) in jac.iter().skip(j).enumerate() {
                        lhs[idx][p] += v / tol * (u / tol);
                    }
                }
            }
        }
        cholesky(&mut lhs, &mut rhs);
        for (u, v) in x.iter_mut().zip(rhs) {
            *u = mix(*u, v, if iter < 2 { 0.72 } else { 0.87 })
        }
    }
    let mut floor = vec![f64::NEG_INFINITY; n];
    for (i, s) in a.iter_mut().enumerate() {
        let (dy, dz) = axes(s);
        let row = &x[10 * i..];
        s.root += dy * row[0] + dz * row[1];
        for (k, c) in contacts[i].iter().enumerate() {
            let mut f = c.patch(row, k);
            let knee = limit(f.bend, 0.113 + 0.054 * s.run, 2.64, 0.026);
            f.ank = s.root + c.hip + reach(knee).sqrt() * (f.ank - s.root - c.hip).normalize();
            floor[i] = floor[i].max(rocker(f.pitch, f.toe).0 - f.ank.y);
            feet[k][i] = f;
        }
    }
    for (i, s) in a.iter_mut().enumerate() {
        let rise = smooth(i, n, 0.026 * HZ, |j| soft(floor[j], 0.0011));
        s.root.y += rise;
        for f in feet.iter_mut() {
            f[i].ank.y += rise;
        }
    }
}
pub(super) fn flight(a: &[Step], poses: &mut [Pose51], detail: Detail) -> Result<(), &'static str> {
    let n = a.len();
    let mut band = vec![[0.; 3]; n];
    let mut rhs = vec![0.; n];
    let samples: Vec<_> = poses
        .iter()
        .map(|p| {
            p.forward_kinematics_with_detail(detail)
                .map(crate::check::support)
                .ok_or("invalid flight pose")
        })
        .collect::<Result<_, _>>()?;
    let damping = (0.021 * HZ).powi(2);
    for i in 0..n {
        let sigma = 0.0002 + 0.0038 * smoother(samples[i].1, 0.002, 0.017);
        band[i][0] += (0.004 / sigma).powi(2);
        if i + 1 < n {
            band[i][0] += damping;
            band[i + 1][0] += damping;
            band[i][1] -= damping;
        }
        if i == 0 || i + 1 == n {
            continue;
        }
        let inertia = (HZ * HZ * sigma / 3.4).powi(2) * a[i].power;
        let b =
            inertia * (-9.81 / (HZ * HZ) - samples[i - 1].0 + 2. * samples[i].0 - samples[i + 1].0);
        let w = inertia + damping * damping;
        for (j, u) in [1., -2., 1.].into_iter().enumerate() {
            rhs[i - 1 + j] += u * b;
            for (k, v) in [1., -2., 1.].into_iter().skip(j).enumerate() {
                band[i - 1 + j][k] += u * v * w;
            }
        }
    }
    cholesky(&mut band, &mut rhs);
    for (p, x) in poses.iter_mut().zip(rhs) {
        p.root_pos.y += 0.014 * (x / 0.014).tanh();
    }
    Ok(())
}
