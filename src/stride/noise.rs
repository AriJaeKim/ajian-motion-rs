//! SeedSequence mixing, PCG64 and a 256-strip normal sampler. Rebuild strip
//! boundaries from their area instead of storing a second lookup asset.
use std::sync::OnceLock;
pub(super) struct Noise {
    state: u128,
    inc: u128,
}
fn hash(x: u32, key: &mut u32, mul: u32) -> u32 {
    let y = x ^ *key;
    *key = key.wrapping_mul(mul);
    let z = y.wrapping_mul(*key);
    z ^ (z >> 16)
}
impl Noise {
    pub fn new(seed: u64) -> Self {
        let mut key = 0x43b0d7e5;
        let mut pool =
            [seed as u32, (seed >> 32) as u32, 0, 0].map(|x| hash(x, &mut key, 0x931e8875));
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    let z = pool[j]
                        .wrapping_mul(0xca01f9dd)
                        .wrapping_sub(hash(pool[i], &mut key, 0x931e8875).wrapping_mul(0x4973f715));
                    pool[j] = z ^ (z >> 16);
                }
            }
        }
        key = 0x8b51f9dd;
        let words: [u128; 8] =
            std::array::from_fn(|i| hash(pool[i % 4], &mut key, 0x58f38ded) as u128);
        let pair = |i: usize| {
            (words[i] << 64) | (words[i + 1] << 96) | words[i + 2] | (words[i + 3] << 32)
        };
        let inc = pair(4) << 1 | 1;
        let mut r = Self {
            state: inc.wrapping_add(pair(0)),
            inc,
        };
        r.next();
        r
    }
    fn next(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(0x2360ed051fc65da44385df649fccf645)
            .wrapping_add(self.inc);
        ((self.state >> 64) as u64 ^ self.state as u64).rotate_right((self.state >> 122) as u32)
    }
    pub fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / 9007199254740992.
    }
    pub fn normal(&mut self) -> f64 {
        const R: f64 = 3.654152885361009;
        static X: OnceLock<[f64; 256]> = OnceLock::new();
        let x = X.get_or_init(|| {
            let area = 0.004928673233974655;
            let mut x = [0.; 256];
            x[255] = R;
            x[0] = area / (-0.5 * R * R).exp();
            for k in (2..=255).rev() {
                x[k - 1] = (-2. * (area / x[k] + (-0.5 * x[k] * x[k]).exp()).ln()).sqrt();
            }
            x
        });
        loop {
            let bits = self.next();
            let i = (bits & 255) as usize;
            let m = (bits >> 9) & ((1 << 52) - 1);
            let v = m as f64 * x[i] / 4503599627370496.;
            let sign = if bits & 256 == 0 { 1. } else { -1. };
            let edge = if i == 1 { 0. } else { x[(i + 255) % 256] };
            if v < edge {
                return sign * v;
            }
            if i == 0 {
                loop {
                    let u = -(-self.uniform()).ln_1p() / R;
                    if -2. * (-self.uniform()).ln_1p() > u * u {
                        return if (m >> 8) & 1 != 0 { -R - u } else { R + u };
                    }
                }
            }
            let f = |a: f64| (-0.5 * a * a).exp();
            if f(x[i]) + self.uniform() * (f(edge) - f(x[i])) < f(v) {
                return sign * v;
            }
        }
    }
    pub fn series(&mut self, axis: &[f64], grain: f64, sd: f64, offset: f64) -> Vec<f64> {
        let start = (axis[0] / grain + offset).floor() - 2.;
        let n = ((axis[axis.len() - 1] / grain + offset).ceil() + 3. - start) as usize;
        let mut values: Vec<_> = (0..n).map(|_| self.normal().clamp(-2., 2.)).collect();
        let second = derivatives(&values);
        for v in &mut values {
            *v *= sd;
        }
        axis.iter()
            .map(|x| {
                let q = x / grain + offset - start;
                let i = q.floor() as usize;
                let t = q - i as f64;
                cubic(
                    values[i],
                    values[i + 1],
                    second[i] * sd,
                    second[i + 1] * sd,
                    t,
                )
            })
            .collect()
    }
}
/// Unit-spaced not-a-knot cubic spline, with endpoint equations eliminated.
pub(super) fn derivatives(y: &[f64]) -> Vec<f64> {
    let n = y.len();
    let mut d = vec![0.; n];
    let mut c = vec![0.; n];
    for i in 1..n - 1 {
        let r = y[i + 1] - 2. * y[i] + y[i - 1];
        if i == 1 || i == n - 2 {
            d[i] = r;
        } else {
            c[i] = 1. / (4. - c[i - 1]);
            d[i] = (6. * r - d[i - 1]) * c[i];
        }
    }
    for i in (1..n - 1).rev() {
        d[i] -= c[i] * d[i + 1];
    }
    d[0] = 2. * d[1] - d[2];
    d[n - 1] = 2. * d[n - 2] - d[n - 3];
    d
}
pub(super) fn cubic(a: f64, b: f64, l: f64, r: f64, t: f64) -> f64 {
    let u = 1. - t;
    a * u + b * t + ((u * u * u - u) * l + (t * t * t - t) * r) / 6.
}
#[test]
fn seeded_draws() {
    let mut r = Noise::new(244);
    assert_eq!(r.state, 176235165494842912964145893726511271128);
    for v in [
        -0.44316236,
        0.71071219,
        -1.6856472,
        0.47768038,
        1.10035925,
        0.35887815,
    ] {
        assert!((r.normal() - v).abs() < 1e-8)
    }
}
