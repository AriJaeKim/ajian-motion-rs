use super::{
    course::{HZ, smooth},
    phase::{ease, limit, mix},
    timeline::{Step, grad, shift},
    weights::table,
};
#[derive(Default, Clone, Copy)]
pub(super) struct Steer {
    pub yaw: f64,
    pub pose: f64,
    pub gaze: f64,
    pub side: f64,
    pub roll: f64,
    pub tilt: f64,
    pub arms: f64,
    pub lean: f64,
    pub outside: f64,
    pub bank: f64,
    pub arm_bank: f64,
    pub eyes: f64,
}
fn regress<const N: usize>(key: &str, x: &[f64]) -> [f64; N] {
    let w = table(key);
    std::array::from_fn(|i| x.iter().enumerate().map(|(j, v)| v * w.at(j * N + i)).sum())
}
pub(super) fn apply(a: &mut [Step]) {
    let n = a.len();
    let h: Vec<_> = a.iter().map(|s| s.h).collect();
    let ahead = |i: usize, dt| shift(n, i, dt, |j| h[j]) - h[i];
    let acc = |i: usize| grad(n, i, |j| h[j]) * a[i].frame.speed;
    let raw: Vec<[f64; 4]> = (0..n)
        .map(|i| {
            let mut v = [0.; 19];
            for j in 0..9 {
                v[j] = ahead(i, table("steer/delays").at(j));
                v[j + 9] = v[j] * ((a[i].frame.speed - 1.43) / 1.95).clamp(-0.5, 1.6);
            }
            v[18] = acc(i);
            regress("steer/coeff", &v)
        })
        .collect();
    let angle: Vec<_> = (0..n).map(|i| smooth(i, n, 0.076 * HZ, |j| h[j])).collect();
    let rate: Vec<_> = (0..n)
        .map(|i| grad(n, i, |k| smooth(k, n, 0.128 * HZ, |j| h[j])))
        .collect();
    let mut corner: Vec<[f64; 4]> = Vec::new();
    let mut bank: Vec<[f64; 7]> = Vec::new();
    for (i, s) in a.iter().enumerate() {
        let speed = s.frame.speed;
        let before = angle[i] - shift(n, i, -0.355, |j| angle[j]);
        let after = shift(n, i, 0.34, |j| angle[j]) - angle[i];
        let r = grad(n, i, |j| angle[j]);
        let line = r * speed;
        let q = ((speed - 2.43) * 0.85).tanh();
        corner.push(regress(
            "corner/coeff",
            &[
                line * 0.22,
                r * 0.4,
                before,
                after,
                (line * 0.28).tanh(),
                (r * 0.55).tanh(),
                q * before,
                q * after,
            ],
        ));
        let steer = 0.82 * rate[i] + 0.18 * shift(n, i, 0.12, |j| rate[j]);
        let theta = limit((speed * steer).atan2(9.81), -0.509, 0.509, 0.062);
        bank.push(regress(
            "bank/beta",
            &[
                theta,
                theta * (speed.clamp(0.75, 5.2) - 3.23) * 0.57,
                theta * (steer.abs() - 1.),
                (ahead(i, 0.19) + ahead(i, -0.19)) / 0.19 * 0.18,
            ],
        ));
    }
    let soft = |x: f64, r: f64| (x / r).tanh() * r;
    for i in 0..n {
        let v = a[i].frame.speed;
        let r = a[i].run;
        let [hip, chest, eye, lean] =
            std::array::from_fn(|k| smooth(i, n, 0.061 * HZ, |j| raw[j][k]));
        let load = ease(v, 0.10, 0.72);
        let yaw = load * soft(0.58 * hip, 0.128);
        let pose = load
            * soft(
                (0.83 - 0.26 * r) * chest + (0.17 + 0.26 * r) * ahead(i, 0.083),
                0.249,
            );
        let mut gaze = soft(0.81 * eye + 0.19 * ahead(i, 0.237), 0.627);
        let mut side = load * soft(0.79 * lean + 0.21 * grad(n, i, |j| h[j]) * v * 0.062, 0.258);
        let mut roll = -0.52 * side;
        let mut tilt = -0.85 * side;
        let [offset, l, z, g] = std::array::from_fn(|k| smooth(i, n, 0.067 * HZ, |j| corner[j][k]));
        let u = r * ease(v, 1.35, 2.34);
        side = mix(side, 0.61 * soft(l, 0.223) + 0.39 * side, u);
        roll = mix(roll, -0.50 * side, u);
        tilt = mix(tilt, 0.47 * soft(z, 0.212) - 0.57 * side, u);
        gaze = mix(
            gaze,
            soft(0.25 * g + 0.46 * ahead(i, 0.215) + 0.29 * gaze, 0.604),
            u,
        );
        let [l, overall, leg, waist, z, _, _] =
            std::array::from_fn(|k| smooth(i, n, 0.068 * HZ, |j| bank[j][k]));
        let w = r * ease(v, 1.45, 2.23);
        a[i].steer = Steer {
            yaw,
            pose,
            gaze,
            side: mix(side, l, 0.917 * w),
            roll: mix(roll, waist, 0.855 * w),
            tilt: mix(tilt, z, 0.78 * w),
            arms: 0.67 * pose + 0.13 * yaw,
            lean: (grad(n, i, |j| a[j].frame.speed) * 0.43).tanh() * 0.023,
            outside: mix(
                u * soft(offset, 0.124),
                limit(leg.sin() * 0.635, -0.301, 0.301, 0.023),
                0.84 * w,
            ),
            bank: w * overall,
            arm_bank: 0.655 * w * l,
            eyes: 0.014 * overall.abs() * w,
        };
    }
}
