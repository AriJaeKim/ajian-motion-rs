use super::{
    arms, balance,
    course::{HZ, smooth},
    feet,
    noise::Noise,
    phase::*,
    timeline::{Step, grad},
};
use crate::digits::{BODY_PACKED_INDICES, Pose51, bone};
use crate::types::Detail;
use glam::{DQuat as Q, DVec3 as V, EulerRot};
use std::f64::consts::TAU;
pub(super) fn xyz(x: f64, y: f64, z: f64) -> Q {
    Q::from_euler(EulerRot::ZYX, z, y, x)
}
pub(super) fn ry(y: f64) -> Q {
    Q::from_rotation_y(y)
}
pub(super) fn align(a: V, b: V) -> Q {
    let a = a.normalize();
    let b = b.normalize();
    let c = a.dot(b);
    if c < -0.99999999 {
        return Q::from_rotation_arc(a, b);
    }
    Q::from_vec4(a.cross(b).extend(1. + c)).normalize()
}
fn torso(a: &[Step], world: &mut [[Q; 51]], rng: &mut Noise, t: &[f64]) {
    let n = a.len();
    let balance = rng.series(t, 1.11, 0.96, 0.);
    let gaze = rng.series(t, 0.74, 0.012, 0.);
    let rad = 1f64.to_radians();
    for (i, (s, q)) in a.iter().zip(world).enumerate() {
        let b = balance[i] * 0.85;
        let z = s.steer;
        let y = s.y;
        let d = s.sprint;
        let breath = ((TAU * (t[i] / 3.76 + 0.15)).sin() + 0.29 * (TAU * t[i] / 1.93).sin()) * 0.85;
        let mut fwd = y[8] * 0.73 + rad * (1.78 + 0.28 * breath) + z.lean;
        let bend = y[7] * 0.84 + z.side;
        let twist = y[5] + z.pose;
        let roll = y[6] * 1.04 + z.tilt;
        let z0 = y[4] + z.roll;
        let y0 = y[3] + z.yaw;
        let mut mid = limit(
            (fwd - 0.51 * s.hip_pitch - 0.042) / 0.49,
            -0.48,
            0.58,
            0.015,
        );
        let midroll = mix(
            limit((-bend - 0.49 * z0) / 0.51, -0.28, 0.28, 0.015),
            limit((-bend - 0.53 * z0) / 0.47, -0.49, 0.49, 0.029),
            ease(z.bank.abs(), 0.034, 0.258),
        );
        let mut chest = fwd * 0.62 + rad * (4.25 + 0.48 * breath) + 0.28 * z.lean;
        if s.power > 0. {
            let mass = limit(d[9] + 0.015, 0.276, 0.675, 0.031);
            mid = mix(
                mid,
                limit(
                    (mass - 0.055 - 0.553 * s.hip_pitch) / 0.447 + z.lean * 1.32,
                    0.205,
                    1.08,
                    0.03,
                ),
                s.power,
            );
            fwd = mix(fwd, mass + 0.65 * z.lean, s.power);
            chest = mix(
                chest,
                limit(
                    0.877 * d[8] + 0.097 * d[9] + 0.45 * z.lean,
                    0.265,
                    0.91,
                    0.025,
                ),
                s.power,
            );
        }
        q[1] = ry(s.h + mix(y0, twist, 0.61)) * xyz(mid, 0., midroll);
        q[2] = ry(s.h + twist * 0.91) * xyz(chest, 0., roll * 0.76 - bend * 0.22);
        let nx = limit(-y[9] * 2.51, -0.125, 0.125, 0.015);
        let turn = smooth(i, n, 0.047 * HZ, |j| a[j].y[5] + a[j].steer.pose) * 0.33
            + b * 0.88 * rad
            + z.gaze;
        let look = b * 1.8 * rad + gaze[i] * 0.85;
        let nod = fwd * 0.087 + grad(n, i, |j| a[j].vertical) * 0.071 - 0.009 * breath + 0.008 * b;
        q[3] = ry(s.h + turn * 0.80 + look * 0.36)
            * xyz(
                0.24 * chest + nod * 0.55 + rad * 3.8,
                0.,
                nx * 0.8 - roll * 0.16,
            );
        q[4] = ry(s.h + turn + look)
            * xyz(
                rad * (1.1 + s.run * 1.88) + nod + z.eyes,
                0.,
                nx * 0.26 + 0.012 * b - bend * 0.12,
            );
        if s.power > 0. {
            let drive = limit(d[13] * 0.237 + 0.034, -0.137, 0.303, 0.025);
            let heading = s.h + z.gaze + look * 0.66 + 0.277 * twist + 0.18 * d[12];
            q[3] = q[3].slerp(
                ry(heading * 0.80 + s.h * 0.20) * xyz(0.62 * chest + nod * 0.62, 0., 0.51 * roll),
                s.power,
            );
            q[4] = q[4].slerp(
                ry(heading) * xyz(drive + 0.39 * nod + z.eyes, 0., 0.34 * roll + 0.22 * d[14]),
                s.power,
            );
        }
        q[5] = ry(s.h + twist + 0.81 * rad) * xyz(chest, 0., roll);
        q[24] = ry(s.h + twist - 0.81 * rad) * xyz(chest, 0., roll);
    }
}
pub(super) fn render(
    a: &mut [Step],
    rng: &mut Noise,
    t: &[f64],
    schedule: Option<&super::course::Schedule>,
    detail: Detail,
) -> Result<Vec<Pose51>, &'static str> {
    let mut world = vec![[Q::IDENTITY; 51]; a.len()];
    feet::solve(a, &mut world, schedule);
    torso(a, &mut world, rng, t);
    if schedule.is_some() {
        for (s, q) in a.iter().zip(&mut world) {
            super::changes::response(s, q);
        }
    }
    arms::apply(a, &mut world, rng, t, detail);
    let mut last = [Q::IDENTITY; 51];
    let mut poses: Vec<_> = match detail {
        Detail::Full => a
            .iter()
            .zip(world)
            .map(|(s, q)| Pose51 {
                root_pos: s.root,
                rotations: std::array::from_fn(|j| {
                    let mut v = if j == 0 {
                        q[j]
                    } else {
                        q[bone(j).0].inverse() * q[j]
                    }
                    .normalize();
                    if v.dot(last[j]) < 0. {
                        v = -v
                    }
                    last[j] = v;
                    v
                }),
            })
            .collect(),
        Detail::Body => a
            .iter()
            .zip(world)
            .map(|(s, q)| {
                let mut rotations = [Q::IDENTITY; 51];
                for &j in &BODY_PACKED_INDICES {
                    let mut v = if j == 0 {
                        q[j]
                    } else {
                        q[bone(j).0].inverse() * q[j]
                    }
                    .normalize();
                    if v.dot(last[j]) < 0. {
                        v = -v
                    }
                    last[j] = v;
                    rotations[j] = v;
                }
                Pose51 {
                    root_pos: s.root,
                    rotations,
                }
            })
            .collect(),
    };
    if a.iter().any(|s| s.power > 0.) {
        balance::flight(a, &mut poses, detail)?;
    }
    Ok(poses)
}
