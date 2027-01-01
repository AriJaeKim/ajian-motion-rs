//! JSON bridge for tools/parity64.py. No Python dependency in the library.
use ajian_motion::{
    check,
    compose::Side,
    conversational_hands::{Cue, SIDES, plan},
    digits::Pose51,
    gesture_pose,
    stride::{self, course::Gait},
};
use serde_json::{Value, json};
fn rows(poses: &[Pose51]) -> Vec<Vec<f64>> {
    poses
        .iter()
        .map(|p| {
            p.root_pos
                .to_array()
                .into_iter()
                .chain(p.rotations.iter().flat_map(|q| q.to_array()))
                .collect()
        })
        .collect()
}
fn main() {
    let req: Value = serde_json::from_reader(std::io::stdin()).unwrap();
    let sec = req["duration"].as_f64().unwrap();
    let result = match req["mode"].as_str().unwrap() {
        "stride" => {
            let gait: Gait = serde_json::from_value(req["kind"].clone()).unwrap();
            let v = req["speed"].as_f64().unwrap();
            let turn = req["turn"].as_f64().unwrap();
            let p =
                stride::generate(gait, v, sec, turn, req["seed"].as_u64().unwrap() as u32).unwrap();
            json!({"poses":rows(&p),"frames":stride::course::trajectory(gait,v,sec,turn).unwrap()})
        }
        "route" => {
            let levels: Vec<_> = serde_json::from_value(req["levels"].clone()).unwrap();
            let turns: Vec<_> = serde_json::from_value(req["turns"].clone()).unwrap();
            let sharpness = req["sharpness"].as_f64().unwrap_or(0.66);
            let seed = u32::try_from(req["seed"].as_u64().unwrap_or(244)).unwrap();
            let p = stride::route(&levels, &turns, sharpness, seed, req["lead"] == "left").unwrap();
            json!({"poses":rows(&p),"frames":stride::course::route(&levels,&turns,sharpness).unwrap()})
        }
        "model" => {
            let ctx = serde_json::from_value(req["context"].clone()).unwrap();
            let style = serde_json::from_value(req["style"].clone()).unwrap();
            json!(stride::inference::forward(&ctx, &style).as_slice())
        }
        _ => {
            let mut p: Vec<_> = req["poses"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| Pose51::from_row(&std::array::from_fn(|i| row[i].as_f64().unwrap())))
                .collect();
            let cues: Vec<Cue> = serde_json::from_value(req["cues"].clone()).unwrap();
            let busy: Vec<_> = serde_json::from_value(req["reserved"].clone()).unwrap();
            let d = plan(&cues, &busy, Side::Right).unwrap();
            let samples: Vec<_> = d
                .iter()
                .map(|v| {
                    (0..p.len())
                        .map(|i| SIDES.map(|s| v.sample(s, sec * i as f64 / (p.len() - 1) as f64)))
                        .collect::<Vec<_>>()
                })
                .collect();
            let metrics = check::measure(&p, sec).unwrap();
            gesture_pose::overlay(&mut p, sec, &d).unwrap();
            json!({"decisions":d,"samples":samples,"poses":rows(&p),"report":check::report("test",&metrics),"metrics":metrics})
        }
    };
    serde_json::to_writer(std::io::stdout(), &result).unwrap();
}
