//! Human-readable diagnostics for public 207-column motion tracks.
use super::{Kind, Measurements, measure};
use crate::digits::{Pose51, ROW_LEN};
use serde::Deserialize;
use std::io::{self, BufReader};
use std::path::Path;

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Self::Slide => "slide",
            Self::Dip => "dip",
            Self::Pop => "pop",
            Self::Fingers => "fingers",
            Self::Follow => "follow",
            Self::Fall => "fall",
            Self::Load => "load",
            Self::Grip => "grip",
            Self::Balance => "balance",
        }
    }
}

/// Render the largest incident in each category and a chronological watch list.
pub fn report(name: &str, m: &Measurements) -> String {
    use Kind::*;
    let mut rows = vec![format!(
        "{name} | {:.2} s | {} frames at {} fps",
        m.seconds, m.frames, m.fps
    )];
    let mut watch = Vec::new();
    for kind in [Slide, Dip, Pop, Fingers, Follow, Fall, Load, Grip, Balance] {
        let mut items = m.found.iter().filter(|e| e.kind == kind);
        let label = kind.name();
        let mut line = if let Some(first) = items.next() {
            let mut worst = first;
            let mut more = 0;
            for e in items {
                more += 1;
                if e.value > worst.value {
                    worst = e;
                }
            }
            watch.push((worst.at, label));
            let suffix = if more > 0 {
                format!(" | {more} more")
            } else {
                String::new()
            };
            format!("{} | at {:.2} s{suffix}", worst.text, worst.at)
        } else {
            match kind {
                Slide => format!(
                    "no heel or ball travels over 1.0 cm while down ({} plants, most {:.1} cm)",
                    m.plants,
                    m.slide * 100.
                ),
                Dip | Follow => continue,
                Pop => format!(
                    "every joint keeps to the path its neighbouring frames trace (most {:.1} cm off)",
                    m.pop * 100.
                ),
                Fingers => format!(
                    "no digit turns over 120 degrees from rest (most {:.0})",
                    m.fold
                ),
                Fall => format!("the mass centre drops at {:.1} g at most", m.fall.max(0.)),
                Load => format!("the feet carry {:.1} body weights at most", m.load),
                Grip => format!("the feet need a friction of {:.1} at most", m.grip),
                Balance if m.stood != 0. => format!(
                    "the weight stays over the feet through {:.1} s of standing ({:.0} cm outside at most)",
                    m.stood,
                    m.lean * 100.
                ),
                Balance => "not judged, the footing never stays the same for 0.6 s".into(),
            }
        };
        if kind == Fall {
            if let Some(g) = m.flight {
                line.push_str(&format!(
                    " | {} flights fall at {g:.2} g on average",
                    m.flights
                ));
            }
            line.push_str(" (free fall is 1 g)");
        }
        rows.push(format!("{label:<8} {line}"));
    }
    if m.level.abs() >= super::DIP_M {
        rows.push(format!(
            "level    the feet stand {:.1} cm {} y = 0",
            m.level.abs() * 100.,
            if m.level > 0. { "above" } else { "below" }
        ));
    }
    if !m.props.is_empty() {
        rows.push(format!(
            "props    {} | only the floor is counted as support",
            m.props.join(", ")
        ));
    }
    watch.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(b.1)));
    let summary = if watch.is_empty() {
        "nothing over the limits".into()
    } else {
        watch
            .into_iter()
            .map(|(t, k)| format!("{t:.2} s {k}"))
            .collect::<Vec<_>>()
            .join(" | ")
    };
    rows.push(format!("watch    {summary}"));
    rows.join("\n")
}

/// Read one public JSON motion track. Prop names are informational only.
pub fn check(path: impl AsRef<Path>) -> io::Result<(Measurements, String)> {
    #[derive(Deserialize)]
    struct Track {
        duration: f64,
        poses: Vec<Vec<f64>>,
        #[serde(default)]
        props: Option<std::collections::BTreeMap<String, serde::de::IgnoredAny>>,
    }
    let path = path.as_ref();
    let track: Track = serde_json::from_reader(BufReader::new(std::fs::File::open(path)?))?;
    let poses: Vec<_> = track
        .poses
        .into_iter()
        .map(|row| {
            let data: &[f64; ROW_LEN] = row.as_slice().try_into().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "expected 207 values per row")
            })?;
            Ok(Pose51::from_row(data))
        })
        .collect::<io::Result<_>>()?;
    let mut m = measure(&poses, track.duration)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if let Some(props) = track.props {
        m.props = props.into_keys().collect();
    }
    let text = report(&path.file_name().unwrap_or_default().to_string_lossy(), &m);
    Ok((m, text))
}
