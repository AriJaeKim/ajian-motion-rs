//! Typed, immutable views into the build-time decoded stride-v1 tables.
#[derive(Clone, Copy)]
pub(super) struct Table {
    pub shape: &'static [usize],
    pub dtype: &'static str,
    pub data: &'static [u8],
}
include!(concat!(env!("OUT_DIR"), "/tables.rs"));
impl Table {
    pub fn at(self, i: usize) -> f64 {
        match self.dtype {
            "<f8" => f64::from_le_bytes(self.data[8 * i..8 * i + 8].try_into().unwrap()),
            "<f4" | "<c8" => {
                f32::from_le_bytes(self.data[4 * i..4 * i + 4].try_into().unwrap()) as f64
            }
            _ => panic!("expected numerical table"),
        }
    }
    pub fn bracket(self, x: f64) -> (usize, f64) {
        let mut i = 0;
        while i + 2 < self.shape[0] && self.at(i + 1) < x {
            i += 1
        }
        (
            i,
            ((x - self.at(i)) / (self.at(i + 1) - self.at(i))).clamp(0., 1.),
        )
    }
}
