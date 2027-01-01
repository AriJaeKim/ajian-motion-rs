//! Decode the pinned, C-order NumPy archive once at compile time. No path
//! from an archive member is used for filesystem access.
use std::{env, fmt::Write, fs, path::PathBuf};
fn short(b: &[u8]) -> usize {
    u16::from_le_bytes(b[..2].try_into().unwrap()) as usize
}
fn long(b: &[u8]) -> usize {
    u32::from_le_bytes(b[..4].try_into().unwrap()) as usize
}
fn main() {
    const MODEL: &str = "model/stride-v1.npz";
    println!("cargo:rerun-if-changed={MODEL}");
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let zip = fs::read(MODEL).unwrap();
    let mut b = &zip[..];
    let mut count = 0;
    let mut index = String::from("pub(super) fn table(key:&str)->Table {match key {\n");
    while b.starts_with(b"PK\x03\x04") {
        assert_eq!(short(&b[6..]), 0);
        assert_eq!(short(&b[8..]), 8);
        let name_end = 30 + short(&b[26..]);
        let key = std::str::from_utf8(&b[30..name_end])
            .unwrap()
            .strip_suffix(".npy")
            .unwrap();
        let start = name_end + short(&b[28..]);
        let end = start + long(&b[18..]);
        let npy =
            miniz_oxide::inflate::decompress_to_vec_with_limit(&b[start..end], 8 << 20).unwrap();
        assert_eq!(npy.len(), long(&b[22..]));
        assert_eq!(&npy[..8], b"\x93NUMPY\x01\x00");
        let offset = 10 + short(&npy[8..]);
        let header = std::str::from_utf8(&npy[10..offset]).unwrap();
        assert!(header.contains("'fortran_order': False"));
        let dtype = header
            .split("'descr': '")
            .nth(1)
            .unwrap()
            .split('\'')
            .next()
            .unwrap();
        let shape: Vec<usize> = header
            .split("'shape': (")
            .nth(1)
            .unwrap()
            .split(')')
            .next()
            .unwrap()
            .split(',')
            .filter(|v| !v.trim().is_empty())
            .map(|v| v.trim().parse().unwrap())
            .collect();
        let size = match dtype {
            "<f8" | "<c8" => 8,
            "<f4" => 4,
            _ => 4 * dtype.strip_prefix("<U").unwrap().parse::<usize>().unwrap(),
        };
        assert_eq!(npy.len() - offset, size * shape.iter().product::<usize>());
        fs::write(dir.join(format!("{count}.bin")), &npy[offset..]).unwrap();
        writeln!(index,r#"{key:?}=>Table{{data:include_bytes!(concat!(env!("OUT_DIR"),"/{count}.bin")),shape:&{shape:?},dtype:{dtype:?}}},"#).unwrap();
        count += 1;
        b = &b[end..];
    }
    assert!(b.starts_with(b"PK\x01\x02"));
    assert_eq!(count, 81);
    index.push_str("_=>panic!(\"unknown stride table\")}}");
    fs::write(dir.join("tables.rs"), index).unwrap();
}
