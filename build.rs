//! Decode the pinned, C-order NumPy archive once at compile time. No path
//! from an archive member is used for filesystem access.
use std::{collections::BTreeMap, env, error::Error, fmt::Write, fs, path::PathBuf};

const SCHEMA: &[(&str, &str, &[usize])] = include!("model/stride_schema.rs");
type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn bytes(data: &[u8], start: usize, len: usize) -> Result<&[u8]> {
    let end = start.checked_add(len).ok_or("archive offset overflow")?;
    data.get(start..end)
        .ok_or_else(|| "truncated archive field".into())
}

fn short(data: &[u8], offset: usize) -> Result<usize> {
    Ok(u16::from_le_bytes(bytes(data, offset, 2)?.try_into()?) as usize)
}

fn long(data: &[u8], offset: usize) -> Result<usize> {
    Ok(u32::from_le_bytes(bytes(data, offset, 4)?.try_into()?) as usize)
}

fn validate<'a>(npy: &'a [u8], dtype: &str, shape: &[usize]) -> Result<&'a [u8]> {
    if !npy.starts_with(b"\x93NUMPY\x01\x00") {
        return Err("expected NumPy v1 data".into());
    }
    let len = short(npy, 8)?;
    let header = std::str::from_utf8(bytes(npy, 10, len)?)?;
    // This archive uses canonical NumPy v1 headers. Match the entire dictionary
    // so duplicate fields or a changed shape cannot override the pinned layout.
    let mut dims = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if shape.len() == 1 {
        dims.push(',');
    }
    let expected = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': ({dims}), }}");
    if header.trim_end() != expected {
        return Err(format!("expected header {expected}").into());
    }
    let width: usize = match dtype {
        "<f8" | "<c8" => 8,
        "<f4" => 4,
        _ => dtype
            .strip_prefix("<U")
            .ok_or("unknown dtype")?
            .parse::<usize>()?
            .checked_mul(4)
            .ok_or("unicode width overflow")?,
    };
    let size = shape
        .iter()
        .copied()
        .try_fold(width, usize::checked_mul)
        .ok_or("table size overflow")?;
    let offset = 10usize.checked_add(len).ok_or("header length overflow")?;
    let data = npy.get(offset..).ok_or("truncated array")?;
    if data.len() != size {
        return Err("unexpected table byte count".into());
    }
    let finite = match dtype {
        "<f8" => data
            .as_chunks::<8>()
            .0
            .iter()
            .all(|&b| f64::from_le_bytes(b).is_finite()),
        // Complex64 stores two adjacent float32 components.
        "<f4" | "<c8" => data
            .as_chunks::<4>()
            .0
            .iter()
            .all(|&b| f32::from_le_bytes(b).is_finite()),
        _ => true,
    };
    if !finite {
        return Err("non-finite table value".into());
    }
    Ok(data)
}

fn main() -> Result<()> {
    const MODEL: &str = "model/stride-v1.npz";
    println!("cargo:rerun-if-changed={MODEL}");
    println!("cargo:rerun-if-changed=model/stride_schema.rs");
    let dir = PathBuf::from(env::var_os("OUT_DIR").ok_or("missing OUT_DIR")?);
    let zip = fs::read(MODEL)?;
    let mut b = zip.as_slice();
    let mut expected: BTreeMap<_, _> = SCHEMA.iter().map(|&(k, d, s)| (k, (d, s))).collect();
    let mut index = String::from("pub(super) fn table(key:&str)->Table {match key {\n");
    while b.starts_with(b"PK\x03\x04") {
        if short(b, 6)? != 0 || short(b, 8)? != 8 {
            return Err("expected unflagged deflate member".into());
        }
        let count = SCHEMA.len() - expected.len();
        let name_len = short(b, 26)?;
        let key = std::str::from_utf8(bytes(b, 30, name_len)?)?
            .strip_suffix(".npy")
            .ok_or("expected .npy member")?;
        let (dtype, shape) = expected
            .remove(key)
            .ok_or_else(|| format!("unknown or duplicate table {key}"))?;
        let extra_len = short(b, 28)?;
        let start = 30usize
            .checked_add(name_len)
            .and_then(|v| v.checked_add(extra_len))
            .ok_or("invalid ZIP member offset")?;
        let compressed = long(b, 18)?;
        let npy = miniz_oxide::inflate::decompress_to_vec_with_limit(
            bytes(b, start, compressed)?,
            8 << 20,
        )
        .map_err(|_| format!("{key}: invalid or oversized deflate stream"))?;
        if npy.len() != long(b, 22)? {
            return Err(format!("{key}: invalid expanded length").into());
        }
        let data = validate(&npy, dtype, shape).map_err(|e| format!("{key}: {e}"))?;
        fs::write(dir.join(format!("{count}.bin")), data)?;
        writeln!(
            index,
            r#"{key:?}=>Table{{data:include_bytes!(concat!(env!("OUT_DIR"),"/{count}.bin")),shape:&{shape:?},dtype:{dtype:?}}},"#
        )?;
        let end = start
            .checked_add(compressed)
            .ok_or("member length overflow")?;
        b = b.get(end..).ok_or("truncated ZIP member")?;
    }
    if !b.starts_with(b"PK\x01\x02") {
        return Err("missing ZIP central directory".into());
    }
    if let Some(key) = expected.keys().next() {
        return Err(format!("missing table {key}").into());
    }
    index.push_str("_=>panic!(\"unknown stride table\")}}");
    fs::write(dir.join("tables.rs"), index)?;
    Ok(())
}
