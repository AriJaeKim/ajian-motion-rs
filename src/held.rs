//! Zero-allocation steady-window memoization for invariant kinematic sub-expressions.

/// Default lossless key width in 32-bit words (covers up to 16 `f32`/`u32`/enum fields
/// bit-for-bit without hashing or collisions).
pub const DEFAULT_KEY_WORDS: usize = 16;

/// Canonicalizes an `f32` into deterministic `u32` bits:
/// - `+0.0` and `-0.0` both map to `0x0000_0000`.
/// - All `NaN` payloads map to canonical quiet NaN `0x7fc0_0000` so repeated `NaN`
///   inputs hit the steady cache instead of thrashing.
#[inline]
pub fn canon_f32_bits(x: f32) -> u32 {
    if x.is_nan() {
        0x7fc0_0000
    } else if x == 0.0 {
        0
    } else {
        x.to_bits()
    }
}

/// Quantizes `x` to multiples of `step` (`step > 0.0`) before bit canonicalization,
/// enabling optional deadband steady-window caching across minor analog input jitter.
#[inline]
pub fn quantize_f32_bits(x: f32, step: f32) -> u32 {
    if !x.is_finite() || !step.is_finite() || step <= 0.0 {
        return canon_f32_bits(x);
    }
    let q = (x / step).round() * step;
    canon_f32_bits(q)
}

/// Stack-allocated lossless key builder packing canonical scalars into `[u32; WORDS]`.
///
/// Every pushed word is stored bit-for-bit without hashing or lossy folding. Pushing more
/// than `WORDS` 32-bit words panics so callers cannot silently introduce hash collisions;
/// widen `WORDS` for larger composite keys (e.g., [`crate::retarget::RETARGET_KEY_WORDS`]).
#[derive(Debug, Clone, Copy)]
pub struct KeyPacker<const WORDS: usize = DEFAULT_KEY_WORDS> {
    words: [u32; WORDS],
    cursor: usize,
}

impl<const WORDS: usize> Default for KeyPacker<WORDS> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const WORDS: usize> KeyPacker<WORDS> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            words: [0; WORDS],
            cursor: 0,
        }
    }

    /// Number of 32-bit words packed so far.
    #[inline]
    pub const fn len(&self) -> usize {
        self.cursor
    }

    /// Returns `true` when no words have been pushed yet.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.cursor == 0
    }

    #[inline]
    pub fn push_u32(&mut self, word: u32) -> &mut Self {
        assert!(
            self.cursor < WORDS,
            "KeyPacker<{WORDS}> capacity overflow at word {}: widen WORDS to keep keys lossless",
            self.cursor
        );
        self.words[self.cursor] = word;
        self.cursor += 1;
        self
    }

    #[inline]
    pub fn push_f32(&mut self, x: f32) -> &mut Self {
        self.push_u32(canon_f32_bits(x))
    }

    #[inline]
    pub fn push_vec3(&mut self, v: glam::Vec3) -> &mut Self {
        self.push_f32(v.x).push_f32(v.y).push_f32(v.z)
    }

    #[inline]
    pub fn push_opt_vec3(&mut self, v: Option<glam::Vec3>) -> &mut Self {
        match v {
            Some(vec) => self.push_u32(1).push_vec3(vec),
            None => self.push_u32(0).push_u32(0).push_u32(0).push_u32(0),
        }
    }

    #[inline]
    pub fn push_quat(&mut self, q: glam::Quat) -> &mut Self {
        self.push_f32(q.x).push_f32(q.y).push_f32(q.z).push_f32(q.w)
    }

    #[inline]
    pub fn push_bool(&mut self, b: bool) -> &mut Self {
        self.push_u32(u32::from(b))
    }

    #[inline]
    pub const fn finish(self) -> [u32; WORDS] {
        self.words
    }
}

/// Implemented by parameter structs whose derived frame-invariant sub-expressions
/// can be memoized in [`Held<T>`].
pub trait SteadyKey<const WORDS: usize = DEFAULT_KEY_WORDS> {
    fn steady_key(&self) -> [u32; WORDS];
}

/// Zero-allocation stack/component memoization cell for steady-parameter windows.
///
/// The default `const WORDS: usize = 16` allows callers to write simply `Held<T>`.
#[derive(Debug, Clone, Copy)]
pub struct Held<T, const WORDS: usize = DEFAULT_KEY_WORDS> {
    key: [u32; WORDS],
    value: Option<T>,
    hits: u64,
    misses: u64,
}

impl<T, const WORDS: usize> Default for Held<T, WORDS> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const WORDS: usize> Held<T, WORDS> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            key: [0; WORDS],
            value: None,
            hits: 0,
            misses: 0,
        }
    }

    /// Returns cached `&T` when `params.steady_key()` matches the active window bit-for-bit,
    /// or recomputes and stores `T` via `compute` in zero heap allocations.
    #[inline]
    pub fn get_or_compute<K, F>(&mut self, params: &K, compute: F) -> &T
    where
        K: SteadyKey<WORDS>,
        F: FnOnce(&K) -> T,
    {
        let next_key = params.steady_key();
        if self.value.is_some() && self.key == next_key {
            self.hits = self.hits.saturating_add(1);
        } else {
            let value = compute(params);
            self.misses = self.misses.saturating_add(1);
            self.key = next_key;
            self.value = Some(value);
        }
        match self.value {
            Some(ref val) => val,
            None => unreachable!(),
        }
    }

    #[inline]
    pub fn invalidate(&mut self) {
        self.value = None;
    }

    #[inline]
    pub const fn is_populated(&self) -> bool {
        self.value.is_some()
    }

    #[inline]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    pub const fn misses(&self) -> u64 {
        self.misses
    }
}
