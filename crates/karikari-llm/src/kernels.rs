//! Matrix products for one model's weights, in the three formats the model file can hold.
//!
//! The quantized formats multiply 8-bit activations, quantized per row with the largest magnitude
//! mapped to 127, by 8-bit or ternary weights scaled per row. Training simulates the same rounding.

/// A weight matrix of `rows` × `cols`, stored row by row.
pub enum Mat {
    F32 { rows: usize, cols: usize, w: Vec<f32> },
    /// 8-bit weights, one scale per row. `rowsum` is each row's sum, for the unsigned-activation trick.
    Q8 { rows: usize, cols: usize, w: Vec<i8>, scale: Vec<f32>, rowsum: Vec<i32> },
    /// Ternary weights packed 4 to a byte as `w + 1`. In each group of 64 columns, byte `j` holds
    /// columns `j`, `j + 16`, `j + 32` and `j + 48` in bits 0, 2, 4 and 6.
    T2 { rows: usize, cols: usize, w: Vec<u8>, scale: Vec<f32> },
    /// 4-bit weights from -7 to 7, stored as `w + 8`. In each group of 64 columns, byte `j` holds
    /// column `j` in its low half and column `j + 32` in its high half.
    Q4 { rows: usize, cols: usize, w: Vec<u8>, scale: Vec<f32> },
}

impl Mat {
    pub fn rows(&self) -> usize {
        match self {
            Mat::F32 { rows, .. } | Mat::Q8 { rows, .. } | Mat::T2 { rows, .. } | Mat::Q4 { rows, .. } => *rows,
        }
    }
    pub fn cols(&self) -> usize {
        match self {
            Mat::F32 { cols, .. } | Mat::Q8 { cols, .. } | Mat::T2 { cols, .. } | Mat::Q4 { cols, .. } => *cols,
        }
    }

    /// Writes row `r`, dequantized, into `out`.
    pub fn row(&self, r: usize, out: &mut [f32]) {
        match self {
            Mat::F32 { cols, w, .. } => out.copy_from_slice(&w[r * cols..(r + 1) * cols]),
            Mat::Q8 { cols, w, scale, .. } => {
                for (o, &q) in out.iter_mut().zip(&w[r * cols..(r + 1) * cols]) {
                    *o = q as f32 * scale[r];
                }
            }
            Mat::T2 { cols, w, scale, .. } => {
                let packed = &w[r * cols / 4..(r + 1) * cols / 4];
                for (g, chunk) in packed.chunks_exact(16).enumerate() {
                    for (j, &b) in chunk.iter().enumerate() {
                        for k in 0..4 {
                            out[g * 64 + k * 16 + j] = (((b >> (2 * k)) & 3) as f32 - 1.0) * scale[r];
                        }
                    }
                }
            }
            Mat::Q4 { cols, w, scale, .. } => {
                let packed = &w[r * cols / 2..(r + 1) * cols / 2];
                for (g, chunk) in packed.chunks_exact(32).enumerate() {
                    for (j, &b) in chunk.iter().enumerate() {
                        out[g * 64 + j] = ((b & 15) as f32 - 8.0) * scale[r];
                        out[g * 64 + 32 + j] = ((b >> 4) as f32 - 8.0) * scale[r];
                    }
                }
            }
        }
    }

    /// `out[t][r] = sum_c self[r][c] * x[t][c]` for `t` rows of `x`. `act` is scratch space.
    pub fn matmul(&self, x: &[f32], out: &mut [f32], act: &mut Act) {
        let (rows, cols) = (self.rows(), self.cols());
        let t = x.len() / cols;
        debug_assert_eq!(out.len(), t * rows);
        match self {
            Mat::F32 { w, .. } => {
                for (xi, oi) in x.chunks_exact(cols).zip(out.chunks_exact_mut(rows)) {
                    for (o, wr) in oi.iter_mut().zip(w.chunks_exact(cols)) {
                        *o = dot_f32(wr, xi);
                    }
                }
            }
            Mat::Q8 { w, scale, rowsum, .. } => {
                act.quantize(x, cols, true);
                q8_matmul(w, scale, rowsum, rows, cols, act, out);
            }
            Mat::T2 { w, scale, .. } => {
                act.quantize(x, cols, false);
                t2_matmul(w, scale, rows, cols, act, out);
            }
            Mat::Q4 { w, scale, .. } => {
                act.quantize(x, cols, false);
                q4_matmul(w, scale, rows, cols, act, out);
            }
        }
    }
}

/// Activations quantized to 8 bits, one scale per row.
#[derive(Default)]
pub struct Act {
    /// Signed values. With `offset`, these are the values plus 128, read as unsigned bytes.
    q: Vec<i8>,
    scale: Vec<f32>,
    /// Sum of each row's signed values.
    sum: Vec<i32>,
}

impl Act {
    fn quantize(&mut self, x: &[f32], cols: usize, offset: bool) {
        let t = x.len() / cols;
        self.q.resize(x.len(), 0);
        self.scale.resize(t, 0.0);
        self.sum.resize(t, 0);
        for i in 0..t {
            let xi = &x[i * cols..(i + 1) * cols];
            let m = xi.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12);
            let inv = 127.0 / m;
            let mut s = 0i32;
            for (q, &v) in self.q[i * cols..(i + 1) * cols].iter_mut().zip(xi) {
                let r = (v * inv).round_ties_even() as i32;
                s += r;
                *q = if offset { (r + 128) as u8 as i8 } else { r as i8 };
            }
            self.scale[i] = m / 127.0;
            self.sum[i] = s;
        }
    }
}

pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // Eight partial sums so the compiler can vectorize without reassociating.
    let mut acc = [0f32; 16];
    let (ac, bc) = (a.chunks_exact(16), b.chunks_exact(16));
    let (ar, br) = (ac.remainder(), bc.remainder());
    for (x, y) in ac.zip(bc) {
        for k in 0..16 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ar.iter().zip(br) {
        s += x * y;
    }
    s
}

fn q8_matmul(w: &[i8], scale: &[f32], rowsum: &[i32], rows: usize, cols: usize, act: &Act, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if x86::has_vnni512() && cols % 64 == 0 {
        unsafe { x86::q8_matmul_vnni512(w, scale, rowsum, rows, cols, act, out) };
        return;
    }
    let t = act.scale.len();
    for i in 0..t {
        let xq = &act.q[i * cols..(i + 1) * cols];
        for r in 0..rows {
            let wr = &w[r * cols..(r + 1) * cols];
            let mut s = 0i32;
            for (&a, &b) in xq.iter().zip(wr) {
                s += (a as u8 as i32) * b as i32;
            }
            s -= 128 * rowsum[r];
            out[i * rows + r] = s as f32 * scale[r] * act.scale[i];
        }
    }
}

fn t2_matmul(w: &[u8], scale: &[f32], rows: usize, cols: usize, act: &Act, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if x86::has_vnni512() {
        unsafe { x86::t2_matmul_vnni512(w, scale, rows, cols, act, out) };
        return;
    }
    let t = act.scale.len();
    let bpr = cols / 4;
    for i in 0..t {
        let xq = &act.q[i * cols..(i + 1) * cols];
        for r in 0..rows {
            let mut s = 0i32;
            for (g, chunk) in w[r * bpr..(r + 1) * bpr].chunks_exact(16).enumerate() {
                for (j, &b) in chunk.iter().enumerate() {
                    for k in 0..4 {
                        s += ((b >> (2 * k)) & 3) as i32 * xq[g * 64 + k * 16 + j] as i32;
                    }
                }
            }
            s -= act.sum[i];
            out[i * rows + r] = s as f32 * scale[r] * act.scale[i];
        }
    }
}

fn q4_matmul(w: &[u8], scale: &[f32], rows: usize, cols: usize, act: &Act, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if x86::has_vnni512() {
        unsafe { x86::q4_matmul_vnni512(w, scale, rows, cols, act, out) };
        return;
    }
    let t = act.scale.len();
    let bpr = cols / 2;
    for i in 0..t {
        let xq = &act.q[i * cols..(i + 1) * cols];
        for r in 0..rows {
            let mut s = 0i32;
            for (g, chunk) in w[r * bpr..(r + 1) * bpr].chunks_exact(32).enumerate() {
                for (j, &b) in chunk.iter().enumerate() {
                    s += (b & 15) as i32 * xq[g * 64 + j] as i32 + (b >> 4) as i32 * xq[g * 64 + 32 + j] as i32;
                }
            }
            s -= 8 * act.sum[i];
            out[i * rows + r] = s as f32 * scale[r] * act.scale[i];
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Act;
    use std::arch::x86_64::*;
    use std::sync::OnceLock;

    pub fn has_vnni512() -> bool {
        static V: OnceLock<bool> = OnceLock::new();
        *V.get_or_init(|| {
            std::env::var_os("KARIKARI_NO_SIMD").is_none()
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vnni")
        })
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    fn hsum(v: __m512i) -> i32 {
        _mm512_reduce_add_epi32(v)
    }

    /// Four rows at a time, so each load of the activations feeds four weight rows.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn q8_matmul_vnni512(
        w: &[i8],
        scale: &[f32],
        rowsum: &[i32],
        rows: usize,
        cols: usize,
        act: &Act,
        out: &mut [f32],
    ) {
        let t = act.scale.len();
        let wp = w.as_ptr();
        let mut r = 0;
        while r < rows {
            let nr = (rows - r).min(4);
            for i in 0..t {
                let xp = unsafe { act.q.as_ptr().add(i * cols) };
                let mut acc = [_mm512_setzero_si512(); 4];
                let mut c = 0;
                while c < cols {
                    let xv = unsafe { _mm512_loadu_si512(xp.add(c) as *const _) };
                    for k in 0..nr {
                        let wv = unsafe { _mm512_loadu_si512(wp.add((r + k) * cols + c) as *const _) };
                        acc[k] = _mm512_dpbusd_epi32(acc[k], xv, wv);
                    }
                    c += 64;
                }
                for k in 0..nr {
                    let s = hsum(acc[k]) - 128 * rowsum[r + k];
                    out[i * rows + r + k] = s as f32 * scale[r + k] * act.scale[i];
                }
            }
            r += nr;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn t2_matmul_vnni512(
        w: &[u8],
        scale: &[f32],
        rows: usize,
        cols: usize,
        act: &Act,
        out: &mut [f32],
    ) {
        let t = act.scale.len();
        let bpr = cols / 4;
        let wp = w.as_ptr();
        let shifts = _mm512_set_epi64(
            0x0006_0006_0006_0006,
            0x0006_0006_0006_0006,
            0x0004_0004_0004_0004,
            0x0004_0004_0004_0004,
            0x0002_0002_0002_0002,
            0x0002_0002_0002_0002,
            0,
            0,
        );
        let three = _mm512_set1_epi8(3);
        let mut r = 0;
        while r < rows {
            let nr = (rows - r).min(4);
            for i in 0..t {
                let xp = unsafe { act.q.as_ptr().add(i * cols) };
                let mut acc = [_mm512_setzero_si512(); 4];
                let mut c = 0;
                while c < cols {
                    let xv = unsafe { _mm512_loadu_si512(xp.add(c) as *const _) };
                    for k in 0..nr {
                        let b = unsafe { _mm_loadu_si128(wp.add((r + k) * bpr + c / 4) as *const _) };
                        let wv = _mm512_and_si512(_mm512_srlv_epi16(_mm512_broadcast_i32x4(b), shifts), three);
                        acc[k] = _mm512_dpbusd_epi32(acc[k], wv, xv);
                    }
                    c += 64;
                }
                for k in 0..nr {
                    let s = hsum(acc[k]) - act.sum[i];
                    out[i * rows + r + k] = s as f32 * scale[r + k] * act.scale[i];
                }
            }
            r += nr;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn q4_matmul_vnni512(
        w: &[u8],
        scale: &[f32],
        rows: usize,
        cols: usize,
        act: &Act,
        out: &mut [f32],
    ) {
        let t = act.scale.len();
        let bpr = cols / 2;
        let wp = w.as_ptr();
        let shifts = _mm512_set_epi64(
            0x0004_0004_0004_0004,
            0x0004_0004_0004_0004,
            0x0004_0004_0004_0004,
            0x0004_0004_0004_0004,
            0,
            0,
            0,
            0,
        );
        let mask = _mm512_set1_epi8(15);
        let mut r = 0;
        while r < rows {
            let nr = (rows - r).min(4);
            for i in 0..t {
                let xp = unsafe { act.q.as_ptr().add(i * cols) };
                let mut acc = [_mm512_setzero_si512(); 4];
                let mut c = 0;
                while c < cols {
                    let xv = unsafe { _mm512_loadu_si512(xp.add(c) as *const _) };
                    for k in 0..nr {
                        let b = unsafe { _mm256_loadu_si256(wp.add((r + k) * bpr + c / 2) as *const _) };
                        let wv = _mm512_and_si512(_mm512_srlv_epi16(_mm512_broadcast_i64x4(b), shifts), mask);
                        acc[k] = _mm512_dpbusd_epi32(acc[k], wv, xv);
                    }
                    c += 64;
                }
                for k in 0..nr {
                    let s = hsum(acc[k]) - 8 * act.sum[i];
                    out[i * rows + r + k] = s as f32 * scale[r + k] * act.scale[i];
                }
            }
            r += nr;
        }
    }
}
