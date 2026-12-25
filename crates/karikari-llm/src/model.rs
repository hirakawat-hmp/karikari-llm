//! The model: reads a KKLM file and runs the looped transformer one step at a time with a key-value cache.

use crate::kernels::{Act, Mat};
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize, Clone, Debug)]
pub struct Config {
    pub vocab: usize,
    pub d: usize,
    pub heads: usize,
    pub ffn: usize,
    pub recur_layers: usize,
    pub ctx: usize,
    /// Which loop embedding each pass through the shared layers adds, in order.
    pub schedule: Vec<usize>,
    pub eos: u32,
    pub rope_base: f32,
    pub norm_eps: f32,
}

#[derive(Deserialize)]
struct TensorInfo {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    offset: usize,
    nbytes: usize,
}

#[derive(Deserialize)]
struct Header {
    config: Config,
    tensors: Vec<TensorInfo>,
}

pub struct Block {
    n1: Vec<f32>,
    n2: Vec<f32>,
    qkv: Mat,
    o: Mat,
    up: Mat,
    down: Mat,
}

pub struct Model {
    pub config: Config,
    emb: Mat,
    loop_emb: Vec<f32>,
    norm: Vec<f32>,
    blocks: Vec<Block>,
    /// Indices into `blocks`, one per layer that runs, in order. Each has its own cache slot.
    order: Vec<(usize, Option<usize>)>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

#[derive(Debug)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
fn err<T>(s: impl Into<String>) -> Result<T, Error> {
    Err(Error(s.into()))
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

impl Model {
    pub fn load(path: &Path) -> Result<Model, Error> {
        let bytes = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        Model::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Model, Error> {
        if bytes.len() < 12 || &bytes[..4] != b"KKLM" {
            return err("not a KKLM model file");
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != 1 {
            return err(format!("unsupported KKLM version {version}"));
        }
        let hlen = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let header: Header =
            serde_json::from_slice(&bytes[12..12 + hlen]).map_err(|e| Error(format!("header: {e}")))?;
        let data_start = (12 + hlen).div_ceil(64) * 64;
        let data = &bytes[data_start..];
        let find = |name: &str| -> Result<&TensorInfo, Error> {
            header.tensors.iter().find(|t| t.name == name).ok_or_else(|| Error(format!("missing tensor {name}")))
        };
        let raw = |t: &TensorInfo| -> Result<&[u8], Error> {
            data.get(t.offset..t.offset + t.nbytes).ok_or_else(|| Error(format!("{} is cut off", t.name)))
        };
        let vec = |name: &str| -> Result<Vec<f32>, Error> {
            let t = find(name)?;
            if t.dtype != "f32" {
                return err(format!("{name} must be f32"));
            }
            Ok(f32s(raw(t)?))
        };
        let mat = |name: &str| -> Result<Mat, Error> {
            let t = find(name)?;
            let b = raw(t)?;
            let (rows, cols) = (t.shape[0], t.shape[1]);
            Ok(match t.dtype.as_str() {
                "f32" => Mat::F32 { rows, cols, w: f32s(b) },
                "q8" => {
                    let w: Vec<i8> = b[..rows * cols].iter().map(|&v| v as i8).collect();
                    let rowsum = w.chunks_exact(cols).map(|r| r.iter().map(|&v| v as i32).sum()).collect();
                    Mat::Q8 { rows, cols, w, scale: f32s(&b[rows * cols..]), rowsum }
                }
                "t2" => {
                    if cols % 64 != 0 {
                        return err(format!("{name}: ternary columns must be a multiple of 64"));
                    }
                    Mat::T2 { rows, cols, w: b[..rows * cols / 4].to_vec(), scale: f32s(&b[rows * cols / 4..]) }
                }
                "q4" => {
                    if cols % 64 != 0 {
                        return err(format!("{name}: 4-bit columns must be a multiple of 64"));
                    }
                    Mat::Q4 { rows, cols, w: b[..rows * cols / 2].to_vec(), scale: f32s(&b[rows * cols / 2..]) }
                }
                other => return err(format!("{name}: unknown dtype {other}")),
            })
        };
        let c = header.config.clone();
        let block = |p: &str| -> Result<Block, Error> {
            Ok(Block {
                n1: vec(&format!("{p}.n1"))?,
                n2: vec(&format!("{p}.n2"))?,
                qkv: mat(&format!("{p}.qkv"))?,
                o: mat(&format!("{p}.o"))?,
                up: mat(&format!("{p}.up"))?,
                down: mat(&format!("{p}.down"))?,
            })
        };
        let mut blocks = vec![block("prelude")?];
        for i in 0..c.recur_layers {
            blocks.push(block(&format!("recur.{i}"))?);
        }
        blocks.push(block("coda")?);
        let mut order = vec![(0, None)];
        for &l in &c.schedule {
            for i in 0..c.recur_layers {
                order.push((1 + i, if i == 0 { Some(l) } else { None }));
            }
        }
        order.push((c.recur_layers + 1, None));
        let hd = c.d / c.heads;
        let (mut cos, mut sin) = (vec![0f32; c.ctx * hd / 2], vec![0f32; c.ctx * hd / 2]);
        for p in 0..c.ctx {
            for i in 0..hd / 2 {
                // Same rounding as the PyTorch reference: frequency in f32, then the angle in f32.
                let f = c.rope_base.powf(-((2 * i) as f32) / hd as f32);
                let a = p as f32 * f;
                cos[p * hd / 2 + i] = a.cos();
                sin[p * hd / 2 + i] = a.sin();
            }
        }
        Ok(Model {
            emb: mat("emb")?,
            loop_emb: vec("loop_emb")?,
            norm: vec("norm")?,
            blocks,
            order,
            cos,
            sin,
            config: c,
        })
    }

    /// Number of layers that run per token, which is also the number of cache slots.
    pub fn depth(&self) -> usize {
        self.order.len()
    }

    pub fn new_cache(&self, len: usize) -> Cache {
        let len = len.min(self.config.ctx);
        let n = self.depth() * len * self.config.d;
        Cache { k: vec![0.0; n], v: vec![0.0; n], len, pos: 0, s: Scratch::default() }
    }

    /// Feeds `tokens` after what the cache holds and returns the logits after the last one.
    pub fn forward(&self, tokens: &[u32], cache: &mut Cache) -> Result<Vec<f32>, Error> {
        let mut logits = vec![0f32; self.config.vocab];
        self.forward_into(tokens, cache, &mut logits)?;
        Ok(logits)
    }

    pub fn forward_into(&self, tokens: &[u32], cache: &mut Cache, logits: &mut [f32]) -> Result<(), Error> {
        let c = &self.config;
        let (d, t, pos) = (c.d, tokens.len(), cache.pos);
        if t == 0 {
            return err("no tokens");
        }
        if pos + t > cache.len {
            return err("context exceeded");
        }
        if tokens.iter().any(|&id| id as usize >= c.vocab) {
            return err("token id out of range");
        }
        let s = &mut cache.s;
        s.x.resize(t * d, 0.0);
        for (i, &id) in tokens.iter().enumerate() {
            self.emb.row(id as usize, &mut s.x[i * d..(i + 1) * d]);
        }
        for (slot, &(b, loop_idx)) in self.order.iter().enumerate() {
            if let Some(l) = loop_idx {
                let le = &self.loop_emb[l * d..(l + 1) * d];
                for xi in s.x.chunks_exact_mut(d) {
                    for (a, b) in xi.iter_mut().zip(le) {
                        *a += b;
                    }
                }
            }
            let off = slot * cache.len * d;
            let kc = &mut cache.k[off..off + cache.len * d];
            let vc = &mut cache.v[off..off + cache.len * d];
            self.block(&self.blocks[b], s, kc, vc, pos, t);
        }
        // Only the last token's logits are needed.
        let last = &s.x[(t - 1) * d..t * d];
        s.h.resize(d, 0.0);
        rmsnorm(last, &self.norm, c.norm_eps, &mut s.h[..d]);
        self.emb.matmul(&s.h[..d], logits, &mut s.act);
        cache.pos += t;
        Ok(())
    }

    fn block(&self, b: &Block, s: &mut Scratch, kc: &mut [f32], vc: &mut [f32], pos: usize, t: usize) {
        let c = &self.config;
        let (d, h, hd) = (c.d, c.heads, c.d / c.heads);
        s.h.resize(t * d, 0.0);
        for i in 0..t {
            rmsnorm(&s.x[i * d..(i + 1) * d], &b.n1, c.norm_eps, &mut s.h[i * d..(i + 1) * d]);
        }
        s.qkv.resize(t * 3 * d, 0.0);
        b.qkv.matmul(&s.h, &mut s.qkv, &mut s.act);
        // RoPE on q and k, then store k and v in the cache.
        for i in 0..t {
            let p = pos + i;
            let row = &mut s.qkv[i * 3 * d..(i + 1) * 3 * d];
            let (cs, sn) = (&self.cos[p * hd / 2..(p + 1) * hd / 2], &self.sin[p * hd / 2..(p + 1) * hd / 2]);
            for part in 0..2 {
                for hh in 0..h {
                    let z = &mut row[part * d + hh * hd..part * d + (hh + 1) * hd];
                    let (a, bb) = z.split_at_mut(hd / 2);
                    for j in 0..hd / 2 {
                        let (x0, x1) = (a[j], bb[j]);
                        a[j] = x0 * cs[j] - x1 * sn[j];
                        bb[j] = x1 * cs[j] + x0 * sn[j];
                    }
                }
            }
            kc[p * d..(p + 1) * d].copy_from_slice(&row[d..2 * d]);
            vc[p * d..(p + 1) * d].copy_from_slice(&row[2 * d..3 * d]);
        }
        // Attention.
        s.y.resize(t * d, 0.0);
        s.att.resize(pos + t, 0.0);
        let scale = 1.0 / (hd as f32).sqrt();
        for i in 0..t {
            let n = pos + i + 1;
            for hh in 0..h {
                let q = &s.qkv[i * 3 * d + hh * hd..i * 3 * d + (hh + 1) * hd];
                let mut m = f32::NEG_INFINITY;
                for p in 0..n {
                    let sc = crate::kernels::dot_f32(q, &kc[p * d + hh * hd..p * d + (hh + 1) * hd]) * scale;
                    s.att[p] = sc;
                    m = m.max(sc);
                }
                let mut sum = 0.0;
                for a in &mut s.att[..n] {
                    *a = (*a - m).exp();
                    sum += *a;
                }
                let inv = 1.0 / sum;
                let y = &mut s.y[i * d + hh * hd..i * d + (hh + 1) * hd];
                y.fill(0.0);
                for p in 0..n {
                    let w = s.att[p] * inv;
                    for (yy, vv) in y.iter_mut().zip(&vc[p * d + hh * hd..p * d + (hh + 1) * hd]) {
                        *yy += w * vv;
                    }
                }
            }
        }
        s.tmp.resize(t * d, 0.0);
        b.o.matmul(&s.y, &mut s.tmp, &mut s.act);
        for (x, o) in s.x.iter_mut().zip(&s.tmp) {
            *x += o;
        }
        for i in 0..t {
            rmsnorm(&s.x[i * d..(i + 1) * d], &b.n2, c.norm_eps, &mut s.h[i * d..(i + 1) * d]);
        }
        s.u.resize(t * c.ffn, 0.0);
        b.up.matmul(&s.h, &mut s.u, &mut s.act);
        for v in &mut s.u {
            *v = gelu_tanh(*v);
        }
        b.down.matmul(&s.u, &mut s.tmp, &mut s.act);
        for (x, o) in s.x.iter_mut().zip(&s.tmp) {
            *x += o;
        }
    }
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(w) {
        *o = v * r * g;
    }
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    const K: f32 = 0.797_884_6; // sqrt(2 / pi)
    0.5 * x * (1.0 + (K * (x + 0.044715 * x * x * x)).tanh())
}

#[derive(Default)]
struct Scratch {
    x: Vec<f32>,
    h: Vec<f32>,
    qkv: Vec<f32>,
    y: Vec<f32>,
    tmp: Vec<f32>,
    u: Vec<f32>,
    att: Vec<f32>,
    act: Act,
}

/// Keys and values for every layer that runs, and where the next token goes.
pub struct Cache {
    k: Vec<f32>,
    v: Vec<f32>,
    len: usize,
    pub pos: usize,
    s: Scratch,
}

impl Cache {
    pub fn capacity(&self) -> usize {
        self.len
    }
    pub fn clear(&mut self) {
        self.pos = 0;
    }
}
