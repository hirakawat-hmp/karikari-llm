//! Meguru looped transformer: forward, backward and AdamW, recorded as one GPU plan per step.
use crate::gpu::{grid1, Buf, Gpu, Plan};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug)]
pub struct Cfg {
    pub vocab: usize,
    pub d: usize,
    pub heads: usize,
    pub ffn: usize,
    pub recur: usize,
    pub loops: usize,
    pub ctx: usize,
}
impl Cfg {
    pub fn from_json(v: &serde_json::Value) -> Self {
        let g = |k: &str| v[k].as_u64().unwrap() as usize;
        Cfg { vocab: g("vocab"), d: g("d"), heads: g("heads"), ffn: g("ffn"), recur: g("recur_layers"), loops: g("loops"), ctx: g("ctx") }
    }
    pub fn hd(&self) -> usize {
        self.d / self.heads
    }
}

pub struct BlockW {
    pub n1: Buf,
    pub n2: Buf,
    pub qkv: Buf,
    pub o: Buf,
    pub up: Buf,
    pub down: Buf,
}
impl BlockW {
    fn alloc(gpu: &Gpu, c: &Cfg) -> Self {
        BlockW {
            n1: gpu.alloc(c.d),
            n2: gpu.alloc(c.d),
            qkv: gpu.alloc(3 * c.d * c.d),
            o: gpu.alloc(c.d * c.d),
            up: gpu.alloc(c.ffn * c.d),
            down: gpu.alloc(c.d * c.ffn),
        }
    }
    fn named(&self, prefix: &str) -> Vec<(String, &Buf)> {
        vec![
            (format!("{prefix}.n1.weight"), &self.n1),
            (format!("{prefix}.n2.weight"), &self.n2),
            (format!("{prefix}.qkv.weight"), &self.qkv),
            (format!("{prefix}.o.weight"), &self.o),
            (format!("{prefix}.up.weight"), &self.up),
            (format!("{prefix}.down.weight"), &self.down),
        ]
    }
}

pub struct Weights {
    pub emb: Buf,
    pub loop_emb: Buf,
    pub prelude: BlockW,
    pub recur: Vec<BlockW>,
    pub coda: BlockW,
    pub norm: Buf,
}
impl Weights {
    pub fn alloc(gpu: &Gpu, c: &Cfg) -> Self {
        Weights {
            emb: gpu.alloc(c.vocab * c.d),
            loop_emb: gpu.alloc(c.loops * c.d),
            prelude: BlockW::alloc(gpu, c),
            recur: (0..c.recur).map(|_| BlockW::alloc(gpu, c)).collect(),
            coda: BlockW::alloc(gpu, c),
            norm: gpu.alloc(c.d),
        }
    }
    /// Names follow the PyTorch module (head.weight is tied to emb.weight).
    pub fn named(&self) -> Vec<(String, &Buf)> {
        let mut v = vec![("loop_emb".to_string(), &self.loop_emb), ("emb.weight".to_string(), &self.emb)];
        v.extend(self.prelude.named("prelude"));
        for (i, b) in self.recur.iter().enumerate() {
            v.extend(b.named(&format!("recur.{i}")));
        }
        v.extend(self.coda.named("coda"));
        v.push(("norm.weight".to_string(), &self.norm));
        v
    }
    pub fn load(&self, gpu: &Gpu, get: &dyn Fn(&str) -> Vec<f32>) {
        for (n, b) in self.named() {
            let data = get(&n);
            assert_eq!(data.len(), b.len, "{n}");
            gpu.write(b, &data);
        }
    }
}

/// Activations saved by one block call.
struct Act {
    x_in: Buf,
    h1: Buf,
    r1: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    p: Buf,
    y: Buf,
    x_mid: Buf,
    h2: Buf,
    r2: Buf,
    u: Buf,
    g: Buf,
    out: Buf,
}

struct Scratch {
    qkv: Buf,
    dg: Buf,
    dh: Buf,
    dxm: Buf,
    dy: Buf,
    dq: Buf,
    dk: Buf,
    dv: Buf,
    dp: Buf,
    ping: Buf,
    pong: Buf,
}

/// Matrix view: element (z1, z2, r, c) at off + z1*s1 + z2*s2 + r*rs + c*cs.
#[derive(Clone, Copy)]
struct V<'a> {
    b: &'a Buf,
    off: usize,
    rs: usize,
    cs: usize,
    s1: usize,
    s2: usize,
}
fn rm<'a>(b: &'a Buf, cols: usize) -> V<'a> {
    V { b, off: 0, rs: cols, cs: 1, s1: 0, s2: 0 }
}
fn tr<'a>(b: &'a Buf, cols: usize) -> V<'a> {
    V { b, off: 0, rs: 1, cs: cols, s1: 0, s2: 0 }
}
impl<'a> V<'a> {
    fn batch(mut self, s1: usize, s2: usize) -> Self {
        self.s1 = s1;
        self.s2 = s2;
        self
    }
    fn at(mut self, off: usize) -> Self {
        self.off = off;
        self
    }
}

pub struct Builder<'g> {
    pub gpu: &'g Gpu,
    pub plan: Plan,
    dummy: Buf,
    dummy2: Buf,
}

impl<'g> Builder<'g> {
    pub fn new(gpu: &'g Gpu) -> Self {
        Builder { gpu, plan: Plan::new(), dummy: gpu.alloc(4), dummy2: gpu.alloc(4) }
    }
    #[allow(clippy::too_many_arguments)]
    fn mm(&mut self, m: usize, n: usize, k: usize, nb1: usize, nb2: usize, a: V, b: V, c: V, beta: f32) {
        let u = |x: usize| x as u32;
        let p = [
            u(m), u(n), u(k), u(nb2),
            u(a.off), u(a.rs), u(a.cs), u(a.s1), u(a.s2),
            u(b.off), u(b.rs), u(b.cs), u(b.s1), u(b.s2),
            u(c.off), u(c.rs), u(c.cs), u(c.s1), u(c.s2),
            1f32.to_bits(), beta.to_bits(),
        ];
        let wg = [n.div_ceil(64) as u32, m.div_ceil(64) as u32, (nb1 * nb2) as u32];
        let tag = format!("matmul {m}x{n}x{k} b{} a{} b{}", nb1 * nb2, if a.cs == 1 { "N" } else { "T" }, if b.cs == 1 { "N" } else { "T" });
        self.plan.push_tagged(self.gpu, "matmul", tag, &p, &[a.b, b.b, c.b], wg);
    }
    /// y[n,out] (=|+=) x[n,in] W[out,in]^T
    fn lin(&mut self, x: &Buf, w: &Buf, y: &Buf, n: usize, inp: usize, out: usize, beta: f32) {
        self.mm(n, out, inp, 1, 1, rm(x, inp), tr(w, inp), rm(y, out), beta);
    }
    /// dx[n,in] (=|+=) dy[n,out] W[out,in]
    fn lin_dx(&mut self, dy: &Buf, w: &Buf, dx: &Buf, n: usize, inp: usize, out: usize, beta: f32) {
        self.mm(n, inp, out, 1, 1, rm(dy, out), rm(w, inp), rm(dx, inp), beta);
    }
    /// dW[out,in] += dy[n,out]^T x[n,in]
    fn lin_dw(&mut self, dy: &Buf, x: &Buf, dw: &Buf, n: usize, inp: usize, out: usize) {
        self.mm(out, inp, n, 1, 1, tr(dy, out), rm(x, inp), rm(dw, inp), 1.0);
    }
    fn elem(&mut self, op: u32, x: Option<&Buf>, y: &Buf, n: usize, extra: [u32; 2]) {
        let x = x.unwrap_or(&self.dummy).clone();
        self.plan.push_tagged(self.gpu, "elem", format!("elem op{op}"), &[n as u32, op, extra[0], extra[1]], &[&x, y], grid1(n.div_ceil(256)));
    }
    fn copy(&mut self, x: &Buf, y: &Buf) {
        self.elem(2, Some(x), y, x.len.min(y.len), [0, 0]);
    }
    pub fn zero(&mut self, y: &Buf) {
        self.elem(5, None, y, y.len, [0, 0]);
    }
    fn rms(&mut self, x: &Buf, w: &Buf, y: &Buf, r: &Buf, rows: usize, d: usize) {
        self.plan.push(self.gpu, "rmsnorm_fwd", &[d as u32, rows as u32], &[x, w, y, r], grid1(rows));
    }
    #[allow(clippy::too_many_arguments)]
    fn rms_bwd(&mut self, x: &Buf, w: &Buf, r: &Buf, dy: &Buf, dst: &Buf, gw: &Buf, rows: usize, d: usize) {
        self.plan.push(self.gpu, "rmsnorm_bwd", &[d as u32, rows as u32, 1], &[x, w, r, dy, dst], grid1(rows));
        self.plan.push(self.gpu, "colsum", &[d as u32, rows as u32, 1, 0], &[dy, x, r, gw], [d.div_ceil(16) as u32, 1, 1]);
    }
}

pub struct Model {
    pub c: Cfg,
    pub b: usize,
    pub t: usize,
    pub w: Weights,
    acts: Vec<Act>,
    s: Scratch,
    cs: Buf,
    pub ids: Buf,
    xf: Buf,
    rf: Buf,
    hn: Buf,
    pub logits: Buf,
}

impl Model {
    /// `save`: keep activations of every block call (for backward); otherwise reuse one set.
    pub fn new(gpu: &Gpu, c: Cfg, b: usize, t: usize, save: bool) -> Self {
        let n = b * t;
        let (d, h, hd) = (c.d, c.heads, c.hd());
        let calls = 2 + c.loops * c.recur;
        let mk_act = || Act {
            x_in: gpu.alloc(n * d),
            h1: gpu.alloc(n * d),
            r1: gpu.alloc(n),
            q: gpu.alloc(n * d),
            k: gpu.alloc(n * d),
            v: gpu.alloc(n * d),
            p: gpu.alloc(b * h * t * t),
            y: gpu.alloc(n * d),
            x_mid: gpu.alloc(n * d),
            h2: gpu.alloc(n * d),
            r2: gpu.alloc(n),
            u: gpu.alloc(n * c.ffn),
            g: gpu.alloc(n * c.ffn),
            out: gpu.alloc(n * d),
        };
        let acts = if save { (0..calls).map(|_| mk_act()).collect() } else { vec![mk_act(), mk_act()] };
        let s = Scratch {
            qkv: gpu.alloc(n * 3 * d),
            dg: if save { gpu.alloc(n * c.ffn) } else { gpu.alloc(1) },
            dh: gpu.alloc(n * d),
            dxm: gpu.alloc(n * d),
            dy: gpu.alloc(n * d),
            dq: gpu.alloc(n * d),
            dk: gpu.alloc(n * d),
            dv: gpu.alloc(n * d),
            dp: if save { gpu.alloc(b * h * t * t) } else { gpu.alloc(1) },
            ping: gpu.alloc(n * d),
            pong: gpu.alloc(n * d),
        };
        // RoPE tables in f64 -> f32, same formula as PyTorch.
        let half = hd / 2;
        let mut cs = vec![0f32; 2 * c.ctx * half];
        for p in 0..c.ctx {
            for i in 0..half {
                let inv = (10000f32).powf(-((2 * i) as f32) / hd as f32);
                let f = p as f32 * inv;
                cs[p * half + i] = f.cos();
                cs[c.ctx * half + p * half + i] = f.sin();
            }
        }
        let _ = h;
        Model {
            c,
            b,
            t,
            w: Weights::alloc(gpu, &c),
            acts,
            s,
            cs: gpu.upload_f32(&cs),
            ids: gpu.alloc(n),
            xf: gpu.alloc(n * d),
            rf: gpu.alloc(n),
            hn: gpu.alloc(n * d),
            logits: gpu.alloc(n * c.vocab),
        }
    }

    fn act_idx(&self, call: usize) -> usize {
        if self.acts.len() > 2 { call } else { call % 2 }
    }

    fn block_fwd(&self, bd: &mut Builder, w: &BlockW, a: &Act) {
        let c = &self.c;
        let (b, t, n, d, h, hd) = (self.b, self.t, self.b * self.t, c.d, c.heads, c.hd());
        bd.rms(&a.x_in, &w.n1, &a.h1, &a.r1, n, d);
        bd.lin(&a.h1, &w.qkv, &self.s.qkv, n, d, 3 * d, 0.0);
        let half = hd / 2;
        let p = [b as u32, t as u32, h as u32, hd as u32, c.ctx as u32, 0];
        bd.plan.push(bd.gpu, "rope_split", &p, &[&self.s.qkv, &a.q, &a.k, &a.v, &self.cs], grid1((n * h * half).div_ceil(256)));
        // S = q k^T per (b,h)
        bd.mm(t, t, hd, b * h, 1, rm(&a.q, hd).batch(t * hd, 0), tr(&a.k, hd).batch(t * hd, 0), rm(&a.p, t).batch(t * t, 0), 0.0);
        let scale = 1.0 / (hd as f32).sqrt();
        bd.plan.push(bd.gpu, "softmax", &[t as u32, (b * h * t) as u32, scale.to_bits(), 0], &[&a.p, &bd.dummy2.clone()], grid1(b * h * t));
        // y[b,t,h*hd+i] = P v
        bd.mm(t, hd, t, b, h, rm(&a.p, t).batch(h * t * t, t * t), rm(&a.v, hd).batch(h * t * hd, t * hd), rm(&a.y, d).batch(t * d, hd), 0.0);
        bd.copy(&a.x_in, &a.x_mid);
        bd.lin(&a.y, &w.o, &a.x_mid, n, d, d, 1.0);
        bd.rms(&a.x_mid, &w.n2, &a.h2, &a.r2, n, d);
        bd.lin(&a.h2, &w.up, &a.u, n, d, c.ffn, 0.0);
        bd.elem(0, Some(&a.u), &a.g, n * c.ffn, [0, 0]);
        bd.copy(&a.x_mid, &a.out);
        bd.lin(&a.g, &w.down, &a.out, n, c.ffn, d, 1.0);
    }

    /// dout -> dx (dx must differ from dout). Accumulates into gw.
    fn block_bwd(&self, bd: &mut Builder, w: &BlockW, gw: &BlockW, a: &Act, dout: &Buf, dx: &Buf) {
        let c = &self.c;
        let s = &self.s;
        let (b, t, n, d, h, hd, f) = (self.b, self.t, self.b * self.t, c.d, c.heads, c.hd(), c.ffn);
        bd.lin_dw(dout, &a.g, &gw.down, n, f, d);
        bd.lin_dx(dout, &w.down, &s.dg, n, f, d, 0.0);
        bd.elem(1, Some(&a.u), &s.dg, n * f, [0, 0]);
        bd.lin_dw(&s.dg, &a.h2, &gw.up, n, d, f);
        bd.lin_dx(&s.dg, &w.up, &s.dh, n, d, f, 0.0);
        bd.copy(dout, &s.dxm);
        bd.rms_bwd(&a.x_mid, &w.n2, &a.r2, &s.dh, &s.dxm, &gw.n2, n, d);
        bd.lin_dw(&s.dxm, &a.y, &gw.o, n, d, d);
        bd.lin_dx(&s.dxm, &w.o, &s.dy, n, d, d, 0.0);
        // attention backward
        let dyh = rm(&s.dy, d).batch(t * d, hd);
        bd.mm(t, t, hd, b, h, dyh, tr(&a.v, hd).batch(h * t * hd, t * hd), rm(&s.dp, t).batch(h * t * t, t * t), 0.0);
        bd.mm(t, hd, t, b, h, tr(&a.p, t).batch(h * t * t, t * t), dyh, rm(&s.dv, hd).batch(h * t * hd, t * hd), 0.0);
        let scale = 1.0 / (hd as f32).sqrt();
        bd.plan.push(bd.gpu, "softmax", &[t as u32, (b * h * t) as u32, scale.to_bits(), 1], &[&a.p, &s.dp], grid1(b * h * t));
        bd.mm(t, hd, t, b * h, 1, rm(&s.dp, t).batch(t * t, 0), rm(&a.k, hd).batch(t * hd, 0), rm(&s.dq, hd).batch(t * hd, 0), 0.0);
        bd.mm(t, hd, t, b * h, 1, tr(&s.dp, t).batch(t * t, 0), rm(&a.q, hd).batch(t * hd, 0), rm(&s.dk, hd).batch(t * hd, 0), 0.0);
        let p = [b as u32, t as u32, h as u32, hd as u32, c.ctx as u32, 1];
        bd.plan.push(bd.gpu, "rope_split", &p, &[&s.qkv, &s.dq, &s.dk, &s.dv, &self.cs], grid1((n * h * hd / 2).div_ceil(256)));
        bd.lin_dw(&s.qkv, &a.h1, &gw.qkv, n, d, 3 * d);
        bd.lin_dx(&s.qkv, &w.qkv, &s.dh, n, d, 3 * d, 0.0);
        bd.copy(&s.dxm, dx);
        bd.rms_bwd(&a.x_in, &w.n1, &a.r1, &s.dh, dx, &gw.n1, n, d);
    }

    /// Record the forward pass up to logits. Block call order: prelude, loops x recur, coda.
    pub fn record_forward(&self, bd: &mut Builder) {
        let c = &self.c;
        let (n, d) = (self.b * self.t, c.d);
        let a0 = &self.acts[0];
        bd.plan.push(bd.gpu, "embed", &[n as u32, d as u32, 0, 0], &[&self.ids, &self.w.emb, &a0.x_in], grid1((n * d).div_ceil(256)));
        let mut call = 0;
        self.block_fwd(bd, &self.w.prelude, a0);
        for l in 0..c.loops {
            for r in 0..c.recur {
                let prev = &self.acts[self.act_idx(call)].out;
                call += 1;
                let a = &self.acts[self.act_idx(call)];
                bd.copy(prev, &a.x_in);
                if r == 0 {
                    bd.elem(4, Some(&self.w.loop_emb), &a.x_in, n * d, [(l * d) as u32, d as u32]);
                }
                self.block_fwd(bd, &self.w.recur[r], a);
            }
        }
        let prev = self.acts[self.act_idx(call)].out.clone();
        call += 1;
        let a = &self.acts[self.act_idx(call)];
        bd.copy(&prev, &a.x_in);
        self.block_fwd(bd, &self.w.coda, a);
        bd.copy(&a.out, &self.xf);
        bd.rms(&self.xf, &self.w.norm, &self.hn, &self.rf, n, d);
        bd.lin(&self.hn, &self.w.emb, &self.logits, n, d, c.vocab, 0.0);
    }

    /// After forward: KL loss against teacher logits, backward into `g`. `losses` gets one value per row.
    /// `emb_csr`: [U+1 offsets | U unique ids | n token indices] (built on the CPU from ids).
    pub fn record_backward(&self, bd: &mut Builder, tlogits: &Buf, losses: &Buf, g: &Weights, emb_csr: &Buf, n_uniq: usize) {
        let c = &self.c;
        let (n, d) = (self.b * self.t, c.d);
        let s = &self.s;
        for (_, b) in g.named() {
            bd.zero(b);
        }
        let invb = 1.0f32 / self.b as f32;
        bd.plan.push(bd.gpu, "kl", &[c.vocab as u32, n as u32, invb.to_bits()], &[&self.logits, tlogits, losses], grid1(n));
        bd.lin_dw(&self.logits, &self.hn, &g.emb, n, d, c.vocab);
        bd.lin_dx(&self.logits, &self.w.emb, &s.dh, n, d, c.vocab, 0.0);
        bd.zero(&s.ping);
        bd.rms_bwd(&self.xf, &self.w.norm, &self.rf, &s.dh, &s.ping, &g.norm, n, d);
        let (mut cur, mut nxt) = (s.ping.clone(), s.pong.clone());
        let mut call = 1 + c.loops * c.recur;
        self.block_bwd(bd, &self.w.coda, &g.coda, &self.acts[call], &cur, &nxt);
        std::mem::swap(&mut cur, &mut nxt);
        for l in (0..c.loops).rev() {
            for r in (0..c.recur).rev() {
                call -= 1;
                self.block_bwd(bd, &self.w.recur[r], &g.recur[r], &self.acts[call], &cur, &nxt);
                std::mem::swap(&mut cur, &mut nxt);
                if r == 0 {
                    bd.plan.push(bd.gpu, "colsum", &[d as u32, n as u32, 0, (l * d) as u32], &[&cur, &bd.dummy.clone(), &bd.dummy2.clone(), &g.loop_emb], [d.div_ceil(16) as u32, 1, 1]);
                }
            }
        }
        call -= 1;
        assert_eq!(call, 0);
        self.block_bwd(bd, &self.w.prelude, &g.prelude, &self.acts[0], &cur, &nxt);
        std::mem::swap(&mut cur, &mut nxt);
        bd.plan.push(bd.gpu, "embed", &[n as u32, d as u32, 1, n_uniq as u32], &[emb_csr, &g.emb, &cur], grid1((n_uniq * d).div_ceil(256)));
    }
}

pub fn emb_csr(ids: &[u32]) -> (Vec<u32>, usize) {
    let mut by: HashMap<u32, Vec<u32>> = HashMap::new();
    for (t, &i) in ids.iter().enumerate() {
        by.entry(i).or_default().push(t as u32);
    }
    let mut keys: Vec<u32> = by.keys().copied().collect();
    keys.sort();
    let u = keys.len();
    let mut offs = vec![0u32];
    let mut toks: Vec<u32> = vec![];
    for k in &keys {
        toks.extend(&by[k]);
        offs.push(toks.len() as u32);
    }
    let mut out = offs;
    out.extend(&keys);
    out.extend(toks);
    (out, u)
}

pub struct Adam {
    pub m: Weights,
    pub v: Weights,
    pub hyper: Buf,
    pub step: u32,
    pub lr: f32,
    pub wd: f32,
    pub b1: f32,
    pub b2: f32,
    pub eps: f32,
}
impl Adam {
    pub fn new(gpu: &Gpu, c: &Cfg, bd: &mut Builder) -> Self {
        let m = Weights::alloc(gpu, c);
        let v = Weights::alloc(gpu, c);
        for (_, b) in m.named().into_iter().chain(v.named()) {
            bd.zero(b);
        }
        Adam { m, v, hyper: gpu.alloc(8), step: 0, lr: 1e-3, wd: 0.01, b1: 0.9, b2: 0.999, eps: 1e-8 }
    }
    pub fn record(&self, bd: &mut Builder, p: &Weights, g: &Weights) {
        let (pn, gn, mn, vn) = (p.named(), g.named(), self.m.named(), self.v.named());
        for i in 0..pn.len() {
            let n = pn[i].1.len;
            bd.plan.push(bd.gpu, "adamw", &[n as u32], &[pn[i].1, gn[i].1, mn[i].1, vn[i].1, &self.hyper], grid1(n.div_ceil(256)));
        }
    }
    /// Call before running the step plan.
    pub fn next(&mut self, gpu: &Gpu) {
        self.step += 1;
        let t = self.step as i32;
        let h = [self.lr, self.wd, self.b1, self.b2, self.eps, 1.0 - self.b1.powi(t), 1.0 - self.b2.powi(t), 0.0];
        gpu.write(&self.hyper, &h);
    }
}
