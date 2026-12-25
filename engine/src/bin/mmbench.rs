//! Standalone check + timing for the matmul kernel (src/matmul.rs + its shaders).
//! usage: mmbench SHAPES.json [impl-name] [--check-only]
//! Prints one JSON line {"impl","error","best_s","median_s","calls"} and exits 1 if the check fails.
use karikari_train::gpu::{Buf, Gpu, Plan};
use karikari_train::matmul::{self, Layout, Mm};
use std::collections::HashMap;
use std::time::Instant;

const TOL: f64 = 3e-3;

fn extent(mm: &Mm, l: &Layout, rows: usize, cols: usize) -> usize {
    l.off + (mm.nb1 - 1) * l.s1 + (mm.nb2 - 1) * l.s2 + (rows - 1) * l.rs + (cols - 1) * l.cs + 1
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Synthetic edge cases: odd sizes in every transpose combination, batched with two levels, beta 0 and 1.
fn edge_cases() -> Vec<Mm> {
    let mut v = vec![];
    let dims = [(1, 1, 1), (37, 45, 19), (65, 129, 66), (3, 200, 7), (130, 2, 257)];
    for &(m, n, k) in &dims {
        for ta in [false, true] {
            for tb in [false, true] {
                for (nb1, nb2) in [(1, 1), (3, 2)] {
                    let a = if ta { Layout { off: 5, rs: 1, cs: m, s1: 0, s2: 0 } } else { Layout { off: 5, rs: k, cs: 1, s1: 0, s2: 0 } };
                    let b = if tb { Layout { off: 0, rs: 1, cs: k, s1: 0, s2: 0 } } else { Layout { off: 0, rs: n, cs: 1, s1: 0, s2: 0 } };
                    let mut a = a;
                    let mut b = b;
                    a.s2 = m * k;
                    a.s1 = m * k * nb2;
                    b.s2 = k * n;
                    b.s1 = k * n * nb2;
                    // C interleaves z2 inside rows, like the attention output layout
                    let c = Layout { off: 3, rs: n * nb2, cs: 1, s1: m * n * nb2, s2: n };
                    let beta = if (m + n + ta as usize) % 2 == 0 { 1.0 } else { 0.0 };
                    v.push(Mm { m, n, k, nb1, nb2, a, b, c, beta });
                }
            }
        }
    }
    v
}

fn key(mm: &Mm) -> String {
    format!("{:?}", mm)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let shapes: Vec<Mm> = serde_json::from_str(&std::fs::read_to_string(&args[1]).expect("shapes")).unwrap();
    let name = args.get(2).cloned().unwrap_or_else(|| "matmul".into());
    let check_only = args.iter().any(|a| a == "--check-only");
    let gpu = Gpu::new().unwrap();
    eprintln!("adapter: {} ({:?})", gpu.info.name, gpu.info.backend);
    let mut rng = Rng(0x9e3779b97f4a7c15);

    // unique problems: real shapes + edge cases
    let mut uniq: Vec<Mm> = vec![];
    let mut seen = HashMap::new();
    for mm in shapes.iter().chain(edge_cases().iter()) {
        if seen.insert(key(mm), uniq.len()).is_none() {
            uniq.push(*mm);
        }
    }
    let mut worst = 0f64;
    let mut bufs: Vec<(Buf, Buf, Buf)> = vec![];
    for mm in &uniq {
        let (na, nbb, nc) = (extent(mm, &mm.a, mm.m, mm.k), extent(mm, &mm.b, mm.k, mm.n), extent(mm, &mm.c, mm.m, mm.n));
        let ha: Vec<f32> = (0..na).map(|_| rng.f()).collect();
        let hb: Vec<f32> = (0..nbb).map(|_| rng.f()).collect();
        let hc: Vec<f32> = (0..nc).map(|_| rng.f()).collect();
        let (a, b, c) = (gpu.upload_f32(&ha), gpu.upload_f32(&hb), gpu.upload_f32(&hc));
        let mut plan = Plan::new();
        matmul::record(&gpu, &mut plan, mm, &a, &b, &c);
        plan.finish(&gpu);
        plan.run(&gpu);
        let got = gpu.read(&c);
        // sample up to 3000 outputs, plus corners
        let total = mm.nb1 * mm.nb2 * mm.m * mm.n;
        let mut idx: Vec<usize> = (0..3000.min(total)).map(|_| (rng.next() as usize) % total).collect();
        idx.push(0);
        idx.push(total - 1);
        let (mut num, mut den) = (0f64, 0f64);
        for &t in &idx {
            let j = t % mm.n;
            let i = (t / mm.n) % mm.m;
            let z = t / (mm.n * mm.m);
            let (z1, z2) = (z / mm.nb2, z % mm.nb2);
            let ao = mm.a.off + z1 * mm.a.s1 + z2 * mm.a.s2;
            let bo = mm.b.off + z1 * mm.b.s1 + z2 * mm.b.s2;
            let co = mm.c.off + z1 * mm.c.s1 + z2 * mm.c.s2 + i * mm.c.rs + j * mm.c.cs;
            let mut s = 0f64;
            for kk in 0..mm.k {
                s += ha[ao + i * mm.a.rs + kk * mm.a.cs] as f64 * hb[bo + kk * mm.b.rs + j * mm.b.cs] as f64;
            }
            let want = s + mm.beta as f64 * hc[co] as f64;
            num = num.max((got[co] as f64 - want).abs());
            den = den.max(want.abs());
        }
        let e = num / den.max(1e-30);
        if e > TOL {
            eprintln!("FAIL {e:.3e} {}", key(mm));
        }
        worst = worst.max(e);
        bufs.push((a, b, c));
    }
    let pass = worst <= TOL;
    if check_only || !pass {
        println!("{{\"impl\":\"{name}\",\"error\":{worst:.3e},\"best_s\":0,\"median_s\":0,\"calls\":{}}}", shapes.len());
        std::process::exit(if pass { 0 } else { 1 });
    }
    // timing: every call of one training step, in order, as one submission
    let mut plan = Plan::new();
    for mm in &shapes {
        let (a, b, c) = &bufs[seen[&key(mm)]];
        matmul::record(&gpu, &mut plan, mm, a, b, c);
    }
    plan.finish(&gpu);
    let mut ts = vec![];
    for i in 0..9 {
        let t0 = Instant::now();
        plan.run(&gpu);
        gpu.sync();
        if i >= 2 {
            ts.push(t0.elapsed().as_secs_f64());
        }
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "{{\"impl\":\"{name}\",\"error\":{worst:.3e},\"best_s\":{:.5},\"median_s\":{:.5},\"calls\":{}}}",
        ts[0],
        ts[ts.len() / 2],
        shapes.len()
    );
}
