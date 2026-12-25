//! Batched strided matmul: C[z] = A[z] B[z] + beta C[z].
use crate::gpu::{Buf, Gpu, Plan};

/// Element (z1, z2, r, c) of a view lives at off + z1*s1 + z2*s2 + r*rs + c*cs.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct Layout {
    pub off: usize,
    pub rs: usize,
    pub cs: usize,
    pub s1: usize,
    pub s2: usize,
}

/// One matmul call: A is m x k, B is k x n, C is m x n, batch z = z1 * nb2 + z2.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct Mm {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub nb1: usize,
    pub nb2: usize,
    pub a: Layout,
    pub b: Layout,
    pub c: Layout,
    pub beta: f32,
}

pub fn features() -> wgpu::Features {
    wgpu::Features::empty()
}

pub fn record(gpu: &Gpu, plan: &mut Plan, mm: &Mm, a: &Buf, b: &Buf, c: &Buf) {
    let u = |x: usize| x as u32;
    let (la, lb, lc) = (mm.a, mm.b, mm.c);
    let p = [
        u(mm.m), u(mm.n), u(mm.k), u(mm.nb2),
        u(la.off), u(la.rs), u(la.cs), u(la.s1), u(la.s2),
        u(lb.off), u(lb.rs), u(lb.cs), u(lb.s1), u(lb.s2),
        u(lc.off), u(lc.rs), u(lc.cs), u(lc.s1), u(lc.s2),
        1f32.to_bits(), mm.beta.to_bits(),
    ];
    let wg = [mm.n.div_ceil(64) as u32, mm.m.div_ceil(64) as u32, (mm.nb1 * mm.nb2) as u32];
    plan.push_src(gpu, "matmul", include_str!("shaders/matmul.wgsl"), tag(mm), &p, &[a, b, c], wg);
}

pub fn tag(mm: &Mm) -> String {
    format!(
        "matmul {}x{}x{} b{} a{} b{}",
        mm.m, mm.n, mm.k, mm.nb1 * mm.nb2,
        if mm.a.cs == 1 { "N" } else { "T" },
        if mm.b.cs == 1 { "N" } else { "T" }
    )
}
