// op 0: G = gelu(U)   1: DG *= gelu'(U) (in place in G)   2: Y = X (copy)   3: Y += X   4: Y[row,j] += X[off+j] (bias, cols=g(3))
// 5: Y = 0
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
fn th(x: f32) -> f32 { return tanh(clamp(x, -15.0, 15.0)); }
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = g(0u); let op = g(1u);
  let i = gid.x + gid.y * 65535u * 256u; if (i >= n) { return; }
  let c = 0.7978845608028654;
  switch op {
    case 0u: { let u = X[i]; Y[i] = 0.5 * u * (1.0 + th(c * (u + 0.044715 * u * u * u))); }
    case 1u: { let u = X[i]; let t = th(c * (u + 0.044715 * u * u * u));
               Y[i] *= 0.5 * (1.0 + t) + 0.5 * u * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * u * u); }
    case 2u: { Y[i] = X[i]; }
    case 3u: { Y[i] += X[i]; }
    case 4u: { Y[i] += X[g(2u) + i % g(3u)]; }
    default: { Y[i] = 0.0; }
  }
}
