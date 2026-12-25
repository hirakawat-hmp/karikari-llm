@group(0) @binding(1) var<storage, read_write> Pm: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read_write> M1: array<f32>;
@group(0) @binding(4) var<storage, read_write> M2: array<f32>;
@group(0) @binding(5) var<storage, read> HY: array<f32>; // lr, wd, b1, b2, eps, bc1, bc2
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = g(0u); let i = gid.x + gid.y * 65535u * 256u; if (i >= n) { return; }
  let lr = HY[0]; let wd = HY[1]; let b1 = HY[2]; let b2 = HY[3]; let eps = HY[4]; let bc1 = HY[5]; let bc2 = HY[6];
  var p = Pm[i] * (1.0 - lr * wd);
  let gr = G[i];
  let m = b1 * M1[i] + (1.0 - b1) * gr; let v = b2 * M2[i] + (1.0 - b2) * gr * gr;
  M1[i] = m; M2[i] = v;
  p -= (lr / bc1) * m / (sqrt(v) / sqrt(bc2) + eps);
  Pm[i] = p;
}
