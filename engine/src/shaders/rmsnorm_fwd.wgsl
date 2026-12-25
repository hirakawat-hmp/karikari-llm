// y = x * rsqrt(mean(x^2)+eps) * w ; r[row] = rsqrt(...). one workgroup per row.
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<storage, read_write> R: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let d = g(0u); let row = wg.x + wg.y * 65535u; if (row >= g(1u)) { return; }
  let base = row * d;
  var s = 0.0;
  for (var j = lid.x; j < d; j += 256u) { let v = X[base + j]; s += v * v; }
  red[lid.x] = s; workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) { if (lid.x < o) { red[lid.x] += red[lid.x + o]; } workgroupBarrier(); }
  let r = inverseSqrt(red[0] / f32(d) + 1e-6);
  for (var j = lid.x; j < d; j += 256u) { Y[base + j] = X[base + j] * r * W[j]; }
  if (lid.x == 0u) { R[row] = r; }
}
