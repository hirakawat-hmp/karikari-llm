// dst (=|+=) r*w*dy - x*r^3/d * sum(w*dy*x)
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> R: array<f32>;
@group(0) @binding(4) var<storage, read> DY: array<f32>;
@group(0) @binding(5) var<storage, read_write> D: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let d = g(0u); let row = wg.x + wg.y * 65535u; if (row >= g(1u)) { return; }
  let acc = g(2u); let base = row * d; let r = R[row];
  var s = 0.0;
  for (var j = lid.x; j < d; j += 256u) { s += W[j] * DY[base + j] * X[base + j]; }
  red[lid.x] = s; workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) { if (lid.x < o) { red[lid.x] += red[lid.x + o]; } workgroupBarrier(); }
  let c = red[0] * r * r * r / f32(d);
  for (var j = lid.x; j < d; j += 256u) {
    let v = r * W[j] * DY[base + j] - X[base + j] * c;
    if (acc != 0u) { D[base + j] += v; } else { D[base + j] = v; }
  }
}
