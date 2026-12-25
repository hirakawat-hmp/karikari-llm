// per row: loss = sum p_t (lt - ls); S <- (softmax(S) - p_t) * inv_b  (grad, in place)
@group(0) @binding(1) var<storage, read_write> S: array<f32>;
@group(0) @binding(2) var<storage, read> TL: array<f32>;
@group(0) @binding(3) var<storage, read_write> L: array<f32>;
var<workgroup> r1: array<f32, 256>;
var<workgroup> r2: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let V = g(0u); let rows = g(1u); let invb = gf(2u);
  let row = wg.x + wg.y * 65535u; if (row >= rows) { return; }
  let base = row * V;
  var ms = -3.4e38; var mt = -3.4e38;
  for (var j = lid.x; j < V; j += 256u) { ms = max(ms, S[base + j]); mt = max(mt, TL[base + j]); }
  r1[lid.x] = ms; r2[lid.x] = mt; workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) { if (lid.x < o) { r1[lid.x] = max(r1[lid.x], r1[lid.x + o]); r2[lid.x] = max(r2[lid.x], r2[lid.x + o]); } workgroupBarrier(); }
  ms = r1[0]; mt = r2[0]; workgroupBarrier();
  var ss = 0.0; var st = 0.0;
  for (var j = lid.x; j < V; j += 256u) { ss += exp(S[base + j] - ms); st += exp(TL[base + j] - mt); }
  r1[lid.x] = ss; r2[lid.x] = st; workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) { if (lid.x < o) { r1[lid.x] += r1[lid.x + o]; r2[lid.x] += r2[lid.x + o]; } workgroupBarrier(); }
  let lses = ms + log(r1[0]); let lset = mt + log(r2[0]); workgroupBarrier();
  var acc = 0.0;
  for (var j = lid.x; j < V; j += 256u) {
    let ls = S[base + j] - lses; let lt = TL[base + j] - lset; let pt = exp(lt);
    acc += pt * (lt - ls);
    S[base + j] = (exp(ls) - pt) * invb;
  }
  r1[lid.x] = acc; workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) { if (lid.x < o) { r1[lid.x] += r1[lid.x + o]; } workgroupBarrier(); }
  if (lid.x == 0u) { L[row] = r1[0]; }
}
