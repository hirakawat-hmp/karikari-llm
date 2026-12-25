// causal softmax rows of S[BH,T,T] in place (fwd), or dS = P*(dP - sum(P*dP))*scale in place in DP (bwd)
@group(0) @binding(1) var<storage, read_write> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> DP: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let T = g(0u); let rows = g(1u); let scale = gf(2u); let bwd = g(3u);
  let row = wg.x + wg.y * 65535u; if (row >= rows) { return; }
  let t = row % T; let base = row * T; let n = t + 1u;
  if (bwd == 0u) {
    var m = -3.4e38;
    for (var j = lid.x; j < n; j += 256u) { m = max(m, S[base + j] * scale); }
    red[lid.x] = m; workgroupBarrier();
    for (var o = 128u; o > 0u; o >>= 1u) { if (lid.x < o) { red[lid.x] = max(red[lid.x], red[lid.x + o]); } workgroupBarrier(); }
    let mx = red[0]; workgroupBarrier();
    var s = 0.0;
    for (var j = lid.x; j < n; j += 256u) { let e = exp(S[base + j] * scale - mx); S[base + j] = e; s += e; }
    red[lid.x] = s; workgroupBarrier();
    for (var o = 128u; o > 0u; o >>= 1u) { if (lid.x < o) { red[lid.x] += red[lid.x + o]; } workgroupBarrier(); }
    let inv = 1.0 / red[0];
    for (var j = lid.x; j < T; j += 256u) { if (j < n) { S[base + j] *= inv; } else { S[base + j] = 0.0; } }
  } else {
    var s = 0.0;
    for (var j = lid.x; j < n; j += 256u) { s += S[base + j] * DP[base + j]; }
    red[lid.x] = s; workgroupBarrier();
    for (var o = 128u; o > 0u; o >>= 1u) { if (lid.x < o) { red[lid.x] += red[lid.x + o]; } workgroupBarrier(); }
    let dot = red[0];
    for (var j = lid.x; j < T; j += 256u) { if (j < n) { DP[base + j] = S[base + j] * (DP[base + j] - dot) * scale; } else { DP[base + j] = 0.0; } }
  }
}
