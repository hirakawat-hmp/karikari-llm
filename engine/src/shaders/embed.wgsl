// fwd: Y[t,j] = E[ids[t], j]. bwd: for each unique row u: dE[uniq[u], j] += sum_{t in list u} DY[t, j]
@group(0) @binding(1) var<storage, read> IDS: array<u32>;   // fwd: ids. bwd: [U+1 offsets | uniq ids U | token list BT]
@group(0) @binding(2) var<storage, read_write> E: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = g(0u); let d = g(1u); let bwd = g(2u); let U = g(3u);
  let i = gid.x + gid.y * 65535u * 256u;
  if (bwd == 0u) {
    if (i >= n * d) { return; }
    let t = i / d; let j = i % d; Y[i] = E[IDS[t] * d + j];
  } else {
    if (i >= U * d) { return; }
    let u = i / d; let j = i % d;
    let a = IDS[u]; let b = IDS[u + 1u]; let row = IDS[U + 1u + u];
    var s = 0.0;
    for (var k = a; k < b; k++) { s += Y[IDS[2u * U + 1u + k] * d + j]; }
    E[row * d + j] += s;
  }
}
