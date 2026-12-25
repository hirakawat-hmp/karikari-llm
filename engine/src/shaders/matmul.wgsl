// C[z] = alpha * A[z] B[z] + beta * C[z], generic strides, 2-level batch z = z1*nb2 + z2.
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
var<workgroup> As: array<f32, 1024>; // [k][m] 16x64
var<workgroup> Bs: array<f32, 1024>; // [k][n] 16x64
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let M = g(0u); let N = g(1u); let K = g(2u); let nb2 = g(3u);
  let z1 = wg.z / nb2; let z2 = wg.z % nb2;
  let a0 = g(4u) + z1 * g(7u) + z2 * g(8u); let a_rs = g(5u); let a_cs = g(6u);
  let b0 = g(9u) + z1 * g(12u) + z2 * g(13u); let b_rs = g(10u); let b_cs = g(11u);
  let c0 = g(14u) + z1 * g(17u) + z2 * g(18u); let c_rs = g(15u); let c_cs = g(16u);
  let alpha = gf(19u); let beta = gf(20u);
  let m0 = wg.y * 64u; let n0 = wg.x * 64u;
  let tid = lid.y * 16u + lid.x;
  var acc: array<f32, 16>;
  for (var i = 0u; i < 16u; i++) { acc[i] = 0.0; }
  for (var k0 = 0u; k0 < K; k0 += 16u) {
    for (var e = 0u; e < 4u; e++) {
      let idx = tid + e * 256u;
      // A: favour contiguous k when a_cs==1, contiguous m when a_rs==1
      var mm: u32; var kk: u32;
      if (a_cs == 1u) { mm = idx / 16u; kk = idx % 16u; } else { kk = idx / 64u; mm = idx % 64u; }
      let gm = m0 + mm; let gk = k0 + kk;
      var v = 0.0;
      if (gm < M && gk < K) { v = A[a0 + gm * a_rs + gk * a_cs]; }
      As[kk * 64u + mm] = v;
      var nn: u32; var kb: u32;
      if (b_cs == 1u) { kb = idx / 64u; nn = idx % 64u; } else { nn = idx / 16u; kb = idx % 16u; }
      let gn = n0 + nn; let gkb = k0 + kb;
      var w = 0.0;
      if (gn < N && gkb < K) { w = B[b0 + gkb * b_rs + gn * b_cs]; }
      Bs[kb * 64u + nn] = w;
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk++) {
      var av: array<f32, 4>; var bv: array<f32, 4>;
      for (var i = 0u; i < 4u; i++) { av[i] = As[kk * 64u + lid.y + 16u * i]; }
      for (var j = 0u; j < 4u; j++) { bv[j] = Bs[kk * 64u + lid.x + 16u * j]; }
      for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) { acc[i * 4u + j] = fma(av[i], bv[j], acc[i * 4u + j]); } }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    let gm = m0 + lid.y + 16u * i;
    for (var j = 0u; j < 4u; j++) {
      let gn = n0 + lid.x + 16u * j;
      if (gm < M && gn < N) {
        let ci = c0 + gm * c_rs + gn * c_cs;
        var v = alpha * acc[i * 4u + j];
        if (beta != 0.0) { v += beta * C[ci]; }
        C[ci] = v;
      }
    }
  }
}
