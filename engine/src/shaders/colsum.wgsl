// out[off+j] += sum_rows A[row,j] * (mode==1 ? B[row,j]*R[row] : 1)
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read> R: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
var<workgroup> red: array<f32, 256>;
// workgroup (16 cols x 16 row-groups)
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let d = g(0u); let rows = g(1u); let mode = g(2u); let off = g(3u);
  let j = wg.x * 16u + lid.x;
  var s = 0.0;
  if (j < d) {
    for (var row = lid.y; row < rows; row += 16u) {
      let a = A[row * d + j];
      if (mode == 1u) { s += a * B[row * d + j] * R[row]; } else { s += a; }
    }
  }
  red[lid.y * 16u + lid.x] = s; workgroupBarrier();
  if (lid.y == 0u && j < d) {
    var t = 0.0; for (var y = 0u; y < 16u; y++) { t += red[y * 16u + lid.x]; }
    O[off + j] += t;
  }
}
