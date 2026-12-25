// fwd: qkv[BT,3d] -> q,k (roped), v as [B,H,T,hd]; bwd: dq,dk,dv -> dqkv (inverse rope)
@group(0) @binding(1) var<storage, read_write> QKV: array<f32>;
@group(0) @binding(2) var<storage, read_write> Q: array<f32>;
@group(0) @binding(3) var<storage, read_write> K: array<f32>;
@group(0) @binding(4) var<storage, read_write> V: array<f32>;
@group(0) @binding(5) var<storage, read> CS: array<f32>; // [ctx, hd/2] cos then [ctx, hd/2] sin at offset ctx*hd/2
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let B = g(0u); let T = g(1u); let H = g(2u); let hd = g(3u); let ctx = g(4u); let bwd = g(5u);
  let half = hd / 2u; let d = H * hd;
  let idx = gid.x + gid.y * 65535u * 256u;
  if (idx >= B * T * H * half) { return; }
  let i = idx % half; let h = (idx / half) % H; let t = (idx / (half * H)) % T; let b = idx / (half * H * T);
  let c = CS[t * half + i]; let s = CS[ctx * half + t * half + i];
  let src = (b * T + t) * 3u * d + h * hd + i;
  let dst = ((b * H + h) * T + t) * hd + i;
  if (bwd == 0u) {
    let qa = QKV[src]; let qc = QKV[src + half];
    Q[dst] = qa * c - qc * s; Q[dst + half] = qc * c + qa * s;
    let ka = QKV[src + d]; let kc = QKV[src + d + half];
    K[dst] = ka * c - kc * s; K[dst + half] = kc * c + ka * s;
    V[dst] = QKV[src + 2u * d]; V[dst + half] = QKV[src + 2u * d + half];
  } else {
    let qa = Q[dst]; let qc = Q[dst + half];
    QKV[src] = qa * c + qc * s; QKV[src + half] = qc * c - qa * s;
    let ka = K[dst]; let kc = K[dst + half];
    QKV[src + d] = ka * c + kc * s; QKV[src + d + half] = kc * c - ka * s;
    QKV[src + 2u * d] = V[dst]; QKV[src + 2u * d + half] = V[dst + half];
  }
}
