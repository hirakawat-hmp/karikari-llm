struct P { u: array<vec4<u32>, 8> }
@group(0) @binding(0) var<uniform> prm: P;
fn g(i: u32) -> u32 { return prm.u[i / 4u][i % 4u]; }
fn gf(i: u32) -> f32 { return bitcast<f32>(g(i)); }
