//! WGSL sources of the non-matmul kernels.
pub fn src(name: &str) -> &'static str {
    match name {
                "rmsnorm_fwd" => include_str!("shaders/rmsnorm_fwd.wgsl"),
        "rmsnorm_bwd" => include_str!("shaders/rmsnorm_bwd.wgsl"),
        "colsum" => include_str!("shaders/colsum.wgsl"),
        "rope_split" => include_str!("shaders/rope_split.wgsl"),
        "softmax" => include_str!("shaders/softmax.wgsl"),
        "elem" => include_str!("shaders/elem.wgsl"),
        "embed" => include_str!("shaders/embed.wgsl"),
        "kl" => include_str!("shaders/kl.wgsl"),
        "adamw" => include_str!("shaders/adamw.wgsl"),
        _ => panic!("unknown kernel {name}"),
    }
}
