#!/bin/sh
# Assemble the standalone matmul kit from the engine sources: relay/make_kit.sh OUT_DIR
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
out=$1
[ ! -e "$out" ] || { echo "exists: $out" >&2; exit 1; }
mkdir -p "$out/src/bin" "$out/src/shaders"
cp "$here/src/gpu.rs" "$here/src/matmul.rs" "$out/src/"
cp "$here/src/shaders/common.wgsl" "$out/src/shaders/"
cp "$here"/src/shaders/matmul*.wgsl "$out/src/shaders/"
cp "$here/src/bin/mmbench.rs" "$out/src/bin/"
cp "$here/relay/shapes_b8_t256.json" "$here/relay/shapes_b2_t64.json" "$out/"
printf 'pub mod gpu;\npub mod kernels;\npub mod matmul;\n' > "$out/src/lib.rs"
printf 'pub fn src(name: &str) -> &'"'"'static str {\n    panic!("unknown kernel {name}")\n}\n' > "$out/src/kernels.rs"
sed -n '1,/^\[dependencies\]/p' "$here/Cargo.toml" | sed 's/^name = .*/name = "karikari-train"/' > "$out/Cargo.toml"
sed -n '/^\[dependencies\]/,$p' "$here/Cargo.toml" | grep -E '^(wgpu|pollster|bytemuck|serde|serde_json|anyhow) ' >> "$out/Cargo.toml"
printf '\n[profile.release]\ndebug = false\n' >> "$out/Cargo.toml"
cp "$here/Cargo.lock" "$out/" 2>/dev/null || true
