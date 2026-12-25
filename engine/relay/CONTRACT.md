# 契約書
- 目的: Meguru の蒸留学習1ステップ分の行列積 580 回(`shapes_b8_t256.json`)を、GPU 上で今の版より速くする。
- 入力と出力: `src/matmul.rs` の `record(gpu, plan, mm, a, b, c)` が、`Mm` 1件ぶんの計算 `C[z] = A[z] B[z] + beta C[z]` を `Plan` に積む。A は m×k、B は k×n、C は m×n。要素 (z1, z2, r, c) の位置は `off + z1*s1 + z2*s2 + r*rs + c*cs`(f32 の要素数で数える)、z = z1*nb2 + z2。バッファは f32。`beta` は 0 か 1。
- 合格条件: `mmbench` の `error`(f64 で計算した正解との、最大絶対誤差 / 正解の最大絶対値)が 3e-3 以下。実際の形に加えて、端の大きさの形も照合される。入力を fp16 や bf16 に丸めて計算してよいが、足し合わせは f32 で行う。
- 照合と計測: `cargo build --release --bin mmbench && ./target/release/mmbench shapes_b8_t256.json <版の名前>`。照合に落ちると 0 以外で終わる。比べるときは blood-rust-relay の `scripts/compare.py` で、新旧を交互に5回ずつ動かす。
- 合格ライン: 旧版より 10% 以上短い(全部の回で速く、短縮の中央値が 10% 以上)。
- 今回の目標: Kaggle の Tesla T4 で `median_s` 1.5 秒以下(fp32 で約 1 TFLOPS)。基準の base は T4 で median_s 17.0 秒(約 0.09 TFLOPS、ピーク 8 TFLOPS の 1% 程度)。区間の目標は、渡した版より 30% 以上短く。
- 最後に使うマシン: Kaggle の Tesla T4(Vulkan、NVIDIA ドライバ 580)、Apple シリコンの Mac(Metal)、Intel や AMD の CPU 内蔵 GPU(Vulkan)。どれでも正しく動くこと。
- 変えてよいもの: `src/matmul.rs`、`src/shaders/` の `matmul` で始まる WGSL(増やしてよい)。`matmul::features()` で wgpu のオプション機能(`SHADER_F16`、`SUBGROUP`、`EXPERIMENTAL_COOPERATIVE_MATRIX` など)を求めてよい。求めた機能が無いアダプターでも正しく動く経路を残す。どの機能が使えるかは `gpu.device.features()` と `gpu.adapter` で調べる。
- 変えてはいけないもの: `src/gpu.rs`、`src/bin/mmbench.rs`、`src/shaders/common.wgsl`、`shapes_*.json`、`Cargo.toml` の依存、許す誤差、この契約書。
- 使ってよいもの: wgpu 31 と、すでに依存にあるクレートだけ。CUDA や Metal を直接呼ばない。`unsafe` は使わない。
- 上限: 1区間 3 時間。
- 環境の注意点:
  - Mac では Metal が使われる。`cargo` は rustup の stable。
  - llvmpipe(CPU の Vulkan)では 1 バインディング 128MB の制限があり、`shapes_b8_t256.json` は動かない。動作確認だけなら `shapes_b2_t64.json` を使う。
  - Kaggle の T4 で Vulkan を使うには、`apt-get install -y libvulkan1` のあと、`{"file_format_version":"1.0.1","ICD":{"library_path":"libEGL_nvidia.so.0","api_version":"1.4.0"}}` を書いた JSON を `VK_ICD_FILENAMES` で指す。
  - `gpu::Plan` は記録した dispatch を1回の submit でまとめて流す。uniform は 1 dispatch あたり 128 バイト(`common.wgsl` の `g(i)` で読む)。

- 基準(T4, 2026-12-25, commit e5a68e6): base の error 6.2e-6、best_s 15.9、median_s 17.0 秒。
