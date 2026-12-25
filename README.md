# karikari-llm

Meguru-30M を軽くした日本語の会話モデルと、その専用の推論エンジン(Rust)。作業中です。

- `crates/karikari-llm/`: KKLM 形式のモデルを動かす CPU エンジンとコマンド
- `training/`: 蒸留、量子化、KKLM への書き出し(Python)
