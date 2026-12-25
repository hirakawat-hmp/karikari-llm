use karikari_llm::{Chat, Options};
use std::io::Write;

const HELP: &str = "使い方: karikari-llm [オプション] メッセージ...
メッセージごとに1往復の会話をします。

  -m, --model <file>        モデル(既定: models/karikari.kklm)
  -t, --tokenizer <file>    トークナイザ(既定: models/tokenizer.json)
      --temperature <x>     0で毎回いちばん確からしい語を選ぶ(既定: 0.7)
      --top-k <n>           候補の数(既定: 40)
      --max-new-tokens <n>  返答の長さの上限(既定: 64)
      --seed <n>            乱数の種
";

fn main() {
    if let Err(e) = run() {
        eprintln!("karikari-llm: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut args = std::env::args().skip(1);
    let (mut model, mut tok) = ("models/karikari.kklm".to_string(), "models/tokenizer.json".to_string());
    let mut o = Options::default();
    let mut messages = Vec::new();
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or_else(|| format!("{a} needs a value"));
        match a.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(());
            }
            "-m" | "--model" => model = val()?,
            "-t" | "--tokenizer" => tok = val()?,
            "--temperature" => o.temperature = val()?.parse()?,
            "--top-k" => o.top_k = val()?.parse()?,
            "--max-new-tokens" => o.max_new_tokens = val()?.parse()?,
            "--seed" => o.seed = val()?.parse()?,
            _ if a.starts_with('-') => return Err(format!("unknown option {a}").into()),
            _ => messages.push(a),
        }
    }
    if messages.is_empty() {
        print!("{HELP}");
        return Ok(());
    }
    let chat = Chat::load(model.as_ref(), tok.as_ref())?;
    let mut history: Vec<(String, String)> = Vec::new();
    for m in messages {
        print!("ユーザー: {m}\nアシスタント: ");
        let mut ids = Vec::new();
        let mut shown = 0;
        chat.reply_with(&m, &history, &o, |t| {
            ids.push(t);
            // Print whole characters as they complete.
            if let Ok(s) = chat.tokenizer.decode(&ids, true) {
                if !s.ends_with('\u{fffd}') && s.len() > shown {
                    let piece = &s[shown..];
                    print!("{}", if shown == 0 { piece.trim_start() } else { piece });
                    shown = s.len();
                    std::io::stdout().flush().ok();
                }
            }
        })?;
        println!();
        let reply = chat.tokenizer.decode(&ids, true)?.trim().to_string();
        history.push((m, reply));
    }
    Ok(())
}
