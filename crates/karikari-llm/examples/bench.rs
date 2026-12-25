//! Measures one thread's speed: prefill of a chat prompt, then decoding a fixed number of tokens.
//! cargo run --release --example bench -- models/karikari.kklm models/tokenizer.json [rounds]

use karikari_llm::{Chat, prompt_text};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let a: Vec<String> = std::env::args().collect();
    let chat = Chat::load(a[1].as_ref(), a[2].as_ref())?;
    let rounds: usize = a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(5);
    let history = vec![
        ("こんにちは！今日は寒いですね。".to_string(), "こんにちは！本当に寒いですね。".to_string()),
        ("週末は何をしていましたか？".to_string(), "友達と映画を見に行きました。".to_string()),
    ];
    let ids = chat.encode(&prompt_text("どんな映画だったんですか？", &history))?;
    let n_gen = 128;
    let m = &chat.model;
    let mut cache = m.new_cache(ids.len() + n_gen);
    let (mut pre, mut dec) = (Vec::new(), Vec::new());
    for r in 0..rounds + 1 {
        cache.clear();
        let t0 = Instant::now();
        let mut logits = m.forward(&ids, &mut cache)?;
        let t1 = Instant::now();
        for _ in 0..n_gen {
            let t = karikari_llm::sample(&logits, &Default::default(), &mut karikari_llm::Rng::new(1));
            m.forward_into(&[t], &mut cache, &mut logits)?;
        }
        let t2 = Instant::now();
        if r > 0 {
            pre.push(ids.len() as f64 / (t1 - t0).as_secs_f64());
            dec.push(n_gen as f64 / (t2 - t1).as_secs_f64());
        }
    }
    let best = |v: &[f64]| v.iter().cloned().fold(0., f64::max);
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    println!(
        "{{\"model\":\"{}\",\"prompt_tokens\":{},\"gen_tokens\":{n_gen},\"prefill_tok_s_best\":{:.1},\"prefill_tok_s_median\":{:.1},\"decode_tok_s_best\":{:.1},\"decode_tok_s_median\":{:.1}}}",
        a[1],
        ids.len(),
        best(&pre),
        med(&mut pre),
        best(&dec),
        med(&mut dec)
    );
    Ok(())
}
