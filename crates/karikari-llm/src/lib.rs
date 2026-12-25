//! karikari-llm: a small Japanese chat model and the CPU engine that runs it.
//!
//! ```no_run
//! let chat = karikari_llm::Chat::load("models/karikari.kklm".as_ref(), "models/tokenizer.json".as_ref())?;
//! let reply = chat.reply("こんにちは！", &[], &karikari_llm::Options::default())?;
//! # Ok::<(), Box<dyn std::error::Error + Send + Sync>>(())
//! ```

pub mod kernels;
pub mod model;

pub use model::{Cache, Config, Error, Model};
use std::path::Path;

/// How to pick each token.
#[derive(Clone, Debug)]
pub struct Options {
    /// 0 picks the most likely token every time.
    pub temperature: f32,
    pub top_k: usize,
    pub max_new_tokens: usize,
    pub seed: u64,
}

impl Default for Options {
    fn default() -> Self {
        Options { temperature: 0.7, top_k: 40, max_new_tokens: 64, seed: 0x5eed }
    }
}

/// The prompt format Meguru-30M was tuned on: alternating roles, ending with the assistant's turn.
pub fn prompt_text(user: &str, history: &[(String, String)]) -> String {
    let mut s = String::new();
    for (u, a) in history {
        s += &format!("ユーザー: {u}\nアシスタント: {a}\n");
    }
    s + &format!("ユーザー: {user}\nアシスタント: ")
}

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Picks the next token from `logits`.
pub fn sample(logits: &[f32], o: &Options, rng: &mut Rng) -> u32 {
    let argmax = || {
        logits.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0
            as u32
    };
    if o.temperature <= 0.0 || o.top_k <= 1 {
        return argmax();
    }
    let k = o.top_k.min(logits.len());
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.select_nth_unstable_by(k - 1, |&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    idx.truncate(k);
    let m = idx.iter().map(|&i| logits[i as usize]).fold(f32::NEG_INFINITY, f32::max);
    let p: Vec<f32> = idx.iter().map(|&i| ((logits[i as usize] - m) / o.temperature).exp()).collect();
    let mut r = rng.next_f32() * p.iter().sum::<f32>();
    for (i, &pi) in idx.iter().zip(&p) {
        r -= pi;
        if r <= 0.0 {
            return *i;
        }
    }
    idx[k - 1]
}

/// A model with its tokenizer.
pub struct Chat {
    pub model: Model,
    pub tokenizer: tokenizers::Tokenizer,
}

impl Chat {
    pub fn load(model: &Path, tokenizer: &Path) -> Result<Chat, Box<dyn std::error::Error + Send + Sync>> {
        Ok(Chat { model: Model::load(model)?, tokenizer: tokenizers::Tokenizer::from_file(tokenizer)? })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(self.tokenizer.encode(text, false)?.get_ids().to_vec())
    }

    /// Generates a reply, keeping at most the last two exchanges of `history`, as Meguru-30M does.
    pub fn reply(
        &self,
        user: &str,
        history: &[(String, String)],
        o: &Options,
    ) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
        let mut out = Vec::new();
        self.reply_with(user, history, o, |t| out.push(t))?;
        Ok(self.tokenizer.decode(&out, true)?.trim().to_string())
    }

    /// Like `reply`, calling `on_token` with each token as it is picked.
    pub fn reply_with(
        &self,
        user: &str,
        history: &[(String, String)],
        o: &Options,
        mut on_token: impl FnMut(u32),
    ) -> Result<usize, Box<dyn std::error::Error + Send + Sync>> {
        let ctx = self.model.config.ctx;
        let mut hist = &history[history.len().saturating_sub(2)..];
        let mut ids = self.encode(&prompt_text(user, hist))?;
        while !hist.is_empty() && ids.len() + o.max_new_tokens > ctx {
            hist = &hist[1..];
            ids = self.encode(&prompt_text(user, hist))?;
        }
        if ids.len() >= ctx {
            return Err("the message is too long".into());
        }
        let n = o.max_new_tokens.min(ctx - ids.len());
        let mut cache = self.model.new_cache(ids.len() + n);
        let mut logits = self.model.forward(&ids, &mut cache)?;
        let mut rng = Rng::new(o.seed);
        let mut count = 0;
        for i in 0..n {
            let t = sample(&logits, o, &mut rng);
            if t == self.model.config.eos {
                break;
            }
            on_token(t);
            count += 1;
            if i + 1 < n {
                self.model.forward_into(&[t], &mut cache, &mut logits)?;
            }
        }
        Ok(count)
    }
}
