//! The engine must give the logits that the PyTorch reference (training/meguru.py with training/quant.py)
//! gives for tiny random models, whether the tokens come at once or one at a time.

use karikari_llm::Model;
use serde_json::Value;

fn check(mode: &str, tol: f32) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/tiny.json")).unwrap()).unwrap();
    let ids: Vec<u32> = fx["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let want: Vec<Vec<f32>> = fx["logits"][mode]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect())
        .collect();
    let model = Model::load(format!("{dir}/tiny-{mode}.kklm").as_ref()).unwrap();
    let worst = |got: &[f32], want: &[f32]| {
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / scale
    };
    // One token at a time.
    let mut cache = model.new_cache(ids.len());
    for (i, &t) in ids.iter().enumerate() {
        let got = model.forward(&[t], &mut cache).unwrap();
        let e = worst(&got, &want[i]);
        assert!(e < tol, "{mode}: token {i} one at a time differs by {e}");
    }
    // A prompt at once, then the rest one at a time.
    let mut cache = model.new_cache(ids.len());
    let got = model.forward(&ids[..12], &mut cache).unwrap();
    assert!(worst(&got, &want[11]) < tol, "{mode}: prompt at once differs");
    for i in 12..ids.len() {
        let got = model.forward(&ids[i..i + 1], &mut cache).unwrap();
        assert!(worst(&got, &want[i]) < tol, "{mode}: token {i} after the prompt differs");
    }
}

#[test]
fn f32_matches_reference() {
    check("f32", 1e-4);
}

// Activation rounding can flip for values near a rounding boundary, so the quantized formats get more room.
#[test]
fn q8_matches_reference() {
    check("q8", 2e-2);
}

#[test]
fn t2_matches_reference() {
    check("t2", 2e-2);
}

#[test]
fn q4_matches_reference() {
    check("q4", 2e-2);
}
