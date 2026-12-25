
use anyhow::{Context, Result};
use karikari_train::gpu::{self, Buf, Gpu};
use karikari_train::model::{emb_csr, Adam, Builder, Cfg, Model, Weights};
use safetensors::SafeTensors;
use std::time::Instant;

fn tensor_f32(st: &SafeTensors, name: &str) -> Vec<f32> {
    let t = st.tensor(name).unwrap_or_else(|_| panic!("missing {name}"));
    match t.dtype() {
        safetensors::Dtype::F32 => bytemuck::pod_collect_to_vec(t.data()),
        safetensors::Dtype::I32 => bytemuck::pod_collect_to_vec::<u8, i32>(t.data()).into_iter().map(|x| x as f32).collect(),
        d => panic!("{name}: dtype {d:?}"),
    }
}

/// max |a-b| / max |b|
fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut num = 0f32;
    let mut den = 0f32;
    for (x, y) in a.iter().zip(b) {
        num = num.max((x - y).abs());
        den = den.max(y.abs());
    }
    if den == 0.0 { num } else { num / den }
}

struct Report {
    worst: f32,
    tol: f32,
}
impl Report {
    fn check(&mut self, name: &str, got: &[f32], want: &[f32]) {
        let e = rel_err(got, want);
        self.worst = self.worst.max(e);
        let flag = if e < self.tol { "ok " } else { "BAD" };
        println!("{flag} {e:.3e} {name}");
    }
}

fn check(dir: &str, tol: f32) -> Result<()> {
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/config.json"))?)?;
    let bytes = std::fs::read(format!("{dir}/golden.safetensors"))?;
    let st = SafeTensors::deserialize(&bytes)?;
    let tc = Cfg::from_json(&meta["teacher"]);
    let sc = Cfg::from_json(&meta["student"]);
    let (b, t) = (meta["B"].as_u64().unwrap() as usize, meta["T"].as_u64().unwrap() as usize);
    let gpu = Gpu::new()?;
    println!("adapter: {} ({:?})", gpu.info.name, gpu.info.backend);

    let teacher = Model::new(&gpu, tc, b, t, false);
    let student = Model::new(&gpu, sc, b, t, true);
    teacher.w.load(&gpu, &|n| tensor_f32(&st, &format!("teacher.{n}")));
    student.w.load(&gpu, &|n| tensor_f32(&st, &format!("param.{n}")));
    let ids: Vec<u32> = tensor_f32(&st, "ids").into_iter().map(|x| x as u32).collect();
    gpu.queue.write_buffer(&teacher.ids.buf, 0, bytemuck::cast_slice(&ids));
    gpu.queue.write_buffer(&student.ids.buf, 0, bytemuck::cast_slice(&ids));
    let (csr, nu) = emb_csr(&ids);
    let csr = gpu.upload_u32(&csr);
    let grads = Weights::alloc(&gpu, &sc);
    let losses = gpu.alloc(b * t);

    let mut rep = Report { worst: 0.0, tol };
    let mut f = Builder::new(&gpu);
    teacher.record_forward(&mut f);
    student.record_forward(&mut f);
    let mut fwd = f.plan;
    fwd.finish(&gpu);
    fwd.run(&gpu);
    rep.check("teacher_logits", &gpu.read(&teacher.logits), &tensor_f32(&st, "teacher_logits"));
    rep.check("student_logits", &gpu.read(&student.logits), &tensor_f32(&st, "student_logits"));

    let mut bw = Builder::new(&gpu);
    let mut adam = Adam::new(&gpu, &sc, &mut bw);
    let lr = meta["lr"].as_f64().unwrap() as f32;
    adam.lr = lr;
    adam.wd = meta["weight_decay"].as_f64().unwrap() as f32;
    adam.b1 = meta["betas"][0].as_f64().unwrap() as f32;
    adam.b2 = meta["betas"][1].as_f64().unwrap() as f32;
    adam.eps = meta["eps"].as_f64().unwrap() as f32;
    student.record_backward(&mut bw, &teacher.logits, &losses, &grads, &csr, nu);
    let mut bwd = bw.plan;
    bwd.finish(&gpu);
    bwd.run(&gpu);
    let loss: f32 = gpu.read(&losses).iter().sum::<f32>() / b as f32;
    rep.check("loss", &[loss], &tensor_f32(&st, "loss"));
    for (n, buf) in grads.named() {
        rep.check(&format!("grad.{n}"), &gpu.read(buf), &tensor_f32(&st, &format!("grad.{n}")));
    }
    let mut ab = Builder::new(&gpu);
    adam.record(&mut ab, &student.w, &grads);
    let mut ap = ab.plan;
    ap.finish(&gpu);
    adam.next(&gpu);
    ap.run(&gpu);
    // compare the update (new - old) relative to the golden update, which is what matters.
    let mut worst_upd = 0f32;
    for (n, buf) in student.w.named() {
        let new = gpu.read(buf);
        let old = tensor_f32(&st, &format!("param.{n}"));
        let want = tensor_f32(&st, &format!("updated.{n}"));
        // On the first Adam step the update is ~lr*sign(g), so elements whose gradient is at the
        // fp32 noise level can flip. Compare only where |g| > 1e-3 max|g|.
        let g = tensor_f32(&st, &format!("grad.{n}"));
        let gmax = g.iter().fold(0f32, |m, x| m.max(x.abs()));
        let keep: Vec<usize> = (0..g.len()).filter(|&i| g[i].abs() > 1e-3 * gmax).collect();
        let du: Vec<f32> = keep.iter().map(|&i| new[i] - old[i]).collect();
        let dw: Vec<f32> = keep.iter().map(|&i| want[i] - old[i]).collect();
        let e = rel_err(&du, &dw);
        worst_upd = worst_upd.max(e);
        if e >= tol * 10.0 {
            println!("BAD {e:.3e} update.{n}");
        }
    }
    println!("adamw update worst rel err {worst_upd:.3e}");
    println!("worst {:.3e} (tol {tol:.0e}) -> {}", rep.worst, if rep.worst < tol { "PASS" } else { "FAIL" });
    if rep.worst >= tol {
        std::process::exit(1);
    }
    Ok(())
}

/// Time full distillation steps (teacher fwd + student fwd/bwd + AdamW) on Meguru weights with random ids.
fn bench(meguru: &str, b: usize, t: usize, sloops: usize, steps: usize) -> Result<()> {
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{meguru}/config.json"))?)?;
    let bytes = std::fs::read(format!("{meguru}/model.safetensors")).context("model.safetensors")?;
    let st = SafeTensors::deserialize(&bytes)?;
    let tc = Cfg::from_json(&cfg);
    let mut sc = tc;
    sc.loops = sloops;
    let gpu = Gpu::new()?;
    println!("adapter: {} ({:?})", gpu.info.name, gpu.info.backend);
    let teacher = Model::new(&gpu, tc, b, t, false);
    let student = Model::new(&gpu, sc, b, t, true);
    teacher.w.load(&gpu, &|n| tensor_f32(&st, n));
    let d = tc.d;
    student.w.load(&gpu, &|n| {
        let v = tensor_f32(&st, n);
        if n == "loop_emb" {
            // teacher rows spread over the student loops, e.g. [0,3,6,9] for 4 of 10
            (0..sloops).flat_map(|i| { let r = i * (tc.loops - 1) / (sloops - 1).max(1); v[r * d..(r + 1) * d].to_vec() }).collect()
        } else {
            v
        }
    });
    let mut rng = 0x1234_5678u64;
    let ids: Vec<u32> = (0..b * t).map(|_| { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; (rng % tc.vocab as u64) as u32 }).collect();
    gpu.queue.write_buffer(&teacher.ids.buf, 0, bytemuck::cast_slice(&ids));
    gpu.queue.write_buffer(&student.ids.buf, 0, bytemuck::cast_slice(&ids));
    let (csr, nu) = emb_csr(&ids);
    let csr: Buf = gpu.upload_u32(&csr);
    let grads = Weights::alloc(&gpu, &sc);
    let losses = gpu.alloc(b * t);
    let mut bd = Builder::new(&gpu);
    let mut adam = Adam::new(&gpu, &sc, &mut bd);
    adam.lr = 1e-4;
    let mut init = bd.plan;
    init.finish(&gpu);
    init.run(&gpu);

    let time = |name: &str, plan: &gpu::Plan, adam: &mut Option<&mut Adam>| {
        let mut v = vec![];
        for i in 0..steps + 2 {
            if let Some(a) = adam.as_mut() { a.next(&gpu); }
            let t0 = Instant::now();
            plan.run(&gpu);
            gpu.sync();
            if i >= 2 { v.push(t0.elapsed().as_secs_f64()); }
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("{name}: min {:.4}s median {:.4}s", v[0], v[v.len() / 2]);
        v[v.len() / 2]
    };
    let all_mms = std::cell::RefCell::new(vec![]);
    let mk = |f: &dyn Fn(&mut Builder)| { let mut bd = Builder::new(&gpu); f(&mut bd); all_mms.borrow_mut().extend(bd.mms.iter().copied()); let mut p = bd.plan; println!("  {} dispatches", p.len()); if std::env::var("MM_DUMP_ONLY").is_err() { p.finish(&gpu); } p };
    let tplan = mk(&|bd| teacher.record_forward(bd));
    let splan = mk(&|bd| { student.record_forward(bd); student.record_backward(bd, &teacher.logits, &losses, &grads, &csr, nu); adam.record(bd, &student.w, &grads); });
    if let Ok(path) = std::env::var("MM_DUMP") {
        std::fs::write(&path, serde_json::to_string(&*all_mms.borrow())?)?;
        println!("wrote {} matmul calls to {path}", all_mms.borrow().len());
        if std::env::var("MM_DUMP_ONLY").is_ok() { return Ok(()); }
    }
    let tt = time("teacher fwd", &tplan, &mut None);
    let ts = time("student fwd+bwd+adamw", &splan, &mut Some(&mut adam));
    for (name, plan) in [("teacher", &tplan), ("student", &splan)] {
        if let Some(prof) = plan.profile(&gpu) {
            let mut agg: std::collections::BTreeMap<String, (f64, usize)> = Default::default();
            let total: f64 = prof.iter().map(|x| x.1).sum();
            for (tag, s) in prof {
                let e = agg.entry(tag).or_default();
                e.0 += s;
                e.1 += 1;
            }
            let mut v: Vec<_> = agg.into_iter().collect();
            v.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
            println!("profile {name}: sum of dispatches {total:.4}s");
            for (tag, (s, c)) in v.iter().take(25) {
                println!("  {:6.1}% {:8.3}ms x{c:<4} {tag}", 100.0 * s / total, 1e3 * s);
            }
        }
    }
    let loss: f32 = gpu.read(&losses).iter().sum::<f32>() / b as f32;
    println!("{{\"B\":{b},\"T\":{t},\"teacher_fwd\":{tt:.4},\"student_step\":{ts:.4},\"total\":{:.4},\"tok_per_s\":{:.0},\"loss\":{loss:.3}}}", tt + ts, (b * t) as f64 / (tt + ts));
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("check") => check(&args[2], args.get(3).map(|s| s.parse().unwrap()).unwrap_or(1e-3)),
        Some("bench") => {
            let p = |i: usize, d: usize| args.get(i).map(|s| s.parse().unwrap()).unwrap_or(d);
            bench(&args[2], p(3, 8), p(4, 256), p(5, 4), p(6, 5))
        }
        _ => {
            eprintln!("usage: karikari-train check GOLDEN_DIR [tol] | bench MEGURU_DIR [B T student_loops steps]");
            Ok(())
        }
    }
}
