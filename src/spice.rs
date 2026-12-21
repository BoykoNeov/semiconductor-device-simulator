//! SPICE .model export (parameters extracted from the compact model at
//! 25 C) and Monte Carlo process variation (seeded, reproducible).

use crate::{params, simulate, Input};

const VT: f64 = 0.025_85;

fn probe(device: usize, era: usize, v: f64, vc: f64) -> crate::Output {
    simulate(&Input {
        device,
        era,
        v_main: v,
        v_ctrl: vc,
        ..Default::default()
    })
}

pub fn spice_model(device: usize, era: usize) -> String {
    let inp = Input { device, era, ..Default::default() };
    let prm = params(&inp);
    let n = prm.era.ideality;
    let name = format!("SEMI_D{}_E{}", device, era);
    let head = format!(
        "* Semiconductor simulator export, device {} era {} (25 C)\n* Teaching compact model, not a foundry model.\n",
        device, era
    );
    match device {
        5 => {
            let o = probe(device, era, 5.0, 0.75);
            let is = (o.current.abs() / (0.75 / VT).exp()).max(1.0e-18);
            format!(
                "{}.model {} NPN(IS={:.3e} BF={:.1} VAF=60 IKF={:.3} ISE={:.3e} NE=1.5 RB=10 RC={:.2} CJE={:.3e} CJC={:.3e} TF={:.3e} VJE=0.75)\n",
                head, name, is, o.gain.max(5.0), prm.era.imax_a,
                is * 100.0, prm.rs, o.capacitance_pf * 0.6e-12,
                o.capacitance_pf * 0.4e-12,
                1.0 / (2.0 * std::f64::consts::PI * o.ft_ghz.max(0.01) * 1.0e9)
            )
        }
        6 | 8 => {
            let vth = prm.era.vth;
            let o = probe(device, era, (vth + 1.0).max(1.0), vth + 1.0);
            let kp = (2.0 * o.current.abs()).max(1.0e-9);
            let lambda = if o.current.abs() > 0.0 {
                (o.gds_ms * 1.0e-3 / o.current.abs()).clamp(0.0, 1.0)
            } else { 0.02 };
            format!(
                "{}.model {} NMOS(LEVEL=1 VTO={:.3} KP={:.3e} LAMBDA={:.4} RD={:.3} RS={:.3} CGSO={:.3e} CGDO={:.3e} TOX={:.3e})\n* KP assumes W/L=1 at model geometry; scale KP by width for power parts.\n",
                head, name, vth, kp, lambda, prm.rs / 2.0, prm.rs / 2.0,
                o.capacitance_pf * 0.5e-12, o.capacitance_pf * 0.5e-12,
                prm.era.tox_nm * 1.0e-9
            )
        }
        7 => {
            let o = probe(device, era, 5.0, 0.0);
            format!(
                "{}.model {} NJF(VTO={:.2} BETA={:.3e} LAMBDA=0.01 RD={:.1} RS={:.1} CGS={:.3e} CGD={:.3e})\n",
                head, name, -2.0, o.current.abs() / 4.0, prm.rs, prm.rs,
                o.capacitance_pf * 0.5e-12, o.capacitance_pf * 0.5e-12
            )
        }
        _ => {
            let o = probe(device, era, 0.6, 0.0);
            let is = (o.current.abs() / (0.6 / (n * VT)).exp()).max(1.0e-18);
            let bv = if device == 2 { prm.vz } else { prm.vbr };
            format!(
                "{}.model {} D(IS={:.3e} N={:.2} RS={:.3} BV={:.1} IBV={:.3e} CJO={:.3e} TT={:.3e} EG={:.2})\n",
                head, name, is, n, prm.rs, bv,
                o.leakage_a.max(1.0e-12), o.capacitance_pf * 1.0e-12,
                o.storage_ns * 1.0e-9, o.eg_ev
            )
        }
    }
}

// ---------------- Monte Carlo ----------------

pub struct McOutput {
    pub n: usize,
    pub i_mean: f64,
    pub i_std: f64,
    pub i_p5: f64,
    pub i_p50: f64,
    pub i_p95: f64,
    pub leak_p50: f64,
    pub leak_p95: f64,
    pub frac_safe: f64,
    pub hist_log_i: Vec<f64>, // counts, log10|I| bins -12..1 step 0.5
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f64 {
        let u1 = self.next().max(1.0e-12);
        let u2 = self.next();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Process variation: doping +-0.15 dex (1 sigma), geometry lognormal
/// sigma 0.25, temperature +-10 C. Seeded => reproducible.
pub fn monte_carlo(device: usize, era: usize, v: f64, vc: f64, seed: u64) -> McOutput {
    let n = 200usize;
    let mut rng = Rng(seed.max(1));
    let (mut currents, mut leaks) = (vec![], vec![]);
    let mut safe = 0usize;
    let mut hist = vec![0.0; 26];
    for _ in 0..n {
        let inp = Input {
            device,
            era,
            v_main: v,
            v_ctrl: vc,
            temp_c: 25.0 + 10.0 * rng.gauss(),
            doping_scale: 0.15 * rng.gauss(),
            geom_scale: (0.25 * rng.gauss()).exp(),
            ..Default::default()
        };
        let o = simulate(&inp);
        currents.push(o.current);
        leaks.push(o.leakage_a.abs());
        if o.verdict == 0 {
            safe += 1;
        }
        let li = o.current.abs().max(1.0e-15).log10();
        let bin = ((li + 12.0) / 0.5).floor().clamp(0.0, 25.0) as usize;
        hist[bin] += 1.0;
    }
    let pct = |xs: &Vec<f64>, q: f64| {
        let mut s = xs.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        s[((s.len() - 1) as f64 * q) as usize]
    };
    let mean = currents.iter().sum::<f64>() / n as f64;
    let var = currents.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    McOutput {
        n,
        i_mean: mean,
        i_std: var.sqrt(),
        i_p5: pct(&currents, 0.05),
        i_p50: pct(&currents, 0.50),
        i_p95: pct(&currents, 0.95),
        leak_p50: pct(&leaks, 0.50),
        leak_p95: pct(&leaks, 0.95),
        frac_safe: safe as f64 / n as f64,
        hist_log_i: hist,
    }
}

pub fn flatten_mc(o: &McOutput) -> Vec<f64> {
    let mut v = vec![
        o.n as f64, o.i_mean, o.i_std, o.i_p5, o.i_p50, o.i_p95,
        o.leak_p50, o.leak_p95, o.frac_safe,
    ];
    v.extend_from_slice(&o.hist_log_i);
    v
}

/// JSON for the desktop GUI /api/spice endpoint: the .model text plus the
/// flattened Monte Carlo array (same layout as the WASM semi_mc export),
/// so the SPICE panel works without embedded WASM too.
pub fn spice_to_json(device: usize, era: usize, v: f64, vc: f64) -> String {
    let model = spice_model(device, era);
    let mut esc = String::with_capacity(model.len() + 16);
    for c in model.chars() {
        match c {
            '"' => esc.push_str("\\\""),
            '\\' => esc.push_str("\\\\"),
            '\n' => esc.push_str("\\n"),
            '\r' => esc.push_str("\\r"),
            '\t' => esc.push_str("\\t"),
            c if (c as u32) < 0x20 => esc.push_str(&format!("\\u{:04x}", c as u32)),
            c => esc.push(c),
        }
    }
    let flat = flatten_mc(&monte_carlo(device, era, v, vc, 42));
    let mut s = format!("{{\"model\":\"{esc}\",\"mc\":[");
    for (i, x) in flat.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        if x.is_finite() {
            s.push_str(&format!("{x:.6e}"));
        } else {
            s.push('0');
        }
    }
    s.push_str("]}");
    s
}
