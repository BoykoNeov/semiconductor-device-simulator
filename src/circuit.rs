//! Circuit mode: working circuits built from the compact device models.
//! Each circuit solves its node equations by Newton iteration (numeric
//! Jacobian) with backward-Euler capacitors, so the device inside the
//! circuit is the same model as the device panels (same era physics).
//!
//! Kinds: 0 half-wave rectifier, 1 full-wave bridge rectifier,
//! 2 CMOS inverter (VTC + transient), 3 common-emitter BJT amplifier,
//! 4 common-source MOSFET amplifier. Kinds 5-23: see each function.

use crate::dd::{fermi_half, fermi_half_inv};
use crate::{currents, params, simulate, sun_photocurrent, Input, K_B, Q};

pub struct CircuitOutput {
    pub kind: usize,
    pub t: Vec<f64>,        // s (or Vin for inverter VTC in `vin`)
    pub vin: Vec<f64>,
    pub vout: Vec<f64>,
    pub i_dev: Vec<f64>,    // A, main device current
    pub v_avg: f64,
    pub v_ripple: f64,      // peak-peak over last cycle
    pub gain: f64,          // small-signal / VTC max slope (signed)
    pub p_load_w: f64,
    pub p_supply_w: f64,
    pub efficiency: f64,    // p_load / p_supply (rectifiers)
    pub vth_inv: f64,       // inverter switching threshold / amp bias Vout
    pub r_eff: f64,         // effective load/collector/drain resistor used
}

fn dev_current(device: usize, era: usize, v: f64, vc: f64, temp_c: f64) -> (f64, f64) {
    let inp = Input {
        device,
        era,
        v_main: v,
        v_ctrl: vc,
        temp_c,
        ..Default::default()
    };
    // Lightweight path: compact currents at ambient temperature (no
    // electrothermal loop / profiles) — Newton needs thousands of calls.
    let prm = params(&inp);
    let c = currents(&inp, &prm, temp_c + 273.15);
    (c.i_main, c.i_ctrl)
}

/// Newton solve of f(x)=0, numeric derivative, damped.
fn newton1<F: Fn(f64) -> f64>(f: F, mut x: f64) -> f64 {
    for _ in 0..60 {
        let fx = f(x);
        if fx.abs() < 1.0e-13 {
            break;
        }
        let h = 1.0e-6 * (1.0 + x.abs());
        let d = (f(x + h) - fx) / h;
        if d.abs() < 1.0e-18 {
            break;
        }
        let step = (fx / d).clamp(-2.0, 2.0);
        x -= step;
        if step.abs() < 1.0e-10 {
            break;
        }
    }
    x
}

pub struct CircuitParams {
    pub kind: usize,
    pub device: usize,
    pub era: usize,
    pub amp: f64,    // AC amplitude / Vdd / Vcc depending on kind
    pub freq: f64,   // Hz
    pub r_load: f64, // ohm
    pub c_filt: f64, // F (0 = none)
    pub temp_c: f64,
}

pub fn solve_circuit(p: &CircuitParams) -> CircuitOutput {
    match p.kind {
        0 | 1 => rectifier(p),
        2 => inverter(p),
        3 => ce_amplifier(p),
        4 => cs_amplifier(p),
        5 => ring_oscillator(p),
        6 => nand_gate(p),
        7 => sram_cell(p),
        8 => dram_cell(p),
        9 => flash_cell(p),
        10 => latchup_cell(p),
        11 => switching_cell(p),
        12 => ageing_cell(p),
        13 => noise_cell(p),
        14 => esd_cell(p),
        15 => thermal_cell(p),
        16 => dvfs_cell(p),
        17 => sq_cell(p),
        18 => set_cell(p),
        19 => josephson_cell(p),
        20 => rram_cell(p),
        21 => hall_cell(p),
        22 => thermo_cell(p),
        _ => mems_cell(p),
    }
}

fn rectifier(p: &CircuitParams) -> CircuitOutput {
    // Diode-like device from selection, else PN diode.
    let dev = if p.device <= 4 { p.device } else { 0 };
    let bridge = p.kind == 1;
    let n_diodes = if bridge { 2.0 } else { 1.0 };
    let cycles = 4.0;
    let n = 480usize;
    let period = 1.0 / p.freq.max(1.0);
    let dt = cycles * period / n as f64;
    let mut vout = 0.0f64;
    let (mut t, mut vin, mut vo, mut idev) = (vec![], vec![], vec![], vec![]);
    let (mut e_load, mut e_supply) = (0.0, 0.0);
    for k in 0..=n {
        let tk = k as f64 * dt;
        let vs = p.amp * (2.0 * std::f64::consts::PI * p.freq * tk).sin();
        let v_prev = vout;
        // KCL at output node: I_diode((|vs|-vout)/n_diodes) [bridge] or
        // I_diode(vs-vout) [half-wave] = vout/R + C dvout/dt
        let f = |v: f64| {
            let vd = if bridge {
                (vs.abs() - v) / n_diodes
            } else {
                vs - v
            };
            let (i_d, _) = dev_current(dev, p.era, vd, 0.0, p.temp_c);
            i_d - v / p.r_load - p.c_filt * (v - v_prev) / dt
        };
        vout = newton1(f, vout);
        let vd = if bridge { (vs.abs() - vout) / n_diodes } else { vs - vout };
        let (i_d, _) = dev_current(dev, p.era, vd, 0.0, p.temp_c);
        t.push(tk);
        vin.push(vs);
        vo.push(vout);
        idev.push(i_d);
        if tk > (cycles - 1.0) * period {
            e_load += vout * vout / p.r_load * dt;
            e_supply += (vs * i_d).abs() * dt;
        }
    }
    let last: Vec<f64> = vo
        .iter()
        .zip(&t)
        .filter(|(_, &tk)| tk > (cycles - 1.0) * period)
        .map(|(&v, _)| v)
        .collect();
    let v_avg = last.iter().sum::<f64>() / last.len().max(1) as f64;
    let v_ripple = last.iter().fold(f64::MIN, |a, &v| a.max(v))
        - last.iter().fold(f64::MAX, |a, &v| a.min(v));
    let p_load = e_load / period;
    let p_supply = e_supply / period;
    CircuitOutput {
        kind: p.kind,
        t,
        vin,
        vout: vo,
        i_dev: idev,
        v_avg,
        v_ripple,
        gain: 0.0,
        p_load_w: p_load,
        p_supply_w: p_supply,
        efficiency: if p_supply > 0.0 { p_load / p_supply } else { 0.0 },
        vth_inv: 0.0,
        r_eff: p.r_load,
    }
}

/// Logic supply: the requested amplitude, held below the voltage where the
/// era's transistors start to avalanche (5 V would destroy a FinFET).
fn logic_vdd(p: &CircuitParams) -> f64 {
    let limit = params(&Input { device: 6, era: p.era, ..Default::default() }).vbr;
    p.amp.max(0.3).min(0.6 * limit)
}

fn inverter(p: &CircuitParams) -> CircuitOutput {
    // NMOS = MOSFET model; PMOS = mirrored MOSFET (Vsg, Vsd).
    let vdd = logic_vdd(p);
    let n = 240usize;
    // VTC sweep
    let (mut vin, mut vout, mut idev) = (vec![], vec![], vec![]);
    let mut v_guess = vdd;
    for k in 0..=n {
        let vi = vdd * k as f64 / n as f64;
        let f = |vo: f64| {
            let (i_n, _) = dev_current(6, p.era, vo, vi, p.temp_c);
            let (i_p, _) = dev_current(6, p.era, vdd - vo, vdd - vi, p.temp_c);
            i_p - i_n
        };
        v_guess = newton1(f, v_guess);
        let (i_n, _) = dev_current(6, p.era, v_guess, vi, p.temp_c);
        vin.push(vi);
        vout.push(v_guess);
        idev.push(i_n);
    }
    let mut gain = 0.0f64;
    let mut vth_inv = vdd / 2.0;
    for k in 1..=n {
        let slope = (vout[k] - vout[k - 1]) / (vin[k] - vin[k - 1]);
        if slope < gain {
            gain = slope;
            vth_inv = vin[k];
        }
    }
    CircuitOutput {
        kind: 2,
        t: vin.clone(),
        vin,
        vout,
        i_dev: idev,
        v_avg: vdd / 2.0,
        v_ripple: 0.0,
        gain,
        p_load_w: 0.0,
        p_supply_w: 0.0,
        efficiency: 0.0,
        vth_inv,
        r_eff: 0.0,
    }
}

/// Common-emitter stage with an unbypassed emitter resistor Re = Rc/10 and
/// a stiff base divider. Rc drops ~45% of Vcc at the design current, so the
/// gain should come out near -Rc/(Re + Vt/Ic).
fn ce_amplifier(p: &CircuitParams) -> CircuitOutput {
    let vcc = p.amp.max(1.0);
    let (ic0, _) = dev_current(5, p.era, vcc / 2.0, 0.75, p.temp_c);
    let ic0 = ic0.max(1.0e-9);
    let rc = (0.45 * vcc / ic0).clamp(10.0, 1.0e8);
    let re = rc / 10.0;
    let vb0 = 0.75 + ic0 * re;
    let collector_voltage = |vac: f64| {
        let vb = vb0 + vac;
        // Collector node for a given emitter voltage, then KCL at the
        // emitter; both are monotonic, so bisection cannot stray.
        let collector = |ve: f64| {
            bisect(|vc| {
                let (ic, _) = dev_current(5, p.era, vc - ve, vb - ve, p.temp_c);
                (vc - vcc) / rc + ic
            }, ve, vcc)
        };
        let ve = bisect(|ve| {
            let (ic, ib) = dev_current(5, p.era, collector(ve) - ve, vb - ve, p.temp_c);
            ve / re - ic - ib
        }, 0.0, vb);
        collector(ve)
    };
    // No capacitors, so the output is a static function of the input:
    // tabulate it once and read the waveform off the table.
    let cells = 32usize;
    let table: Vec<f64> = (0..=cells)
        .map(|k| collector_voltage(0.05 * (2.0 * k as f64 / cells as f64 - 1.0)))
        .collect();
    let n = 360usize;
    let period = 1.0 / p.freq.max(1.0);
    let (mut t, mut vin, mut vo, mut idev) = (vec![], vec![], vec![], vec![]);
    for k in 0..=n {
        let phase = 4.0 * std::f64::consts::PI * k as f64 / n as f64;
        let pos = 0.5 * (phase.sin() + 1.0) * cells as f64;
        let c = (pos as usize).min(cells - 1);
        let vc = table[c] + (pos - c as f64) * (table[c + 1] - table[c]);
        t.push(2.0 * period * k as f64 / n as f64);
        vin.push(0.05 * phase.sin());
        vo.push(vc);
        idev.push((vcc - vc) / rc);
    }
    let v_avg = vo.iter().sum::<f64>() / vo.len() as f64;
    let vpp_out = vo.iter().fold(f64::MIN, |a, &v| a.max(v))
        - vo.iter().fold(f64::MAX, |a, &v| a.min(v));
    CircuitOutput {
        kind: 3, t, vin, vout: vo, i_dev: idev,
        v_avg, v_ripple: vpp_out, gain: -vpp_out / 0.1,
        p_load_w: 0.0, p_supply_w: 0.0, efficiency: 0.0,
        vth_inv: v_avg, r_eff: rc,
    }
}

/// Root of an increasing function on [lo, hi].
fn bisect<F: Fn(f64) -> f64>(f: F, mut lo: f64, mut hi: f64) -> f64 {
    for _ in 0..36 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 { hi = mid } else { lo = mid }
    }
    0.5 * (lo + hi)
}

fn cs_amplifier(p: &CircuitParams) -> CircuitOutput {
    // Vdd = amp, Rd = r_load, gate bias swept to mid-rail by construction:
    // choose Vg bias = Vth + 0.3 V (era vth approx from model output).
    let vdd = p.amp.max(0.5);
    let probe = simulate(&Input {
        device: 6,
        era: p.era,
        v_main: vdd / 2.0,
        v_ctrl: vdd / 2.0,
        temp_c: p.temp_c,
        ..Default::default()
    });
    let vg_bias = probe.vbi_or_vth + 0.35;
    let (id0, _) = dev_current(6, p.era, vdd / 2.0, vg_bias, p.temp_c);
    let rd = (vdd / (2.0 * id0.max(1.0e-12))).clamp(10.0, 1.0e8);
    let n = 360usize;
    let period = 1.0 / p.freq.max(1.0);
    let (mut t, mut vin, mut vo, mut idev) = (vec![], vec![], vec![], vec![]);
    let mut vd = vdd / 2.0;
    for k in 0..=n {
        let tk = 2.0 * period * k as f64 / n as f64;
        let vac = 0.05 * (2.0 * std::f64::consts::PI * p.freq * tk).sin();
        let vg = vg_bias + vac;
        let f = |x: f64| {
            let (id, _) = dev_current(6, p.era, x, vg, p.temp_c);
            (vdd - x) / rd - id
        };
        vd = newton1(f, vd);
        let (id, _) = dev_current(6, p.era, vd, vg, p.temp_c);
        t.push(tk);
        vin.push(vac);
        vo.push(vd);
        idev.push(id);
    }
    let v_avg = vo.iter().sum::<f64>() / vo.len() as f64;
    let vpp_out = vo.iter().fold(f64::MIN, |a, &v| a.max(v))
        - vo.iter().fold(f64::MAX, |a, &v| a.min(v));
    CircuitOutput {
        kind: 4,
        t,
        vin,
        vout: vo,
        i_dev: idev,
        v_avg,
        v_ripple: vpp_out,
        gain: -vpp_out / 0.1,
        p_load_w: 0.0,
        p_supply_w: 0.0,
        efficiency: 0.0,
        vth_inv: v_avg,
        r_eff: rd,
    }
}


/// Node capacitance per inverter stage: gate cap of next stage (fanout 1)
/// plus self/drain cap, from the compact model's capacitance estimate.
fn node_cap_f(p: &CircuitParams, vdd: f64) -> f64 {
    let probe = simulate(&Input {
        device: 6,
        era: p.era,
        v_main: vdd / 2.0,
        v_ctrl: vdd / 2.0,
        temp_c: p.temp_c,
        ..Default::default()
    });
    (2.0 * probe.capacitance_pf * 1.0e-12).max(1.0e-18)
}

fn inv_currents(p: &CircuitParams, vdd: f64, vin: f64, vout: f64) -> (f64, f64) {
    let (i_n, _) = dev_current(6, p.era, vout, vin, p.temp_c);
    let (i_p, _) = dev_current(6, p.era, vdd - vout, vdd - vin, p.temp_c);
    (i_n, i_p)
}

/// Ring oscillator: N (odd) CMOS inverters in a loop, backward-Euler
/// node capacitors, Gauss-Seidel Newton per step. Stats reuse fields:
/// gain = frequency Hz, v_ripple = period s, vth_inv = stage delay s,
/// p_supply_w = average supply power, r_eff = node cap F.
fn ring_oscillator(p: &CircuitParams) -> CircuitOutput {
    let vdd = logic_vdd(p);
    let stages = 5usize;
    let c_node = node_cap_f(p, vdd);
    // Delay estimate for time window: tau ~ C*Vdd / I_on.
    let (i_on, _) = dev_current(6, p.era, vdd / 2.0, vdd, p.temp_c);
    let tau = c_node * vdd / i_on.abs().max(1.0e-12);
    let period_est = 2.0 * stages as f64 * tau;
    let t_end = 6.0 * period_est;
    let n = 720usize;
    let dt = t_end / n as f64;
    let mut v: Vec<f64> = (0..stages)
        .map(|i| if i % 2 == 0 { vdd } else { 0.0 })
        .collect();
    v[0] = vdd * 0.55; // perturb off the metastable pattern
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    let mut p_sum = 0.0;
    for k in 0..=n {
        let v_prev = v.clone();
        for _ in 0..6 {
            for i in 0..stages {
                let vi = v[(i + stages - 1) % stages];
                let f = |vo: f64| {
                    let (i_n, i_p) = inv_currents(p, vdd, vi, vo);
                    i_p - i_n - c_node * (vo - v_prev[i]) / dt
                };
                v[i] = newton1(f, v[i]).clamp(-0.2 * vdd, 1.2 * vdd);
            }
        }
        let mut i_supply = 0.0;
        for i in 0..stages {
            let vi = v[(i + stages - 1) % stages];
            let (_, i_p) = inv_currents(p, vdd, vi, v[i]);
            i_supply += i_p.max(0.0);
        }
        p_sum += vdd * i_supply;
        t.push(k as f64 * dt);
        vin.push(v[0]);
        vout.push(v[1]);
        idev.push(i_supply);
    }
    // Period from rising crossings of node 0 through Vdd/2 (skip first).
    let mut crossings = vec![];
    for k in 1..vin.len() {
        if vin[k - 1] < vdd / 2.0 && vin[k] >= vdd / 2.0 {
            let f = (vdd / 2.0 - vin[k - 1]) / (vin[k] - vin[k - 1]);
            crossings.push(t[k - 1] + f * (t[k] - t[k - 1]));
        }
    }
    let period = if crossings.len() >= 2 {
        (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64
    } else {
        period_est
    };
    CircuitOutput {
        kind: 5,
        t,
        vin,
        vout,
        i_dev: idev,
        v_avg: vdd / 2.0,
        v_ripple: period,
        gain: 1.0 / period,
        p_load_w: 0.0,
        p_supply_w: p_sum / (n + 1) as f64,
        efficiency: 0.0,
        vth_inv: period / (2.0 * stages as f64),
        r_eff: c_node,
    }
}

/// 2-input NAND: PMOS parallel, NMOS series (mid-node solved).
/// VTC sweep of input A with B = Vdd, plus truth-table levels in stats:
/// gain = max VTC slope, vth_inv = switching threshold.
fn nand_gate(p: &CircuitParams) -> CircuitOutput {
    let vdd = logic_vdd(p);
    let n = 240usize;
    let (mut vin, mut vout, mut idev) = (vec![], vec![], vec![]);
    let mut v_guess = vdd;
    for k in 0..=n {
        let va = vdd * k as f64 / n as f64;
        let vb = vdd;
        let f = |vo: f64| {
            // Series NMOS: solve mid node vm: I_top(vo-vm, va-vm)=I_bot(vm, vb)
            let vm = newton1(
                |vm: f64| {
                    let (i_top, _) = dev_current(6, p.era, vo - vm, va - vm, p.temp_c);
                    let (i_bot, _) = dev_current(6, p.era, vm, vb, p.temp_c);
                    i_top - i_bot
                },
                vo / 2.0,
            );
            let (i_n, _) = dev_current(6, p.era, vm, vb, p.temp_c);
            let (i_pa, _) = dev_current(6, p.era, vdd - vo, vdd - va, p.temp_c);
            let (i_pb, _) = dev_current(6, p.era, vdd - vo, vdd - vb, p.temp_c);
            i_pa + i_pb - i_n
        };
        v_guess = newton1(f, v_guess).clamp(-0.1, vdd + 0.1);
        vin.push(va);
        vout.push(v_guess);
        idev.push(0.0);
    }
    let mut gain = 0.0f64;
    let mut vth_inv = vdd / 2.0;
    for k in 1..=n {
        let slope = (vout[k] - vout[k - 1]) / (vin[k] - vin[k - 1]);
        if slope < gain {
            gain = slope;
            vth_inv = vin[k];
        }
    }
    CircuitOutput {
        kind: 6,
        t: vin.clone(),
        vin,
        vout,
        i_dev: idev,
        v_avg: vdd / 2.0,
        v_ripple: 0.0,
        gain,
        p_load_w: 0.0,
        p_supply_w: 0.0,
        efficiency: 0.0,
        vth_inv,
        r_eff: node_cap_f(p, vdd),
    }
}


fn inverter_vtc(p: &CircuitParams, vdd: f64, vin: f64, guess: f64) -> f64 {
    newton1(
        |vo: f64| {
            let (i_n, i_p) = inv_currents(p, vdd, vin, vo);
            i_p - i_n
        },
        guess,
    )
    .clamp(-0.1, vdd + 0.1)
}

/// 6T SRAM cell: butterfly curves (inverter VTC + mirrored), static
/// noise margin = side of largest square fitting between the curves
/// (grid search), write margin from access-transistor pull-down of Q
/// against the PMOS keeper. Stats: vth_inv = SNM (V), gain = SNM/Vdd,
/// p_load_w = Q voltage during write attempt, efficiency = write ok.
fn sram_cell(p: &CircuitParams) -> CircuitOutput {
    let vdd = logic_vdd(p);
    let n = 240usize;
    let (mut vin, mut vout, mut mirror) = (vec![], vec![], vec![]);
    let mut guess = vdd;
    for k in 0..=n {
        let vi = vdd * k as f64 / n as f64;
        guess = inverter_vtc(p, vdd, vi, guess);
        vin.push(vi);
        vout.push(guess);
        mirror.push(guess);
    }
    // Mirrored curve: x = f(y) => for plot, i_dev holds f evaluated so
    // that (mirror[k], vin[k]) traces the second inverter.
    let interp = |x: f64| -> f64 {
        let t = (x / vdd * n as f64).clamp(0.0, n as f64 - 1.0);
        let i = t.floor() as usize;
        let frac = t - i as f64;
        vout[i] * (1.0 - frac) + vout[i + 1] * frac
    };
    // SNM grid search: square [x,x+s]x[y,y+s] fits in lower-left lobe if
    // f(x+s) >= y+s (below VTC) and f(y) <= x (right of mirrored VTC),
    // symmetric lobe same by symmetry.
    let mut snm = 0.0;
    let steps = 120usize;
    for si in (1..=steps).rev() {
        let s = vdd * 0.5 * si as f64 / steps as f64;
        let mut fits = false;
        for xi in 0..=steps {
            let x = (vdd - s) * xi as f64 / steps as f64;
            for yi in 0..=steps {
                let y = (vdd - s) * yi as f64 / steps as f64;
                if interp(x + s) >= y + s && interp(y) <= x {
                    fits = true;
                    break;
                }
            }
            if fits {
                break;
            }
        }
        if fits {
            snm = s;
            break;
        }
    }
    // Write attempt: Q=1 held by PMOS (QB=0), access NMOS gate=Vdd,
    // bitline=0 pulls Q down. Solve Q node KCL.
    let q_write = newton1(
        |q: f64| {
            let (_, i_p) = inv_currents(p, vdd, 0.0, q);
            // Access device: Vds=q, Vgs=Vdd (source at bitline 0)
            let (i_acc, _) = dev_current(6, p.era, q, vdd, p.temp_c);
            0.5 * i_p - i_acc // PMOS keeper sized 0.5x (real cell ratio)
        },
        vdd / 2.0,
    )
    .clamp(0.0, vdd);
    let trip = inverter_vtc(p, vdd, vdd / 2.0, vdd / 2.0);
    // Read disturb: WL on, BL=BLB=Vdd, Q=0 node is pulled up through
    // the access device against the pull-down NMOS (cell ratio
    // beta = PD/AX strength). Divider voltage Vread(beta); read SNM
    // approx = hold SNM - Vread at the design beta=1.5.
    let vread = |beta: f64| -> f64 {
        newton1(
            |q: f64| {
                // Access: Vds=Vdd-q, Vgs=Vdd-q (source follower from BL)
                let (i_acc, _) = dev_current(6, p.era, vdd - q, vdd - q, p.temp_c);
                // Pull-down: Vds=q, Vgs=Vdd (QB=1), scaled by beta
                let (i_pd, _) = dev_current(6, p.era, q, vdd, p.temp_c);
                i_acc - beta * i_pd
            },
            vdd * 0.2,
        )
        .clamp(0.0, vdd)
    };
    let betas = [0.5, 1.0, 1.5, 2.0, 3.0];
    let vreads: Vec<f64> = betas.iter().map(|&b| vread(b)).collect();
    // Encode sweep in i_dev[0..5]=beta, i_dev[5..10]=Vread (mirror
    // curve itself is plotted from vin/vout, i_dev was redundant).
    let mut sweep = mirror.clone();
    for k in 0..5 {
        sweep[k] = betas[k];
        sweep[5 + k] = vreads[k];
    }
    CircuitOutput {
        kind: 7,
        t: vin.clone(),
        vin,
        vout,
        i_dev: sweep,
        v_avg: trip,
        v_ripple: (snm - vreads[2]).max(0.0), // read SNM at beta=1.5
        gain: snm / vdd,
        p_load_w: q_write,
        p_supply_w: vreads[2], // Vread at beta=1.5
        efficiency: if q_write < trip { 1.0 } else { 0.0 },
        vth_inv: snm,
        r_eff: node_cap_f(p, vdd),
    }
}


/// 1T1C DRAM cell + sense amplifier. Bitlines precharged to Vdd/2,
/// access transistor shares cell charge Cs with bitline Cbl:
/// dV = (Vcell - Vdd/2) * Cs/(Cs+Cbl). Cross-coupled latch (same
/// inverter pair as SRAM) then resolves BL/BLB to rails; node cap
/// is Cbl. Stats: v_ripple = signal dV, vth_inv = Cs/(Cs+Cbl),
/// p_load_w = refresh time estimate from access-device leakage,
/// efficiency = latch resolved to >90% Vdd.
fn dram_cell(p: &CircuitParams) -> CircuitOutput {
    let vdd = logic_vdd(p);
    let cs = 25.0e-15;
    let cbl = 250.0e-15;
    let vpre = vdd / 2.0;
    let dv = (vdd - vpre) * cs / (cs + cbl); // stored "1"
    // Latch transient: nodes BL, BLB with cap cbl each.
    let (mut bl, mut blb) = (vpre + dv, vpre);
    let i_on = {
        let (i, _) = dev_current(6, p.era, vdd, vdd, p.temp_c);
        i.abs().max(1.0e-9)
    };
    let tau = cbl * vdd / i_on;
    let t_end = 60.0 * tau;
    let steps = 480usize;
    let dt = t_end / steps as f64;
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    for k in 0..=steps {
        t.push(k as f64 * dt);
        vin.push(bl);
        vout.push(blb);
        idev.push(i_on);
        // Backward Euler; the two nodes are iterated to a common solution
        // from the same previous time level.
        let (bl_old, blb_old) = (bl, blb);
        for _ in 0..4 {
            for (first, old) in [(true, bl_old), (false, blb_old)] {
                let gate = if first { blb } else { bl };
                let v = newton1(
                    |v: f64| {
                        let (i_n, i_p) = inv_currents(p, vdd, gate, v);
                        cbl * (v - old) / dt - (i_p - i_n)
                    },
                    if first { bl } else { blb },
                )
                .clamp(-0.1, vdd + 0.1);
                if first { bl = v } else { blb = v }
            }
        }
    }
    // Sense-amp offset Monte Carlo: Pelgrom-style sigma_Vt grows as
    // devices shrink; read fails when offset exceeds signal dV.
    // Seeded xorshift + Box-Muller, n=2000, reproducible.
    let sigma = [0.005, 0.008, 0.010, 0.015, 0.020, 0.028, 0.035][p.era.min(6)];
    let mut rng_state: u64 = 0x9E3779B97F4A7C15;
    let mut next_u = move || {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        (rng_state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut fails = 0usize;
    let n_mc = 2000usize;
    for _ in 0..n_mc {
        let u1 = next_u().max(1.0e-12);
        let u2 = next_u();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        if z * sigma > dv {
            fails += 1;
        }
    }
    let fail_frac = fails as f64 / n_mc as f64;
    // Analytic Phi(-dv/sigma) via erf approximation for comparison.
    let x = dv / (sigma * std::f64::consts::SQRT_2);
    let te = 1.0 / (1.0 + 0.3275911 * x);
    let erf = 1.0 - (-x * x).exp() * te * (0.254829592
        + te * (-0.284496736 + te * (1.421413741 + te * (-1.453152027 + te * 1.061405429))));
    let fail_analytic = 0.5 * (1.0 - erf);
    idev[0] = fail_frac;
    idev[1] = sigma;
    idev[2] = fail_analytic;
    // Refresh: access device off-leakage drains Cs by Vdd/2.
    let (i_leak, _) = dev_current(6, p.era, vdd / 2.0, 0.0, p.temp_c);
    let t_refresh = cs * (vdd / 2.0) / i_leak.abs().max(1.0e-15);
    CircuitOutput {
        kind: 8,
        t,
        vin,
        vout,
        i_dev: idev,
        v_avg: vpre,
        v_ripple: dv,
        gain: dv / vdd,
        p_load_w: t_refresh.min(10.0),
        p_supply_w: i_leak.abs(),
        efficiency: if bl > 0.9 * vdd && blb < 0.1 * vdd { 1.0 } else { 0.0 },
        vth_inv: cs / (cs + cbl),
        r_eff: cbl,
    }
}


/// Floating-gate flash cell: Fowler-Nordheim tunnelling through
/// 8 nm tunnel oxide, coupling ratio 0.6. Program pulse +18 V on
/// control gate injects electrons, Vth rises; erase -18 V removes
/// them (stopped at the erased level by erase-verify). J_FN = A E^2 exp(-B/E), B=2.4e8 V/cm (Si/SiO2, phi=3.1eV).
/// Stats: v_ripple = program window dVth, p_load_w = retention years
/// at zero bias (same FN law at built-in field), vth_inv = FN field
/// MV/cm during program, efficiency = window > 2 V.
fn flash_cell(p: &CircuitParams) -> CircuitOutput {
    let v_prog = if p.amp > 3.0 { p.amp } else { 18.0 };
    let tox_cm = 8.0e-7;
    let alpha = 0.6;
    let b_fn = 2.4e8;
    let a_fn = 1.0e-6;
    // Stored charge Q shifts Vth by Q/Cpp and the floating gate by
    // Q/Ctotal = alpha * dVth, so programming limits itself.
    let c_tunnel = 3.9 * crate::EPS0 / tox_cm;
    let k_rate = 1.0 / (c_tunnel * alpha / (1.0 - alpha)); // 1/Cpp
    let steps = 360usize;
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    let (mut dv_p, mut dv_e) = (0.0f64, 3.0f64);
    let mut time = 1.0e-9;
    for k in 0..=steps {
        t.push(time);
        vin.push(dv_p);
        vout.push(dv_e);
        let e = (alpha * (v_prog - dv_p)).max(0.0) / tox_cm;
        idev.push(a_fn * e * e * (-b_fn / e.max(1.0)).exp());
        let dt = time * 0.04;
        let jp = idev[k];
        dv_p += k_rate * jp * dt;
        let ee = (alpha * (v_prog + dv_e)).max(0.0) / tox_cm;
        let je = a_fn * ee * ee * (-b_fn / ee.max(1.0)).exp();
        dv_e = (dv_e - k_rate * je * dt).max(0.0);
        time += dt;
    }
    // Retention: zero-bias field from stored charge only.
    let e_ret = alpha * dv_p.max(0.1) / tox_cm;
    let j_ret = a_fn * e_ret * e_ret * (-b_fn / e_ret).exp();
    let retention_s = if j_ret > 0.0 {
        (dv_p / 2.0) / (k_rate * j_ret)
    } else {
        1.0e12
    };
    // Endurance: trap generation closes the window logarithmically
    // with P/E cycles; SILC leakage degrades retention from the
    // ~10 yr defect-limited baseline. Encoded in idev[0..4].
    let window_at = |n: f64| dv_p * (1.0 - 0.08 * (1.0 + n / 100.0).log10()).max(0.2);
    let retention_at = |n: f64| 10.0 / (1.0 + n / 1000.0).sqrt();
    idev[0] = window_at(1.0e3);
    idev[1] = window_at(1.0e4);
    idev[2] = window_at(1.0e5);
    idev[3] = retention_at(1.0e4);
    idev[4] = retention_at(1.0e5);
    CircuitOutput {
        kind: 9,
        t,
        vin,
        vout,
        i_dev: idev,
        v_avg: v_prog,
        v_ripple: dv_p,
        gain: dv_p / v_prog,
        p_load_w: (retention_s / (365.25 * 86400.0)).min(100.0), // FN alone >> spec; defect/TAT limited in practice
        p_supply_w: j_ret,
        efficiency: if dv_p > 2.0 { 1.0 } else { 0.0 },
        vth_inv: alpha * v_prog / tox_cm / 1.0e6,
        r_eff: tox_cm,
    }
}


/// CMOS latch-up: parasitic PNPN (PMOS source / n-well / p-substrate /
/// NMOS source). Injected current flowing through well resistance Rw
/// forward-biases the parasitic emitter when Iinj*Rw > ~0.7 V; if the
/// alpha sum exceeds 1 the thyristor regenerates and clamps the
/// supply at Vhold ~1.2 V until power is removed. Epi/modern eras
/// have lower Rw, so trigger current rises. Sweep log Iinj.
/// Stats: v_ripple = Itrig (A), vth_inv = Vhold, gain = alpha sum,
/// p_load_w = latched supply current, efficiency = latched at max inj.
fn latchup_cell(p: &CircuitParams) -> CircuitOutput {
    let vdd = if p.amp > 0.5 { p.amp } else { 5.0 };
    let rw = [2000.0, 1500.0, 1000.0, 600.0, 300.0, 150.0, 100.0][p.era.min(6)];
    let alpha_sum = [1.6, 1.5, 1.4, 1.3, 1.2, 1.15, 1.1][p.era.min(6)];
    let i_trig = 0.7 / rw;
    let v_hold = 1.2;
    let r_supply = 10.0;
    let steps = 360usize;
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    for k in 0..=steps {
        let log_i = -6.0 + 4.0 * k as f64 / steps as f64; // 1uA..10mA
        let i_inj = 10f64.powf(log_i);
        // Smooth regeneration transition around Itrig.
        let f = 1.0 / (1.0 + (-(i_inj / i_trig).ln() * 8.0).exp());
        let v_node = vdd + f * (v_hold - vdd);
        let i_supply = i_inj + f * (vdd - v_hold).max(0.0) / r_supply;
        t.push(i_inj);
        vin.push(i_inj * 1000.0); // mA
        vout.push(v_node);
        idev.push(i_supply);
    }
    CircuitOutput {
        kind: 10,
        t,
        vin,
        vout,
        i_dev: idev,
        v_avg: vdd,
        v_ripple: i_trig,
        gain: alpha_sum,
        p_load_w: (vdd - v_hold).max(0.0) / r_supply,
        p_supply_w: rw,
        efficiency: if alpha_sum > 1.0 { 1.0 } else { 0.0 },
        vth_inv: v_hold,
        r_eff: rw,
    }
}


/// Clamped inductive (double-pulse) switching. Vbus = amp*20 V, 20 A load,
/// gate resistance r_load (clamped to 1..100 ohm) stretching the era's
/// switching times. Turn-on: current rises at full Vbus, then the diode's
/// reverse-recovery charge passes, then the voltage falls. Turn-off: the
/// voltage rises at full current, then the current falls, with a bipolar
/// tail in the silicon eras. Energies are integrals of the plotted waveform.
/// vin=Vds (V), vout=Id (A), i_dev=power (W).
/// Stats: v_ripple=Eon+Eoff (J), gain=Psw at 50 kHz (W),
/// vth_inv=peak power (W), p_load_w=SOA margin ratio,
/// efficiency=within SOA, p_supply_w=ton+toff ns, r_eff=Rg.
fn switching_cell(p: &CircuitParams) -> CircuitOutput {
    let vbus = (p.amp * 20.0).clamp(10.0, 800.0);
    let iload = 20.0;
    let rg = p.r_load.clamp(1.0, 100.0);
    // (t_on_ns, t_off_ns, qrr_uC, soa_peak_kw, tail fraction) by era
    let (t_on, t_off, qrr, soa_kw, tail) = [
        (2000.0, 3000.0, 5.0, 2.0, 0.25),
        (1500.0, 2500.0, 4.0, 3.0, 0.25),
        (800.0, 1200.0, 2.0, 15.0, 0.2),
        (300.0, 600.0, 1.0, 25.0, 0.15), // Si IGBT era
        (80.0, 100.0, 0.3, 30.0, 0.05),  // fast Si / early SiC
        (25.0, 30.0, 0.05, 40.0, 0.0),   // SiC MOSFET
        (8.0, 10.0, 0.0, 60.0, 0.0),     // GaN (no Qrr)
    ][p.era.min(6)];
    let rg_factor = 0.5 + rg / 20.0;
    let (ton, toff) = (t_on * rg_factor, t_off * rg_factor);
    let trr = 0.5 * ton;
    let i_rr = 2.0 * qrr * 1.0e3 / trr; // triangular pulse, uC / ns -> A
    let gap = ton; // on-state in between
    // Corners: (time ns, volts, amps); the tail is exponential after them.
    let mut corners = vec![(0.0, vbus, 0.0), (0.5 * ton, vbus, iload)];
    if qrr > 0.0 {
        corners.push((0.5 * ton + 0.5 * trr, vbus, iload + i_rr));
        corners.push((0.5 * ton + trr, vbus, iload));
    }
    let t1 = corners[corners.len() - 1].0;
    let t2 = t1 + 0.5 * ton;
    let t3 = t2 + gap;
    corners.extend([
        (t2, 0.0, iload),
        (t3, 0.0, iload),
        (t3 + 0.5 * toff, vbus, iload),
        (t3 + toff, vbus, iload * tail),
    ]);
    let t4 = t3 + toff;
    let steps = 720usize;
    let t_end = t4 + 1.5 * toff;
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    let (mut e_tot, mut peak_w) = (0.0, 0.0f64);
    for k in 0..=steps {
        let tt = t_end * k as f64 / steps as f64;
        let (vds, id) = match corners.windows(2).find(|w| tt < w[1].0) {
            Some(w) => {
                let f = (tt - w[0].0) / (w[1].0 - w[0].0);
                (w[0].1 + f * (w[1].1 - w[0].1), w[0].2 + f * (w[1].2 - w[0].2))
            }
            None => (vbus, iload * tail * (-(tt - t4) / (0.5 * toff)).exp()),
        };
        let power = vds * id;
        if k > 0 {
            e_tot += 0.5 * (power + idev[k - 1]) * t_end / steps as f64 * 1.0e-9;
        }
        peak_w = peak_w.max(power);
        t.push(tt * 1.0e-9);
        vin.push(vds);
        vout.push(id);
        idev.push(power);
    }
    let soa_margin = soa_kw * 1000.0 / peak_w;
    CircuitOutput {
        kind: 11, t, vin, vout, i_dev: idev,
        v_avg: vbus, v_ripple: e_tot, gain: e_tot * 50_000.0,
        p_load_w: soa_margin, p_supply_w: ton + toff,
        efficiency: if soa_margin > 1.0 { 1.0 } else { 0.0 },
        vth_inv: peak_w, r_eff: rg,
    }
}


/// Ageing: NBTI/HCI dVth = A * Vstress^m * exp(-Ea/kT) * t^n.
/// amp = stress voltage (V), temp from CircuitParams.
/// Stats: v_ripple=dVth@10yr (V), gain=exponent n, vth_inv=years to 50mV,
/// p_load_w=dVth@1yr, efficiency=within 50mV@10yr.
fn ageing_cell(p: &CircuitParams) -> CircuitOutput {
    let v = p.amp.clamp(0.5, 12.0);
    let tk = p.temp_c + 273.15;
    let n_exp = 0.25;
    let ea = 0.25; // eV effective
    let a0 = 1.5e-4 * (v / 1.0).powf(4.0) * (-ea / 8.617e-5 * (1.0 / tk - 1.0 / 298.15)).exp();
    let dvth = |years: f64| a0 * (years * 3.156e7).powf(n_exp);
    let steps = 360usize;
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    for k in 0..=steps {
        let log_y = -4.0 + 6.0 * k as f64 / steps as f64; // 1e-4..100 yr
        let y = 10f64.powf(log_y);
        t.push(y);
        vin.push(dvth(y) * 1000.0);
        vout.push(50.0);
        idev.push(dvth(y));
    }
    let years_50 = (0.05 / a0).powf(1.0 / n_exp) / 3.156e7;
    CircuitOutput { kind: 12, t, vin, vout, i_dev: idev, v_avg: v,
        v_ripple: dvth(10.0), gain: n_exp, p_load_w: dvth(1.0),
        p_supply_w: a0, efficiency: if dvth(10.0) < 0.05 { 1.0 } else { 0.0 },
        vth_inv: years_50, r_eff: ea }
}

/// Noise: thermal 4kTR + shot 2qI + 1/f K/f spectral density vs f.
/// amp = bias current mA. Stats: v_ripple=corner Hz, gain=white nV/rtHz,
/// vth_inv=integrated uVrms 10Hz-1MHz, p_load_w=shot pA/rtHz.
fn noise_cell(p: &CircuitParams) -> CircuitOutput {
    let i_ma = p.amp.clamp(0.01, 100.0);
    let tk = p.temp_c + 273.15;
    let r = 1000.0;
    let s_thermal = 4.0 * 1.381e-23 * tk * r; // V^2/Hz
    let s_shot_i = 2.0 * 1.602e-19 * i_ma * 1e-3; // A^2/Hz
    let s_shot = s_shot_i * r * r;
    let k_flicker = 1.0e-12 * i_ma; // V^2 at 1 Hz
    let s_white = s_thermal + s_shot;
    let corner = k_flicker / s_white;
    let steps = 360usize;
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    for k in 0..=steps {
        let log_f = 0.0 + 7.0 * k as f64 / steps as f64;
        let f = 10f64.powf(log_f);
        t.push(f);
        vin.push((s_white + k_flicker / f).sqrt() * 1e9);
        vout.push(s_white.sqrt() * 1e9);
        idev.push((k_flicker / f).sqrt() * 1e9);
    }
    let integ = (s_white * 1e6 + k_flicker * (1e6f64 / 10.0).ln()).sqrt();
    CircuitOutput { kind: 13, t, vin, vout, i_dev: idev, v_avg: i_ma,
        v_ripple: corner, gain: s_white.sqrt() * 1e9, p_load_w: s_shot_i.sqrt() * 1e12,
        p_supply_w: s_thermal.sqrt() * 1e9, efficiency: 1.0,
        vth_inv: integ * 1e6, r_eff: r }
}

/// ESD HBM: 100pF charged to amp*500 V through 1.5k into clamp.
/// Stats: v_ripple=peak A, gain=clamp V, vth_inv=energy mJ,
/// p_load_w=tau ns, efficiency=survives (<2kV era3 / scaled).
fn esd_cell(p: &CircuitParams) -> CircuitOutput {
    let v_hbm = (p.amp * 500.0).clamp(250.0, 8000.0);
    let r_hbm = 1500.0;
    let c_hbm = 100e-12;
    let v_clamp = [12.0, 10.0, 9.0, 8.0, 6.0, 5.0, 4.0][p.era.min(6)];
    let i_peak = (v_hbm - v_clamp) / r_hbm;
    let tau = r_hbm * c_hbm;
    let energy = 0.5 * c_hbm * v_hbm * v_hbm;
    let steps = 360usize;
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    for k in 0..=steps {
        let tt = 600e-9 * k as f64 / steps as f64;
        let i = i_peak * (-tt / tau).exp() * (1.0 - (-tt / 10e-9).exp());
        t.push(tt);
        vin.push(i);
        vout.push(v_clamp + i * 2.0);
        idev.push(i);
    }
    let v_fail = [500.0, 800.0, 1200.0, 2000.0, 2000.0, 1500.0, 1000.0][p.era.min(6)];
    CircuitOutput { kind: 14, t, vin, vout, i_dev: idev, v_avg: v_hbm,
        v_ripple: i_peak, gain: v_clamp, p_load_w: tau * 1e9,
        p_supply_w: v_fail, efficiency: if v_hbm <= v_fail { 1.0 } else { 0.0 },
        vth_inv: energy * 1000.0, r_eff: r_hbm }
}

/// Thermal transient: Foster ladder Zth(t), pulsed power amp W.
/// Stats: v_ripple=Zth steady K/W, gain=dT steady, vth_inv=dT@1ms,
/// p_load_w=dT@1s.
fn thermal_cell(p: &CircuitParams) -> CircuitOutput {
    let power = p.amp.clamp(0.1, 100.0);
    let stages = [(0.5, 1e-4), (1.0, 1e-3), (2.0, 0.05), (3.0, 1.0), (3.5, 30.0)];
    let zth = |t: f64| stages.iter().map(|(r, tau)| r * (1.0 - (-t / tau).exp())).sum::<f64>();
    let steps = 360usize;
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    for k in 0..=steps {
        let log_t = -5.0 + 7.0 * k as f64 / steps as f64;
        let tt = 10f64.powf(log_t);
        t.push(tt);
        vin.push(power * zth(tt));
        vout.push(power * 10.0);
        idev.push(zth(tt));
    }
    CircuitOutput { kind: 15, t, vin, vout, i_dev: idev, v_avg: power,
        v_ripple: 10.0, gain: power * 10.0, p_load_w: power * zth(1.0),
        p_supply_w: power * zth(0.001), efficiency: 1.0,
        vth_inv: power * zth(0.001), r_eff: 10.0 }
}


/// DVFS energy-delay: E_dyn=C V^2, delay ~ V/(V-Vth)^1.3 (exponential
/// below threshold, which is what makes the leakage energy turn up),
/// E_leak = V*I_leak*delay. Sweep Vdd. Era Vth/C/leak.
/// Stats: v_ripple=Vopt, gain=Emin fJ, vth_inv=delay@Vopt ns,
/// p_load_w=E@nominal fJ.
fn dvfs_cell(p: &CircuitParams) -> CircuitOutput {
    let (vth, c_ff, i_leak_ua, v_nom) = [
        (1.5, 500.0, 0.001, 5.0), (1.2, 300.0, 0.01, 5.0),
        (1.0, 100.0, 0.1, 3.3), (1.8, 50.0, 1.0, 5.0),
        (0.6, 5.0, 0.5, 1.8), (0.38, 1.0, 2.0, 1.0),
        (0.30, 0.5, 1.0, 0.8),
    ][p.era.min(6)];
    // Drive (V-Vth)^1.3 above threshold running into exp((V-Vth)/nVt) below.
    let s = 1.3 * 1.3 * K_B * (p.temp_c + 273.15) / Q;
    let delay_ns = |v: f64| {
        let d = s * ((v - vth) / s).exp().ln_1p();
        0.1 * v / d.powf(1.3) * c_ff
    };
    let energy_fj = |v: f64| {
        c_ff * v * v + v * i_leak_ua * 1e-6 * delay_ns(v) * 1e-9 * 1e15
    };
    let steps = 360usize;
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    let (mut v_opt, mut e_min) = (v_nom, f64::MAX);
    for k in 0..=steps {
        let v_min = 0.15 * v_nom;
        let v = v_min + (v_nom * 1.3 - v_min) * k as f64 / steps as f64;
        let e = energy_fj(v);
        if e < e_min { e_min = e; v_opt = v; }
        t.push(v);
        vin.push(e);
        vout.push(delay_ns(v));
        idev.push(e * delay_ns(v));
    }
    CircuitOutput { kind: 16, t, vin, vout, i_dev: idev, v_avg: v_nom,
        v_ripple: v_opt, gain: e_min, p_load_w: energy_fj(v_nom),
        p_supply_w: vth, efficiency: 1.0, vth_inv: delay_ns(v_opt), r_eff: c_ff }
}

/// Shockley-Queisser detailed balance: the 5778 K spectrum of
/// `sun_photocurrent` against the cell's own thermal emission,
/// J(V) = Jph - J0 (exp(qV/kT) - 1), at the chosen cell temperature.
/// vin=efficiency %, vout=Voc (V), i_dev=Jsc (mA/cm^2).
/// Stats: v_ripple=eta_max, gain=Eg_opt, vth_inv=eta_Si(1.12),
/// p_load_w=best two-junction tandem.
fn sq_cell(p: &CircuitParams) -> CircuitOutput {
    let kt = K_B * (p.temp_c + 273.15) / Q; // eV
    // Radiative dark current (A/cm^2): 2 pi q/(h^3 c^2) Int E^2 e^(-E/kT).
    let j0 = |eg: f64| {
        let (h, c) = (4.135_667e-15, 2.997_925e10); // eV s, cm/s
        2.0 * std::f64::consts::PI * Q / (h * h * h * c * c)
            * kt * (eg * eg + 2.0 * eg * kt + 2.0 * kt * kt) * (-eg / kt).exp()
    };
    // Maximum power (fraction of 0.1 W/cm^2) and Voc for photocurrent jph.
    let cell = |jph: f64, j0: f64| {
        let voc = kt * (jph / j0).ln_1p();
        // dP/dV = 0: v = Voc - kT ln(1 + v/kT)
        let mut v = 0.9 * voc;
        for _ in 0..30 {
            v = (voc - kt * (v / kt).ln_1p()).max(0.0);
        }
        (v * (jph - j0 * (v / kt).exp_m1()) / 0.1, voc)
    };
    let steps = 360usize;
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    let (mut eg_opt, mut eta_max) = (1.34, 0.0f64);
    for k in 0..=steps {
        let eg = 0.3 + 2.7 * k as f64 / steps as f64;
        let jph = sun_photocurrent(eg);
        let (e, voc) = cell(jph, j0(eg));
        if e > eta_max { eta_max = e; eg_opt = eg; }
        t.push(eg);
        vin.push(e * 100.0);
        vout.push(voc);
        idev.push(jph * 1.0e3);
    }
    // Independently contacted tandem: the bottom cell gets what is left.
    let mut tandem = 0.0f64;
    for a in 0..40 {
        let top = 1.2 + 0.025 * a as f64;
        for b in 0..30 {
            let bottom = 0.5 + 0.025 * b as f64;
            if bottom < top {
                let j = (sun_photocurrent(bottom) - sun_photocurrent(top)).max(0.0);
                tandem = tandem.max(cell(sun_photocurrent(top), j0(top)).0 + cell(j, j0(bottom)).0);
            }
        }
    }
    let eta_si = cell(sun_photocurrent(1.12), j0(1.12)).0;
    CircuitOutput { kind: 17, t, vin, vout, i_dev: idev, v_avg: 1.12,
        v_ripple: eta_max, gain: eg_opt, p_load_w: tandem,
        p_supply_w: eta_si, efficiency: 1.0, vth_inv: eta_si, r_eff: 5778.0 }
}

/// Single-electron box / asymmetric transistor: the Coulomb staircase.
/// amp = total capacitance (aF). The slow junction passes current in
/// proportion to the mean number of extra electrons on the island, which
/// is a thermal average over charging energies Ec (n - CV/e)^2: sharp
/// steps e/C wide when kT << Ec, a straight line when kT > Ec.
/// vin=current (nA, 1 Mohm junction), vout=ohmic limit (nA).
/// Stats: v_ripple=Ec meV, gain=Ec/kT, vth_inv=T for Ec=5kT, p_load_w=step mV.
fn set_cell(p: &CircuitParams) -> CircuitOutput {
    let c_af = p.amp.clamp(0.1, 100.0);
    let ec_ev = Q / (2.0 * c_af * 1e-18);
    let tk = p.temp_c + 273.15;
    let kt_ev = K_B * tk / Q;
    let step_v = 2.0 * ec_ev;
    let steps = 360usize;
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    for k in 0..=steps {
        let ng = -3.5 + 7.0 * k as f64 / steps as f64; // CV/e
        let centre = ng.round();
        let span = 6 + (4.0 * (kt_ev / ec_ev).sqrt()) as i64;
        let (mut z, mut mean) = (0.0, 0.0);
        for d in -span..=span {
            let n = centre + d as f64;
            let w = (-ec_ev / kt_ev * ((n - ng).powi(2) - (centre - ng).powi(2))).exp();
            z += w;
            mean += n * w;
        }
        let i_na = mean / z * step_v / 1.0e6 * 1.0e9;
        t.push(ng * step_v * 1000.0);
        vin.push(i_na);
        vout.push(ng * step_v / 1.0e6 * 1.0e9);
        idev.push(i_na);
    }
    CircuitOutput { kind: 18, t, vin, vout, i_dev: idev, v_avg: c_af,
        v_ripple: ec_ev * 1000.0, gain: ec_ev / kt_ev,
        p_load_w: step_v * 1000.0, p_supply_w: tk,
        efficiency: if ec_ev > 5.0 * kt_ev { 1.0 } else { 0.0 },
        vth_inv: ec_ev * Q / (5.0 * K_B), r_eff: c_af }
}

/// Josephson junction under microwave drive: the overdamped RSJ equation
/// dphi/dtau = i_dc + i_rf sin(Omega tau) - sin(phi) integrated in time, so
/// the Shapiro steps at V = n h f / 2e come out of the dynamics.
/// amp = Ic uA, freq = drive frequency in Hz (0.5..100 GHz). Ic R = 40 uV.
/// vin=<V> uV with drive, vout=<V> uV without (sqrt(i^2-1) law).
/// Stats: v_ripple=step uV, gain=Ic uA, vth_inv=R ohm,
/// p_load_w=plasma GHz (1 pF), p_supply_w=Ej meV.
fn josephson_cell(p: &CircuitParams) -> CircuitOutput {
    let ic_ua = p.amp.clamp(0.1, 1000.0);
    let f_ghz = (p.freq * 1.0e-9).clamp(0.5, 100.0);
    let v_step_uv = 2.067_834 * f_ghz; // h/2e = 2.068 uV/GHz
    let icr = 40.0;
    let omega = v_step_uv / icr;
    let i_rf = 1.0 + omega;
    let i_max = (1.0 + (3.4 * omega).powi(2)).sqrt().max(1.5);
    let half = 120usize;
    let mean_v = |i_dc: f64| {
        let per_period = (40.0 + 60.0 / omega).min(800.0) as usize;
        let h = 2.0 * std::f64::consts::PI / omega / per_period as f64;
        let rate = |phi: f64, tau: f64| i_dc + i_rf * (omega * tau).sin() - phi.sin();
        let (settle, periods) = (10, 40);
        let (mut phi, mut start) = (0.0f64, 0.0);
        for k in 0..(settle + periods) * per_period {
            if k == settle * per_period {
                start = phi;
            }
            let tau = k as f64 * h;
            let k1 = rate(phi, tau);
            let k2 = rate(phi + 0.5 * h * k1, tau + 0.5 * h);
            phi += h * k2;
        }
        (phi - start) / (periods * per_period) as f64 / h
    };
    let pos: Vec<f64> = (0..=half).map(|k| mean_v(i_max * k as f64 / half as f64) * icr).collect();
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    for k in 0..=2 * half {
        let (sign, m) = if k < half { (-1.0, half - k) } else { (1.0, k - half) };
        let i = i_max * m as f64 / half as f64;
        t.push(sign * i * ic_ua);
        vin.push(sign * pos[m]);
        vout.push(sign * (i * i - 1.0).max(0.0).sqrt() * icr);
        idev.push(sign * pos[m] / v_step_uv);
    }
    let hbar = 1.054_57e-34;
    let ej_mev = hbar * ic_ua * 1.0e-6 / (2.0 * Q) / Q * 1.0e3;
    let plasma = (2.0 * Q * ic_ua * 1.0e-6 / (hbar * 1.0e-12)).sqrt() / (2.0 * std::f64::consts::PI);
    CircuitOutput { kind: 19, t, vin, vout, i_dev: idev, v_avg: f_ghz,
        v_ripple: v_step_uv, gain: ic_ua, p_load_w: plasma * 1.0e-9,
        p_supply_w: ej_mev, efficiency: 1.0, vth_inv: icr / ic_ua, r_eff: 2.067_834 }
}


/// RRAM memristor: filament state x, dx/dt = k*sinh(V/V0) window, driven
/// by a 100 ns sine of amplitude amp. The last of four cycles is shown, so
/// the pinched loop is the periodic one. vin=current mA, vout=state 0..1.
/// Stats: v_ripple=Roff/Ron, gain=Vset (x crossing 0.5 upward, 0 if never),
/// vth_inv=Ipeak mA, p_load_w=E/cycle pJ, p_supply_w=Ron.
fn rram_cell(p: &CircuitParams) -> CircuitOutput {
    let vamp = p.amp.clamp(0.5, 5.0);
    let (ron, roff) = (1000.0, 100_000.0);
    let steps = 720usize;
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    let mut x = 0.1f64;
    let (mut power, mut v_set, mut i_peak) = (0.0, 0.0, 0.0f64);
    let dt = 1.0 / steps as f64;
    for cycle in 0..4 {
        for k in 0..=steps {
            let phase = 2.0 * std::f64::consts::PI * k as f64 / steps as f64;
            let v = vamp * phase.sin();
            let before = x;
            let window = 4.0 * x * (1.0 - x);
            x = (x + 2.0 * (v / 0.5).sinh().clamp(-20.0, 20.0) * window * dt).clamp(0.01, 0.99);
            if cycle < 3 {
                continue;
            }
            let i = v / (ron * x + roff * (1.0 - x));
            if before < 0.5 && x >= 0.5 {
                v_set = v;
            }
            i_peak = i_peak.max(i.abs());
            power += v * i * dt;
            t.push(v);
            vin.push(i * 1000.0);
            vout.push(x);
            idev.push(i);
        }
    }
    CircuitOutput { kind: 20, t, vin, vout, i_dev: idev, v_avg: vamp,
        v_ripple: roff / ron, gain: v_set, p_load_w: power * 100.0e-9 * 1.0e12,
        p_supply_w: ron, efficiency: 1.0, vth_inv: i_peak * 1000.0, r_eff: roff }
}

/// Hall: VH = I B/(n q t). amp=B tesla, era doping.
/// Stats: v_ripple=VH mV, gain=mobility, vth_inv=RH, p_load=GMR%.
fn hall_cell(p: &CircuitParams) -> CircuitOutput {
    let b_max = p.amp.clamp(0.01, 2.0);
    let n_cm3 = [1e15, 3e15, 1e16, 3e16, 1e17, 3e17, 1e18][p.era.min(6)];
    let i_ma = 1.0;
    let thick_um = 1.0;
    let vh = |b: f64| i_ma * 1e-3 * b / (n_cm3 * 1e6 * 1.602e-19 * thick_um * 1e-6);
    let steps = 360usize;
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    for k in 0..=steps {
        let b = -b_max + 2.0 * b_max * k as f64 / steps as f64;
        t.push(b);
        vin.push(vh(b) * 1000.0);
        vout.push(b * 10.0);
        idev.push(vh(b));
    }
    CircuitOutput { kind: 21, t, vin, vout, i_dev: idev, v_avg: b_max,
        v_ripple: vh(1.0) * 1000.0, gain: 1400.0 / (1.0 + n_cm3 / 1e17),
        p_load_w: 10.0, p_supply_w: n_cm3, efficiency: 1.0,
        vth_inv: 1.0 / (n_cm3 * 1e6 * 1.602e-19), r_eff: thick_um }
}

/// Thermoelectric figure of merit from a single parabolic band with
/// acoustic-phonon scattering (Bi2Te3-like: m* = m0, sigma_E0 = 1.2e5 S/m,
/// lattice kappa 1.2 W/mK). Seebeck falls and conductivity rises with
/// doping, and the electrons' own heat conduction (Wiedemann-Franz) counts,
/// so ZT peaks near 1e19-1e20. vin=ZT, vout=S uV/K, i_dev=sigma S/cm.
/// Stats: v_ripple=ZTmax, gain=S uV/K at the optimum, vth_inv=dTmax
/// Peltier K, p_load_w=generator efficiency % (100 K across), v_avg=log10 n.
fn thermo_cell(p: &CircuitParams) -> CircuitOutput {
    let tk = p.temp_c + 273.15;
    let kq = K_B / Q; // V/K
    let nc = 2.51e19 * (tk / 300.0).powf(1.5);
    let sigma_e0 = 1.2e5 * (300.0 / tk).sqrt();
    let kappa_l = 1.2 * 300.0 / tk;
    // Unnormalised Fermi integrals of order 0, 1, 2.
    let fermi = |order: i32, eta: f64| {
        let (n, hi) = (240, eta.max(0.0) + 30.0);
        let h = hi / n as f64;
        (0..=n)
            .map(|k| {
                let x = k as f64 * h;
                let w = if k == 0 || k == n { 1.0 } else if k % 2 == 1 { 4.0 } else { 2.0 };
                w * x.powi(order) / (1.0 + (x - eta).exp())
            })
            .sum::<f64>() * h / 3.0
    };
    // (S V/K, sigma S/m, ZT)
    let point = |logn: f64| {
        let eta = fermi_half_inv(10f64.powf(logn) / nc);
        debug_assert!((fermi_half(eta) * nc / 10f64.powf(logn) - 1.0).abs() < 0.05);
        let f0 = eta.exp().ln_1p();
        let (f1, f2) = (fermi(1, eta), fermi(2, eta));
        let seebeck = kq * (2.0 * f1 / f0 - eta);
        let sigma = sigma_e0 * f0;
        let lorenz = kq * kq * (3.0 * f0 * f2 - 4.0 * f1 * f1) / (f0 * f0);
        (seebeck, sigma, seebeck * seebeck * sigma * tk / (kappa_l + lorenz * sigma * tk))
    };
    let steps = 240usize;
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    let (mut zt_max, mut logn_opt, mut s_opt) = (0.0f64, 19.0, 0.0);
    for k in 0..=steps {
        let logn = 17.0 + 4.0 * k as f64 / steps as f64;
        let (seebeck, sigma, z) = point(logn);
        if z > zt_max { zt_max = z; logn_opt = logn; s_opt = seebeck; }
        t.push(logn);
        vin.push(z);
        vout.push(seebeck * 1.0e6);
        idev.push(sigma * 0.01);
    }
    let t_hot = tk + 100.0;
    let m = (1.0 + zt_max).sqrt();
    let eta_gen = 100.0 / t_hot * (m - 1.0) / (m + tk / t_hot);
    CircuitOutput { kind: 22, t, vin, vout, i_dev: idev, v_avg: logn_opt,
        v_ripple: zt_max, gain: s_opt * 1.0e6, p_load_w: eta_gen * 100.0,
        p_supply_w: tk, efficiency: 1.0, vth_inv: 0.5 * zt_max * tk, r_eff: kappa_l }
}

/// MEMS resonator: Lorentzian |Z| vs f, Q by era, amp=f0 MHz.
/// Stats: v_ripple=Q, gain=bandwidth kHz, vth_inv=Rm ohm.
fn mems_cell(p: &CircuitParams) -> CircuitOutput {
    let f0_mhz = p.amp.clamp(0.1, 100.0);
    let q = [100.0, 500.0, 2000.0, 10000.0, 50000.0, 100000.0, 200000.0][p.era.min(6)];
    let steps = 720usize;
    let (mut t, mut vin, mut vout, mut idev) = (vec![], vec![], vec![], vec![]);
    for k in 0..=steps {
        let df = -5.0 + 10.0 * k as f64 / steps as f64; // in bandwidths
        let resp = 1.0 / (1.0 + (2.0 * df).powi(2)).sqrt();
        t.push(f0_mhz + df * f0_mhz / q);
        vin.push(resp);
        vout.push(0.707);
        idev.push(resp);
    }
    CircuitOutput { kind: 23, t, vin, vout, i_dev: idev, v_avg: f0_mhz,
        v_ripple: q, gain: f0_mhz * 1000.0 / q, p_load_w: 50.0,
        p_supply_w: f0_mhz, efficiency: 1.0, vth_inv: 100.0, r_eff: q }
}

pub fn flatten_circuit(o: &CircuitOutput) -> Vec<f64> {
    let mut flat = vec![0.0; 16];
    flat[0] = o.kind as f64;
    flat[1] = o.t.len() as f64;
    flat[2] = o.v_avg;
    flat[3] = o.v_ripple;
    flat[4] = o.gain;
    flat[5] = o.p_load_w;
    flat[6] = o.p_supply_w;
    flat[7] = o.efficiency;
    flat[8] = o.vth_inv;
    flat[9] = o.r_eff;
    flat.extend_from_slice(&o.t);
    flat.extend_from_slice(&o.vin);
    flat.extend_from_slice(&o.vout);
    flat.extend_from_slice(&o.i_dev);
    flat
}

pub fn circuit_to_json(o: &CircuitOutput) -> String {
    let flat = flatten_circuit(o);
    let mut s = String::from("{\"flat\":[");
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
