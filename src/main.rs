//! Desktop CLI for the semiconductor device simulator.
//! Usage:
//!   semi list
//!   semi sim --device mosfet --era 5 --v 1.0 --vc 1.2 --temp 85
//!   semi iv  --device diode  --era 3
//!   semi eras --device bjt --v 5 --vc 0.75
//!   semi validate

use semiconductor::{simulate, solve_circuit, solve_dd, solve_dd_transient_ext, validate, CircuitParams, Device, Input};

/// Circuit names in `kind` order (see src/circuit.rs).
const CIRCUITS: [&str; 24] = [
    "rectifier", "bridge", "inverter", "ce", "cs", "ring", "nand", "sram", "dram", "flash",
    "latchup", "switching", "ageing", "noise", "esd", "thermal", "dvfs", "sq", "set",
    "josephson", "rram", "hall", "thermo", "mems",
];

fn fail(message: &str) -> ! {
    eprintln!("error: {message}");
    std::process::exit(2);
}

fn device_id(name: &str) -> usize {
    match name.to_ascii_lowercase().as_str() {
        "diode" | "pn" | "pn-diode" => 0,
        "schottky" => 1,
        "zener" => 2,
        "led" | "solar" | "led-solar" => 3,
        "tunnel" | "esaki" => 4,
        "bjt" | "transistor" => 5,
        "mosfet" | "mos" | "fet" => 6,
        "jfet" => 7,
        "igbt" => 8,
        "scr" | "thyristor" => 9,
        other => match other.parse() {
            Ok(id) if id < 10 => id,
            _ => fail(&format!("unknown device '{name}' (try: semi list)")),
        },
    }
}

fn parse_args(args: &[String]) -> Input {
    let mut inp = Input::default();
    let mut i = 0;
    while i < args.len() {
        let val = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--device" => inp.device = device_id(&val),
            "--era" => inp.era = val.parse().unwrap_or(3),
            "--v" => inp.v_main = val.parse().unwrap_or(0.7),
            "--vc" => inp.v_ctrl = val.parse().unwrap_or(0.0),
            "--temp" => inp.temp_c = val.parse().unwrap_or(25.0),
            "--doping" => inp.doping_scale = val.parse().unwrap_or(0.0),
            "--geom" => inp.geom_scale = val.parse().unwrap_or(1.0),
            "--light" => inp.light = val.parse().unwrap_or(0.0),
            "--hours" => inp.stress_hours = val.parse().unwrap_or(1000.0),
            "--esd" => inp.esd_kv = val.parse().unwrap_or(0.0),
            "--dvdt" => inp.dvdt = val.parse().unwrap_or(1.0),
            _ => {}
        }
        i += 2;
    }
    inp
}

fn fmt_i(i: f64) -> String {
    let a = i.abs();
    if a >= 1.0 {
        format!("{i:.3} A")
    } else if a >= 1.0e-3 {
        format!("{:.3} mA", i * 1.0e3)
    } else if a >= 1.0e-6 {
        format!("{:.3} uA", i * 1.0e6)
    } else if a >= 1.0e-9 {
        format!("{:.3} nA", i * 1.0e9)
    } else {
        format!("{i:.3e} A")
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("help");
    match cmd {
        "list" => {
            for id in 0..10 {
                println!("{id}  {}", Device::from_id(id).name());
            }
            println!("\nEras 0..=6 are generations within each family (see docs/PHYSICS.md).");
        }
        "validate" => {
            let mut pass = 0;
            let rows = validate();
            for (name, value, reference, tol) in &rows {
                let ok = (value - reference).abs() <= tol * reference.abs().max(1.0e-30);
                if ok {
                    pass += 1;
                }
                println!(
                    "[{}] {name}: model {value:.6e}  reference {reference:.6e}",
                    if ok { "PASS" } else { "FAIL" }
                );
            }
            println!("\n{pass}/{} validation anchors pass", rows.len());
        }
        "iv" => {
            let inp = parse_args(&args[1..]);
            let out = simulate(&inp);
            println!("V,I");
            for (v, i) in out.iv_v.iter().zip(out.iv_i.iter()) {
                println!("{v:.4},{i:.6e}");
            }
        }
        "eras" => {
            let mut inp = parse_args(&args[1..]);
            println!("era,current_A,leakage_A,vbr_V,ft_GHz,Tj_C,verdict");
            for era in 0..=6 {
                inp.era = era;
                let o = simulate(&inp);
                println!(
                    "{era},{:.6e},{:.6e},{:.2},{:.4},{:.1},{}",
                    o.current, o.leakage_a, o.vbr, o.ft_ghz, o.tj_c, o.verdict
                );
            }
        }
        "dd" => {
            let inp = parse_args(&args[1..]);
            let t0 = std::time::Instant::now();
            let o = solve_dd(&inp);
            let compact = simulate(&inp);
            println!("2-D drift-diffusion: {} era {} V={} Vc={} (solver V={:.3} Vc={:.3}{})",
                Device::from_id(inp.device).name(), inp.era, inp.v_main, inp.v_ctrl,
                o.solver_v_main, o.solver_v_ctrl, if o.bias_clamped {" clamped"} else {""});
            println!("  grid {}x{}  {:.2} x {:.2} um  converged {} residual {:.2e} V  iters {}  {:.0} ms",
                o.nx, o.ny, o.width_um, o.height_um, o.converged, o.residual, o.iterations,
                t0.elapsed().as_secs_f64()*1.0e3);
            println!("  I_main 2D {}   compact {}", fmt_i(o.i_main), fmt_i(compact.current));
            println!("  Tj avg {:.1} C  max {:.1} C  P {:.4} W (electrothermal)", o.tj_avg_c, o.tj_max_c, o.power_w);
            println!("  I_ctrl 2D {}   compact {}", fmt_i(o.i_ctrl), fmt_i(compact.ctrl_current));
            println!("  I_other 2D {}  continuity err {:.2e}  Emax {:.0} kV/cm  Qinv {:.3e} C/cm2",
                fmt_i(o.i_other), o.continuity_err, o.max_efield_kv_cm, o.inversion_charge_c_cm2);
            println!("  BTBT integral {}  max eta (degeneracy) {:.2}", fmt_i(o.btbt_current), o.max_eta);
            if args.iter().any(|a| a == "--row") {
                let y = o.ny / 2;
                println!("  x_um psi logn logp E_kVcm logJ");
                for x in (0..o.nx).step_by(2) {
                    let i = y * o.nx + x;
                    println!("  {:.2} {:+.3} {:.2} {:.2} {:.0} {:.2}",
                        x as f64 / (o.nx - 1) as f64 * o.width_um,
                        o.psi[i], o.logn[i], o.logp[i], o.efield_kv_cm[i], o.logj[i]);
                }
            }
        }
        "dd-transient" => {
            // --v/--vc = initial bias, --v1/--vc1 = final bias
            let inp = parse_args(&args[1..]);
            let get = |name: &str, def: f64| {
                args.windows(2).find(|w| w[0] == name)
                    .and_then(|w| w[1].parse().ok()).unwrap_or(def)
            };
            let (v1, vc1) = (get("--v1", -5.0), get("--vc1", 0.0));
            let t0 = std::time::Instant::now();
            let o = solve_dd_transient_ext(&inp, inp.v_main, inp.v_ctrl, v1, vc1, get("--rmain", 0.0), get("--rctrl", 0.0));
            println!("transient DD: {} era {} ({:.3} V, Vc {:.3}) -> ({:.3} V, Vc {:.3}), window {:.3e} s, {:.0} ms",
                Device::from_id(inp.device).name(), inp.era, inp.v_main, inp.v_ctrl, v1, vc1,
                o.t_end, t0.elapsed().as_secs_f64() * 1.0e3);
            println!("  I initial {}  final {}  peak reverse {}  Qrr {:.4e} C  t_half {:.4e} s",
                fmt_i(o.i_initial), fmt_i(o.i_final), fmt_i(o.peak_reverse), o.q_recovered, o.t_half);
            println!("  t_s,i_main_A,i_ctrl_A,q_stored_C,v_main_term_V,v_ctrl_term_V");
            for k in 0..o.t.len() {
                println!("  {:.6e},{:.6e},{:.6e},{:.6e},{:.4},{:.4}", o.t[k], o.i_main[k], o.i_ctrl[k], o.q_stored[k], o.v_main_term[k], o.v_ctrl_term[k]);
            }
        }
        "spice" => {
            let inp = parse_args(&args[1..]);
            print!("{}", semiconductor::spice_model(inp.device, inp.era));
        }
        "mc" => {
            let inp = parse_args(&args[1..]);
            let o = semiconductor::monte_carlo(inp.device, inp.era, inp.v_main, inp.v_ctrl, 42);
            println!("Monte Carlo n={} I mean {:.4e} std {:.4e} p5 {:.4e} p50 {:.4e} p95 {:.4e} leak p95 {:.3e} safe {:.0}%",
                o.n, o.i_mean, o.i_std, o.i_p5, o.i_p50, o.i_p95, o.leak_p95, o.frac_safe*100.0);
        }
        "circuit" => {
            let inp = parse_args(&args[1..]);
            let get = |name: &str, def: f64| {
                args.windows(2).find(|w| w[0] == name)
                    .and_then(|w| w[1].parse().ok()).unwrap_or(def)
            };
            let kind_name = args.windows(2).find(|w| w[0] == "--kind")
                .map(|w| w[1].as_str()).unwrap_or("rectifier");
            let kind = kind_name
                .parse()
                .ok()
                .filter(|k| *k < CIRCUITS.len())
                .or_else(|| CIRCUITS.iter().position(|c| *c == kind_name))
                .unwrap_or_else(|| fail(&format!("unknown circuit '{kind_name}' (one of: {})", CIRCUITS.join(" "))));
            let o = solve_circuit(&CircuitParams {
                kind, device: inp.device, era: inp.era,
                amp: get("--amp", 10.0), freq: get("--freq", 50.0),
                r_load: get("--rload", 1000.0), c_filt: get("--cfilt", 0.0),
                temp_c: inp.temp_c,
            });
            println!("circuit {}: device {} era {}", CIRCUITS[kind], Device::from_id(inp.device).name(), inp.era);
            if kind > 4 {
                println!("  statistics (meaning per circuit: src/circuit.rs)");
                println!("  v_avg {:.4e}  v_ripple {:.4e}  gain {:.4e}  p_load {:.4e}\n  p_supply {:.4e}  efficiency {:.4e}  vth_inv {:.4e}  r_eff {:.4e}",
                    o.v_avg, o.v_ripple, o.gain, o.p_load_w, o.p_supply_w, o.efficiency, o.vth_inv, o.r_eff);
                return;
            }
            println!("  Vavg {:.3} V  ripple/Vpp {:.3} V  gain {:.2}  Pload {:.4} W  eff {:.1}%  Vth/bias {:.3} V",
                o.v_avg, o.v_ripple, o.gain, o.p_load_w, o.efficiency * 100.0, o.vth_inv);
        }
        "sim" => {
            let inp = parse_args(&args[1..]);
            let o = simulate(&inp);
            println!("{}  era {}  V={} Vc={} Tamb={} C", Device::from_id(inp.device).name(), inp.era, inp.v_main, inp.v_ctrl, inp.temp_c);
            println!("  current        {}", fmt_i(o.current));
            println!("  control current {}", fmt_i(o.ctrl_current));
            println!("  power          {:.4} W   Tj {:.1} C", o.power_w, o.tj_c);
            println!("  Vbi/Vth {:.3} V  depletion {:.3} um  Emax {:.1} kV/cm", o.vbi_or_vth, o.depletion_um, o.emax_kv_cm);
            println!("  gm {:.3} mS  gds {:.3} mS  gain {:.3}  fT {:.3} GHz  C {:.3} pF", o.gm_ms, o.gds_ms, o.gain, o.ft_ghz, o.capacitance_pf);
            println!("  Vbr {:.2} V  leakage {}  Eg {:.2} eV  lambda {:.0} nm", o.vbr, fmt_i(o.leakage_a), o.eg_ev, o.wavelength_nm);
            println!("  delay {:.3} ns  storage/tail {:.3} ns  charge {:.2} pC  Esw {:.2} pJ", o.delay_ns, o.storage_ns, o.charge_pc, o.e_switch_pj);
            println!("  verdict {} (0 safe..3 destroyed)  dominant failure code {}", o.verdict, o.dominant_failure);
            println!("  stress ratios: V {:.2} Tj {:.2} SOA {:.2} EM {:.2} oxide {:.2} latch {:.2} ESD {:.2} runaway {:.2}",
                o.v_ratio, o.tj_ratio, o.soa_ratio, o.em_ratio, o.oxide_ratio, o.latch_ratio, o.esd_ratio, o.runaway_ratio);
            println!("  MTTF {:.3e} h  degradation {:.2} %", o.mttf_h, o.degradation_pct);
        }
        _ => {
            if !matches!(cmd, "help" | "--help" | "-h") {
                eprintln!("error: unknown command '{cmd}'\n");
            }
            println!("semi — semiconductor device simulator (Rust core)\n");
            println!("  semi list");
            println!("  semi sim --device mosfet --era 5 --v 1.0 --vc 1.2 --temp 85");
            println!("  semi iv --device diode --era 3");
            println!("  semi eras --device bjt --v 5 --vc 0.75");
            println!("  semi validate");
            println!("  semi dd --device mosfet --era 5 --v 1 --vc 1   (2-D drift-diffusion)");
            println!("  semi dd-transient --device diode --v 0.75 --v1 -5 --rmain 1000   (switching, CSV)");
            println!("  semi circuit --kind bridge --amp 10 --freq 50 --rload 1000 --cfilt 1e-3");
            println!("  semi spice --device mosfet --era 5   (.model card)");
            println!("  semi mc --device mosfet --era 5 --v 1 --vc 1   (process variation)");
            println!("\nOptions: --temp C  --doping dex  --geom scale  --light suns  --hours h  --esd kV  --dvdt V/us");
            println!("Circuits: {}", CIRCUITS.join(" "));
            println!("Devices: diode schottky zener led tunnel bjt mosfet jfet igbt scr");
        }
    }
}
