use semiconductor::{simulate, solve_circuit, CircuitParams, Input};

fn cp(kind: usize, device: usize, era: usize, amp: f64, cfilt: f64) -> CircuitParams {
    CircuitParams { kind, device, era, amp, freq: 50.0, r_load: 1000.0, c_filt: cfilt, temp_c: 25.0 }
}

#[test]
fn rectifier_and_bridge() {
    let half = solve_circuit(&cp(0, 0, 3, 10.0, 0.0));
    // (10-0.7)/pi ~ 2.96 V average, large ripple without filter cap.
    assert!(half.v_avg > 2.2 && half.v_avg < 3.6, "half Vavg {}", half.v_avg);
    assert!(half.v_ripple > 5.0, "ripple {}", half.v_ripple);
    let filt = solve_circuit(&cp(0, 0, 3, 10.0, 1.0e-3));
    assert!(filt.v_avg > 7.5, "filtered Vavg {}", filt.v_avg);
    assert!(filt.v_ripple < half.v_ripple * 0.1, "filtered ripple {}", filt.v_ripple);
    let bridge = solve_circuit(&cp(1, 0, 3, 10.0, 1.0e-3));
    assert!(bridge.v_avg > 6.5, "bridge Vavg {}", bridge.v_avg);
    assert!(bridge.v_ripple < filt.v_ripple, "bridge ripple {}", bridge.v_ripple);
    assert!(filt.efficiency > 0.5 && filt.efficiency < 1.0);
}

#[test]
fn inverter_vtc() {
    let inv = solve_circuit(&cp(2, 6, 3, 5.0, 0.0));
    assert!(*inv.vout.first().unwrap() > 4.5, "VOH {}", inv.vout[0]);
    assert!(*inv.vout.last().unwrap() < 0.5, "VOL {}", inv.vout.last().unwrap());
    assert!(inv.gain < -5.0, "VTC gain {}", inv.gain);
    assert!(inv.vth_inv > 1.0 && inv.vth_inv < 4.0, "Vth {}", inv.vth_inv);
    // Monotonic decreasing.
    assert!(inv.vout.windows(2).all(|w| w[1] <= w[0] + 0.05));
}

#[test]
fn amplifiers_invert_with_gain() {
    let mut p = cp(3, 5, 3, 10.0, 0.0);
    p.freq = 1000.0;
    let ce = solve_circuit(&p);
    assert!(ce.gain < -3.0, "CE gain {}", ce.gain);
    assert!(ce.v_avg > 2.0 && ce.v_avg < 8.0, "CE bias {}", ce.v_avg);
    let mut p = cp(4, 6, 3, 5.0, 0.0);
    p.freq = 1000.0;
    let cs = solve_circuit(&p);
    assert!(cs.gain < -3.0, "CS gain {}", cs.gain);
    assert!(cs.v_avg > 1.0 && cs.v_avg < 4.0, "CS bias {}", cs.v_avg);
}

#[test]
fn carrier_profiles_not_inverted() {
    // PN diode: holes majority on P (left), electrons majority on N (right),
    // depletion centre emptied relative to both.
    let o = simulate(&Input { device: 0, era: 3, v_main: 0.0, ..Default::default() });
    let n = o.logn.len();
    assert!(o.logp[4] > o.logn[4] + 5.0, "P side p{} n{}", o.logp[4], o.logn[4]);
    assert!(o.logn[n - 5] > o.logp[n - 5] + 5.0, "N side n{} p{}", o.logn[n-5], o.logp[n-5]);
    // The junction sits off-centre (the lighter side depletes further), so
    // look for a point where both carriers are well below their majority.
    let depleted = (0..n).any(|i| o.logn[i] < o.logn[n - 5] - 2.5 && o.logp[i] < o.logp[4] - 2.5);
    assert!(depleted, "no depleted region between the neutral sides");
}

#[test]
fn four_layer_profiles_scr_igbt() {
    // SCR is P-N-P-N and IGBT is P+ collector / N- drift / P body / N+
    // emitter: doping sign and majority carrier must alternate per quarter.
    for (device, v, vc) in [(9usize, 20.0, 0.0), (8, 10.0, 0.0)] {
        let o = simulate(&Input { device, era: 3, v_main: v, v_ctrl: vc, ..Default::default() });
        let n = o.logn.len();
        for (q, expect_p) in [(0usize, true), (1, false), (2, true), (3, false)] {
            let i = (2 * q + 1) * n / 8;
            if expect_p {
                assert!(o.doping[i] < 0.0 && o.logp[i] > o.logn[i] + 2.0,
                    "dev{device} q{q} P: dop{} p{} n{}", o.doping[i], o.logp[i], o.logn[i]);
            } else {
                assert!(o.doping[i] > 0.0 && o.logn[i] > o.logp[i] + 2.0,
                    "dev{device} q{q} N: dop{} n{} p{}", o.doping[i], o.logn[i], o.logp[i]);
            }
        }
    }
    // Blocking SCR injects nothing: minority stays far below majority.
    let o = simulate(&Input { device: 9, era: 3, v_main: 20.0, ..Default::default() });
    assert!(o.logp[4] > o.logn[4] + 5.0, "blocking SCR anode p{} n{}", o.logp[4], o.logn[4]);
}

#[test]
fn ring_oscillator_and_nand() {
    // Ring oscillates, frequency rises with era scaling.
    let slow = solve_circuit(&cp(5, 6, 2, 5.0, 0.0));
    let fast = solve_circuit(&cp(5, 6, 5, 1.0, 0.0));
    assert!(slow.gain > 1.0e4 && slow.gain < 1.0e7, "era2 freq {}", slow.gain);
    assert!(fast.gain > 1.0e9, "FinFET freq {}", fast.gain);
    assert!(fast.vth_inv < slow.vth_inv * 0.01, "stage delay scaling");
    let swing = fast.vin.iter().fold(f64::MIN, |a, &v| a.max(v))
        - fast.vin.iter().fold(f64::MAX, |a, &v| a.min(v));
    assert!(swing > 0.7, "ring swing {}", swing);
    // NAND: rails, threshold close to the inverter's (one PMOS, weaker series NMOS).
    let nand = solve_circuit(&cp(6, 6, 3, 5.0, 0.0));
    let inv = solve_circuit(&cp(2, 6, 3, 5.0, 0.0));
    assert!(*nand.vout.first().unwrap() > 4.5);
    assert!(*nand.vout.last().unwrap() < 0.5);
    assert!(nand.gain < -5.0);
    assert!((nand.vth_inv - inv.vth_inv).abs() < 0.3, "nand th {} inv {}", nand.vth_inv, inv.vth_inv);
}

#[test]
fn spice_export_and_monte_carlo() {
    let d = semiconductor::spice_model(0, 3);
    assert!(d.contains(".model") && d.contains("IS=") && d.contains("BV="));
    let m = semiconductor::spice_model(6, 5);
    assert!(m.contains("NMOS") && m.contains("VTO=0.380"));
    let b = semiconductor::spice_model(5, 3);
    assert!(b.contains("NPN") && b.contains("BF="));
    let mc = semiconductor::monte_carlo(6, 5, 1.0, 1.0, 42);
    assert_eq!(mc.n, 200);
    assert!(mc.i_p5 < mc.i_p50 && mc.i_p50 < mc.i_p95);
    assert!(mc.i_std > 0.0 && mc.frac_safe > 0.9);
    let mc2 = semiconductor::monte_carlo(6, 5, 1.0, 1.0, 42);
    assert_eq!(mc.i_p50, mc2.i_p50); // seeded reproducible
}

#[test]
fn spice_json_for_desktop_gui() {
    // The desktop GUI has no embedded WASM; /api/spice must carry both the
    // .model text (JSON-escaped) and the flattened MC array.
    let j = semiconductor::spice_to_json(0, 3, 0.75, 0.0);
    assert!(j.starts_with("{\"model\":\""), "{j}");
    assert!(j.contains(".model SEMI_D0_E3 D("));
    assert!(j.contains("\\n"), "newlines must be escaped: {j}");
    assert!(!j.contains('\n'), "raw newline would break JSON: {j}");
    let mc = j.split("\"mc\":[").nth(1).unwrap().trim_end_matches("]}");
    let vals: Vec<f64> = mc.split(',').map(|x| x.parse().unwrap()).collect();
    assert_eq!(vals.len(), 9 + 26);
    assert_eq!(vals[0], 200.0);
    assert!(vals[3] < vals[4] && vals[4] < vals[5]); // p5 < p50 < p95
}

#[test]
fn sram_butterfly_snm_write() {
    let o = solve_circuit(&cp(7, 6, 3, 5.0, 0.0));
    assert!(o.vth_inv > 1.0 && o.vth_inv < 2.5, "SNM {}", o.vth_inv);
    assert!(o.gain > 0.2 && o.gain < 0.5);
    assert_eq!(o.efficiency, 1.0, "write should succeed, Q={}", o.p_load_w);
    let f = solve_circuit(&cp(7, 6, 5, 1.0, 0.0));
    assert!(f.vth_inv > 0.15 && f.vth_inv <= 0.5, "FinFET SNM {}", f.vth_inv);
}

#[test]
fn sram_read_disturb_cell_ratio() {
    let o = solve_circuit(&cp(7, 6, 3, 5.0, 0.0));
    // Sweep encoded i_dev[0..5]=beta, i_dev[5..10]=Vread, decreasing.
    for k in 0..4 {
        assert!(o.i_dev[5 + k] > o.i_dev[6 + k], "Vread not decreasing at {k}");
    }
    assert!(o.i_dev[7] > 0.2 && o.i_dev[7] < 1.5, "Vread(1.5)={}", o.i_dev[7]);
    assert!(o.v_ripple < o.vth_inv && o.v_ripple > 0.0, "read SNM {}", o.v_ripple);
    assert!((o.p_supply_w - o.i_dev[7]).abs() < 1e-12);
}

#[test]
fn dram_charge_sharing_sense_amp() {
    let o = solve_circuit(&cp(8, 6, 5, 1.0, 0.0));
    // dV = (Vdd/2)*25/275 = 45.5 mV at Vdd=1
    assert!((o.v_ripple - 0.04545).abs() < 0.002, "dV {}", o.v_ripple);
    assert_eq!(o.efficiency, 1.0, "latch must resolve");
    assert!(*o.vin.last().unwrap() > 0.9);
    assert!(*o.vout.last().unwrap() < 0.1);
    assert!(o.p_load_w > 0.0 && o.p_load_w < 1.0, "refresh {}", o.p_load_w);
}

#[test]
fn dram_sense_amp_offset_mc() {
    let o = solve_circuit(&cp(8, 6, 5, 1.0, 0.0));
    // dv=45mV, sigma=28mV -> fail ~5%
    assert!(o.i_dev[0] > 0.01 && o.i_dev[0] < 0.12, "fail {}", o.i_dev[0]);
    assert!((o.i_dev[0] - o.i_dev[2]).abs() < 0.02, "MC {} vs analytic {}", o.i_dev[0], o.i_dev[2]);
    let old = solve_circuit(&cp(8, 6, 3, 5.0, 0.0));
    assert!(old.i_dev[0] < 0.001, "era3 fail {}", old.i_dev[0]);
}

#[test]
fn flash_fn_program_retention() {
    let o = solve_circuit(&cp(9, 6, 3, 18.0, 0.0));
    assert!(o.v_ripple > 2.0 && o.v_ripple < 7.0, "window {}", o.v_ripple);
    assert!(o.p_load_w > 1.0, "retention years {}", o.p_load_w);
    assert!(*o.vout.last().unwrap() < 0.5, "erase incomplete");
    assert!(o.vth_inv > 10.0 && o.vth_inv < 16.0, "FN field {}", o.vth_inv);
}

#[test]
fn flash_endurance_window_closure() {
    let o = solve_circuit(&cp(9, 6, 3, 18.0, 0.0));
    assert!(o.i_dev[0] > o.i_dev[1] && o.i_dev[1] > o.i_dev[2], "window must close");
    assert!(o.i_dev[2] > 2.0 && o.i_dev[2] < o.v_ripple, "window@100k {}", o.i_dev[2]);
    assert!(o.i_dev[3] > o.i_dev[4] && o.i_dev[4] > 0.3, "retention degrades");
}

#[test]
fn latchup_trigger_by_era() {
    let old = solve_circuit(&cp(10, 6, 3, 5.0, 0.0));
    let modern = solve_circuit(&cp(10, 6, 6, 3.3, 0.0));
    assert!(old.v_ripple > 0.0005 && old.v_ripple < 0.005, "Itrig era3 {}", old.v_ripple);
    assert!(modern.v_ripple > old.v_ripple * 3.0, "epi raises trigger");
    assert!(*old.vout.last().unwrap() < 1.5, "latched clamp");
    assert!(old.vout[0] > 4.9, "unlatched at low injection");
}

#[test]
fn switching_loss_era_scaling() {
    let si = solve_circuit(&cp(11, 8, 3, 20.0, 10000.0));
    let sic = solve_circuit(&cp(11, 8, 5, 20.0, 10000.0));
    let gan = solve_circuit(&cp(11, 8, 6, 20.0, 10000.0));
    assert!(si.v_ripple > sic.v_ripple * 5.0, "Si {} vs SiC {}", si.v_ripple, sic.v_ripple);
    assert!(gan.v_ripple < sic.v_ripple, "GaN fastest");
    assert!(sic.efficiency > 0.0, "inside SOA at 400V/20A");
}

#[test]
fn ageing_noise_esd_thermal() {
    let age = solve_circuit(&cp(12, 6, 5, 1.2, 0.0));
    assert!(age.v_ripple > 0.0 && age.v_ripple < 0.2, "dVth10yr {}", age.v_ripple);
    let noise = solve_circuit(&cp(13, 6, 5, 1.0, 0.0));
    assert!(noise.gain > 3.0 && noise.gain < 25.0, "white {}", noise.gain);
    assert!(noise.v_ripple > 0.0);
    let esd = solve_circuit(&cp(14, 6, 3, 4.0, 0.0));
    assert!((esd.v_ripple - 1.328).abs() < 0.05, "Ipeak {}", esd.v_ripple);
    assert!(esd.efficiency > 0.0, "2kV survives era3");
    let th = solve_circuit(&cp(15, 6, 5, 5.0, 0.0));
    assert!((th.gain - 50.0).abs() < 0.1);
    assert!(th.vth_inv < th.p_load_w && th.p_load_w < th.gain);
}

#[test]
fn dvfs_sq_set_josephson() {
    let dvfs = solve_circuit(&cp(16, 6, 5, 1.0, 0.0));
    assert!(dvfs.v_ripple > 0.38 && dvfs.v_ripple < 1.0, "Vopt {}", dvfs.v_ripple);
    let sq = solve_circuit(&cp(17, 3, 5, 1.0, 0.0));
    assert!(sq.v_ripple > 0.25 && sq.v_ripple < 0.40, "eta_max {}", sq.v_ripple);
    assert!(sq.gain > 0.9 && sq.gain < 1.8, "Eg_opt {}", sq.gain);
    let set = solve_circuit(&cp(18, 6, 6, 1.0, 0.0));
    assert!((set.v_ripple - 80.1).abs() < 2.0, "Ec meV {}", set.v_ripple);
    let mut jjp = cp(19, 6, 6, 10.0, 0.0); jjp.freq = 10.0e9; // Hz
    let jj = solve_circuit(&jjp);
    assert!((jj.v_ripple - 20.68).abs() < 0.1, "Shapiro uV {}", jj.v_ripple);
}

#[test]
fn rram_hall_thermo_mems() {
    let rram = solve_circuit(&cp(20, 6, 6, 2.0, 0.0));
    assert!((rram.v_ripple - 100.0).abs() < 1.0);
    assert!(rram.vin.iter().any(|i| i.abs() > 0.1), "conducts");
    let hall = solve_circuit(&cp(21, 6, 3, 1.0, 0.0));
    assert!(hall.v_ripple > 10.0 && hall.v_ripple < 500.0, "VH mV {}", hall.v_ripple);
    let te = solve_circuit(&cp(22, 6, 6, 1.0, 0.0));
    assert!(te.v_ripple > 0.2 && te.v_ripple < 3.0, "ZT {}", te.v_ripple);
    let mems = solve_circuit(&cp(23, 6, 5, 10.0, 0.0));
    assert!((mems.v_ripple - 100000.0).abs() < 1.0);
    assert!((mems.gain - 0.1).abs() < 0.01, "BW kHz {}", mems.gain);
}

#[test]
fn ce_gain_follows_its_resistor_ratio() {
    let mut p = cp(3, 5, 3, 10.0, 0.0);
    p.freq = 1000.0;
    let o = solve_circuit(&p);
    // Unbypassed Re = Rc/10 caps the gain just below 10.
    assert!(o.gain < -5.0 && o.gain > -10.0, "gain {}", o.gain);
    // Output is inverted: collector lowest where the input is highest.
    let hi = (0..o.vin.len()).max_by(|&a, &b| o.vin[a].total_cmp(&o.vin[b])).unwrap();
    assert!(o.vout[hi] < o.v_avg);
}

#[test]
fn shockley_queisser_limit() {
    let o = solve_circuit(&cp(17, 3, 5, 1.0, 0.0));
    assert!((0.29..0.33).contains(&o.v_ripple), "single junction {}", o.v_ripple);
    assert!((0.38..0.46).contains(&o.p_load_w), "tandem {}", o.p_load_w);
    let mut hot = cp(17, 3, 5, 1.0, 0.0);
    hot.temp_c = 85.0;
    assert!(solve_circuit(&hot).v_ripple < o.v_ripple, "cells lose efficiency when hot");
}

#[test]
fn shapiro_steps_sit_at_multiples_of_hf_over_2e() {
    let mut p = cp(19, 6, 6, 10.0, 0.0);
    p.freq = 10.0e9;
    let o = solve_circuit(&p);
    // i_dev is V/step: a flat first step shows as many points at exactly 1.
    let on_first = o.i_dev.iter().filter(|v| (**v - 1.0).abs() < 0.01).count();
    assert!(on_first >= 4, "points on the first step: {on_first}");
}

#[test]
fn coulomb_staircase_needs_cold() {
    let mut cold = cp(18, 6, 6, 1.0, 0.0);
    cold.temp_c = -269.0;
    let c = solve_circuit(&cold);
    let mut warm = cp(18, 6, 6, 100.0, 0.0);
    warm.temp_c = 25.0;
    let w = solve_circuit(&warm);
    let dev = |o: &semiconductor::CircuitOutput| {
        o.vin.iter().zip(&o.vout).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()))
            / o.vout.last().unwrap()
    };
    assert!(dev(&c) > 0.1, "steps at 4 K: {}", dev(&c));
    assert!(dev(&w) < 0.01, "washed out at 300 K with 100 aF: {}", dev(&w));
}

#[test]
fn switching_energy_is_the_waveform_integral() {
    let o = solve_circuit(&cp(11, 8, 5, 20.0, 0.0));
    let e: f64 = (1..o.t.len())
        .map(|k| 0.5 * (o.i_dev[k] + o.i_dev[k - 1]) * (o.t[k] - o.t[k - 1]))
        .sum();
    assert!((e / o.v_ripple - 1.0).abs() < 1.0e-9);
}
