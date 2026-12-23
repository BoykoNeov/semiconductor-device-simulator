use semiconductor::{flatten, simulate, validate, Input, N_HEADER, N_IV, N_PROFILE, N_TRAN};

fn inp(device: usize, era: usize, v: f64, vc: f64) -> Input {
    Input { device, era, v_main: v, v_ctrl: vc, ..Default::default() }
}

#[test]
fn validation_anchors_pass() {
    for (name, value, reference, tol) in validate() {
        assert!(
            (value - reference).abs() <= tol * reference.abs(),
            "{name}: {value:e} vs {reference:e}"
        );
    }
}

#[test]
fn diode_rectifies_and_breaks_down() {
    let fwd = simulate(&inp(0, 3, 0.8, 0.0)).current;
    let rev = simulate(&inp(0, 3, -5.0, 0.0)).current;
    assert!(fwd > 1.0e-3 && rev.abs() < 1.0e-8, "{fwd:e} {rev:e}");
    let bd = simulate(&inp(0, 3, -58.0, 0.0));
    assert!(bd.current < -1.0e-6 && bd.regime == 3);
}

#[test]
fn schottky_turns_on_before_pn_and_recovers_fast() {
    let sch = simulate(&inp(1, 3, 0.35, 0.0));
    let pn = simulate(&inp(0, 3, 0.35, 0.0));
    assert!(sch.current > 100.0 * pn.current);
    assert!(sch.storage_ns < pn.storage_ns);
}

#[test]
fn zener_conducts_in_reverse_at_vz() {
    let below = simulate(&inp(2, 3, -4.0, 0.0)).current.abs();
    let above = simulate(&inp(2, 3, -6.5, 0.0)).current.abs();
    assert!(above > 100.0 * below.max(1.0e-12), "{below:e} {above:e}");
}

#[test]
fn tunnel_diode_negative_resistance() {
    let peak = simulate(&inp(4, 3, 0.07, 0.0)).current;
    let valley = simulate(&inp(4, 3, 0.3, 0.0)).current;
    assert!(peak > 3.0 * valley);
    assert_eq!(simulate(&inp(4, 3, 0.2, 0.0)).regime, 6);
}

#[test]
fn led_emits_and_solar_cell_generates() {
    let led = simulate(&inp(3, 4, 3.2, 0.0));
    assert!(led.current > 0.0 && led.optical_mw > 0.0);
    assert!((430.0..480.0).contains(&led.wavelength_nm));
    let mut sun = inp(3, 5, 0.0, 0.0);
    sun.light = 1.0;
    let cell = simulate(&sun);
    assert!(cell.current < 0.0 && cell.photocurrent_a > 0.0);
}

#[test]
fn bjt_gain_saturation_and_early_effect() {
    let active = simulate(&inp(5, 3, 5.0, 0.75));
    assert!(active.gain > 30.0 && active.regime == 1);
    let sat = simulate(&inp(5, 3, 0.1, 0.85));
    assert_eq!(sat.regime, 2);
    let higher_vce = simulate(&inp(5, 3, 10.0, 0.75)).current;
    assert!(higher_vce > active.current); // Early effect
}

#[test]
fn mosfet_subthreshold_linear_saturation() {
    let off = simulate(&inp(6, 5, 1.0, 0.0));
    let on = simulate(&inp(6, 5, 1.0, 1.0));
    assert!(on.current > 1.0e4 * off.current.abs().max(1.0e-15));
    assert_eq!(off.regime, 4);
    let linear = simulate(&inp(6, 4, 0.2, 3.0));
    assert_eq!(linear.regime, 8);
    assert!(on.ft_ghz > 10.0);
}

#[test]
fn jfet_pinches_off() {
    let open = simulate(&inp(7, 3, 5.0, 0.0)).current;
    let pinched = simulate(&inp(7, 3, 5.0, -3.5)).current;
    assert!(open > 100.0 * pinched.abs().max(1.0e-15));
}

#[test]
fn igbt_gate_controls_collector() {
    let off = simulate(&inp(8, 4, 10.0, 0.0)).current;
    let on = simulate(&inp(8, 4, 10.0, 12.0)).current;
    assert!(on > 0.1 && on > 1.0e6 * off.abs().max(1.0e-15));
}

#[test]
fn scr_latches_with_gate_or_dvdt() {
    let blocking = simulate(&inp(9, 3, 20.0, 0.0));
    assert_eq!(blocking.regime, 9);
    let gated = simulate(&inp(9, 3, 20.0, 30.0));
    assert_eq!(gated.regime, 5);
    assert!(gated.current > 100.0 * blocking.current.abs().max(1.0e-12));
    let mut fast = inp(9, 3, 20.0, 0.0);
    fast.dvdt = 500.0;
    assert_eq!(simulate(&fast).regime, 5);
}

#[test]
fn failure_mechanisms_trigger() {
    // Avalanche / overvoltage.
    let ov = simulate(&inp(0, 3, -90.0, 0.0));
    assert!(ov.verdict >= 2 && ov.v_ratio > 1.0);
    // Gate oxide overstress.
    let ox = simulate(&inp(6, 5, 1.0, 4.0));
    assert!(ox.oxide_ratio > 1.0 && ox.verdict >= 2);
    // ESD pulse.
    let mut esd = inp(6, 5, 1.0, 1.0);
    esd.esd_kv = 8.0;
    assert!(simulate(&esd).esd_ratio > 1.0);
    // Self-heating raises Tj.
    let hot = simulate(&inp(8, 4, 30.0, 12.0));
    assert!(hot.tj_c > 60.0);
}

#[test]
fn eras_change_physics() {
    // SiC diode holds far more voltage than silicon, needs more forward volts.
    let si = simulate(&inp(0, 3, 0.7, 0.0));
    let sic = simulate(&inp(0, 5, 0.7, 0.0));
    assert!(sic.vbr > 5.0 * si.vbr);
    assert!(sic.current < si.current * 1.0e-6);
    // Germanium BJT leaks far more than silicon.
    let ge = simulate(&inp(5, 1, 5.0, 0.3));
    let si_bjt = simulate(&inp(5, 3, 5.0, 0.75));
    assert!(ge.leakage_a > 1.0e6 * si_bjt.leakage_a);
    // FinFET-era MOS is far faster than 1960s MOS.
    let old = simulate(&inp(6, 2, 5.0, 5.0));
    let new = simulate(&inp(6, 5, 1.0, 1.0));
    assert!(new.ft_ghz > 100.0 * old.ft_ghz.max(1.0e-6));
}

#[test]
fn everything_finite_across_space() {
    for device in 0..10 {
        for era in 0..=6 {
            for (v, vc) in [(-10.0, -2.0), (0.0, 0.0), (0.7, 0.75), (5.0, 5.0), (60.0, 15.0)] {
                let mut i = inp(device, era, v, vc);
                i.temp_c = 125.0;
                i.esd_kv = 2.0;
                i.dvdt = 100.0;
                let o = simulate(&i);
                assert!(o.current.is_finite() && o.tj_c.is_finite());
                assert!(o.ec.iter().all(|x| x.is_finite()));
                assert!(o.logn.iter().all(|x| x.is_finite()));
                assert_eq!(o.x.len(), N_PROFILE);
                assert_eq!(o.iv_v.len(), N_IV);
                assert_eq!(o.tran_t.len(), N_TRAN);
                assert_eq!(flatten(&o).len(), N_HEADER + 11 * N_PROFILE + 2 * N_IV + 3 * N_TRAN);
            }
        }
    }
}

/// Output curves must rise steadily: a dip is a false negative resistance and
/// a step is two model branches that do not meet.
#[test]
fn transistor_output_curves_are_smooth_and_monotonic() {
    for (device, vc) in [
        (5, [0.3, 0.3, 0.75, 0.75, 0.8, 0.8, 0.8]),
        (6, [20.0, 14.0, 10.0, 5.0, 3.3, 1.0, 0.9]),
        (7, [-1.0; 7]),
        (8, [10.0; 7]),
    ] {
        for era in 0..7 {
            let o = simulate(&Input { device, era, v_main: 1.0, v_ctrl: vc[era], ..Default::default() });
            for k in 2..o.iv_i.len() {
                let (a, b, c) = (o.iv_i[k - 2], o.iv_i[k - 1], o.iv_i[k]);
                assert!(c >= b * 0.999, "device {device} era {era}: current falls at {} V", o.iv_v[k]);
                if o.iv_v[k] > 0.3 * o.vbr && o.iv_v[k] < 0.7 * o.vbr {
                    assert!((c - 2.0 * b + a).abs() < 0.05 * c, "device {device} era {era}: step at {} V", o.iv_v[k]);
                }
            }
        }
    }
}

#[test]
fn no_bias_means_no_current() {
    for device in 0..10 {
        for era in 0..7 {
            let on = [0.0, 0.0, 0.0, 0.0, 0.0, 0.7, 5.0, 0.0, 10.0, 30.0][device];
            let o = simulate(&Input { device, era, v_main: 0.0, v_ctrl: on, ..Default::default() });
            // A transistor's control junction may leak a little into the output.
            let floor = 1.0e-15 + if device >= 5 { 2.0 * o.ctrl_current.abs() } else { 0.0 };
            assert!(o.current.abs() <= floor, "device {device} era {era}: {} A at 0 V", o.current);
        }
    }
}

#[test]
fn thyristor_latches_on_gate_current_and_breaks_over_near_vbr() {
    let run = |v: f64, ig: f64| simulate(&Input { device: 9, era: 3, v_main: v, v_ctrl: ig, ..Default::default() });
    assert!(run(20.0, 0.0).current < 1.0e-5);
    assert!(run(20.0, 20.0).current > 1.0);
    assert!(run(0.97 * run(1.0, 0.0).vbr, 0.0).current > 1.0);
}

#[test]
fn zener_may_regulate_but_a_rectifier_may_not_break_down() {
    let zener = simulate(&Input { device: 2, era: 3, v_main: -5.62, ..Default::default() });
    assert!(zener.current < -1.0e-3 && zener.verdict == 0);
    let diode = simulate(&Input { device: 0, era: 3, v_main: -57.0, ..Default::default() });
    assert!(diode.verdict >= 2);
}

#[test]
fn mosfet_off_current_has_a_junction_floor() {
    let off = |era, temp_c| simulate(&Input { device: 6, era, v_main: 2.0, v_ctrl: 0.0, temp_c, ..Default::default() }).current;
    // 10 um process: about a picoampere, set by generation and not by the gate.
    assert!((1.0e-14..1.0e-11).contains(&off(3, 25.0)));
    let ratio = off(3, 85.0) / off(3, 25.0);
    assert!((20.0..100.0).contains(&ratio), "generation follows ni: {ratio}");
    assert!(off(0, 25.0) < 2.0e-6);
}
