use semiconductor::{fermi_half, fermi_half_inv, simulate, solve_dd, solve_dd_grid, Input};

fn inp(device: usize, era: usize, v: f64, vc: f64) -> Input {
    Input { device, era, v_main: v, v_ctrl: vc, ..Default::default() }
}

#[test]
fn diode_equilibrium_and_rectification() {
    let eq = solve_dd(&inp(0, 3, 0.0, 0.0));
    assert!(eq.i_main.abs() < 1.0e-9, "equilibrium I={}", eq.i_main);
    let fwd = solve_dd(&inp(0, 3, 0.75, 0.0));
    let rev = solve_dd(&inp(0, 3, -5.0, 0.0));
    assert!(fwd.i_main > 1.0e-3, "fwd {}", fwd.i_main);
    assert!(rev.i_main.abs() < 1.0e-6, "rev {}", rev.i_main); // nA-level plane noise: sign not meaningful
    assert!(fwd.i_main / rev.i_main.abs() > 1.0e4);
    assert!(fwd.continuity_err < 0.05, "continuity {}", fwd.continuity_err);
}

#[test]
fn mosfet_inversion_and_on_off() {
    let on = solve_dd(&inp(6, 5, 1.0, 1.0));
    let off = solve_dd(&inp(6, 5, 1.0, 0.0));
    assert!(on.i_main > 1.0e-5, "on {}", on.i_main);
    assert!(on.i_main / off.i_main.abs().max(1.0e-15) > 100.0);
    assert!(on.inversion_charge_c_cm2 > 1.0e-8);
    // DD and compact model agree within a factor of 5 at this bias.
    let compact = simulate(&inp(6, 5, 1.0, 1.0)).current;
    let ratio = on.i_main / compact;
    assert!((0.2..5.0).contains(&ratio), "DD/compact ratio {ratio}");
}

#[test]
fn bjt_gain_and_jfet_pinchoff() {
    let bjt = solve_dd(&inp(5, 3, 5.0, 0.75));
    assert!(bjt.i_main > bjt.i_ctrl && bjt.i_ctrl > 0.0,
        "Ic {} Ib {}", bjt.i_main, bjt.i_ctrl);
    let open = solve_dd(&inp(7, 3, 5.0, 0.0));
    let pinched = solve_dd(&inp(7, 3, 5.0, -3.0));
    assert!(open.i_main > pinched.i_main.abs() * 2.0,
        "open {} pinched {}", open.i_main, pinched.i_main);
}

#[test]
fn grid_refinement_converges() {
    let coarse = solve_dd_grid(&inp(0, 3, 0.7, 0.0), 36, 18);
    let fine = solve_dd_grid(&inp(0, 3, 0.7, 0.0), 60, 30);
    let ratio = coarse.i_main / fine.i_main;
    assert!((0.5..2.0).contains(&ratio), "coarse/fine {ratio}");
}

#[test]
fn fields_are_finite_and_physical() {
    for (d, e, v, vc) in [(0,3,0.75,0.0),(5,3,5.0,0.75),(6,5,1.0,1.0),(8,4,2.0,12.0)] {
        let o = solve_dd(&inp(d, e, v, vc));
        assert!(o.psi.iter().all(|x| x.is_finite()));
        assert!(o.logn.iter().all(|x| (0.0..23.0).contains(x)));
        assert!(o.max_efield_kv_cm > 0.0);
    }
}

#[test]
fn fermi_dirac_statistics() {
    // Normalised F_1/2(0) = 0.765147..., Boltzmann limit, degenerate limit.
    assert!((fermi_half(0.0) - 0.765147).abs() < 0.002, "F(0)={}", fermi_half(0.0));
    assert!((fermi_half(-8.0) / (-8.0f64).exp() - 1.0).abs() < 0.01);
    let deg = 4.0 / (3.0 * std::f64::consts::PI.sqrt()) * 10.0f64.powf(1.5);
    assert!((fermi_half(10.0) / deg - 1.0).abs() < 0.05, "F(10)={} deg={deg}", fermi_half(10.0));
    for eta in [-6.0, -1.0, 0.0, 2.0, 5.0] {
        let back = fermi_half_inv(fermi_half(eta));
        assert!((back - eta).abs() < 0.02, "eta {eta} roundtrip {back}");
    }
    // Degenerate tunnel junction: Fermi level inside the bands.
    let tun = solve_dd(&inp(4, 3, 0.07, 0.0));
    assert!(tun.max_eta > 2.0, "tunnel max_eta {}", tun.max_eta);
}

#[test]
fn btbt_tunnel_peak_valley_and_zener() {
    // Esaki: BTBT integral peaks at low forward bias, collapses in valley.
    let peak = solve_dd(&inp(4, 3, 0.03, 0.0));
    let valley = solve_dd(&inp(4, 3, 0.3, 0.0));
    assert!(peak.btbt_current > 5.0 * valley.btbt_current.max(1.0e-12),
        "peak BTBT {} valley {}", peak.btbt_current, valley.btbt_current);
    assert!(peak.btbt_current > 1.0e-5, "peak BTBT {}", peak.btbt_current);
    // Zener reverse BTBT generation far exceeds plain diode reverse.
    let zen = solve_dd(&inp(2, 3, -6.2, 0.0));
    let dio = solve_dd(&inp(0, 3, -5.0, 0.0));
    assert!(zen.btbt_current > 1.0e-9 && zen.btbt_current > 1.0e3 * dio.btbt_current,
        "zener BTBT {}", zen.btbt_current);
    // Above ~5 V silicon breaks down by avalanche, not by tunnelling: the
    // current runs away between 6 V and 8 V with little BTBT in it.
    let broken = solve_dd(&inp(2, 3, -8.0, 0.0));
    assert!(broken.i_main < -1.0e4 * zen.i_main.abs().min(1.0e-5) && broken.converged,
        "breakdown {} vs {}", broken.i_main, zen.i_main);
    assert!(broken.btbt_current < 0.01 * broken.i_main.abs());
    assert!(dio.btbt_current < 1.0e-9, "diode BTBT {}", dio.btbt_current);
}

#[test]
fn transient_reverse_recovery_and_storage() {
    use semiconductor::solve_dd_transient;
    // Diode forward -> reverse: reverse-recovery peak and recovered charge.
    let rr = solve_dd_transient(&inp(0, 3, 0.75, 0.0), 0.75, 0.0, -5.0, 0.0);
    assert!(rr.i_initial > 1.0e-3, "I0 {}", rr.i_initial);
    assert!(rr.peak_reverse < -1.0e-3, "peak reverse {}", rr.peak_reverse);
    assert!(rr.q_recovered > 1.0e-11, "Qrr {}", rr.q_recovered);
    assert!(rr.i_final.abs() < rr.i_initial.abs() * 0.01, "Ifinal {}", rr.i_final);
    assert_eq!(rr.snapshots.len(), 8);
    // Stored minority charge decays during recovery.
    assert!(rr.q_stored[0] > *rr.q_stored.last().unwrap() * 10.0);
    // BJT base drive removal: collector current persists (storage) then falls.
    let bjt = solve_dd_transient(&inp(5, 3, 5.0, 0.75), 5.0, 0.75, 5.0, 0.0);
    assert!(bjt.i_initial > 1.0e-5, "Ic0 {}", bjt.i_initial);
    assert!(bjt.i_final.abs() < bjt.i_initial * 0.05, "Ic final {}", bjt.i_final);
    assert!(bjt.t_half > 1.0e-10 && bjt.t_half < 1.0e-7, "t_half {}", bjt.t_half);
    // MOS turn-on: drain current rises, gate displacement current flows.
    let mos = solve_dd_transient(&inp(6, 5, 1.0, 0.0), 1.0, 0.0, 1.0, 1.0);
    assert!(mos.i_final > 5.0e-5, "Id final {}", mos.i_final);
    assert!(mos.i_ctrl.iter().any(|&i| i.abs() > 1.0e-6), "gate displacement current");
}

#[test]
fn transient_external_circuit_limits_current() {
    use semiconductor::solve_dd_transient_ext;
    // Diode reverse recovery through 1 kohm: peak reverse current is
    // limited by the resistor (~5.7 mA max), unlike voltage-pinned -55 mA.
    let rr = solve_dd_transient_ext(&inp(0, 3, 0.75, 0.0), 0.75, 0.0, -5.0, 0.0, 1000.0, 0.0);
    assert!(rr.peak_reverse > -0.02, "peak reverse with R {}", rr.peak_reverse);
    assert!(rr.peak_reverse < -1.0e-4, "still recovers {}", rr.peak_reverse);
    assert!(rr.v_main_term[0] < 0.75 && rr.v_main_term[0] > 0.4,
        "terminal drop {}", rr.v_main_term[0]);
    // BJT base resistance: extraction current limited, storage extends.
    let pinned = solve_dd_transient_ext(&inp(5, 3, 5.0, 0.75), 5.0, 0.75, 5.0, 0.0, 0.0, 0.0);
    let rb = solve_dd_transient_ext(&inp(5, 3, 5.0, 0.75), 5.0, 0.75, 5.0, 0.0, 0.0, 10000.0);
    assert!(rb.t_half > pinned.t_half * 3.0,
        "storage t_half Rb {} vs pinned {}", rb.t_half, pinned.t_half);
    let ib_max = rb.i_ctrl.iter().fold(0.0f64, |a, &i| a.max(i.abs()));
    assert!(ib_max < 2.0e-4, "base extraction limited {}", ib_max);
}

#[test]
fn electrothermal_self_heating() {
    // FinFET at Vgs=Vds=1: ~140 uW with silicon's real conductivity -> a K or two,
    // mobility feedback reduces current vs isothermal solve.
    let hot = solve_dd(&inp(6, 5, 1.0, 1.0));
    assert!(hot.tj_avg_c > 25.5 && hot.tj_avg_c < 60.0, "Tj {}", hot.tj_avg_c);
    assert!(hot.tj_max_c >= hot.tj_avg_c);
    assert!(hot.temp_c.iter().all(|t| t.is_finite() && *t >= 24.0));
    // Large-area diode at mA: negligible rise.
    let diode = solve_dd(&inp(0, 3, 0.75, 0.0));
    assert!(diode.tj_avg_c < 27.0, "diode Tj {}", diode.tj_avg_c);
    assert!(diode.power_w > 0.001);
}

#[test]
fn quantum_confinement_and_nonlocal_btbt() {
    let fin = solve_dd(&inp(6, 5, 1.0, 1.0));
    assert!(fin.qshift_max_ev > 0.03 && fin.qshift_max_ev < 0.05, "dE {}", fin.qshift_max_ev);
    assert!(fin.i_main > 50e-6 && fin.i_main < 200e-6, "FinFET Id {}", fin.i_main);
    let old = solve_dd(&inp(6, 3, 5.0, 5.0));
    assert_eq!(old.qshift_max_ev, 0.0);
    let tun = solve_dd(&inp(4, 3, 0.03, 0.0));
    assert!(tun.btbt_current > 5e-6, "nonlocal BTBT {}", tun.btbt_current);
}

#[test]
fn bgn_and_tat_present() {
    let inp = |device: usize, v: f64| Input {
        device, era: 3, v_main: v, v_ctrl: 0.0, temp_c: 25.0,
        doping_scale: 0.0, geom_scale: 1.0, light: 0.0,
        stress_hours: 1.0, esd_kv: 0.0, dvdt: 0.0,
    };
    let rev = solve_dd(&inp(0, -20.0));
    assert!(rev.tat_current > 0.0, "TAT integral {}", rev.tat_current);
    assert!(rev.bgn_max_ev > 0.005, "BGN max {}", rev.bgn_max_ev);
    let tun = solve_dd(&inp(4, 0.07));
    assert!(tun.bgn_max_ev > 0.05, "tunnel BGN {}", tun.bgn_max_ev);
    let fwd = solve_dd(&inp(0, 0.75));
    assert!(fwd.tat_current < rev.tat_current, "TAT reverse-only");
}

#[test]
fn equilibrium_carries_no_current() {
    // Detailed balance: with every terminal grounded nothing may flow.
    for (d, e) in [(0, 3), (0, 6), (1, 3), (2, 3), (3, 4), (4, 3), (5, 3), (6, 3), (6, 5), (7, 3), (8, 4), (9, 3)] {
        let o = solve_dd(&inp(d, e, 0.0, 0.0));
        assert!(o.i_main.abs() < 1.0e-9, "device {d} era {e}: {} A at 0 V", o.i_main);
        assert!(o.converged, "device {d} era {e}");
    }
}

#[test]
fn blocking_devices_block_and_converge() {
    for (d, e, v) in [(8, 4, 60.0), (9, 3, 20.0), (6, 5, 1.0), (7, 3, 5.0), (0, 5, -100.0)] {
        let vc = if d == 7 { -4.0 } else { 0.0 };
        let o = solve_dd(&inp(d, e, v, vc));
        assert!(o.converged && o.i_main.abs() < 1.0e-6, "device {d}: {} A", o.i_main);
    }
}

#[test]
fn esaki_curve_has_a_peak_a_valley_and_a_diffusion_rise() {
    let i = |v: f64| {
        let o = solve_dd(&inp(4, 3, v, 0.0));
        assert!(o.converged, "tunnel diode at {v} V");
        o.i_main
    };
    let (rev, peak, valley, fwd) = (i(-0.1), i(0.05), i(0.35), i(0.9));
    assert!(rev < -peak, "no blocking direction: {rev}");
    assert!(peak > 1.0e-4 && valley >= 0.0 && peak > 100.0 * valley, "peak {peak} valley {valley}");
    assert!(fwd > peak, "forward {fwd}");
}

#[test]
fn compact_and_dd_agree_in_order_of_magnitude() {
    for (d, e, v, vc) in [(1, 3, 0.4, 0.0), (3, 4, 2.9, 0.0), (6, 3, 5.0, 3.5), (6, 4, 3.3, 2.5), (7, 3, 5.0, 0.0), (7, 3, 5.0, -1.0)] {
        let i = inp(d, e, v, vc);
        let (dd, compact) = (solve_dd(&i).i_main, simulate(&i).current);
        assert!((0.3..3.0).contains(&(dd / compact)), "device {d} era {e}: DD {dd} compact {compact}");
    }
}

#[test]
fn mesh_coordinates_match_the_domain() {
    let o = solve_dd(&inp(0, 3, 0.5, 0.0));
    assert_eq!((o.x_um.len(), o.y_um.len()), (o.nx, o.ny));
    assert!((o.x_um[o.nx - 1] - o.width_um).abs() < 1.0e-9 * o.width_um);
    assert!(o.x_um.windows(2).all(|w| w[1] > w[0]));
}
