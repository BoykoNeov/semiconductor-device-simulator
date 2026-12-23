//! 2-D Poisson + drift-diffusion solver.
//!
//! Steady-state coupled system on a rectangular grid:
//!   Poisson:      div(eps grad psi) = -q(p - n + Nd - Na)
//!   Electrons:    div Jn =  q(R - G),  Jn = q mu_n n E + q Dn grad n
//!   Holes:        div Jp = -q(R - G),  Jp = q mu_p p E - q Dp grad p
//! with SRH recombination, optional photogeneration and impact ionisation.
//!
//! Discretisation: Scharfetter-Gummel exponential fitting on every edge
//! (exact for constant current/field per edge, stable across depletion
//! regions where n changes by decades per cell), Gummel iteration
//! (Poisson -> electrons -> holes) with bias ramping and damped
//! quasi-Fermi updates, direct banded inner solves. Zero crates.
//!
//! This is the research-grade layer under the compact models: the compact
//! model answers instantly everywhere; this solver shows the actual 2-D
//! potential, carrier, field and current-density distributions and
//! integrates terminal currents from the contact fluxes. Where they
//! disagree, the disagreement itself is information (geometry, high
//! injection, pinch-off shape) and the UI shows both numbers.

use crate::{params, thermal_voltage, Device, Input, Params, EPS0, Q};

pub const DD_NX: usize = 48;
pub const DD_NY: usize = 24;
pub const DD_HEADER: usize = 32;

#[derive(Clone, Debug, Default)]
pub struct DdOutput {
    pub nx: usize,
    pub ny: usize,
    pub width_um: f64,
    pub height_um: f64,
    pub psi: Vec<f64>,          // electrostatic potential, V
    pub logn: Vec<f64>,         // log10 n, cm^-3
    pub logp: Vec<f64>,         // log10 p, cm^-3
    pub efield_kv_cm: Vec<f64>, // |E|
    pub logj: Vec<f64>,         // log10 |J|, A/cm^2
    pub jx_dir: Vec<f64>,       // unit vector of J
    pub jy_dir: Vec<f64>,
    pub i_main: f64,  // A, into main terminal (anode/collector/drain)
    pub i_ctrl: f64,  // A, into control terminal (base/gate)
    pub i_other: f64, // A, into remaining terminal(s)
    pub converged: bool,
    pub residual: f64,        // max quasi-Fermi update in final iteration, V
    pub iterations: usize,    // total Gummel iterations across ramp
    pub continuity_err: f64,  // |sum terminal I| / max |terminal I|
    pub solver_v_main: f64,   // bias actually solved (may be clamped)
    pub solver_v_ctrl: f64,
    pub bias_clamped: bool,
    pub max_efield_kv_cm: f64,
    pub inversion_charge_c_cm2: f64, // MOS channel sheet charge estimate
    pub btbt_current: f64,           // A, q * integral |BTBT rate| dV (slice)
    pub max_eta: f64,                // max degeneracy eta_n/eta_p (FD depth)
    pub qshift_max_ev: f64,          // max quantum confinement shift, eV
    pub tat_current: f64,            // A, trap-assisted tunnelling integral
    pub bgn_max_ev: f64,             // max bandgap narrowing, eV
    pub temp_c: Vec<f64>,            // lattice temperature field, degC
    pub tj_max_c: f64,               // peak lattice temperature
    pub tj_avg_c: f64,               // power-weighted mean junction temp
    pub power_w: f64,                // terminal electrical power
    pub slice_width_cm: f64,         // into-page width of the 2-D slice
    pub x_um: Vec<f64>,              // node coordinates (the mesh is non-uniform)
    pub y_um: Vec<f64>,
}

struct Geom {
    nx: usize,
    ny: usize,
    hx: Vec<f64>, // cm, edge spacing between columns
    hy: Vec<f64>, // cm, edge spacing between rows
    wx: Vec<f64>, // cm, cell width per column
    wy: Vec<f64>, // cm, cell height per row
    width_um: f64,
    height_um: f64,
    net: Vec<f64>,   // Nd - Na, cm^-3
    eps_r: Vec<f64>,
    oxide: Vec<bool>,
    generation: Vec<f64>, // photogeneration G, cm^-3 s^-1 (at light=1 scaled in)
    // Contact assignment per node: -1 none, 0 main, 1 other, 2 control, 3 body
    contact: Vec<i8>,
    // Boundary values as (offset, voltage_id): psi_bc = offset + V[id],
    // fermi_bc = V[id] for ohmic contacts; gate has psi only.
    psi_bc: Vec<Option<(f64, usize)>>,
    fermi_bc: Vec<Option<usize>>,
    width_cm: f64, // into the page, for terminal current integration
    tau: f64,      // SRH lifetime, s
    device: Device,
    qshift: Vec<f64>,    // quantum confinement potential shift, V (density-gradient inspired)
    bgn: Vec<f64>,       // bandgap narrowing dEg, eV (Slotboom)
    tox_cm: f64,         // gate oxide thickness (MOS / IGBT)
    r_series: f64,       // lumped contact/bulk resistance of a two-terminal device
}

fn bernoulli(x: f64) -> f64 {
    if x.abs() < 1.0e-6 {
        1.0 - x / 2.0 + x * x / 12.0
    } else if x > 60.0 {
        x * (-x).exp()
    } else if x < -60.0 {
        -x
    } else {
        x / x.exp_m1()
    }
}


// ---------------- Fermi-Dirac statistics ----------------
// Normalised Fermi-Dirac integral of order 1/2:
//   F(eta) = (2/sqrt(pi)) * integral_0^inf sqrt(x)/(1+exp(x-eta)) dx
// Boltzmann limit F -> exp(eta); degenerate limit F -> (4/(3 sqrt(pi))) eta^3/2.
// Carrier densities: n = Nc F(eta_n), p = Nv F(eta_p) with
//   eta_n = (psi - phin)/Vt + ln(ni/Nc)
//   eta_p = (phip - psi)/Vt + ln(ni/Nv)
// which reduce exactly to the Boltzmann forms when eta << 0.
const FERMI_ETA_MIN: f64 = -12.0;
const FERMI_ETA_MAX: f64 = 14.0;
const FERMI_STEP: f64 = 0.01;

fn fermi_table() -> &'static [f64] {
    static TABLE: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let count = ((FERMI_ETA_MAX - FERMI_ETA_MIN) / FERMI_STEP) as usize + 1;
        let mut table = Vec::with_capacity(count);
        for i in 0..count {
            let eta = FERMI_ETA_MIN + i as f64 * FERMI_STEP;
            // x = t^2 substitution: F = (4/sqrt(pi)) int t^2/(1+exp(t^2-eta)) dt
            let t_max = (eta.max(0.0) + 50.0).sqrt();
            let n = 320usize;
            let h = t_max / n as f64;
            let mut sum = 0.0;
            for k in 0..=n {
                let t = k as f64 * h;
                let arg = t * t - eta;
                let f = if arg > 60.0 {
                    0.0
                } else {
                    t * t / (1.0 + arg.exp())
                };
                let w = if k == 0 || k == n {
                    1.0
                } else if k % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                sum += w * f;
            }
            table.push(4.0 / std::f64::consts::PI.sqrt() * sum * h / 3.0);
        }
        table
    })
}

pub fn fermi_half(eta: f64) -> f64 {
    if eta < FERMI_ETA_MIN {
        let e = eta.exp();
        return e - e * e / 2.8284271247461903 + e * e * e / 5.196152422706632;
    }
    if eta > FERMI_ETA_MAX {
        let c = 4.0 / (3.0 * std::f64::consts::PI.sqrt());
        let pi = std::f64::consts::PI;
        return c * eta.powf(1.5)
            * (1.0 + pi * pi / (8.0 * eta * eta)
                + 7.0 * pi.powi(4) / (640.0 * eta.powi(4)));
    }
    let table = fermi_table();
    let pos = (eta - FERMI_ETA_MIN) / FERMI_STEP;
    let i = (pos.floor() as usize).min(table.len() - 2);
    let frac = pos - i as f64;
    table[i] * (1.0 - frac) + table[i + 1] * frac
}

pub fn fermi_half_deriv(eta: f64) -> f64 {
    let h = 0.02;
    (fermi_half(eta + h) - fermi_half(eta - h)) / (2.0 * h)
}

/// Inverse: eta such that F(eta) = u (= n/Nc or p/Nv).
pub fn fermi_half_inv(u: f64) -> f64 {
    let u = u.max(1.0e-280);
    if u < 1.0e-4 {
        // Joyce-Dixon first correction.
        return u.ln() + u / 2.8284271247461903;
    }
    // Newton from a Joyce-Dixon / degenerate blended guess.
    let mut eta = if u < 1.0 {
        u.ln() + u / 2.8284271247461903
    } else {
        (u * 3.0 * std::f64::consts::PI.sqrt() / 4.0).powf(2.0 / 3.0)
    };
    for _ in 0..16 {
        let f = fermi_half(eta) - u;
        let d = fermi_half_deriv(eta).max(1.0e-12);
        let step = (f / d).clamp(-2.0, 2.0);
        eta -= step;
        if step.abs() < 1.0e-10 {
            break;
        }
    }
    eta
}

/// ln gamma where gamma = F(eta)/exp(eta): n = ni exp((psi_eff-phin)/Vt)
/// with psi_eff = psi + Vt ln gamma_n. Using psi_eff in the SG edge
/// formula makes Jn vanish exactly at constant phin even when degenerate
/// (plain Boltzmann SG would drive spurious equilibrium currents). It also
/// carries the generalised Einstein relation, so the prefactor stays Vt.
fn ln_gamma(eta: f64) -> f64 {
    if eta < FERMI_ETA_MIN {
        // Same series as fermi_half: any mismatch between the two shows up
        // as a spurious current in equilibrium.
        let e = eta.exp();
        (-e / 2.8284271247461903 + e * e / 5.196152422706632).ln_1p()
    } else {
        fermi_half(eta).ln() - eta
    }
}

/// Slotboom-de Graaff bandgap narrowing (eV) for net doping `net`, split
/// equally between the band edges.
fn bandgap_narrowing(net: f64) -> f64 {
    let l = (net.abs().max(1.0) / 1.0e17).ln();
    (0.009 * (l + (l * l + 0.5).sqrt())).clamp(0.0, 0.12)
}

/// Ohmic-contact potential offset with Fermi-Dirac statistics: solve
/// charge neutrality n(psi) - p(psi) = Nnet at phin = phip = 0.
fn contact_psi_offset(net: f64, ni: f64, vt: f64, nc: f64, nv: f64) -> f64 {
    let half_bgn = 0.5 * bandgap_narrowing(net) / vt;
    let ln_ni_nc = (ni / nc).ln() + half_bgn;
    let ln_ni_nv = (ni / nv).ln() + half_bgn;
    let f = |offset: f64| {
        nc * fermi_half(offset / vt + ln_ni_nc)
            - nv * fermi_half(-offset / vt + ln_ni_nv)
            - net
    };
    let (mut lo, mut hi) = (-3.0f64, 3.0f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 { hi = mid; } else { lo = mid; }
    }
    0.5 * (lo + hi)
}

fn build_geom(input: &Input, p: &Params, nx: usize, ny: usize, t_k: f64) -> Geom {
    let device = Device::from_id(input.device);
    let vt = thermal_voltage(t_k);
    let ni = p.mat.ni(t_k);
    let nc = p.mat.nc(t_k);
    let nv = p.mat.nv(t_k);
    // Gate work-function offset that puts the long-channel threshold at the
    // era's Vth (what a threshold implant / metal gate does in practice).
    let gate_offset = |na: f64, quantum: f64| {
        let phi_f = vt * (na / ni).ln();
        let q_dep = (2.0 * p.mat.eps_r * EPS0 * Q * na * 2.0 * phi_f).sqrt();
        let cox = 3.9 * EPS0 / (crate::tox_nm(device, p) * 1.0e-7);
        phi_f + q_dep / cox + quantum - crate::vth_at(device, p, t_k)
    };
    let w_nm = [0.0, 0.0, 0.0, 0.0, 10.0, 7.0, 5.0][input.era.min(6)];
    let de_ev = if input.era >= 4 { 0.376 / (0.19 * w_nm * w_nm) } else { 0.0 }; // h^2/(8 m0 (1nm)^2)=0.376 eV
    let (w_um, h_um) = match device {
        Device::Mosfet => {
            let w = (6.0 * p.era.feature_um).clamp(0.3, 6.0);
            (w, w / 2.0)
        }
        Device::Bjt | Device::Jfet => (6.0, 3.0),
        Device::Igbt | Device::Scr => {
            // The light base/drift region must hold the solver's 80 V
            // without punching through to the opposite junction.
            let (n_light, frac) = if device == Device::Igbt { (p.nd.max(1.0e14), 0.44) } else { (p.nd.max(1.0e15), 0.25) };
            let w_dep = (2.0 * p.mat.eps_r * EPS0 * 80.0 / (Q * n_light)).sqrt() * 1.0e4;
            let w = (1.4 * w_dep / frac).clamp(6.0, 150.0);
            (w, (w / 2.0).min(6.0))
        }
        _ => {
            let (w_dep, _) = crate::depletion(p, t_k, 0.0);
            // Always ~14 depletion widths, so a 7 nm tunnel junction is
            // resolved as well as a 1 um power junction.
            let w = (14.0 * w_dep * 1.0e4).clamp(0.08, 24.0);
            (w, w / 2.0)
        }
    };
    let n = nx * ny;
    // Coordinate fractions. MOS/IGBT rows stretch toward the surface so
    // the first (oxide) interval is ~era gate-oxide thickness scale,
    // not domain_height/ny.
    // x-stretching concentrates columns at the junction(s) so depletion
    // fields (and BTBT rates) are resolved; MOS keeps uniform x.
    let stretch_x: f64 = match device {
        Device::Mosfet => 0.0,
        Device::PnDiode | Device::Schottky | Device::Zener | Device::LedSolar
        | Device::Tunnel => 1.6,
        _ => 1.1,
    };
    let xs: Vec<f64> = (0..nx)
        .map(|i| {
            let t = i as f64 / (nx - 1) as f64;
            if stretch_x > 0.0 {
                0.5 + 0.5 * ((2.0 * t - 1.0) * stretch_x.tanh()).atanh() / stretch_x
            } else {
                t
            }
        })
        .collect();
    let stretch_y = matches!(device, Device::Mosfet | Device::Igbt);
    let ys: Vec<f64> = (0..ny)
        .map(|i| {
            let t = i as f64 / (ny - 1) as f64;
            if stretch_y {
                let k = 3.0f64;
                ((k * t).exp() - 1.0) / (k.exp() - 1.0)
            } else {
                t
            }
        })
        .collect();
    let hx: Vec<f64> = (0..nx - 1)
        .map(|i| (xs[i + 1] - xs[i]) * w_um * 1.0e-4)
        .collect();
    let hy: Vec<f64> = (0..ny - 1)
        .map(|i| (ys[i + 1] - ys[i]) * h_um * 1.0e-4)
        .collect();
    let cell = |h: &[f64], i: usize| -> f64 {
        // Boundary nodes own half a cell, so the cells tile the domain.
        let left = if i == 0 { 0.0 } else { h[i - 1] };
        let right = if i >= h.len() { 0.0 } else { h[i] };
        0.5 * (left + right)
    };
    let wx: Vec<f64> = (0..nx).map(|i| cell(&hx, i)).collect();
    let wy: Vec<f64> = (0..ny).map(|i| cell(&hy, i)).collect();
    let mut g = Geom {
        nx,
        ny,
        hx,
        hy,
        wx,
        wy,
        width_um: w_um,
        height_um: h_um,
        net: vec![0.0; n],
        eps_r: vec![p.mat.eps_r; n],
        oxide: vec![false; n],
        generation: vec![0.0; n],
        contact: vec![-1; n],
        psi_bc: vec![None; n],
        fermi_bc: vec![None; n],
        width_cm: 1.0e-3,
        tau: 1.0e-7,
        device,
        qshift: vec![0.0; n],
        bgn: vec![0.0; n],
        tox_cm: crate::tox_nm(device, &p) * 1.0e-7,
        r_series: if device.is_diode_like() { p.rs } else { 0.0 },
    };
    let idx = |x: usize, y: usize| y * nx + x;
    let set_contact = |g: &mut Geom, x: usize, y: usize, id: i8, volt_id: usize, ohmic: bool| {
        let i = idx(x, y);
        g.contact[i] = id;
        let offset = if ohmic {
            contact_psi_offset(g.net[i], ni, vt, nc, nv)
        } else {
            0.0
        };
        g.psi_bc[i] = Some((offset, volt_id));
        if ohmic {
            g.fermi_bc[i] = Some(volt_id);
        }
    };
    // Voltage ids: 0 = main bias, 1 = control bias, 2 = zero.
    match device {
        Device::PnDiode | Device::Zener | Device::LedSolar | Device::Tunnel => {
            g.tau = if device == Device::LedSolar { 1.0e-8 } else { 5.0e-8 };
            for y in 0..ny {
                for x in 0..nx {
                    let u = xs[x];
                    let s = 0.5 + 0.5 * ((u - 0.5) / 0.015).tanh();
                    g.net[idx(x, y)] = p.nd * s - p.na * (1.0 - s);
                    if device == Device::LedSolar && (0.35..0.65).contains(&u) {
                        g.generation[idx(x, y)] = input.light.clamp(0.0, 2.0) * 1.0e21;
                    }
                }
            }
            for y in 0..ny {
                set_contact(&mut g, 0, y, 0, 0, true); // anode at V
                set_contact(&mut g, nx - 1, y, 1, 2, true); // cathode at 0
            }
            g.width_cm = p.area_cm2 / (h_um * 1.0e-4); // same area as the compact model
        }
        Device::Schottky => {
            g.tau = 5.0e-8;
            for y in 0..ny {
                for x in 0..nx {
                    let u = xs[x];
                    g.net[idx(x, y)] = if u > 0.8 { p.nd * 50.0 } else { p.nd };
                }
            }
            for y in 0..ny {
                // Metal contact: psi pinned by barrier height, Fermi at V.
                let i = idx(0, y);
                g.contact[i] = 0;
                // n(metal) = Nc exp(-phi_B / Vt) at the interface.
                g.psi_bc[i] = Some((vt * (nc / ni).ln() - p.barrier_ev - 0.5 * bandgap_narrowing(p.nd), 0));
                g.fermi_bc[i] = Some(0);
                set_contact(&mut g, nx - 1, y, 1, 2, true);
            }
            g.width_cm = p.area_cm2 / (h_um * 1.0e-4); // same area as the compact model
        }
        Device::Bjt => {
            g.tau = 5.0e-7;
            for y in 0..ny {
                for x in 0..nx {
                    let u = xs[x];
                    g.net[idx(x, y)] = if u < 0.35 {
                        (p.nd * 200.0).clamp(1.0e20, 2.0e20) // emitter N++
                    } else if (0.39..0.47).contains(&u) && ys[y] < 0.08 {
                        // P+ extrinsic base: an ohmic contact straight onto
                        // the active base would collect the electrons.
                        -(p.na * 200.0).clamp(5.0e19, 1.0e20)
                    } else if u < 0.50 {
                        -p.na // base P
                    } else {
                        p.nd // collector N
                    };
                }
            }
            for y in 0..ny {
                set_contact(&mut g, 0, y, 1, 2, true); // emitter 0
                set_contact(&mut g, nx - 1, y, 0, 0, true); // collector Vce
            }
            for x in 0..nx {
                let u = xs[x];
                if (0.40..0.46).contains(&u) {
                    set_contact(&mut g, x, 0, 2, 1, true); // base Vbe (top)
                }
            }
            g.width_cm = (p.area_cm2 / (h_um * 1.0e-4)).min(1.0);
        }
        Device::Mosfet => {
            g.tau = 1.0e-7;
            let tox_rows = 1usize;
            for y in 0..ny {
                for x in 0..nx {
                    let u = xs[x];
                    let v = ys[y];
                    let i = idx(x, y);
                    if y < tox_rows && (0.25..0.75).contains(&u) {
                        g.oxide[i] = true;
                        g.eps_r[i] = 3.9;
                        g.net[i] = 0.0;
                    } else if v < 0.38 && !(0.25..=0.75).contains(&u) {
                        g.net[i] = p.nd; // source/drain N+
                    } else {
                        g.net[i] = -p.na; // P body
                    }
                }
            }
            for x in 0..nx {
                let u = xs[x];
                if u < 0.25 {
                    set_contact(&mut g, x, 0, 1, 2, true); // source 0
                } else if u > 0.75 {
                    set_contact(&mut g, x, 0, 0, 0, true); // drain Vds
                } else {
                    // Gate electrode on top of oxide: psi only, no carriers.
                    let i = idx(x, 0);
                    g.contact[i] = 2;
                    g.psi_bc[i] = Some((gate_offset(p.na, de_ev), 1));
                }
                set_contact(&mut g, x, ny - 1, 3, 2, true); // body 0
            }
            // Same W/L = 2 as the compact model; the drawn gate is half the
            // domain.
            g.width_cm = w_um * 1.0e-4 * input.geom_scale.clamp(0.05, 50.0);
        }
        Device::Jfet => {
            g.tau = 1.0e-7;
            let n_chan = 1.0e16 * 10f64.powf(input.doping_scale) * p.era.doping_mult;
            for y in 0..ny {
                for x in 0..nx {
                    let u = xs[x];
                    let v = ys[y];
                    g.net[idx(x, y)] = if (0.3..0.7).contains(&u) && !(0.3..=0.7).contains(&v) {
                        -p.na * 10.0 // P gates
                    } else {
                        n_chan
                    };
                }
            }
            for y in 0..ny {
                set_contact(&mut g, 0, y, 1, 2, true);
                set_contact(&mut g, nx - 1, y, 0, 0, true);
            }
            for x in 0..nx {
                let u = xs[x];
                if (0.34..0.66).contains(&u) {
                    set_contact(&mut g, x, 0, 2, 1, true);
                    set_contact(&mut g, x, ny - 1, 2, 1, true);
                }
            }
            // ~60 um wide: the size that carries the compact model's Idss.
            g.width_cm = 6.0e-3 * input.geom_scale.clamp(0.05, 50.0);
        }
        Device::Igbt => {
            // Lateral IGBT: N+ emitter / P body / N- drift / P+ collector,
            // gate over the P body. MOS channel feeds electrons into the
            // drift region; P+ collector injects holes (conductivity
            // modulation) — both carrier types in the drift region.
            g.tau = 2.0e-7;
            for y in 0..ny {
                for x in 0..nx {
                    let u = xs[x];
                    let v = ys[y];
                    let i = idx(x, y);
                    if y < 1 && (0.12..0.42).contains(&u) {
                        g.oxide[i] = true;
                        g.eps_r[i] = 3.9;
                    } else if u < 0.16 && v < 0.35 {
                        g.net[i] = 1.0e19; // N+ emitter
                    } else if u < 0.38 {
                        g.net[i] = -(1.0e16 * p.era.doping_mult); // P body
                    } else if u < 0.82 {
                        g.net[i] = p.nd.max(1.0e14); // N- drift
                    } else {
                        g.net[i] = -p.na; // P+ collector
                    }
                }
            }
            for y in 0..ny {
                set_contact(&mut g, 0, y, 1, 2, true); // emitter/body 0
                set_contact(&mut g, nx - 1, y, 0, 0, true); // collector Vce
            }
            for x in 0..nx {
                let u = xs[x];
                if u < 0.12 {
                    set_contact(&mut g, x, 0, 1, 2, true);
                } else if (0.12..0.42).contains(&u) {
                    let i = idx(x, 0);
                    g.contact[i] = 2;
                    g.psi_bc[i] = Some((gate_offset(1.0e16 * p.era.doping_mult, de_ev), 1));
                }
            }
            g.width_cm = (p.area_cm2 / (h_um * 1.0e-4)).min(0.1); // slice
        }
        Device::Scr => {
            g.tau = 2.0e-7;
            for y in 0..ny {
                for x in 0..nx {
                    let u = xs[x];
                    g.net[idx(x, y)] = match u {
                        u if u < 0.25 => -p.na,
                        u if u < 0.5 => p.nd.max(1.0e15),
                        u if u < 0.75 => -p.na,
                        _ => (p.nd * 100.0).min(1.0e19),
                    };
                }
            }
            for y in 0..ny {
                set_contact(&mut g, 0, y, 0, 0, true); // anode Vak
                set_contact(&mut g, nx - 1, y, 1, 2, true); // cathode 0
            }
            for x in 0..nx {
                let u = xs[x];
                if (0.54..0.72).contains(&u) {
                    set_contact(&mut g, x, 0, 2, 1, true); // P-gate
                }
            }
            g.width_cm = (p.area_cm2 / (h_um * 1.0e-4)).min(1.0); // slice
        }
    }
    // Quantum confinement: infinite-well ground-state shift
    // dE = h^2/(8 m* W^2), m*=0.19 m0, W = fin/sheet thickness by era.
    // Applied near the gate surface in the channel, decaying with depth
    // (density-gradient-inspired; pushes inversion charge off the oxide).
    if matches!(device, Device::Mosfet | Device::Igbt) && input.era >= 4 {
        for y in 0..ny {
            for x in 0..nx {
                let u = xs[x];
                if (0.2..0.8).contains(&u) && !g.oxide[idx(x, y)] {
                    // Row 1 is the oxide interface.
                    let depth_nm = (ys[y] - ys[1.min(y)]) * h_um * 1000.0;
                    g.qshift[idx(x, y)] = de_ev * (-depth_nm / (0.5 * w_nm)).exp();
                }
            }
        }
    }
    // Bandgap narrowing (Slotboom-de Graaff): heavy doping shrinks Eg,
    // raising ni_eff^2 by exp(dEg/Vt); split half/half between bands.
    for i in 0..nx * ny {
        if !g.oxide[i] {
            g.bgn[i] = bandgap_narrowing(g.net[i]);
        }
    }
    g
}

/// Generation and tunnelling-recombination rates, cm^-3 s^-1, all >= 0.
/// Electrons and holes differ because tunnelling separates them in space.
struct Rates {
    gen_n: Vec<f64>,
    gen_p: Vec<f64>,
    sink_n: Vec<f64>,
    sink_p: Vec<f64>,
}

impl Rates {
    fn average(&mut self, old: &Rates) {
        for (a, b) in [
            (&mut self.gen_n, &old.gen_n),
            (&mut self.gen_p, &old.gen_p),
            (&mut self.sink_n, &old.sink_n),
            (&mut self.sink_p, &old.sink_p),
        ] {
            a.iter_mut().zip(b).for_each(|(a, b)| *a = 0.5 * (*a + *b));
        }
    }
}

struct Solver {
    g: Geom,
    vt: f64,
    ni: f64,
    psi: Vec<f64>,
    phin: Vec<f64>,
    phip: Vec<f64>,
    n: Vec<f64>,
    p: Vec<f64>,
    mu_n: Vec<f64>,
    mu_p: Vec<f64>,
    vsat: f64,
    ecrit: f64,
    nc: f64,
    nv: f64,
    ln_ni_nc: f64,
    ln_ni_nv: f64,
    eta_n: Vec<f64>,
    eta_p: Vec<f64>,
    pe_n: Vec<f64>, // effective band potentials for the SG edges, V
    pe_p: Vec<f64>,
    btbt_a: f64,
    btbt_b: f64,
    btbt_scale: f64, // ramped 0->1 with bias steps (continuation)
    eg_ev: f64,
    dt_inv: f64,     // 1/dt for transient backward Euler, 0 = steady
    n_prev: Vec<f64>,
    p_prev: Vec<f64>,
}

impl Solver {
    fn idx(&self, x: usize, y: usize) -> usize {
        y * self.g.nx + x
    }
    fn refresh_carriers(&mut self) {
        for i in 0..self.psi.len() {
            if self.g.oxide[i] {
                self.n[i] = 0.0;
                self.p[i] = 0.0;
            } else {
                // Band edges move with confinement (up) and narrowing (in).
                let un = self.psi[i] - self.g.qshift[i] + 0.5 * self.g.bgn[i];
                let up = self.psi[i] + 0.5 * self.g.qshift[i] - 0.5 * self.g.bgn[i];
                self.eta_n[i] = (un - self.phin[i]) / self.vt + self.ln_ni_nc;
                self.eta_p[i] = (self.phip[i] - up) / self.vt + self.ln_ni_nv;
                self.pe_n[i] = un + self.vt * ln_gamma(self.eta_n[i]);
                self.pe_p[i] = up - self.vt * ln_gamma(self.eta_p[i]);
                self.n[i] = (self.nc * fermi_half(self.eta_n[i])).clamp(0.0, 1.0e23);
                self.p[i] = (self.nv * fermi_half(self.eta_p[i])).clamp(0.0, 1.0e23);
            }
        }
    }
    fn apply_bc(&mut self, volts: [f64; 3]) {
        for i in 0..self.psi.len() {
            if let Some((offset, vid)) = self.g.psi_bc[i] {
                self.psi[i] = offset + volts[vid];
            }
            if let Some(vid) = self.g.fermi_bc[i] {
                self.phin[i] = volts[vid];
                self.phip[i] = volts[vid];
            }
        }
        self.refresh_carriers();
    }
    fn neighbors(&self, x: usize, y: usize) -> [(Option<usize>, f64, f64); 4] {
        // (neighbor index, edge spacing, cell width in that direction)
        let (nx, ny) = (self.g.nx, self.g.ny);
        [
            (
                if x + 1 < nx { Some(self.idx(x + 1, y)) } else { None },
                self.g.hx[x.min(nx - 2)],
                self.g.wx[x],
            ),
            (
                if x > 0 { Some(self.idx(x - 1, y)) } else { None },
                self.g.hx[x.saturating_sub(1)],
                self.g.wx[x],
            ),
            (
                if y + 1 < ny { Some(self.idx(x, y + 1)) } else { None },
                self.g.hy[y.min(ny - 2)],
                self.g.wy[y],
            ),
            (
                if y > 0 { Some(self.idx(x, y - 1)) } else { None },
                self.g.hy[y.saturating_sub(1)],
                self.g.wy[y],
            ),
        ]
    }
    fn oid(&self, x: usize, y: usize) -> usize {
        // Unknown ordering with bandwidth = ny (y fastest).
        x * self.g.ny + y
    }
    /// Banded Gaussian elimination. a[i][k] = coeff of unknown i+k-bw.
    fn band_solve(mut a: Vec<f64>, mut b: Vec<f64>, bw: usize) -> Vec<f64> {
        // Flat band storage: a[row * stride + (col - row + bw)]
        let n = b.len();
        let stride = 2 * bw + 1;
        for i in 0..n {
            let r_max = (i + bw + 1).min(n);
            let len = r_max - i - 1;
            let (head, tail) = a.split_at_mut((i + 1) * stride);
            let row_i = &mut head[i * stride..];
            if row_i[bw].abs() < 1.0e-300 {
                row_i[bw] = 1.0e-300_f64.copysign(row_i[bw]);
            }
            let pivot = row_i[bw];
            let upper = &row_i[bw + 1..bw + 1 + len];
            for d in 1..=len {
                let row_r = &mut tail[(d - 1) * stride..d * stride];
                let factor = row_r[bw - d] / pivot;
                if factor == 0.0 {
                    continue;
                }
                for (t, u) in row_r[bw - d + 1..bw - d + 1 + len].iter_mut().zip(upper) {
                    *t -= factor * u;
                }
                b[i + d] -= factor * b[i];
            }
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = b[i];
            let c_max = (i + bw + 1).min(n);
            for c in i + 1..c_max {
                sum -= a[i * stride + c - i + bw] * x[c];
            }
            x[i] = sum / a[i * stride + bw];
        }
        x
    }
    fn new_band(&self) -> (Vec<f64>, Vec<f64>, usize) {
        let bw = self.g.ny;
        (
            vec![0.0; self.psi.len() * (2 * bw + 1)],
            vec![0.0; self.psi.len()],
            bw,
        )
    }
    /// Permittivity over distance for an edge (F/cm^2). An oxide edge uses
    /// the real gate-oxide thickness rather than the mesh spacing, so Cox is
    /// right whatever the grid.
    fn edge_permittance(&self, i: usize, j: usize, h: f64) -> f64 {
        if self.g.oxide[i] != self.g.oxide[j] {
            3.9 * EPS0 / self.g.tox_cm
        } else {
            2.0 * self.g.eps_r[i] * self.g.eps_r[j] / (self.g.eps_r[i] + self.g.eps_r[j]) * EPS0 / h
        }
    }
    /// Nonlinear Poisson solve (Newton, direct band solve per step).
    /// n/p are functions of psi with quasi-Fermi levels frozen.
    fn solve_poisson(&mut self) -> f64 {
        let mut max_delta = 0.0f64;
        for _ in 0..40 {
            self.refresh_carriers();
            let (mut a, mut rhs, bw) = self.new_band();
            for y in 0..self.g.ny {
                for x in 0..self.g.nx {
                    let i = self.idx(x, y);
                    let row = self.oid(x, y);
                    if self.g.psi_bc[i].is_some() {
                        a[row * (2 * bw + 1) + bw] = 1.0;
                        rhs[row] = 0.0;
                        continue;
                    }
                    let mut f = Q * (self.p[i] - self.n[i] + self.g.net[i]);
                    let mut diag = if self.g.oxide[i] {
                        0.0
                    } else {
                        -Q / self.vt
                            * (self.nc * fermi_half_deriv(self.eta_n[i])
                                + self.nv * fermi_half_deriv(self.eta_p[i]))
                    };
                    for (nb, h, w) in self.neighbors(x, y) {
                        if let Some(j) = nb {
                            let c = self.edge_permittance(i, j, h) / w;
                            f += c * (self.psi[j] - self.psi[i]);
                            diag -= c;
                            let (nx_, ny_) = (j % self.g.nx, j / self.g.nx);
                            let col = self.oid(nx_, ny_);
                            a[row * (2 * bw + 1) + col - row + bw] += c;
                        }
                    }
                    a[row * (2 * bw + 1) + bw] += diag;
                    rhs[row] = -f;
                }
            }
            let delta = Self::band_solve(a, rhs, bw);
            max_delta = 0.0;
            // Damped Newton: cap the largest potential step.
            let raw_max = delta.iter().fold(0.0f64, |m, d| m.max(d.abs()));
            let scale = if raw_max > 1.0 { 1.0 / raw_max } else { 1.0 };
            for y in 0..self.g.ny {
                for x in 0..self.g.nx {
                    let i = self.idx(x, y);
                    if self.g.psi_bc[i].is_none() {
                        let d = scale * delta[self.oid(x, y)];
                        self.psi[i] = (self.psi[i] + d).clamp(-120.0, 120.0);
                        max_delta = max_delta.max(d.abs());
                    }
                }
            }
            if max_delta < 3.0e-6 {
                break;
            }
        }
        self.refresh_carriers();
        max_delta
    }
    /// FD mass-action factor: equilibrium np = ni^2 * gamma_n * gamma_p
    /// with gamma = F(eta)/exp(eta) (1 in Boltzmann limit, <1 degenerate).
    fn gamma_np(&self, i: usize) -> f64 {
        // BGN: ni_eff^2 = ni^2 exp(dEg/Vt) in heavily doped regions.
        (self.g.bgn[i] / self.vt + ln_gamma(self.eta_n[i]) + ln_gamma(self.eta_p[i])).exp()
    }
    /// Semiconductor field components at a node (V/cm), averaged over the
    /// adjoining edges; the much larger oxide field is left out.
    fn semi_field(&self, x: usize, y: usize) -> (f64, f64) {
        let i = self.idx(x, y);
        let nb = self.neighbors(x, y);
        let axis = |fwd: usize| {
            let (mut sum, mut count) = (0.0, 0.0);
            for (k, sign) in [(fwd, 1.0), (fwd + 1, -1.0)] {
                if let (Some(j), h, _) = nb[k] {
                    if !self.g.oxide[j] {
                        sum += sign * (self.psi[i] - self.psi[j]) / h;
                        count += 1.0;
                    }
                }
            }
            if count > 0.0 { sum / count } else { 0.0 }
        };
        (axis(0), axis(2))
    }
    /// Node-centred electron and hole current densities (A/cm^2).
    fn node_currents(&self, x: usize, y: usize) -> [(f64, f64); 2] {
        let i = self.idx(x, y);
        let nb = self.neighbors(x, y);
        let axis = |fwd: usize| {
            let (mut jn, mut jp) = (0.0, 0.0);
            for (k, sign) in [(fwd, 0.5), (fwd + 1, -0.5)] {
                if let (Some(j), h, _) = nb[k] {
                    let (a, b) = self.edge_current(i, j, h);
                    jn += sign * a;
                    jp += sign * b;
                }
            }
            (jn, jp)
        };
        let ((nx, px), (ny, py)) = (axis(0), axis(2));
        [(nx, ny), (px, py)]
    }
    /// Impact ionisation (cm^-3 s^-1), van Overstraeten-de Man coefficients
    /// scaled from silicon by critical field. Driven by the actual current
    /// and the field component along it, so it vanishes in equilibrium and
    /// ignores the confining field of an inversion layer.
    fn impact_rate(&self, x: usize, y: usize) -> f64 {
        let (ex, ey) = self.semi_field(x, y);
        let s = self.ecrit / 3.0e5;
        if ex.hypot(ey) < 1.5e5 * s {
            return 0.0;
        }
        let js = self.node_currents(x, y);
        let mut gen = 0.0;
        let i = self.idx(x, y);
        let coeffs = [(self.n[i], 7.03e5, 1.231e6), (self.p[i], 1.582e6, 2.036e6)];
        for ((jx, jy), (c, a, b)) in js.into_iter().zip(coeffs) {
            let j = jx.hypot(jy);
            // Only current along the field heats carriers; diffusion up the
            // barrier of a forward junction cools them.
            // (Net current lost in the round-off of drift minus diffusion is none.)
            let e_par = if j > 1.0e-9 * Q * c * self.vsat { (ex * jx + ey * jy) / j } else { 0.0 };
            if e_par > 1.0e5 * s {
                gen += a * s * (-b * s / e_par).exp() * j / Q;
            }
        }
        gen.min(1.0e27)
    }
    /// Kane/Hurkx band-to-band rate at field `e` before occupancy.
    fn kane(&self, i: usize, e: f64) -> f64 {
        if e <= 3.0e5 {
            return 0.0;
        }
        // Bandgap narrowing lowers the barrier.
        let b = self.btbt_b * (1.0 - self.g.bgn[i] / self.eg_ev.max(0.1)).max(0.5).powf(1.5);
        self.btbt_scale * (self.btbt_a * e.powf(2.5) * (-b / e).exp()).min(1.0e28)
    }
    /// Band-to-band tunnelling pairs along a row of a two-terminal junction.
    /// An electron leaves the valence band where the mid-gap has fallen by
    /// Eg/2 and enters the conduction band at the same energy on the n side,
    /// so the hole and electron appear a tunnelling length apart. The rate is
    /// weighted by f_v - f_c at that energy: zero in equilibrium, generation
    /// in reverse bias (Zener), recombination in forward bias (Esaki), and
    /// nothing once the bands uncross - peak and valley need no fitted window.
    /// Integrated over energy with interpolated turning points, so it does not
    /// depend on nodes happening to fall inside a narrow overlap window.
    /// Calls `f(n-side node, p-side node, pairs per cm^2 s)`; each turning
    /// point's share goes to its two bracketing nodes.
    fn tunnel_row(&self, y: usize, mut f: impl FnMut(usize, usize, f64)) {
        const LEVELS: usize = 48;
        let nx = self.g.nx;
        let psi = &self.psi[y * nx..(y + 1) * nx];
        let (left, right) = (psi[0], psi[nx - 1]);
        let gap = self.eg_ev - self.g.bgn[y * nx].max(self.g.bgn[y * nx + nx - 1]);
        let window = (right - left).abs() - gap;
        if window <= 0.0 {
            return;
        }
        let sign = (right - left).signum();
        let p_end = left.min(right);
        // Crossing of a psi level: (left node, fraction, distance from x = 0).
        let cross = |level: f64| {
            let (mut k, mut x0) = (0, 0.0);
            while k + 2 < nx && (psi[k + 1] - level) * sign < 0.0 {
                x0 += self.g.hx[k];
                k += 1;
            }
            let t = ((level - psi[k]) / (psi[k + 1] - psi[k])).clamp(0.0, 1.0);
            (k, if t.is_nan() { 0.5 } else { t }, x0)
        };
        let lerp = |v: &[f64], k: usize, t: f64| v[y * nx + k] * (1.0 - t) + v[y * nx + k + 1] * t;
        let de = window / LEVELS as f64;
        for l in 0..LEVELS {
            let low = p_end + (l as f64 + 0.5) * de;
            let ((kp, tp, xp), (kn, tn, xn)) = (cross(low), cross(low + gap));
            let path = ((xn + tn * self.g.hx[kn]) - (xp + tp * self.g.hx[kp])).abs();
            let field = gap / path.max(1.0e-8);
            let occ = |phi: f64| {
                1.0 / (1.0 + ((phi - low - 0.5 * gap) / self.vt).clamp(-200.0, 200.0).exp())
            };
            let occupancy = occ(lerp(&self.phip, kp, tp)) - occ(lerp(&self.phin, kn, tn));
            // G dx = G dE / field.
            let pairs = self.kane(y * nx + kn, field) * occupancy * de / field;
            for (a, wa) in [(kn, 1.0 - tn), (kn + 1, tn)] {
                for (b, wb) in [(kp, 1.0 - tp), (kp + 1, tp)] {
                    f(y * nx + a, y * nx + b, pairs * wa * wb);
                }
            }
        }
    }
    /// Local band-to-band generation for the genuinely 2-D devices
    /// (gate-induced drain leakage and the like). Reverse split only.
    fn btbt_local(&self, x: usize, y: usize) -> f64 {
        let i = self.idx(x, y);
        let (ex, ey) = self.semi_field(x, y);
        self.kane(i, ex.hypot(ey)) * self.reverse_split(i)
    }
    /// Integral of |tunnelling rate| over the cross-section, cm^-1 s^-1.
    fn btbt_total(&self) -> f64 {
        let mut sum = 0.0;
        for y in 0..self.g.ny {
            if self.g.device.is_diode_like() {
                self.tunnel_row(y, |_, _, pairs| sum += pairs.abs() * self.g.wy[y]);
            } else {
                for x in 0..self.g.nx {
                    if !self.g.oxide[self.idx(x, y)] {
                        sum += self.btbt_local(x, y) * self.g.wx[x] * self.g.wy[y];
                    }
                }
            }
        }
        sum
    }
    /// Trap-assisted tunnelling (Hurkx-flavoured): mid-gap traps let
    /// carriers tunnel in two steps, so generation turns on at much
    /// lower field than direct BTBT. Reverse split only.
    fn tat_rate_at(&self, i: usize, e: f64) -> f64 {
        if e <= 1.0e5 || self.g.oxide[i] {
            return 0.0;
        }
        (1.0e20 * (-1.2e6 / e).exp()).min(1.0e26) * self.reverse_split(i)
    }
    /// 1 - np/np_eq, floored at zero: 0 in equilibrium and forward bias, 1
    /// where carriers are depleted. Keeps field-driven generation
    /// consistent with detailed balance.
    fn reverse_split(&self, i: usize) -> f64 {
        -((self.phip[i] - self.phin[i]) / self.vt).min(0.0).exp_m1()
    }
    /// Everything but SRH: photogeneration, impact ionisation, trap-assisted
    /// and band-to-band tunnelling.
    fn gen_array(&self) -> Rates {
        let mut r = Rates {
            gen_n: self.g.generation.clone(),
            gen_p: Vec::new(),
            sink_n: vec![0.0; self.psi.len()],
            sink_p: vec![0.0; self.psi.len()],
        };
        let diode = self.g.device.is_diode_like();
        // A carrier has to gain at least Eg before it can ionise.
        let (lo, hi) = self.psi.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
        let can_ionise = hi - lo > self.eg_ev;
        for y in 0..self.g.ny {
            for x in 0..self.g.nx {
                let i = self.idx(x, y);
                if !self.g.oxide[i] {
                    let (ex, ey) = self.semi_field(x, y);
                    if can_ionise {
                        r.gen_n[i] += self.impact_rate(x, y);
                    }
                    r.gen_n[i] += self.tat_rate_at(i, ex.hypot(ey));
                    if !diode {
                        r.gen_n[i] += self.btbt_local(x, y);
                    }
                }
            }
        }
        r.gen_p = r.gen_n.clone();
        if diode {
            for y in 0..self.g.ny {
                self.tunnel_row(y, |jn, jp, pairs| {
                    let share = |j: usize| pairs / self.g.wx[j % self.g.nx];
                    if pairs > 0.0 {
                        r.gen_n[jn] += share(jn);
                        r.gen_p[jp] += share(jp);
                    } else {
                        r.sink_n[jn] -= share(jn);
                        r.sink_p[jp] -= share(jp);
                    }
                });
            }
        }
        r
    }
    /// Electron continuity: linear system in n, direct band solve.
    fn solve_electrons(&mut self, gen: &Rates) {
        let tau = self.g.tau;
        let (mut a, mut rhs, bw) = self.new_band();
        for y in 0..self.g.ny {
            for x in 0..self.g.nx {
                let i = self.idx(x, y);
                let row = self.oid(x, y);
                if self.g.oxide[i] {
                    a[row * (2 * bw + 1) + bw] = 1.0;
                    rhs[row] = 0.0;
                    continue;
                }
                if self.g.fermi_bc[i].is_some() {
                    a[row * (2 * bw + 1) + bw] = 1.0;
                    rhs[row] = self.n[i];
                    continue;
                }
                let denom = tau * (self.n[i] + self.ni) + tau * (self.p[i] + self.ni);
                let a_n = self.p[i] / denom;
                let b = self.ni * self.ni * self.gamma_np(i) / denom;
                // Tunnelling recombination is taken proportional to the
                // carrier it removes, so it can never drive n below zero.
                let mut diag = -Q * (a_n + gen.sink_n[i] / self.n[i].max(1.0));
                for (nb, h, w) in self.neighbors(x, y) {
                    if let Some(j) = nb {
                        if self.g.oxide[j] {
                            continue;
                        }
                        let dpsi = self.pe_n[j] - self.pe_n[i];
                        let e_field = ((self.psi[j] - self.psi[i]) / h).abs();
                        let mu = 0.5 * (self.mu_n[i] + self.mu_n[j]);
                        let mu = mu / (1.0 + mu * e_field / self.vsat);
                        let c = Q * mu * self.vt / (h * w);
                        diag -= c * bernoulli(-dpsi / self.vt);
                        let col = self.oid(j % self.g.nx, j / self.g.nx);
                        a[row * (2 * bw + 1) + col - row + bw] += c * bernoulli(dpsi / self.vt);
                    }
                }
                a[row * (2 * bw + 1) + bw] += diag - Q * self.dt_inv;
                rhs[row] = -Q * (b + gen.gen_n[i]) - Q * self.n_prev[i] * self.dt_inv;
            }
        }
        let sol = Self::band_solve(a, rhs, bw);
        for y in 0..self.g.ny {
            for x in 0..self.g.nx {
                let i = self.idx(x, y);
                if !self.g.oxide[i] && self.g.fermi_bc[i].is_none() {
                    self.n[i] = sol[self.oid(x, y)].clamp(0.0, 1.0e22);
                }
            }
        }
    }
    fn solve_holes(&mut self, gen: &Rates) {
        let tau = self.g.tau;
        let (mut a, mut rhs, bw) = self.new_band();
        for y in 0..self.g.ny {
            for x in 0..self.g.nx {
                let i = self.idx(x, y);
                let row = self.oid(x, y);
                if self.g.oxide[i] {
                    a[row * (2 * bw + 1) + bw] = 1.0;
                    rhs[row] = 0.0;
                    continue;
                }
                if self.g.fermi_bc[i].is_some() {
                    a[row * (2 * bw + 1) + bw] = 1.0;
                    rhs[row] = self.p[i];
                    continue;
                }
                let denom = tau * (self.n[i] + self.ni) + tau * (self.p[i] + self.ni);
                let a_p = self.n[i] / denom;
                let b = self.ni * self.ni * self.gamma_np(i) / denom;
                let mut diag = Q * (a_p + gen.sink_p[i] / self.p[i].max(1.0));
                for (nb, h, w) in self.neighbors(x, y) {
                    if let Some(j) = nb {
                        if self.g.oxide[j] {
                            continue;
                        }
                        let dpsi = self.pe_p[j] - self.pe_p[i];
                        let e_field = ((self.psi[j] - self.psi[i]) / h).abs();
                        let mu = 0.5 * (self.mu_p[i] + self.mu_p[j]);
                        let mu = mu / (1.0 + mu * e_field / self.vsat);
                        let c = Q * mu * self.vt / (h * w);
                        diag += c * bernoulli(dpsi / self.vt);
                        let col = self.oid(j % self.g.nx, j / self.g.nx);
                        a[row * (2 * bw + 1) + col - row + bw] -= c * bernoulli(-dpsi / self.vt);
                    }
                }
                a[row * (2 * bw + 1) + bw] += diag + Q * self.dt_inv;
                rhs[row] = Q * (b + gen.gen_p[i]) + Q * self.p_prev[i] * self.dt_inv;
            }
        }
        let sol = Self::band_solve(a, rhs, bw);
        for y in 0..self.g.ny {
            for x in 0..self.g.nx {
                let i = self.idx(x, y);
                if !self.g.oxide[i] && self.g.fermi_bc[i].is_none() {
                    self.p[i] = sol[self.oid(x, y)].clamp(0.0, 1.0e22);
                }
            }
        }
    }
    /// Damped quasi-Fermi update from solved n/p. Returns max |delta| (V),
    /// undamped, over nodes where the carrier matters.
    fn update_fermi(&mut self, damp: f64) -> f64 {
        let mut max_d = 0.0f64;
        for i in 0..self.psi.len() {
            if self.g.oxide[i] || self.g.fermi_bc[i].is_some() {
                continue;
            }
            // Minority densities far below one carrier per cm^3 are linear-
            // solver round-off. Floor them there (or at mass action, if that
            // is lower still) but leave genuine reverse-bias depletion alone:
            // np << ni^2 is what drives SRH, TAT and BTBT generation.
            let np_eq = self.ni * self.ni * self.gamma_np(i);
            let n_floor = (np_eq / (self.p[i] + self.ni)).min(1.0e-4);
            let p_floor = (np_eq / (self.n[i] + self.ni)).min(1.0e-4);
            let eta_n = fermi_half_inv(self.n[i].max(n_floor) / self.nc);
            let eta_p = fermi_half_inv(self.p[i].max(p_floor) / self.nv);
            let un = self.psi[i] - self.g.qshift[i] + 0.5 * self.g.bgn[i];
            let up = self.psi[i] + 0.5 * self.g.qshift[i] - 0.5 * self.g.bgn[i];
            let dn = un - self.vt * (eta_n - self.ln_ni_nc) - self.phin[i];
            let dp = up + self.vt * (eta_p - self.ln_ni_nv) - self.phip[i];
            self.phin[i] += (damp * dn).clamp(-2.0, 2.0);
            self.phip[i] += (damp * dp).clamp(-2.0, 2.0);
            // Minority quasi-Fermi levels in degenerate majority regions
            // are ill-conditioned and physically irrelevant.
            let wn = self.n[i] / (self.n[i] + 1.0e10);
            let wp = self.p[i] / (self.p[i] + 1.0e10);
            max_d = max_d.max(dn.abs() * wn).max(dp.abs() * wp);
        }
        max_d
    }
    /// Re-solve both continuity equations at the final potential and leave
    /// n/p exactly as solved. Discrete div J = q(R - G) then holds to
    /// round-off, so terminal currents do not depend on the damping of the
    /// last quasi-Fermi update.
    fn finalize_carriers(&mut self) {
        self.refresh_carriers();
        let gen = self.gen_array();
        self.solve_electrons(&gen);
        self.solve_holes(&gen);
    }
    /// SG current density from node i to neighbor j (A/cm^2), (Jn, Jp),
    /// with FD effective potentials and generalised Einstein factor.
    fn edge_current(&self, i: usize, j: usize, h: f64) -> (f64, f64) {
        if self.g.oxide[i] || self.g.oxide[j] {
            return (0.0, 0.0);
        }
        let e_field = ((self.psi[j] - self.psi[i]) / h).abs();
        let mu_n = 0.5 * (self.mu_n[i] + self.mu_n[j]);
        let mu_p = 0.5 * (self.mu_p[i] + self.mu_p[j]);
        let mu_n = mu_n / (1.0 + mu_n * e_field / self.vsat);
        let mu_p = mu_p / (1.0 + mu_p * e_field / self.vsat);
        let dpsi_n = self.pe_n[j] - self.pe_n[i];
        let dpsi_p = self.pe_p[j] - self.pe_p[i];
        let jn = Q * mu_n * self.vt / h
            * (bernoulli(dpsi_n / self.vt) * self.n[j]
                - bernoulli(-dpsi_n / self.vt) * self.n[i]);
        let jp = Q * mu_p * self.vt / h
            * (bernoulli(dpsi_p / self.vt) * self.p[i]
                - bernoulli(-dpsi_p / self.vt) * self.p[j]);
        (jn, jp)
    }
    /// Left-to-right current through the quietest column gap in from..to.
    fn column_current(&self, from: usize, to: usize) -> f64 {
        // Pairs tunnelling across each gap carry current between the bands.
        let nx = self.g.nx;
        let mut tunnel = vec![0.0; nx];
        for y in 0..self.g.ny {
            self.tunnel_row(y, |jn, jp, pairs| {
                let (xn, xp) = (jn % nx, jp % nx);
                let sign = if xn > xp { -1.0 } else { 1.0 };
                for t in &mut tunnel[xn.min(xp)..xn.max(xp)] {
                    *t += sign * Q * pairs * self.g.wy[y] * self.g.width_cm;
                }
            });
        }
        let mut best = (f64::INFINITY, 0.0);
        for x in from..to {
            let (mut noise, mut sum) = (0.0, tunnel[x]);
            for y in 0..self.g.ny {
                let (i, j) = (self.idx(x, y), self.idx(x + 1, y));
                let (jn, jp) = self.edge_current(i, j, self.g.hx[x]);
                sum += (jn + jp) * self.g.wy[y] * self.g.width_cm;
                noise += (self.n[i].min(self.n[j]) + self.p[i].min(self.p[j])) * self.g.wy[y] / self.g.hx[x];
            }
            if noise < best.0 {
                best = (noise, sum);
            }
        }
        best.1
    }
    /// Currents into the device at [main, other, control, body] contacts:
    /// flux through every edge that leaves a contact, plus displacement
    /// current when `step` = (psi at the previous time, dt). Call after
    /// `finalize_carriers`; the fluxes are then conservative to round-off,
    /// so the sum over terminals is a genuine continuity check. An insulated
    /// gate's charging current comes out of the oxide edges the same way.
    fn terminal_currents(&self, step: Option<(&[f64], f64)>) -> [f64; 4] {
        if step.is_none() && self.g.device.is_diode_like() {
            // The same steady current crosses every column. Measure it where
            // carriers are scarcest: at a degenerate contact it would be the
            // tiny difference of two huge fluxes and drown in round-off.
            let half = self.g.nx / 2;
            return [self.column_current(0, half), -self.column_current(half, self.g.nx - 1), 0.0, 0.0];
        }
        let mut out = [0.0; 4];
        let slot = |id: i8| match id {
            0 => 0, // main
            1 => 1, // other
            2 => 2, // control
            _ => 3, // body
        };
        for y in 0..self.g.ny {
            for x in 0..self.g.nx {
                let i = self.idx(x, y);
                if self.g.contact[i] < 0 {
                    continue;
                }
                for (nb, h, w) in self.neighbors(x, y) {
                    let Some(j) = nb else { continue };
                    if self.g.contact[j] == self.g.contact[i] {
                        continue;
                    }
                    let (jn, jp) = self.edge_current(i, j, h);
                    let mut flux = jn + jp;
                    if let Some((prev, dt)) = step {
                        let de = (self.psi[i] - self.psi[j]) - (prev[i] - prev[j]);
                        flux += self.edge_permittance(i, j, h) * de / dt;
                    }
                    let area = self.g.wx[x] * self.g.wy[y] / w * self.g.width_cm;
                    out[slot(self.g.contact[i])] += flux * area;
                }
            }
        }
        out
    }
}

/// Linearised Scharfetter-Gummel edge: currents i -> j (A/cm^2) and their
/// derivatives with respect to [psi_i, psi_j, c_i, c_j], c = own carrier.
struct EdgeLin {
    jn: f64,
    djn: [f64; 4],
    jp: f64,
    djp: [f64; 4],
}

/// External circuit seen by the coupled solver: source voltages and series
/// resistances of the main and control terminals (0 = ideal source).
#[derive(Clone, Copy)]
struct Drive {
    vs: [f64; 2],
    r: [f64; 2],
}

fn bernoulli_deriv(x: f64) -> f64 {
    if x.abs() < 1.0e-3 {
        -0.5 + x / 6.0
    } else if x > 60.0 {
        (1.0 - x) * (-x).exp()
    } else if x < -60.0 {
        -1.0
    } else {
        let e = x.exp_m1();
        (e - x * (e + 1.0)) / (e * e)
    }
}

impl Solver {
    /// Recompute eta, quasi-Fermi levels and band potentials from n and p,
    /// which are the primary variables of the coupled solve.
    fn sync_from_carriers(&mut self) {
        for i in 0..self.psi.len() {
            if self.g.oxide[i] {
                continue;
            }
            let un = self.psi[i] - self.g.qshift[i] + 0.5 * self.g.bgn[i];
            let up = self.psi[i] + 0.5 * self.g.qshift[i] - 0.5 * self.g.bgn[i];
            self.eta_n[i] = fermi_half_inv(self.n[i] / self.nc);
            self.eta_p[i] = fermi_half_inv(self.p[i] / self.nv);
            self.phin[i] = un - self.vt * (self.eta_n[i] - self.ln_ni_nc);
            self.phip[i] = up + self.vt * (self.eta_p[i] - self.ln_ni_nv);
            self.pe_n[i] = un + self.vt * ln_gamma(self.eta_n[i]);
            self.pe_p[i] = up - self.vt * ln_gamma(self.eta_p[i]);
        }
    }
    /// d ln(gamma)/dc of carrier density c with Fermi level eta.
    fn dln_gamma(eta: f64, c: f64, band: f64) -> f64 {
        if eta < -4.0 {
            0.0
        } else {
            1.0 / c - 1.0 / (band * fermi_half_deriv(eta))
        }
    }
    fn edge_lin(&self, i: usize, j: usize, h: f64) -> EdgeLin {
        if self.g.oxide[i] || self.g.oxide[j] {
            return EdgeLin { jn: 0.0, djn: [0.0; 4], jp: 0.0, djp: [0.0; 4] };
        }
        let vt = self.vt;
        let e_field = ((self.psi[j] - self.psi[i]) / h).abs();
        let sat = |a: f64, b: f64| {
            let mu = 0.5 * (a + b);
            Q * vt / h * mu / (1.0 + mu * e_field / self.vsat)
        };
        let kn = sat(self.mu_n[i], self.mu_n[j]);
        let kp = sat(self.mu_p[i], self.mu_p[j]);
        let (un, up) = ((self.pe_n[j] - self.pe_n[i]) / vt, (self.pe_p[j] - self.pe_p[i]) / vt);
        let (ni, nj, pi, pj) = (self.n[i], self.n[j], self.p[i], self.p[j]);
        let (bn, bnm) = (bernoulli(un), bernoulli(-un));
        let (bp, bpm) = (bernoulli(up), bernoulli(-up));
        // d/du of the two brackets; pe_n rises and pe_p falls with ln gamma.
        let dn = kn * (bernoulli_deriv(un) * nj + bernoulli_deriv(-un) * ni);
        let dp = kp * (bernoulli_deriv(up) * pi + bernoulli_deriv(-up) * pj);
        EdgeLin {
            jn: kn * (bn * nj - bnm * ni),
            djn: [
                -dn / vt,
                dn / vt,
                -kn * bnm - dn * Self::dln_gamma(self.eta_n[i], ni, self.nc),
                kn * bn + dn * Self::dln_gamma(self.eta_n[j], nj, self.nc),
            ],
            jp: kp * (bp * pi - bpm * pj),
            djp: [
                -dp / vt,
                dp / vt,
                kp * bp + dp * Self::dln_gamma(self.eta_p[i], pi, self.nv),
                -kp * bpm - dp * Self::dln_gamma(self.eta_p[j], pj, self.nv),
            ],
        }
    }
    /// Coupled Newton solve of Poisson + both continuity equations, with
    /// the external resistors as extra equations bordering the band matrix.
    /// Mobility and field-driven generation lag one iteration. `v` holds the
    /// device-side terminal voltages and is updated. Backward Euler from
    /// (psi_prev, n_prev, p_prev) when `step` is given.
    fn newton(&mut self, drive: Drive, v: &mut [f64; 2], step: Option<(&[f64], f64)>, max_it: usize, tol: f64) -> (f64, usize) {
        let (nx, ny) = (self.g.nx, self.g.ny);
        let size = 3 * nx * ny;
        let bw = 3 * ny + 2;
        let stride = 2 * bw + 1;
        let dt_inv = step.map_or(0.0, |(_, dt)| 1.0 / dt);
        let floor = 1.0e-30;
        self.n.iter_mut().chain(self.p.iter_mut()).for_each(|c| *c = c.max(floor));
        self.sync_from_carriers();
        let mut residual = f64::INFINITY;
        let mut last: Option<Rates> = None;
        for it in 1..=max_it {
            let mut gen = self.gen_array();
            if let (Some(old), true) = (&last, it > 4 && self.g.device.is_diode_like()) {
                gen.average(old);
            }
            for (k, r) in drive.r.iter().enumerate() {
                if *r <= 0.0 {
                    v[k] = drive.vs[k];
                }
            }
            let mut a = vec![0.0; size * stride];
            // Right-hand sides: Newton step, d/dV_main, d/dV_ctrl.
            let mut rhs = vec![[0.0f64; 3]; size];
            for y in 0..ny {
                for x in 0..nx {
                    let i = self.idx(x, y);
                    let row = 3 * self.oid(x, y);
                    let at = |r: usize, c: usize| r * stride + c + bw - r;
                    let semi = !self.g.oxide[i];
                    let (net_n, net_p) = if semi { (self.n[i], self.p[i]) } else { (0.0, 0.0) };
                    if let Some((offset, vid)) = self.g.psi_bc[i] {
                        a[at(row, row)] = 1.0;
                        rhs[row][0] = offset + if vid < 2 { v[vid] } else { 0.0 } - self.psi[i];
                        if vid < 2 {
                            rhs[row][1 + vid] = 1.0;
                        }
                    } else {
                        let mut f = Q * (net_p - net_n + self.g.net[i]);
                        if semi {
                            a[at(row, row + 1)] = -Q;
                            a[at(row, row + 2)] = Q;
                        }
                        for (nb, h, w) in self.neighbors(x, y) {
                            let Some(j) = nb else { continue };
                            let c = self.edge_permittance(i, j, h) / w;
                            f += c * (self.psi[j] - self.psi[i]);
                            a[at(row, row)] -= c;
                            a[at(row, 3 * self.oid(j % nx, j / nx))] += c;
                        }
                        rhs[row][0] = -f;
                    }
                    if !semi || self.g.fermi_bc[i].is_some() {
                        a[at(row + 1, row + 1)] = 1.0;
                        a[at(row + 2, row + 2)] = 1.0;
                        continue;
                    }
                    let (n, p) = (net_n, net_p);
                    let denom = self.g.tau * (n + p + 2.0 * self.ni);
                    let srh = (n * p - self.ni * self.ni * self.gamma_np(i)) / denom;
                    let (sn, sp) = (gen.sink_n[i] / n.max(1.0), gen.sink_p[i] / p.max(1.0));
                    let mut fn_ = -Q * (srh - gen.gen_n[i] + sn * n + (n - self.n_prev[i]) * dt_inv);
                    let mut fp = Q * (srh - gen.gen_p[i] + sp * p + (p - self.p_prev[i]) * dt_inv);
                    let (rn, rp) = ((p - srh * self.g.tau) / denom, (n - srh * self.g.tau) / denom);
                    a[at(row + 1, row + 1)] = -Q * (rn + sn + dt_inv);
                    a[at(row + 1, row + 2)] = -Q * rp;
                    a[at(row + 2, row + 1)] = Q * rn;
                    a[at(row + 2, row + 2)] = Q * (rp + sp + dt_inv);
                    for (nb, h, w) in self.neighbors(x, y) {
                        let Some(j) = nb else { continue };
                        let e = self.edge_lin(i, j, h);
                        let col = 3 * self.oid(j % nx, j / nx);
                        fn_ += e.jn / w;
                        fp += e.jp / w;
                        a[at(row + 1, row)] += e.djn[0] / w;
                        a[at(row + 1, col)] += e.djn[1] / w;
                        a[at(row + 1, row + 1)] += e.djn[2] / w;
                        a[at(row + 1, col + 1)] += e.djn[3] / w;
                        a[at(row + 2, row)] += e.djp[0] / w;
                        a[at(row + 2, col)] += e.djp[1] / w;
                        a[at(row + 2, row + 2)] += e.djp[2] / w;
                        a[at(row + 2, col + 2)] += e.djp[3] / w;
                    }
                    rhs[row + 1][0] = -fn_;
                    rhs[row + 2][0] = -fp;
                }
            }
            band_solve_multi(&mut a, &mut rhs, bw);
            let dv = self.border_step(drive, v, step, &rhs);
            let (mut max_psi, mut max_c) = (0.0f64, 0.0f64);
            let total = |k: usize| rhs[k][0] + rhs[k][1] * dv[0] + rhs[k][2] * dv[1];
            for i in 0..nx * ny {
                max_psi = max_psi.max(total(3 * self.oid(i % nx, i / nx)).abs());
            }
            if !max_psi.is_finite() {
                return (f64::INFINITY, it);
            }
            // Damp large potential moves; full steps near the solution.
            let scale = if max_psi > 1.0 { 1.0 / max_psi } else { 1.0 };
            v[0] += scale * dv[0];
            v[1] += scale * dv[1];
            for i in 0..nx * ny {
                let row = 3 * self.oid(i % nx, i / nx);
                self.psi[i] += scale * total(row);
                if self.g.oxide[i] || self.g.fermi_bc[i].is_some() {
                    continue;
                }
                for (c, k) in [(&mut self.n[i], 1), (&mut self.p[i], 2)] {
                    let new = (*c + scale * total(row + k)).clamp(0.05 * *c, 1.0e22).max(floor);
                    max_c = max_c.max((new - *c).abs() / (new + 1.0e10));
                    *c = new;
                }
            }
            self.sync_from_carriers();
            if dt_inv == 0.0 && self.g.device.is_diode_like() {
                // With 1e20 majority carriers in the same matrix the minority
                // ones are lost in round-off; the separate continuity
                // systems resolve them.
                self.solve_electrons(&gen);
                self.solve_holes(&gen);
                self.n.iter_mut().chain(self.p.iter_mut()).for_each(|c| *c = c.max(floor));
                self.sync_from_carriers();
            }
            last = Some(gen);
            residual = max_psi.max(self.vt * max_c);
            if residual < tol {
                return (residual, it);
            }
        }
        (residual, max_it)
    }
    /// Terminal-voltage updates that satisfy I = (Vs - V)/R on the
    /// linearised device, given the solutions in `sol`.
    fn border_step(&self, drive: Drive, v: &[f64; 2], step: Option<(&[f64], f64)>, sol: &[[f64; 3]]) -> [f64; 2] {
        if drive.r[0] <= 0.0 && drive.r[1] <= 0.0 {
            return [0.0; 2];
        }
        let nx = self.g.nx;
        // cur[k] = [I, dI/dV_main, dI/dV_ctrl] of terminal k after the step.
        let mut cur = [[0.0f64; 3]; 2];
        for i in 0..self.psi.len() {
            let k = match self.g.contact[i] {
                0 => 0,
                2 => 1,
                _ => continue,
            };
            let row = 3 * self.oid(i % nx, i / nx);
            for (nb, h, w) in self.neighbors(i % nx, i / nx) {
                let Some(j) = nb else { continue };
                if self.g.contact[j] == self.g.contact[i] {
                    continue;
                }
                let col = 3 * self.oid(j % nx, j / nx);
                let area = self.g.wx[i % nx] * self.g.wy[i / nx] / w * self.g.width_cm;
                let e = self.edge_lin(i, j, h);
                let cap = step.map_or(0.0, |(_, dt)| self.edge_permittance(i, j, h) / dt);
                let displacement = step.map_or(0.0, |(prev, _)| {
                    cap * ((self.psi[i] - self.psi[j]) - (prev[i] - prev[j]))
                });
                for (s, slot) in cur[k].iter_mut().enumerate() {
                    let base = if s == 0 { e.jn + e.jp + displacement } else { 0.0 };
                    let d = (e.djn[0] + e.djp[0] + cap) * sol[row][s]
                        + (e.djn[1] + e.djp[1] - cap) * sol[col][s]
                        + e.djn[2] * sol[row + 1][s]
                        + e.djn[3] * sol[col + 1][s]
                        + e.djp[2] * sol[row + 2][s]
                        + e.djp[3] * sol[col + 2][s];
                    *slot += (base + d) * area;
                }
            }
        }
        // R I + V + dV = Vs for each resistor; dV = 0 on ideal sources.
        let mut m = [[1.0, 0.0], [0.0, 1.0]];
        let mut b = [0.0; 2];
        for k in 0..2 {
            let r = drive.r[k];
            if r > 0.0 {
                b[k] = drive.vs[k] - v[k] - r * cur[k][0];
                m[k] = [r * cur[k][1], r * cur[k][2]];
                m[k][k] += 1.0;
            }
        }
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        [
            (b[0] * m[1][1] - b[1] * m[0][1]) / det,
            (m[0][0] * b[1] - m[1][0] * b[0]) / det,
        ]
    }
}

/// Banded Gaussian elimination in place for three right-hand sides.
fn band_solve_multi(a: &mut [f64], b: &mut [[f64; 3]], bw: usize) {
    let n = b.len();
    let stride = 2 * bw + 1;
    for i in 0..n {
        let len = (i + bw + 1).min(n) - i - 1;
        let (head, tail) = a.split_at_mut((i + 1) * stride);
        let row_i = &head[i * stride..];
        let pivot = row_i[bw];
        let upper = &row_i[bw + 1..bw + 1 + len];
        let bi = b[i];
        for d in 1..=len {
            let row = &mut tail[(d - 1) * stride..d * stride];
            let factor = row[bw - d] / pivot;
            if factor == 0.0 {
                continue;
            }
            for (t, u) in row[bw - d + 1..bw - d + 1 + len].iter_mut().zip(upper) {
                *t -= factor * u;
            }
            for (t, u) in b[i + d].iter_mut().zip(bi) {
                *t -= factor * u;
            }
        }
    }
    for i in (0..n).rev() {
        let len = (i + bw + 1).min(n) - i - 1;
        let row = &a[i * stride + bw..i * stride + bw + 1 + len];
        let mut sum = b[i];
        for (c, x) in row[1..].iter().zip(&b[i + 1..]) {
            for k in 0..3 {
                sum[k] -= c * x[k];
            }
        }
        b[i] = sum.map(|s| s / row[0]);
    }
}

fn clamp_solver_bias(input: &Input, p: &Params) -> (f64, f64, bool) {
    let device = Device::from_id(input.device);
    let (v, vc) = (input.v_main, input.v_ctrl);
    let (cv, cvc) = match device {
        Device::PnDiode | Device::Schottky | Device::Zener | Device::LedSolar | Device::Tunnel => {
            (v.clamp(-(2.0 * p.vbr).min(60.0), p.mat.eg300 + 1.2), 0.0)
        }
        Device::Bjt => (v.clamp(0.0, (2.0 * p.vbr).min(60.0)), vc.clamp(-0.5, 1.15)),
        Device::Mosfet => (v.clamp(0.0, (2.0 * p.vbr).min(30.0)), vc.clamp(-2.0, 12.0)),
        Device::Jfet => (v.clamp(0.0, 30.0), vc.clamp(-6.0, 0.8)),
        Device::Igbt => (v.clamp(0.0, 80.0), vc.clamp(0.0, 18.0)),
        Device::Scr => {
            // Gate current (mA) mapped to a gate junction voltage; no
            // drive means the gate is tied to the cathode.
            let vg = if vc <= 0.0 { 0.0 } else { (0.55 + 0.012 * vc).min(1.15) };
            (v.clamp(0.0, 80.0), vg)
        }
    };
    let clamped = (cv - v).abs() > 1.0e-9
        || (device != Device::Scr && (cvc - vc).abs() > 1.0e-9 && device_is_ctrl(device));
    (cv, cvc, clamped)
}
fn device_is_ctrl(d: Device) -> bool {
    !d.is_diode_like()
}

pub fn solve_dd(input: &Input) -> DdOutput {
    solve_dd_electrothermal(input, DD_NX, DD_NY)
}

/// Electrothermal DD: iterate DD solve -> Joule-heating field -> heat
/// equation -> power-weighted Tj -> re-solve DD at Tj (mobility, ni, Vt all
/// shift). The temperature field is spatial; electrical feedback uses the
/// power-weighted mean (documented approximation). Re-solves start from the
/// previous solution, so only the first one pays for the bias ramp.
pub fn solve_dd_electrothermal(input: &Input, nx: usize, ny: usize) -> DdOutput {
    let amb = input.temp_c;
    let p = params(input);
    let (vm, vc, clamped) = clamp_solver_bias(input, &p);
    let mut tj = amb;
    let rows = electrical_rows(input, ny);
    let mut solver = make_solver(input, &p, nx, rows, amb + 273.15);
    let (mut iters, mut residual, mut v_int) = ramp_to(&mut solver, vm, vc);
    solver.finalize_carriers();
    for pass in 0..6 {
        let power = solver.power(vm, vc);
        // Heat still spreads in two dimensions towards the sink.
        let full = solver.expand(input, &p, ny, tj + 273.15);
        let (dt_grid, dt_avg, dt_max) = full.thermal_field(power, p.mat.k_th);
        // Package/substrate series thermal resistance (era Rth) adds a
        // uniform offset under the spatial field.
        let pkg = power * crate::rth_eff(input, &p);
        let tj_new = (amb + pkg + dt_avg).min(amb + 300.0);
        if (tj_new - tj).abs() < 0.5 || pass == 5 {
            let mut out = full.output(vm, vc, clamped, residual, iters);
            out.power_w = power;
            out.temp_c = dt_grid.iter().map(|d| (amb + pkg + d).min(amb + 300.0)).collect();
            out.tj_avg_c = tj_new;
            out.tj_max_c = (amb + pkg + dt_max).min(amb + 300.0);
            return out;
        }
        tj += 0.8 * (tj_new - tj);
        let mut hot = make_solver(input, &p, nx, rows, tj + 273.15);
        hot.psi = solver.psi;
        hot.phin = solver.phin;
        hot.phip = solver.phip;
        hot.btbt_scale = 1.0;
        solver = hot;
        let (r, n) = gummel(&mut solver, [v_int, vc, 0.0], 8, STEADY_TOL);
        residual = r;
        iters += n;
        if residual >= STEADY_TOL && solver.g.r_series <= 0.0 {
            let (r, n) = polish(&mut solver, [vm, vc]);
            residual = r;
            iters += n;
        }
        if solver.g.r_series > 0.0 {
            let (r, n, v) = settle_series(&mut solver, v_int, vm);
            v_int = v;
            iters += n;
            residual = r;
        }
        solver.finalize_carriers();
    }
    unreachable!("the last pass always returns")
}

/// Isothermal solve on an arbitrary grid.
pub fn solve_dd_grid(input: &Input, nx: usize, ny: usize) -> DdOutput {
    let p = params(input);
    let (vm, vc, clamped) = clamp_solver_bias(input, &p);
    let mut solver = make_solver(input, &p, nx, electrical_rows(input, ny), input.temp_c + 273.15);
    let (iters, residual, _) = ramp_to(&mut solver, vm, vc);
    solver.finalize_carriers();
    let mut out = solver.expand(input, &p, ny, input.temp_c + 273.15).output(vm, vc, clamped, residual, iters);
    out.power_w = solver.power(vm, vc);
    out
}

/// Rows needed for the electrical solve. A two-terminal junction has
/// full-face contacts and is uniform along y, so two rows carry the whole
/// answer at a fraction of the cost.
fn electrical_rows(input: &Input, ny: usize) -> usize {
    if Device::from_id(input.device).is_diode_like() { 2 } else { ny }
}

fn make_solver(input: &Input, p: &Params, nx: usize, ny: usize, t_k: f64) -> Solver {
    let vt = thermal_voltage(t_k);
    let ni = p.mat.ni(t_k);
    let (nc, nv) = (p.mat.nc(t_k), p.mat.nv(t_k));
    let geom = build_geom(input, p, nx, ny, t_k);
    let n_nodes = nx * ny;
    let mut solver = Solver {
        mu_n: geom.net.iter().map(|net| p.mat.mobility_n(t_k, net.abs())).collect(),
        mu_p: geom.net.iter().map(|net| p.mat.mobility_p(t_k, net.abs())).collect(),
        psi: geom.net.iter().map(|net| contact_psi_offset(*net, ni, vt, nc, nv)).collect(),
        phin: vec![0.0; n_nodes],
        phip: vec![0.0; n_nodes],
        n: vec![ni; n_nodes],
        p: vec![ni; n_nodes],
        vt,
        ni,
        vsat: p.mat.vsat,
        ecrit: p.mat.ecrit,
        nc,
        nv,
        ln_ni_nc: (ni / nc).ln(),
        ln_ni_nv: (ni / nv).ln(),
        eta_n: vec![-30.0; n_nodes],
        eta_p: vec![-30.0; n_nodes],
        pe_n: vec![0.0; n_nodes],
        pe_p: vec![0.0; n_nodes],
        // Hurkx: phonon-assisted tunnelling in silicon, G = A E^2.5 exp(-B/E).
        btbt_a: 4.0e14,
        btbt_b: 1.9e7 * (p.mat.eg(t_k) / 1.12).powf(1.5),
        btbt_scale: 0.0,
        eg_ev: p.mat.eg(t_k),
        dt_inv: 0.0,
        n_prev: vec![ni; n_nodes],
        p_prev: vec![ni; n_nodes],
        g: geom,
    };
    solver.apply_bc([0.0, 0.0, 0.0]);
    solver
}

/// Quasi-Fermi change (V) below which a steady state counts as converged.
const STEADY_TOL: f64 = 1.0e-4;

/// Ramp a fresh solver from equilibrium to (v_main, v_ctrl), extrapolating
/// each step from the last two. A two-terminal device sees v_main through
/// its series resistance. Returns (iterations, final residual, internal
/// main voltage).
fn ramp_to(solver: &mut Solver, v_main: f64, v_ctrl: f64) -> (usize, f64, f64) {
    let max_v = v_main.abs().max(v_ctrl.abs());
    // Finer steps through the forward knee, coarser once depleted.
    let steps = (if max_v <= 3.0 { max_v / 0.25 } else { 12.0 + (max_v - 3.0) / 2.0 }).ceil() as usize;
    let mut prev = [solver.psi.clone(), solver.phin.clone(), solver.phip.clone()];
    solver.btbt_scale = 0.0;
    let (r0, n0) = gummel(solver, [0.0; 3], 30, STEADY_TOL);
    if steps == 0 {
        solver.btbt_scale = 1.0;
        let (r, n) = gummel(solver, [0.0; 3], 30, STEADY_TOL);
        return (n0 + n, r.min(r0), 0.0);
    }
    let (mut iters, mut residual) = (n0, r0);
    let frac = |k: usize| {
        let v = if max_v <= 3.0 || k <= 12 {
            0.25 * k as f64
        } else {
            3.0 + 2.0 * (k - 12) as f64
        };
        (v / max_v).min(1.0)
    };
    for step in 1..=steps {
        let s = if step == steps { 1.0 } else { frac(step) };
        let now = [solver.psi.clone(), solver.phin.clone(), solver.phip.clone()];
        if step >= 2 {
            let ratio = (s - frac(step - 1)) / (frac(step - 1) - frac(step - 2)).max(1.0e-9);
            let ratio = ratio.min(4.0);
            for i in 0..solver.psi.len() {
                solver.psi[i] += ratio * (now[0][i] - prev[0][i]);
                solver.phin[i] += ratio * (now[1][i] - prev[1][i]);
                solver.phip[i] += ratio * (now[2][i] - prev[2][i]);
            }
        }
        prev = now;
        solver.btbt_scale = if solver.g.r_series > 0.0 { 1.0 } else { s };
        let last = step == steps && solver.g.r_series <= 0.0;
        let (r, n) = gummel(solver, [v_main * s, v_ctrl * s, 0.0], 15, if last { STEADY_TOL } else { 2.0e-3 });
        residual = r;
        iters += n;
        if last && residual >= STEADY_TOL {
            let (r, n) = polish(solver, [v_main, v_ctrl]);
            residual = r;
            iters += n;
        }
        if solver.g.r_series > 0.0 && (step == steps || solver.series_excess(v_main * s, v_main) > 0.0) {
            // The rest of the applied voltage drops across the resistance.
            solver.finalize_carriers();
            let (r, n, v) = settle_series(solver, v_main * s, v_main);
            return (iters + n, r, v);
        }
    }
    (iters, residual, v_main)
}

/// Put the series resistance of a two-terminal device in the loop.
/// Returns (residual, iterations, internal voltage).
fn settle_series(solver: &mut Solver, start: f64, v_main: f64) -> (f64, usize, f64) {
    if solver.g.device == Device::Tunnel {
        // Minority carriers next to 1e20 majority ones are below the coupled
        // matrix's round-off; the decoupled iteration keeps them apart.
        let (r0, n0) = gummel(solver, [start, 0.0, 0.0], 200, STEADY_TOL);
        let (n, r, v) = load_line(solver, start, v_main);
        return (if n > 0 { r } else { r0 }, n0 + n, v);
    }
    let mut v = [start, 0.0];
    let drive = Drive { vs: [v_main, 0.0], r: [solver.g.r_series, 0.0] };
    let (r, n) = solver.newton(drive, &mut v, None, 60, STEADY_TOL);
    (r, n, v[0])
}

/// Find the internal voltage v with v + I(v) R = v_main (regula falsi with
/// the Illinois modification), starting from the solved state at `start`.
fn load_line(solver: &mut Solver, start: f64, v_main: f64) -> (usize, f64, f64) {
    let (mut iters, mut residual, mut v) = (0, f64::INFINITY, start);
    let mut f = solver.series_excess(v, v_main);
    let sign = v_main.signum();
    let (mut lo, mut hi): (Option<(f64, f64)>, Option<(f64, f64)>) = (None, None);
    let mut last_side = 0;
    for _ in 0..30 {
        if f.abs() < 2.0e-4 {
            break;
        }
        if f > 0.0 {
            hi = Some((v, f));
            if last_side == 1 {
                lo = lo.map(|(a, fa)| (a, 0.5 * fa));
            }
            last_side = 1;
        } else {
            lo = Some((v, f));
            if last_side == -1 {
                hi = hi.map(|(a, fa)| (a, 0.5 * fa));
            }
            last_side = -1;
        }
        v = match (lo, hi) {
            (Some((a, fa)), Some((b, fb))) => (a * fb - b * fa) / (fb - fa),
            // No bracket yet: small steps, since I(v) may be exponential.
            (None, _) => v - sign * f.clamp(0.0, 0.1 + 0.05 * v.abs()),
            (_, None) => v - sign * f.clamp(-0.05 - 0.02 * v.abs(), 0.0),
        };
        let (r, n) = gummel(solver, [v, 0.0, 0.0], 200, STEADY_TOL);
        iters += n;
        residual = r;
        f = solver.series_excess(v, v_main);
    }
    (iters, residual, v)
}

/// Finish a steady state with the coupled Newton solver, going back to
/// Gummel from the starting point if it does not converge.
fn polish(solver: &mut Solver, volts: [f64; 2]) -> (f64, usize) {
    let saved = [solver.psi.clone(), solver.phin.clone(), solver.phip.clone()];
    let (r, n) = solver.newton(Drive { vs: volts, r: [0.0; 2] }, &mut volts.clone(), None, 25, STEADY_TOL);
    if r < STEADY_TOL {
        return (r, n);
    }
    [solver.psi, solver.phin, solver.phip] = saved;
    let (r, m) = gummel(solver, [volts[0], volts[1], 0.0], 120, STEADY_TOL);
    (r, n + m)
}

/// Gummel iterations at fixed terminal voltages; returns (residual, count).
fn gummel(solver: &mut Solver, volts: [f64; 3], outer_max: usize, tol: f64) -> (f64, usize) {
    let mut damp = 1.0f64;
    let mut prev_residual = f64::INFINITY;
    let mut residual = f64::INFINITY;
    solver.apply_bc(volts);
    if volts == [0.0; 3] && solver.dt_inv == 0.0 && solver.g.generation.iter().all(|g| *g == 0.0) {
        // Equilibrium: both Fermi levels are flat, so Poisson is everything.
        solver.phin.fill(0.0);
        solver.phip.fill(0.0);
        let delta = solver.solve_poisson();
        solver.refresh_carriers();
        return (delta, 1);
    }
    let mut last: Option<Rates> = None;
    for it in 1..=outer_max {
        solver.solve_poisson();
        let mut gen = solver.gen_array();
        if let (Some(old), true) = (&last, it > 12 && solver.g.device == Device::Tunnel) {
            // Strong tunnelling / ionisation feedback: average out ringing.
            gen.average(old);
        }
        solver.solve_electrons(&gen);
        solver.solve_holes(&gen);
        residual = solver.update_fermi(damp);
        last = Some(gen);
        solver.refresh_carriers();
        if residual < tol {
            return (residual, it);
        }
        // Gummel can limit-cycle in degenerate junctions: back off when
        // the residual grows, recover slowly.
        if residual > prev_residual {
            damp = (damp * 0.6).max(0.15);
        } else {
            damp = (damp * 1.15).min(1.0);
        }
        prev_residual = residual;
    }
    (residual, outer_max)
}

impl Solver {
    /// The same solution on `ny` rows (see `electrical_rows`).
    fn expand(&self, input: &Input, p: &Params, ny: usize, t_k: f64) -> Solver {
        let mut full = make_solver(input, p, self.g.nx, ny, t_k);
        full.btbt_scale = self.btbt_scale;
        let tile = |v: &[f64]| -> Vec<f64> {
            if self.g.ny == ny { v.to_vec() } else { v[..self.g.nx].repeat(ny) }
        };
        full.psi = tile(&self.psi);
        full.phin = tile(&self.phin);
        full.phip = tile(&self.phip);
        full.refresh_carriers();
        full.n = tile(&self.n);
        full.p = tile(&self.p);
        full
    }
    fn x_um(&self) -> Vec<f64> {
        cumulative_um(&self.g.hx)
    }
    fn y_um(&self) -> Vec<f64> {
        cumulative_um(&self.g.hy)
    }
    /// |v + I(v) R| - |v_main| for a two-terminal device at internal
    /// voltage v. Leaves the carriers finalised.
    fn series_excess(&mut self, v: f64, v_main: f64) -> f64 {
        self.finalize_carriers();
        let i = self.terminal_currents(None)[0];
        (v + i * self.g.r_series - v_main) * v_main.signum()
    }
    fn power(&self, v_main: f64, v_ctrl: f64) -> f64 {
        let term = self.terminal_currents(None);
        (v_main * term[0]).abs() + (v_ctrl * term[2]).abs()
    }
    /// E magnitude (V/cm) and total current density (A/cm^2) at a node,
    /// from forward differences (backward on the far edges).
    fn node_field_current(&self, x: usize, y: usize) -> (f64, f64, f64) {
        let axis = |along_x: bool| {
            let (pos, last) = if along_x { (x, self.g.nx - 1) } else { (y, self.g.ny - 1) };
            let k = pos.min(last - 1);
            let (a, b, h) = if along_x {
                (self.idx(k, y), self.idx(k + 1, y), self.g.hx[k])
            } else {
                (self.idx(x, k), self.idx(x, k + 1), self.g.hy[k])
            };
            let h_field = if self.g.oxide[a] != self.g.oxide[b] { self.g.tox_cm } else { h };
            let (jn, jp) = self.edge_current(a, b, h);
            ((self.psi[a] - self.psi[b]) / h_field, jn + jp)
        };
        let ((ex, jx), (ey, jy)) = (axis(true), axis(false));
        ((ex * ex + ey * ey).sqrt(), jx, jy)
    }
    /// Steady heat equation: div(k grad dT) = -H with H = |J||E| (Joule
    /// heating), scaled so its volume integral is the terminal power. Bottom
    /// edge is the heat sink (dT = 0), other edges adiabatic. Direct solve on
    /// the same non-uniform mesh. Returns (dT grid, power-weighted mean, max).
    fn thermal_field(&self, power: f64, k_th: f64) -> (Vec<f64>, f64, f64) {
        let (nx, ny) = (self.g.nx, self.g.ny);
        let mut heat = vec![0.0; nx * ny]; // W per node
        for y in 0..ny {
            for x in 0..nx {
                let (e, jx, jy) = self.node_field_current(x, y);
                // The floor makes forward junctions (recombination) heat too.
                heat[self.idx(x, y)] = (jx * jx + jy * jy).sqrt()
                    * (e.min(self.ecrit) + 2000.0)
                    * self.g.wx[x] * self.g.wy[y];
            }
        }
        let total: f64 = heat.iter().sum();
        if total <= 0.0 || power <= 0.0 {
            return (vec![0.0; nx * ny], 0.0, 0.0);
        }
        heat.iter_mut().for_each(|h| *h *= power / total);
        let (mut a, mut rhs, bw) = self.new_band();
        for y in 0..ny {
            for x in 0..nx {
                let (i, row) = (self.idx(x, y), self.oid(x, y));
                let base = row * (2 * bw + 1) + bw;
                if y == ny - 1 {
                    a[base] = 1.0;
                    continue;
                }
                for (nb, h, w) in self.neighbors(x, y) {
                    if let Some(j) = nb {
                        // Edge conductance = k * cross-section / distance.
                        let area = self.g.wx[x] * self.g.wy[y] / w * self.g.width_cm;
                        let c = k_th * area / h;
                        a[base] += c;
                        a[base + self.oid(j % nx, j / nx) - row] -= c;
                    }
                }
                rhs[row] = heat[i];
            }
        }
        let sol = Self::band_solve(a, rhs, bw);
        let grid: Vec<f64> = (0..nx * ny).map(|i| sol[self.oid(i % nx, i / nx)]).collect();
        let mean = grid.iter().zip(&heat).map(|(t, h)| t * h).sum::<f64>() / power;
        let max = grid.iter().cloned().fold(0.0, f64::max);
        (grid, mean, max)
    }
    /// Collect fields, currents and diagnostics (isothermal defaults).
    fn output(&self, v_main: f64, v_ctrl: f64, bias_clamped: bool, residual: f64, iterations: usize) -> DdOutput {
        let (nx, ny) = (self.g.nx, self.g.ny);
        let n_nodes = nx * ny;
        let t_c = self.vt * Q / crate::K_B - 273.15;
        let term = self.terminal_currents(None);
        let max_i = term.iter().fold(0.0f64, |a, c| a.max(c.abs())).max(1.0e-12);
        let snap = self.snapshot(0.0);
        let mut out = DdOutput {
            nx,
            ny,
            width_um: self.g.width_um,
            height_um: self.g.height_um,
            max_efield_kv_cm: snap.efield_kv_cm.iter().cloned().fold(0.0, f64::max),
            psi: snap.psi,
            logn: snap.logn,
            logp: snap.logp,
            efield_kv_cm: snap.efield_kv_cm,
            logj: snap.logj,
            jx_dir: vec![0.0; n_nodes],
            jy_dir: vec![0.0; n_nodes],
            i_main: term[0],
            i_ctrl: term[2],
            i_other: term[1] + term[3],
            converged: residual < 2.0e-3,
            residual,
            iterations,
            continuity_err: term.iter().sum::<f64>().abs() / max_i,
            solver_v_main: v_main,
            solver_v_ctrl: v_ctrl,
            bias_clamped,
            qshift_max_ev: self.g.qshift.iter().cloned().fold(0.0, f64::max),
            bgn_max_ev: self.g.bgn.iter().cloned().fold(0.0, f64::max),
            max_eta: -30.0,
            temp_c: vec![t_c; n_nodes],
            tj_max_c: t_c,
            tj_avg_c: t_c,
            slice_width_cm: self.g.width_cm,
            x_um: self.x_um(),
            y_um: self.y_um(),
            ..Default::default()
        };
        let (mut tat, mut q_inv) = (0.0, 0.0);
        for y in 0..ny {
            for x in 0..nx {
                let i = self.idx(x, y);
                let (_, jx, jy) = self.node_field_current(x, y);
                let jm = (jx * jx + jy * jy).sqrt();
                if jm > 0.0 {
                    out.jx_dir[i] = jx / jm;
                    out.jy_dir[i] = jy / jm;
                }
                out.max_eta = out.max_eta.max(self.eta_n[i]).max(self.eta_p[i]);
                let (ex, ey) = self.semi_field(x, y);
                let e = ex.hypot(ey);
                let dv = self.g.wx[x] * self.g.wy[y];
                tat += self.tat_rate_at(i, e) * dv;
            }
        }
        out.btbt_current = Q * self.btbt_total() * self.g.width_cm;
        out.tat_current = Q * tat * self.g.width_cm;
        if self.g.device == Device::Mosfet {
            // Sheet inversion charge: electrons in the top rows under the
            // middle of the gate, averaged over the columns.
            let cols: Vec<usize> = (0..nx)
                .filter(|&x| (0.3..0.7).contains(&(x as f64 / (nx - 1) as f64)))
                .collect();
            for &x in &cols {
                for y in 1..(ny / 3).max(3) {
                    q_inv += Q * self.n[self.idx(x, y)] * self.g.wy[y];
                }
            }
            out.inversion_charge_c_cm2 = q_inv / cols.len().max(1) as f64;
        }
        out
    }
}

fn cumulative_um(h: &[f64]) -> Vec<f64> {
    let mut x = 0.0;
    std::iter::once(0.0)
        .chain(h.iter().map(|d| {
            x += d * 1.0e4;
            x
        }))
        .collect()
}

/// Flatten for WASM/desktop JSON: DD_HEADER scalars then
/// psi, logn, logp, efield, logj, jx_dir, jy_dir grids (row-major, y down).
pub fn flatten_dd(out: &DdOutput) -> Vec<f64> {
    let mut v = vec![0.0; DD_HEADER];
    let header = [
        out.nx as f64,
        out.ny as f64,
        out.width_um,
        out.height_um,
        out.i_main,
        out.i_ctrl,
        out.i_other,
        if out.converged { 1.0 } else { 0.0 },
        out.residual,
        out.iterations as f64,
        out.continuity_err,
        out.solver_v_main,
        out.solver_v_ctrl,
        if out.bias_clamped { 1.0 } else { 0.0 },
        out.max_efield_kv_cm,
        out.inversion_charge_c_cm2,
        out.btbt_current,
        out.max_eta,
        out.tj_max_c,
        out.tj_avg_c,
        out.power_w,
        out.qshift_max_ev,
        out.tat_current,
        out.bgn_max_ev,
    ];
    v[..header.len()].copy_from_slice(&header);
    for arr in [
        &out.psi,
        &out.logn,
        &out.logp,
        &out.efield_kv_cm,
        &out.logj,
        &out.jx_dir,
        &out.jy_dir,
        &out.temp_c,
        &out.x_um,
        &out.y_um,
    ] {
        v.extend_from_slice(arr);
    }
    v
}

pub fn dd_to_json(out: &DdOutput) -> String {
    flat_to_json(&flatten_dd(out))
}
pub fn dd_transient_to_json(out: &DdTransientOutput) -> String {
    flat_to_json(&flatten_dd_transient(out))
}
fn flat_to_json(flat: &[f64]) -> String {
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


// ---------------- Transient drift-diffusion ----------------
// Backward-Euler time stepping of the continuity equations:
//   div Jn = q(R - G + dn/dt),  div Jp = -q(R - G + dp/dt)
// with Poisson solved at each Gummel iteration (quasi-static field).
// Terminal currents add displacement current eps*dE/dt on every contact
// edge, which includes the MOS/IGBT gate charging current through the oxide.

pub struct DdSnapshot {
    pub t: f64,
    pub psi: Vec<f64>,
    pub logn: Vec<f64>,
    pub logp: Vec<f64>,
    pub efield_kv_cm: Vec<f64>,
    pub logj: Vec<f64>,
}

pub struct DdTransientOutput {
    pub nx: usize,
    pub ny: usize,
    pub width_um: f64,
    pub height_um: f64,
    pub t_end: f64,
    pub t: Vec<f64>,
    pub i_main: Vec<f64>,
    pub i_ctrl: Vec<f64>,
    pub q_stored: Vec<f64>, // C, q * integral min(n,p) dV (minority stored charge)
    pub v_main_term: Vec<f64>, // actual terminal voltage (after series R drop)
    pub v_ctrl_term: Vec<f64>,
    pub r_main: f64,
    pub r_ctrl: f64,
    pub snapshots: Vec<DdSnapshot>,
    pub i_initial: f64,
    pub i_final: f64,
    pub peak_reverse: f64,  // most negative i_main (reverse recovery peak)
    pub q_recovered: f64,   // C, integral of negative i_main over time
    pub t_half: f64,        // s, time i_main crosses halfway initial->final
    pub x_um: Vec<f64>,
    pub y_um: Vec<f64>,
}

impl Solver {
    fn stored_charge(&self) -> f64 {
        let mut q = 0.0;
        for y in 0..self.g.ny {
            for x in 0..self.g.nx {
                let i = self.idx(x, y);
                if !self.g.oxide[i] {
                    q += self.n[i].min(self.p[i]) * self.g.wx[x] * self.g.wy[y];
                }
            }
        }
        Q * q * self.g.width_cm
    }
    fn snapshot(&self, t: f64) -> DdSnapshot {
        let (nx, ny) = (self.g.nx, self.g.ny);
        let mut snap = DdSnapshot {
            t,
            psi: self.psi.clone(),
            logn: vec![0.0; nx * ny],
            logp: vec![0.0; nx * ny],
            efield_kv_cm: vec![0.0; nx * ny],
            logj: vec![0.0; nx * ny],
        };
        for y in 0..ny {
            for x in 0..nx {
                let i = self.idx(x, y);
                snap.logn[i] = self.n[i].max(1.0).log10();
                snap.logp[i] = self.p[i].max(1.0).log10();
                let (e, jx, jy) = self.node_field_current(x, y);
                snap.efield_kv_cm[i] = e / 1.0e3;
                snap.logj[i] = (jx * jx + jy * jy).sqrt().max(1.0e-12).log10();
            }
        }
        snap
    }
}

/// Transient solve: steady state at (v0, vc0), then bias ramps to
/// (v1, vc1) over 2% of the time window; log-spaced backward-Euler steps.
pub fn solve_dd_transient(input: &Input, v0: f64, vc0: f64, v1: f64, vc1: f64) -> DdTransientOutput {
    solve_dd_transient_ext(input, v0, vc0, v1, vc1, 0.0, 0.0)
}

/// Mixed-mode transient: source voltages (v0,vc0)->(v1,vc1) reach the
/// device through series resistances r_main / r_ctrl (load resistor,
/// base/gate resistance). Terminal voltages are solved each step by an
/// outer KCL fixed-point iteration: V_term = V_source - R * I_device.
pub fn solve_dd_transient_ext(
    input: &Input, v0: f64, vc0: f64, v1: f64, vc1: f64, r_main: f64, r_ctrl: f64,
) -> DdTransientOutput {
    let (nx, ny) = (48usize, 24usize);
    let device = Device::from_id(input.device);
    let p = params(input);
    let mut solver = make_solver(input, &p, nx, electrical_rows(input, ny), input.temp_c + 273.15);
    let clamp = |v: f64, vc: f64| {
        let mut inp = *input;
        inp.v_main = v;
        inp.v_ctrl = vc;
        clamp_solver_bias(&inp, &p)
    };
    let (vm0, vc_0, _) = clamp(v0, vc0);
    let (vm1, vc_1, _) = clamp(v1, vc1);

    // Initial steady state with bias ramping.
    // The device's own series resistance adds to the external one.
    let r_ext = r_main;
    let r_main = r_ext + solver.g.r_series;
    let (_, _, v_int0) = ramp_to(&mut solver, vm0, vc_0);
    let mut v_term = [v_int0, vc_0];
    let r = [r_main, r_ctrl];
    if r_ext > 0.0 || r_ctrl > 0.0 {
        solver.finalize_carriers();
        solver.newton(Drive { vs: [vm0, vc_0], r }, &mut v_term, None, 60, STEADY_TOL);
    }
    solver.finalize_carriers();
    let term0 = solver.terminal_currents(None);
    let i_initial = term0[0];

    let t_end = match device {
        Device::Mosfet | Device::Jfet => (2.0e-9 * p.era.feature_um).clamp(1.0e-11, 1.0e-6),
        Device::Igbt => 5.0e-6,
        Device::Scr => 1.0e-5,
        _ => 1.0e-6,
    };
    let t_ramp = 0.02 * t_end;
    // Log-spaced time steps.
    let mut times = vec![0.0];
    let mut dt = t_end / 2.0e4;
    let mut t = 0.0;
    while t < t_end && times.len() < 64 {
        t += dt;
        times.push(t.min(t_end));
        dt *= 1.25;
    }
    let n_steps = times.len();
    let snap_at: Vec<usize> = (0..8).map(|k| k * (n_steps - 1) / 7).collect();

    let mut out = DdTransientOutput {
        nx, ny,
        width_um: solver.g.width_um,
        height_um: solver.g.height_um,
        t_end,
        t: Vec::new(), i_main: Vec::new(), i_ctrl: Vec::new(), q_stored: Vec::new(),
        v_main_term: Vec::new(), v_ctrl_term: Vec::new(), r_main: r_ext, r_ctrl,
        snapshots: Vec::new(),
        i_initial,
        x_um: solver.x_um(),
        y_um: make_solver(input, &p, nx, ny, input.temp_c + 273.15).y_um(),
        i_final: 0.0, peak_reverse: 0.0, q_recovered: 0.0, t_half: 0.0,
    };
    for (k, &tk) in times.iter().enumerate() {
        if k > 0 {
            let dt_k = tk - times[k - 1];
            let frac = (tk / t_ramp).clamp(0.0, 1.0);
            let vs_main = vm0 + (vm1 - vm0) * frac;
            let vs_ctrl = vc_0 + (vc_1 - vc_0) * frac;
            let psi_prev = solver.psi.clone();
            solver.n_prev.copy_from_slice(&solver.n);
            solver.p_prev.copy_from_slice(&solver.p);
            solver.newton(Drive { vs: [vs_main, vs_ctrl], r }, &mut v_term, Some((&psi_prev, dt_k)), 30, 1.0e-4);
            let term = solver.terminal_currents(Some((&psi_prev, dt_k)));
            let (i_main, i_ctrl) = (term[0], term[2]);
            out.t.push(tk);
            out.i_main.push(i_main);
            out.i_ctrl.push(i_ctrl);
            out.q_stored.push(solver.stored_charge());
            out.v_main_term.push(v_term[0] + i_main * solver.g.r_series);
            out.v_ctrl_term.push(v_term[1]);
            if snap_at.contains(&k) {
                out.snapshots.push(solver.expand(input, &p, ny, input.temp_c + 273.15).snapshot(tk));
            }
        } else {
            out.t.push(0.0);
            out.i_main.push(i_initial);
            out.i_ctrl.push(term0[2]);
            out.q_stored.push(solver.stored_charge());
            out.v_main_term.push(v_term[0] + i_initial * solver.g.r_series);
            out.v_ctrl_term.push(v_term[1]);
            out.snapshots.push(solver.expand(input, &p, ny, input.temp_c + 273.15).snapshot(0.0));
        }
    }
    out.i_final = *out.i_main.last().unwrap_or(&0.0);
    out.peak_reverse = out.i_main.iter().fold(0.0f64, |a, &i| a.min(i));
    for k in 1..out.t.len() {
        let i_avg = 0.5 * (out.i_main[k] + out.i_main[k - 1]);
        if i_avg < 0.0 {
            out.q_recovered += -i_avg * (out.t[k] - out.t[k - 1]);
        }
    }
    let half = 0.5 * (out.i_initial + out.i_final);
    out.t_half = out.t_end;
    for k in 1..out.t.len() {
        let (a, b) = (out.i_main[k - 1] - half, out.i_main[k] - half);
        if a == 0.0 || a.signum() != b.signum() {
            out.t_half = out.t[k];
            break;
        }
    }
    out
}

pub fn flatten_dd_transient(out: &DdTransientOutput) -> Vec<f64> {
    let mut flat = vec![0.0; 32];
    flat[0] = out.nx as f64;
    flat[1] = out.ny as f64;
    flat[2] = out.width_um;
    flat[3] = out.height_um;
    flat[4] = out.t_end;
    flat[5] = out.t.len() as f64;
    flat[6] = out.snapshots.len() as f64;
    flat[7] = out.i_initial;
    flat[8] = out.i_final;
    flat[9] = out.peak_reverse;
    flat[10] = out.q_recovered;
    flat[11] = out.t_half;
    flat[12] = out.r_main;
    flat[13] = out.r_ctrl;
    flat.extend_from_slice(&out.t);
    flat.extend_from_slice(&out.i_main);
    flat.extend_from_slice(&out.i_ctrl);
    flat.extend_from_slice(&out.q_stored);
    flat.extend_from_slice(&out.v_main_term);
    flat.extend_from_slice(&out.v_ctrl_term);
    for snap in &out.snapshots {
        flat.push(snap.t);
        flat.extend_from_slice(&snap.psi);
        flat.extend_from_slice(&snap.logn);
        flat.extend_from_slice(&snap.logp);
        flat.extend_from_slice(&snap.efield_kv_cm);
        flat.extend_from_slice(&snap.logj);
    }
    flat.extend_from_slice(&out.x_um);
    flat.extend_from_slice(&out.y_um);
    flat
}
