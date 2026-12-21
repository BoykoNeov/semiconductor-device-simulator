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
//! quasi-Fermi updates, Gauss-Seidel/SOR inner solves. Zero crates.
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
    btbt_gate: f64,      // BTBT strength factor (degeneracy/device)
    btbt_closure_v: f64, // forward bias where band overlap closes (Esaki valley)
    qshift: Vec<f64>,    // quantum confinement potential shift, V (density-gradient inspired)
    bgn: Vec<f64>,       // bandgap narrowing dEg, eV (Slotboom)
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
    let u = u.max(1.0e-30);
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

/// Generalised Einstein factor: Dn/mu_n = Vt * F(eta)/F'(eta) (>= Vt,
/// equality in the Boltzmann limit, larger when degenerate).
fn einstein_factor(eta: f64) -> f64 {
    if eta < -4.0 {
        1.0
    } else {
        (fermi_half(eta) / fermi_half_deriv(eta).max(1.0e-12)).clamp(1.0, 60.0)
    }
}

/// ln gamma where gamma = F(eta)/exp(eta): n = ni exp((psi_eff-phin)/Vt)
/// with psi_eff = psi + Vt ln gamma_n. Using psi_eff in the SG edge
/// formula makes Jn vanish exactly at constant phin even when degenerate
/// (plain Boltzmann SG would drive spurious equilibrium currents).
fn ln_gamma(eta: f64) -> f64 {
    if eta < -4.0 {
        0.0
    } else {
        fermi_half(eta).ln() - eta
    }
}

/// Ohmic-contact potential offset with Fermi-Dirac statistics: solve
/// charge neutrality n(psi) - p(psi) = Nnet at phin = phip = 0.
fn contact_psi_offset(net: f64, ni: f64, vt: f64, nc: f64, nv: f64) -> f64 {
    let ln_ni_nc = (ni / nc).ln();
    let ln_ni_nv = (ni / nv).ln();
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
    let (w_um, h_um) = match device {
        Device::Mosfet => {
            let w = (6.0 * p.era.feature_um).clamp(0.3, 6.0);
            (w, w / 2.0)
        }
        Device::Bjt | Device::Jfet | Device::Igbt | Device::Scr => (6.0, 3.0),
        _ => {
            let (w_dep, _) = crate::depletion(p, t_k, 0.0);
            let w = (14.0 * w_dep * 1.0e4).clamp(2.0, 24.0);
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
        let left = if i == 0 { h[0] } else { h[i - 1] };
        let right = if i >= h.len() { h[h.len() - 1] } else { h[i] };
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
        btbt_gate: {
            let deg = ((p.na.max(1.0).log10() + p.nd.max(1.0).log10() - 36.0) / 4.0)
                .clamp(0.0, 1.0);
            match device {
                Device::Tunnel | Device::Zener => 0.3 + 0.7 * deg,
                Device::Mosfet => 0.05,
                Device::Bjt => 0.1 + 0.3 * deg,
                Device::Jfet => 0.1,
                Device::Igbt | Device::Scr => 0.2,
                _ => 0.5 * deg,
            }
        },
        btbt_closure_v: if device == Device::Tunnel { 0.35 } else { 10.0 },
        qshift: vec![0.0; n],
        bgn: vec![0.0; n],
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
            let wcap = if device == Device::LedSolar { 0.4 } else { 0.1 };
            g.width_cm = (p.area_cm2 / (h_um * 1.0e-4)).clamp(1.0e-5, wcap);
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
                let vbi_sch = p.barrier_ev - vt * (2.8e19 / p.nd.max(1.0e12)).ln().clamp(0.0, 0.6);
                g.psi_bc[i] = Some((contact_psi_offset(p.nd, ni, vt, nc, nv) - vbi_sch.max(0.05), 0));
                g.fermi_bc[i] = Some(0);
                set_contact(&mut g, nx - 1, y, 1, 2, true);
            }
            g.width_cm = (p.area_cm2 / (h_um * 1.0e-4)).clamp(1.0e-5, 1.0);
        }
        Device::Bjt => {
            g.tau = 5.0e-7;
            for y in 0..ny {
                for x in 0..nx {
                    let u = xs[x];
                    g.net[idx(x, y)] = if u < 0.35 {
                        (p.nd * 200.0).min(2.0e20) // emitter N++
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
                if (0.38..0.48).contains(&u) {
                    set_contact(&mut g, x, 0, 2, 1, true); // base Vbe (top)
                }
            }
            g.width_cm = (p.area_cm2 / (h_um * 1.0e-4)).clamp(1.0e-5, 1.0);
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
                    } else if v < 0.38 && (u < 0.25 || u > 0.75) {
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
                    g.psi_bc[i] = Some((0.0, 1));
                }
                set_contact(&mut g, x, ny - 1, 3, 2, true); // body 0
            }
            // Width into page matches compact-model W = 2*L*geom.
            g.width_cm = 2.0 * p.era.feature_um * 1.0e-4 * input.geom_scale.clamp(0.05, 50.0);
        }
        Device::Jfet => {
            g.tau = 1.0e-7;
            let n_chan = 1.0e16 * 10f64.powf(input.doping_scale) * p.era.doping_mult;
            for y in 0..ny {
                for x in 0..nx {
                    let u = xs[x];
                    let v = ys[y];
                    g.net[idx(x, y)] = if (0.3..0.7).contains(&u) && (v < 0.3 || v > 0.7) {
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
            g.width_cm = 1.0e-3 * input.geom_scale.clamp(0.05, 50.0);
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
                    g.psi_bc[i] = Some((0.0, 1));
                }
            }
            g.width_cm = (p.area_cm2 / (h_um * 1.0e-4)).clamp(1.0e-5, 0.1);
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
            g.width_cm = (p.area_cm2 / (h_um * 1.0e-4)).clamp(1.0e-5, 1.0);
        }
    }
    // Quantum confinement: infinite-well ground-state shift
    // dE = h^2/(8 m* W^2), m*=0.19 m0, W = fin/sheet thickness by era.
    // Applied near the gate surface in the channel, decaying with depth
    // (density-gradient-inspired; pushes inversion charge off the oxide).
    if matches!(device, Device::Mosfet | Device::Igbt) && input.era >= 4 {
        let w_nm = [0.0, 0.0, 0.0, 0.0, 10.0, 7.0, 5.0][input.era.min(6)];
        let de_ev = 0.376 / (0.19 * w_nm * w_nm); // h^2/(8 m0 (1nm)^2)=0.376 eV
        for y in 0..ny {
            for x in 0..nx {
                let u = xs[x];
                if (0.2..0.8).contains(&u) && !g.oxide[idx(x, y)] {
                    let depth_nm = ys[y] * h_um * 1000.0;
                    g.qshift[idx(x, y)] = de_ev * (-depth_nm / (0.5 * w_nm)).exp();
                }
            }
        }
    }
    // Bandgap narrowing (Slotboom-de Graaff): heavy doping shrinks Eg,
    // raising ni_eff^2 by exp(dEg/Vt); split half/half between bands.
    for i in 0..nx * ny {
        let n_dop = g.net[i].abs().max(1.0);
        let l = (n_dop / 1.0e17).ln();
        g.bgn[i] = (0.009 * (l + (l * l + 0.5).sqrt())).clamp(0.0, 0.12);
    }
    g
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
                self.eta_n[i] = (self.psi[i] - self.phin[i] - self.g.qshift[i] ) / self.vt + self.ln_ni_nc;
                self.eta_p[i] = (self.phip[i] - self.psi[i] - 0.5 * self.g.qshift[i] ) / self.vt + self.ln_ni_nv;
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
                self.g.hx[(x - 1).min(nx - 2)],
                self.g.wx[x],
            ),
            (
                if y + 1 < ny { Some(self.idx(x, y + 1)) } else { None },
                self.g.hy[y.min(ny - 2)],
                self.g.wy[y],
            ),
            (
                if y > 0 { Some(self.idx(x, y - 1)) } else { None },
                self.g.hy[(y - 1).min(ny - 2)],
                self.g.wy[y],
            ),
        ]
    }
    /// Poisson solve with Newton-linearised charge (frozen n0/p0 at psi0).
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
            let pivot = a[i * stride + bw];
            let pivot = if pivot.abs() < 1.0e-300 {
                if pivot >= 0.0 { 1.0e-300 } else { -1.0e-300 }
            } else {
                pivot
            };
            a[i * stride + bw] = pivot;
            let r_max = (i + bw + 1).min(n);
            for r in i + 1..r_max {
                let factor = a[r * stride + bw - (r - i)] / pivot;
                if factor == 0.0 {
                    continue;
                }
                a[r * stride + bw - (r - i)] = 0.0;
                for c in i + 1..r_max {
                    a[r * stride + c - r + bw] -= factor * a[i * stride + c - i + bw];
                }
                b[r] -= factor * b[i];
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
    /// Nonlinear Poisson solve (Newton, direct band solve per step).
    /// n/p are functions of psi with quasi-Fermi levels frozen.
    fn solve_poisson(&mut self) -> f64 {
        let mut max_delta = 0.0f64;
        for _ in 0..7 {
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
                            let eps = 2.0 * self.g.eps_r[i] * self.g.eps_r[j]
                                / (self.g.eps_r[i] + self.g.eps_r[j])
                                * EPS0;
                            let c = eps / (h * w);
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
            let scale = if raw_max > 0.45 { 0.45 / raw_max } else { 1.0 };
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
        let bgn_factor = (self.g.bgn[i] / self.vt).exp();
        let g = |eta: f64| {
            if eta < -4.0 {
                1.0
            } else {
                (fermi_half(eta).ln() - eta).exp().clamp(0.0, 1.0)
            }
        };
        bgn_factor * g(self.eta_n[i]) * g(self.eta_p[i])
    }
    fn generation(&self, i: usize, x: usize, y: usize) -> f64 {
        // Photogeneration + impact ionisation (Chynoweth, capped).
        let mut gen = self.g.generation[i];
        let mut e2 = 0.0;
        if x + 1 < self.g.nx {
            e2 += ((self.psi[self.idx(x + 1, y)] - self.psi[i]) / self.g.hx[x]).powi(2);
        }
        if y + 1 < self.g.ny {
            e2 += ((self.psi[self.idx(x, y + 1)] - self.psi[i]) / self.g.hy[y]).powi(2);
        }
        let e = e2.sqrt();
        if e > 0.8 * self.ecrit {
            let alpha = 7.0e5 * (-1.23e6 * (3.0e5 / self.ecrit) / e).exp(); // 1/cm
            let j = Q * (self.mu_n[i] * self.n[i] + self.mu_p[i] * self.p[i]) * e;
            gen += (alpha * j / Q).min(1.0e22);
        }
        gen -= self.btbt_rate_at(i, self.e_nonlocal(x, y, e));
        gen += self.tat_rate_at(i, e);
        gen
    }
    /// Nonlocal BTBT field: WKB tunnelling samples the field along the
    /// tunnelling path Lt = Eg/(qE), not at a point. Average |dpsi/dx|
    /// over +/- Lt/2 along x; ratio to local field clamped for stability.
    fn e_nonlocal(&self, x: usize, y: usize, e_local: f64) -> f64 {
        if e_local <= 2.0e5 {
            return e_local;
        }
        let lt_cm = self.eg_ev / e_local; // Eg[eV] / E[V/cm] = cm
        let mut dist = 0.0;
        let mut dpsi = 0.0;
        let mut xx = x;
        while xx + 1 < self.g.nx && dist < 0.5 * lt_cm {
            dpsi += (self.psi[self.idx(xx + 1, y)] - self.psi[self.idx(xx, y)]).abs();
            dist += self.g.hx[xx];
            xx += 1;
        }
        let mut dist_l = 0.0;
        let mut xx = x;
        while xx > 0 && dist_l < 0.5 * lt_cm {
            dpsi += (self.psi[self.idx(xx, y)] - self.psi[self.idx(xx - 1, y)]).abs();
            dist_l += self.g.hx[xx - 1];
            xx -= 1;
        }
        let total = dist + dist_l;
        if total <= 0.0 {
            return e_local;
        }
        let e_avg = dpsi / total;
        e_avg.clamp(0.7 * e_local, 1.3 * e_local)
    }
    /// Signed net BTBT recombination rate (cm^-3 s^-1): positive =
    /// recombination (forward Esaki tunnelling), negative = pair
    /// generation (reverse Zener tunnelling). Kane field dependence,
    /// sign from quasi-Fermi split, forward band-overlap closure.
    fn btbt_rate_at(&self, i: usize, e: f64) -> f64 {
        if e <= 2.0e5 || self.g.btbt_gate <= 0.0 || self.g.oxide[i] {
            return 0.0;
        }
        let b_eff = self.btbt_b * (1.0 - self.g.bgn[i] / self.eg_ev.max(0.1)).max(0.5).powf(1.5); // BGN lowers Kane B
        let g_kane = (self.btbt_a * e * e * (-b_eff / e).exp()).min(1.0e28);
        let split = self.phip[i] - self.phin[i];
        // Forward: tunnelling window opens with bias, then band overlap
        // closes (Esaki peak/valley). Reverse: generation saturates.
        let window = if split > 0.01 {
            let overlap = (1.0 - split / self.g.btbt_closure_v).clamp(0.0, 1.0);
            ((split - 0.01) / (split + 0.04)) * overlap
        } else if split < -0.01 {
            -((-split - 0.01) / (2.0 * self.vt)).tanh()
        } else {
            0.0
        };
        self.btbt_scale * self.g.btbt_gate * g_kane * window
    }
    /// Trap-assisted tunnelling (Hurkx-flavoured): mid-gap traps let
    /// carriers tunnel in two steps, so generation turns on at much
    /// lower field than direct BTBT. Reverse split only.
    fn tat_rate_at(&self, i: usize, e: f64) -> f64 {
        if e <= 1.0e5 || self.g.oxide[i] {
            return 0.0;
        }
        // Local quasi-Fermi split stays near zero in the depletion
        // region even under reverse bias, so gate on field alone:
        // TAT is field-enhanced generation where E is high.
        (1.0e20 * (-1.2e6 / e).exp()).min(1.0e26)
    }
    fn gen_array(&self) -> Vec<f64> {
        let mut gen = vec![0.0; self.psi.len()];
        for y in 0..self.g.ny {
            for x in 0..self.g.nx {
                let i = self.idx(x, y);
                if !self.g.oxide[i] {
                    gen[i] = self.generation(i, x, y);
                }
            }
        }
        gen
    }
    /// Electron continuity: linear system in n, direct band solve.
    fn solve_electrons(&mut self, gen: &[f64]) {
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
                let mut diag = -Q * a_n;
                for (nb, h, w) in self.neighbors(x, y) {
                    if let Some(j) = nb {
                        if self.g.oxide[j] {
                            continue;
                        }
                        let dpsi = (self.psi[j] + self.vt * ln_gamma(self.eta_n[j]))
                            - (self.psi[i] + self.vt * ln_gamma(self.eta_n[i]));
                        let e_field = ((self.psi[j] - self.psi[i]) / h).abs();
                        let mu = 0.5 * (self.mu_n[i] + self.mu_n[j]);
                        let mu = mu / (1.0 + mu * e_field / self.vsat);
                        let g_e = 0.5
                            * (einstein_factor(self.eta_n[i])
                                + einstein_factor(self.eta_n[j]));
                        let c = Q * mu * self.vt * g_e / (h * w);
                        diag -= c * bernoulli(-dpsi / self.vt);
                        let col = self.oid(j % self.g.nx, j / self.g.nx);
                        a[row * (2 * bw + 1) + col - row + bw] += c * bernoulli(dpsi / self.vt);
                    }
                }
                a[row * (2 * bw + 1) + bw] += diag - Q * self.dt_inv;
                rhs[row] = -Q * (b + gen[i]) - Q * self.n_prev[i] * self.dt_inv;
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
    fn solve_holes(&mut self, gen: &[f64]) {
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
                let mut diag = Q * a_p;
                for (nb, h, w) in self.neighbors(x, y) {
                    if let Some(j) = nb {
                        if self.g.oxide[j] {
                            continue;
                        }
                        let dpsi = (self.psi[j] - self.vt * ln_gamma(self.eta_p[j]))
                            - (self.psi[i] - self.vt * ln_gamma(self.eta_p[i]));
                        let e_field = ((self.psi[j] - self.psi[i]) / h).abs();
                        let mu = 0.5 * (self.mu_p[i] + self.mu_p[j]);
                        let mu = mu / (1.0 + mu * e_field / self.vsat);
                        let g_e = 0.5
                            * (einstein_factor(self.eta_p[i])
                                + einstein_factor(self.eta_p[j]));
                        let c = Q * mu * self.vt * g_e / (h * w);
                        diag += c * bernoulli(dpsi / self.vt);
                        let col = self.oid(j % self.g.nx, j / self.g.nx);
                        a[row * (2 * bw + 1) + col - row + bw] -= c * bernoulli(-dpsi / self.vt);
                    }
                }
                a[row * (2 * bw + 1) + bw] += diag + Q * self.dt_inv;
                rhs[row] = Q * (b + gen[i]) + Q * self.p_prev[i] * self.dt_inv;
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
    /// Damped quasi-Fermi update from solved n/p. Returns max |delta| (V).
    fn update_fermi(&mut self, damp: f64) -> f64 {
        let mut max_d = 0.0f64;
        for i in 0..self.psi.len() {
            if self.g.oxide[i] || self.g.fermi_bc[i].is_some() {
                continue;
            }
            // Floor minority densities at their mass-action equilibrium
            // values so minority quasi-Fermi levels do not drift in
            // degenerate majority regions where n or p solves to ~0.
            let gamma = self.gamma_np(i);
            let n_floor = self.ni * self.ni * gamma / (self.p[i] + self.ni);
            let p_floor = self.ni * self.ni * gamma / (self.n[i] + self.ni);
            let eta_n = fermi_half_inv(self.n[i].max(n_floor).max(1.0e-12) / self.nc);
            let eta_p = fermi_half_inv(self.p[i].max(p_floor).max(1.0e-12) / self.nv);
            let phin_new = self.psi[i] - self.g.qshift[i] - self.vt * (eta_n - self.ln_ni_nc);
            let phip_new = self.psi[i] + self.vt * (eta_p - self.ln_ni_nv);
            let dn = (damp * (phin_new - self.phin[i])).clamp(-0.12, 0.12);
            let dp = (damp * (phip_new - self.phip[i])).clamp(-0.12, 0.12);
            self.phin[i] += dn;
            self.phip[i] += dp;
            // Residual weighted by carrier relevance: minority quasi-Fermi
            // levels in degenerate majority regions (n or p ~ 0) are
            // ill-conditioned and physically irrelevant.
            let wn = self.n[i] / (self.n[i] + 1.0e10);
            let wp = self.p[i] / (self.p[i] + 1.0e10);
            max_d = max_d.max(dn.abs() * wn).max(dp.abs() * wp);
        }
        max_d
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
        let dpsi_n = (self.psi[j] + self.vt * ln_gamma(self.eta_n[j]))
            - (self.psi[i] + self.vt * ln_gamma(self.eta_n[i]));
        let dpsi_p = (self.psi[j] - self.vt * ln_gamma(self.eta_p[j]))
            - (self.psi[i] - self.vt * ln_gamma(self.eta_p[i]));
        let gn = 0.5 * (einstein_factor(self.eta_n[i]) + einstein_factor(self.eta_n[j]));
        let gp = 0.5 * (einstein_factor(self.eta_p[i]) + einstein_factor(self.eta_p[j]));
        let jn = Q * mu_n * self.vt * gn / h
            * (bernoulli(dpsi_n / self.vt) * self.n[j]
                - bernoulli(-dpsi_n / self.vt) * self.n[i]);
        let jp = Q * mu_p * self.vt * gp / h
            * (bernoulli(dpsi_p / self.vt) * self.p[i]
                - bernoulli(-dpsi_p / self.vt) * self.p[j]);
        (jn, jp)
    }
    /// Terminal currents by integrating total current density across
    /// interior control planes offset from the contacts. Integrating the
    /// contact-adjacent edge instead amplifies quasi-Fermi numerical noise
    /// by the majority-carrier conductivity (q*mu*N ~ S/cm), giving
    /// spurious mA at reverse bias; interior planes are well conditioned
    /// because div(Jn+Jp) = 0 in steady state.
    fn plane_flux_x(&self, col: usize) -> f64 {
        // Integral of Jx across vertical plane between col and col+1.
        let mut sum = 0.0;
        for y in 0..self.g.ny {
            let i = self.idx(col, y);
            let j = self.idx(col + 1, y);
            let (jn, jp) = self.edge_current(i, j, self.g.hx[col]);
            sum += (jn + jp) * self.g.wy[y] * self.g.width_cm;
        }
        sum
    }
    fn plane_flux_x_rows(&self, col: usize, y0: usize, y1: usize) -> f64 {
        let mut sum = 0.0;
        for y in y0..=y1 {
            let i = self.idx(col, y);
            let j = self.idx(col + 1, y);
            let (jn, jp) = self.edge_current(i, j, self.g.hx[col]);
            sum += (jn + jp) * self.g.wy[y] * self.g.width_cm;
        }
        sum
    }
    fn plane_flux_y(&self, row: usize, x0: usize, x1: usize) -> f64 {
        // Integral of Jy across horizontal plane between row and row+1.
        let mut sum = 0.0;
        for x in x0..=x1 {
            let i = self.idx(x, row);
            let j = self.idx(x, row + 1);
            let (jn, jp) = self.edge_current(i, j, self.g.hy[row]);
            sum += (jn + jp) * self.g.wx[x] * self.g.width_cm;
        }
        sum
    }
    fn terminal_currents(&self) -> [f64; 4] {
        // Returns [main, other, control, body] currents into the device,
        // integrated across control planes offset a few cells from each
        // contact (see plane_flux_x note on contact noise).
        let nx = self.g.nx;
        let ny = self.g.ny;
        let left = self.plane_flux_x(4);
        let right = self.plane_flux_x(nx - 6);
        let seg = |a: f64, b: f64| {
            (
                (a * (nx - 1) as f64) as usize,
                (b * (nx - 1) as f64) as usize,
            )
        };
        match self.g.device {
            Device::PnDiode | Device::Schottky | Device::Zener | Device::LedSolar
            | Device::Tunnel => [left, -right, 0.0, 0.0],
            Device::Bjt => {
                let (bx0, bx1) = seg(0.30, 0.55);
                let base = self.plane_flux_y(2, bx0, bx1);
                [-right, left, base, 0.0]
            }
            Device::Mosfet => {
                // Channel current across a vertical plane under the gate,
                // top half only (surface channel + pinch-off region).
                let mid = nx / 2;
                let chan = self.plane_flux_x_rows(mid, 1, ny / 2);
                let body = -self.plane_flux_y(ny - 4, 2, nx - 3);
                [-chan, chan, 0.0, body]
            }
            Device::Jfet => {
                let (gx0, gx1) = seg(0.28, 0.72);
                let gate = self.plane_flux_y(2, gx0, gx1)
                    - self.plane_flux_y(ny - 4, gx0, gx1);
                [-right, left, gate, 0.0]
            }
            Device::Igbt => [-right, left, 0.0, 0.0],
            Device::Scr => {
                let (gx0, gx1) = seg(0.50, 0.75);
                let gate = self.plane_flux_y(2, gx0, gx1);
                [left, -right, gate, 0.0]
            }
        }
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
            // Gate current (mA) mapped to a gate junction voltage.
            (v.clamp(0.0, 80.0), (0.55 + 0.012 * vc.max(0.0)).clamp(0.0, 1.15))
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

/// Electrothermal DD: iterate DD solve -> Joule-heating field ->
/// heat equation -> power-weighted Tj -> re-solve DD at Tj (mobility,
/// ni, Vt all shift). Temperature field is spatial; electrical
/// feedback uses the power-weighted mean (documented approximation).
pub fn solve_dd_electrothermal(input: &Input, nx: usize, ny: usize) -> DdOutput {
    let amb = input.temp_c;
    let mut tj = amb;
    let mut out = solve_dd_grid(input, nx, ny);
    for _ in 0..3 {
        let p = params(input);
        out.power_w = (out.solver_v_main * out.i_main).abs()
            + (out.solver_v_ctrl * out.i_ctrl).abs();
        let (dt_grid, dt_avg, dt_max) = thermal_field(&out, p.mat.name);
        // Package/substrate series thermal resistance (era Rth) adds a
        // uniform offset under the spatial field.
        let pkg = out.power_w * p.era.rth_k_w
            / input.geom_scale.clamp(0.2, 10.0).sqrt();
        out.temp_c = dt_grid.iter().map(|d| amb + pkg + d).collect();
        out.tj_avg_c = amb + pkg + dt_avg;
        out.tj_max_c = amb + pkg + dt_max;
        let tj_new = out.tj_avg_c.min(amb + 300.0);
        if (tj_new - tj).abs() < 0.5 {
            break;
        }
        tj += 0.7 * (tj_new - tj);
        let mut hot = *input;
        hot.temp_c = tj;
        out = solve_dd_grid(&hot, nx, ny);
    }
    out
}

/// Steady heat equation on the DD grid: div(k grad dT) = -H with
/// H = |J|*|E| (Joule heating, W/cm^3), bottom edge = substrate heat
/// sink (dT=0), other edges adiabatic. Returns (dT grid, power-weighted
/// mean dT, max dT). k in W/cm/K by material.
fn thermal_field(out: &DdOutput, mat_name: &str) -> (Vec<f64>, f64, f64) {
    let k = match mat_name {
        "Si" | "SiGe" => 1.5,
        "Ge" => 0.6,
        "GaAs" | "GaAsP" | "GaP" | "AlGaInP" => 0.55,
        "SiC" => 3.7,
        "GaN" | "InGaN" => 1.3,
        _ => 1.0,
    };
    let (nx, ny) = (out.nx, out.ny);
    let dx = out.width_um * 1.0e-4 / nx as f64;
    let dy = out.height_um * 1.0e-4 / ny as f64;
    // Heating shape: Joule J*E (E capped at breakdown scale) plus a
    // recombination floor so forward junctions heat too; normalized so
    // integral H dV * slice_width = terminal power exactly.
    let mut h: Vec<f64> = (0..nx * ny)
        .map(|i| {
            10f64.powf(out.logj[i])
                * ((out.efield_kv_cm[i] * 1000.0).min(3.0e5) + 2000.0)
        })
        .collect();
    let cell = dx * dy;
    let integral: f64 = h.iter().sum::<f64>() * cell * out.slice_width_cm;
    if integral > 0.0 && out.power_w > 0.0 {
        let scale = out.power_w / integral;
        for v in h.iter_mut() { *v *= scale; }
    } else {
        for v in h.iter_mut() { *v = 0.0; }
    }
    let mut dt_grid = vec![0.0f64; nx * ny];
    let (ax, ay) = (1.0 / (dx * dx), 1.0 / (dy * dy));
    let denom = 2.0 * (ax + ay);
    for _ in 0..4000 {
        let mut max_change = 0.0f64;
        for y in 0..ny - 1 {
            // bottom row (y = ny-1) is the heat sink, stays 0
            for x in 0..nx {
                let i = y * nx + x;
                let te = dt_grid[y * nx + (x + 1).min(nx - 1)];
                let tw = dt_grid[y * nx + x.saturating_sub(1)];
                let tn = dt_grid[y.saturating_sub(1) * nx + x];
                let ts = dt_grid[(y + 1) * nx + x];
                let new = ((te + tw) * ax + (tn + ts) * ay + h[i] / k) / denom;
                let upd = dt_grid[i] + 1.7 * (new - dt_grid[i]); // SOR
                max_change = max_change.max((upd - dt_grid[i]).abs());
                dt_grid[i] = upd;
            }
        }
        if max_change < 1.0e-7 {
            break;
        }
    }
    let (mut wsum, mut hsum, mut tmax) = (0.0, 0.0, 0.0f64);
    for i in 0..nx * ny {
        wsum += h[i] * dt_grid[i];
        hsum += h[i];
        tmax = tmax.max(dt_grid[i]);
    }
    let tavg = if hsum > 0.0 { wsum / hsum } else { 0.0 };
    (dt_grid, tavg, tmax)
}


pub fn solve_dd_grid(input: &Input, nx: usize, ny: usize) -> DdOutput {
    let p = params(input);
    let t_k = input.temp_c + 273.15;
    let vt = thermal_voltage(t_k);
    let ni = p.mat.ni(t_k);
    let (v_main, v_ctrl, bias_clamped) = clamp_solver_bias(input, &p);
    let geom = build_geom(input, &p, nx, ny, t_k);
    let n_nodes = nx * ny;
    let mut solver = Solver {
        mu_n: geom
            .net
            .iter()
            .map(|net| p.mat.mobility_n(t_k, net.abs()))
            .collect(),
        mu_p: geom
            .net
            .iter()
            .map(|net| p.mat.mobility_p(t_k, net.abs()))
            .collect(),
        psi: geom
            .net
            .iter()
            .map(|net| contact_psi_offset(*net, ni, vt, p.mat.nc(t_k), p.mat.nv(t_k)))
            .collect(),
        phin: vec![0.0; n_nodes],
        phip: vec![0.0; n_nodes],
        n: vec![ni; n_nodes],
        p: vec![ni; n_nodes],
        vt,
        ni,
        vsat: p.mat.vsat,
        ecrit: p.mat.ecrit,
        nc: p.mat.nc(t_k),
        nv: p.mat.nv(t_k),
        ln_ni_nc: (ni / p.mat.nc(t_k)).ln(),
        ln_ni_nv: (ni / p.mat.nv(t_k)).ln(),
        eta_n: vec![-30.0; n_nodes],
        eta_p: vec![-30.0; n_nodes],
        btbt_a: 1.5e20, // recalibrated for nonlocal path-averaged field
        btbt_b: 4.0e6 * (p.mat.eg(t_k) / 1.12).powf(1.5),
        btbt_scale: 0.0,
        eg_ev: p.mat.eg(t_k),
        dt_inv: 0.0,
        n_prev: vec![ni; n_nodes],
        p_prev: vec![ni; n_nodes],
        g: geom,
    };
    solver.apply_bc([0.0, 0.0, 0.0]);
    // Initial quasi-Fermi guess: linear interpolation across the device
    // between main-terminal and zero potentials (helps depletion regions
    // where n/p are tiny and Fermi levels are otherwise ill-conditioned).
    let fermi_guess: Vec<f64> = (0..n_nodes)
        .map(|i| {
            let u = (i % nx) as f64 / (nx - 1) as f64;
            v_main * (1.0 - u) + v_ctrl * 0.25 * (1.0 - (2.0 * u - 1.0).abs())
        })
        .collect();

    // Bias ramping: warm-start each step from the previous solution.
    let max_v = v_main.abs().max(v_ctrl.abs());
    let steps = ((max_v / 0.3).ceil() as usize).clamp(3, 16);
    let mut total_iters = 0usize;
    let mut residual = f64::INFINITY;
    for step in 1..=steps {
        let s = step as f64 / steps as f64;
        let volts = [v_main * s, v_ctrl * s, 0.0];
        if step == 1 {
            for i in 0..n_nodes {
                if solver.g.fermi_bc[i].is_none() && !solver.g.oxide[i] {
                    solver.phin[i] = fermi_guess[i] * s;
                    solver.phip[i] = fermi_guess[i] * s;
                }
            }
        }
        solver.btbt_scale = s;
        solver.apply_bc(volts);
        let outer_max = if step == steps { 60 } else { 8 };
        let mut damp = 0.65f64;
        let mut prev_residual = f64::INFINITY;
        for _ in 0..outer_max {
            total_iters += 1;
            solver.solve_poisson();
            solver.apply_bc(volts);
            let gen = solver.gen_array();
            solver.solve_electrons(&gen);
            solver.solve_holes(&gen);
            residual = solver.update_fermi(damp);
            // Adaptive damping: Gummel iteration can limit-cycle in
            // degenerate junctions; back off when residual grows.
            if residual > prev_residual * 1.2 {
                damp = (damp * 0.6).max(0.12);
            } else {
                damp = (damp * 1.1).min(0.65);
            }
            prev_residual = residual;
            solver.apply_bc(volts);
            if residual < if step == steps { 4.0e-4 } else { 2.0e-3 } {
                break;
            }
        }
    }
    solver.refresh_carriers();
    let converged = residual < 2.0e-3;
    let term = solver.terminal_currents();
    let i_main = term[0];
    let i_ctrl = term[2];
    let i_other = term[1] + term[3];
    let max_i = term.iter().fold(0.0f64, |a, c| a.max(c.abs())).max(1.0e-18);
    let continuity_err = term.iter().sum::<f64>().abs() / max_i;

    // Output fields.
    let mut out = DdOutput {
        nx,
        ny,
        width_um: solver.g.width_um,
        height_um: solver.g.height_um,
        psi: solver.psi.clone(),
        logn: vec![0.0; n_nodes],
        logp: vec![0.0; n_nodes],
        efield_kv_cm: vec![0.0; n_nodes],
        logj: vec![-12.0; n_nodes],
        jx_dir: vec![0.0; n_nodes],
        jy_dir: vec![0.0; n_nodes],
        i_main,
        i_ctrl,
        i_other,
        converged,
        residual,
        iterations: total_iters,
        continuity_err,
        solver_v_main: v_main,
        solver_v_ctrl: v_ctrl,
        bias_clamped,
        max_efield_kv_cm: 0.0,
        inversion_charge_c_cm2: 0.0,
        btbt_current: 0.0,
        qshift_max_ev: solver.g.qshift.iter().cloned().fold(0.0, f64::max),
        tat_current: 0.0,
        bgn_max_ev: solver.g.bgn.iter().cloned().fold(0.0, f64::max),
        max_eta: -30.0,
        temp_c: vec![input.temp_c; n_nodes],
        tj_max_c: input.temp_c,
        tj_avg_c: input.temp_c,
        power_w: 0.0,
        slice_width_cm: solver.g.width_cm,
    };
    for y in 0..ny {
        for x in 0..nx {
            let i = solver.idx(x, y);
            out.logn[i] = solver.n[i].max(1.0).log10();
            out.logp[i] = solver.p[i].max(1.0).log10();
            // E = -grad psi, J from edge currents (central where possible).
            let ex = if x + 1 < nx {
                -(solver.psi[solver.idx(x + 1, y)] - solver.psi[i]) / solver.g.hx[x]
            } else {
                -(solver.psi[i] - solver.psi[solver.idx(x - 1, y)]) / solver.g.hx[x - 1]
            };
            let ey = if y + 1 < ny {
                -(solver.psi[solver.idx(x, y + 1)] - solver.psi[i]) / solver.g.hy[y]
            } else {
                -(solver.psi[i] - solver.psi[solver.idx(x, y - 1)]) / solver.g.hy[y - 1]
            };
            let e = (ex * ex + ey * ey).sqrt();
            out.efield_kv_cm[i] = e / 1.0e3;
            out.max_efield_kv_cm = out.max_efield_kv_cm.max(e / 1.0e3);
            let (jnx, jpx) = if x + 1 < nx {
                solver.edge_current(i, solver.idx(x + 1, y), solver.g.hx[x])
            } else {
                let (a, b) = solver.edge_current(solver.idx(x - 1, y), i, solver.g.hx[x - 1]);
                (a, b)
            };
            let (jny, jpy) = if y + 1 < ny {
                solver.edge_current(i, solver.idx(x, y + 1), solver.g.hy[y])
            } else {
                solver.edge_current(solver.idx(x, y - 1), i, solver.g.hy[y - 1])
            };
            let jx = jnx + jpx;
            let jy = jny + jpy;
            let jm = (jx * jx + jy * jy).sqrt();
            out.logj[i] = jm.max(1.0e-12).log10();
            if jm > 0.0 {
                out.jx_dir[i] = jx / jm;
                out.jy_dir[i] = jy / jm;
            }
        }
    }
    {
        let mut integral = 0.0;
        let mut tat_integral = 0.0;
        for y in 0..ny {
            for x in 0..nx {
                let i = solver.idx(x, y);
                out.max_eta = out.max_eta.max(solver.eta_n[i]).max(solver.eta_p[i]);
                let e = out.efield_kv_cm[i] * 1.0e3;
                integral += solver.btbt_rate_at(i, solver.e_nonlocal(x, y, e)).abs()
                    * solver.g.wx[x]
                    * solver.g.wy[y];
                tat_integral += solver.tat_rate_at(i, e) * solver.g.wx[x] * solver.g.wy[y];
            }
        }
        out.btbt_current = Q * integral * solver.g.width_cm;
        out.tat_current = Q * tat_integral * solver.g.width_cm;
    }
    if Device::from_id(input.device) == Device::Mosfet {
        // Sheet inversion charge: integrate excess electrons in top rows
        // under the gate.
        let mut q_sheet = 0.0;
        let mut cols = 0usize;
        for x in 0..nx {
            let u = x as f64 / (nx - 1) as f64;
            if (0.3..0.7).contains(&u) {
                cols += 1;
                for y in 1..(ny / 3).max(3) {
                    let i = solver.idx(x, y);
                    q_sheet += Q * solver.n[i] * solver.g.wy[y];
                }
            }
        }
        if cols > 0 {
            out.inversion_charge_c_cm2 = q_sheet / cols as f64;
        }
    }
    out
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
    let flat = flat;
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
// Terminal currents add displacement current eps*dE/dt across the
// measurement plane; MOS/IGBT gate current is -dQ_semi/dt (charge
// neutrality: gate charge mirrors semiconductor charge).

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
}

fn make_solver(input: &Input, nx: usize, ny: usize) -> (Solver, Params, f64) {
    let p = params(input);
    let t_k = input.temp_c + 273.15;
    let vt = thermal_voltage(t_k);
    let ni = p.mat.ni(t_k);
    let geom = build_geom(input, &p, nx, ny, t_k);
    let n_nodes = nx * ny;
    let solver = Solver {
        mu_n: geom.net.iter().map(|net| p.mat.mobility_n(t_k, net.abs())).collect(),
        mu_p: geom.net.iter().map(|net| p.mat.mobility_p(t_k, net.abs())).collect(),
        psi: geom
            .net
            .iter()
            .map(|net| contact_psi_offset(*net, ni, vt, p.mat.nc(t_k), p.mat.nv(t_k)))
            .collect(),
        phin: vec![0.0; n_nodes],
        phip: vec![0.0; n_nodes],
        n: vec![ni; n_nodes],
        p: vec![ni; n_nodes],
        vt,
        ni,
        vsat: p.mat.vsat,
        ecrit: p.mat.ecrit,
        nc: p.mat.nc(t_k),
        nv: p.mat.nv(t_k),
        ln_ni_nc: (ni / p.mat.nc(t_k)).ln(),
        ln_ni_nv: (ni / p.mat.nv(t_k)).ln(),
        eta_n: vec![-30.0; n_nodes],
        eta_p: vec![-30.0; n_nodes],
        btbt_a: 1.5e20, // recalibrated for nonlocal path-averaged field
        btbt_b: 4.0e6 * (p.mat.eg(t_k) / 1.12).powf(1.5),
        btbt_scale: 0.0,
        eg_ev: p.mat.eg(t_k),
        dt_inv: 0.0,
        n_prev: vec![ni; n_nodes],
        p_prev: vec![ni; n_nodes],
        g: geom,
    };
    (solver, p, t_k)
}

/// Gummel iterations at fixed terminal voltages; returns residual.
fn gummel(solver: &mut Solver, volts: [f64; 3], outer_max: usize, tol: f64) -> f64 {
    let mut damp = 0.65f64;
    let mut prev_residual = f64::INFINITY;
    let mut residual = f64::INFINITY;
    for _ in 0..outer_max {
        solver.solve_poisson();
        solver.apply_bc(volts);
        let gen = solver.gen_array();
        solver.solve_electrons(&gen);
        solver.solve_holes(&gen);
        residual = solver.update_fermi(damp);
        if residual > prev_residual * 1.2 {
            damp = (damp * 0.6).max(0.12);
        } else {
            damp = (damp * 1.1).min(0.65);
        }
        prev_residual = residual;
        solver.apply_bc(volts);
        if residual < tol {
            break;
        }
    }
    residual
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
    fn semi_charge(&self) -> f64 {
        let mut q = 0.0;
        for y in 0..self.g.ny {
            for x in 0..self.g.nx {
                let i = self.idx(x, y);
                if !self.g.oxide[i] {
                    q += (self.p[i] - self.n[i] + self.g.net[i]) * self.g.wx[x] * self.g.wy[y];
                }
            }
        }
        Q * q * self.g.width_cm
    }
    /// Displacement-current flux across vertical plane at column `col`.
    fn displacement_flux_x(&self, col: usize, psi_prev: &[f64], dt: f64) -> f64 {
        let mut total = 0.0;
        for y in 0..self.g.ny {
            let i = self.idx(col, y);
            let j = self.idx(col + 1, y);
            let h = self.g.hx[col];
            let ex = -(self.psi[j] - self.psi[i]) / h;
            let ex_prev = -(psi_prev[j] - psi_prev[i]) / h;
            let eps = 0.5 * (self.g.eps_r[i] + self.g.eps_r[j]) * EPS0;
            total += eps * (ex - ex_prev) / dt * self.g.wy[y];
        }
        total * self.g.width_cm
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
                let ex = if x + 1 < nx { -(self.psi[self.idx(x + 1, y)] - self.psi[i]) / self.g.hx[x] } else { 0.0 };
                let ey = if y + 1 < ny { -(self.psi[self.idx(x, y + 1)] - self.psi[i]) / self.g.hy[y] } else { 0.0 };
                snap.efield_kv_cm[i] = (ex * ex + ey * ey).sqrt() / 1.0e3;
                let jx = if x + 1 < nx {
                    let (jn, jp) = self.edge_current(i, self.idx(x + 1, y), self.g.hx[x]);
                    jn + jp
                } else { 0.0 };
                let jy = if y + 1 < ny {
                    let (jn, jp) = self.edge_current(i, self.idx(x, y + 1), self.g.hy[y]);
                    jn + jp
                } else { 0.0 };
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
    let (mut solver, p, _t_k) = make_solver(input, nx, ny);
    let clamp = |v: f64, vc: f64| {
        let mut inp = *input;
        inp.v_main = v;
        inp.v_ctrl = vc;
        clamp_solver_bias(&inp, &p)
    };
    let (vm0, vc_0, _) = clamp(v0, vc0);
    let (vm1, vc_1, _) = clamp(v1, vc1);

    // Initial steady state with bias ramping.
    solver.apply_bc([0.0, 0.0, 0.0]);
    let steps = (((vm0.abs().max(vc_0.abs())) / 0.3).ceil() as usize).clamp(3, 16);
    for step in 1..=steps {
        let s = step as f64 / steps as f64;
        solver.btbt_scale = s;
        if step == 1 {
            for i in 0..nx * ny {
                if solver.g.fermi_bc[i].is_none() && !solver.g.oxide[i] {
                    let u = (i % nx) as f64 / (nx - 1) as f64;
                    let guess = vm0 * (1.0 - u) + vc_0 * 0.25 * (1.0 - (2.0 * u - 1.0).abs());
                    solver.phin[i] = guess * s;
                    solver.phip[i] = guess * s;
                }
            }
        }
        gummel(&mut solver, [vm0 * s, vc_0 * s, 0.0], if step == steps { 60 } else { 8 },
               if step == steps { 4.0e-4 } else { 2.0e-3 });
    }
    // Outer KCL for initial steady state with series resistances.
    let (mut vt_main, mut vt_ctrl) = (vm0, vc_0);
    // Secant conductance estimates for the outer KCL Newton iteration:
    // F(Vt) = I_dev(Vt) - (Vs - Vt)/R, dF/dVt = g_dev + 1/R.
    let (mut g_main, mut g_ctrl) = (0.01f64, 0.001f64);
    let (mut prev_im, mut prev_vm) = (f64::NAN, f64::NAN);
    let (mut prev_ic, mut prev_vc) = (f64::NAN, f64::NAN);
    if r_main > 0.0 || r_ctrl > 0.0 {
        for _ in 0..10 {
            solver.refresh_carriers();
            let term = solver.terminal_currents();
            if prev_vm.is_finite() && (vt_main - prev_vm).abs() > 1.0e-6 {
                g_main = ((term[0] - prev_im) / (vt_main - prev_vm)).abs().clamp(1.0e-9, 10.0);
            }
            if prev_vc.is_finite() && (vt_ctrl - prev_vc).abs() > 1.0e-6 {
                g_ctrl = ((term[2] - prev_ic) / (vt_ctrl - prev_vc)).abs().clamp(1.0e-9, 10.0);
            }
            prev_im = term[0]; prev_vm = vt_main;
            prev_ic = term[2]; prev_vc = vt_ctrl;
            let dm = if r_main > 0.0 {
                let f = term[0] - (vm0 - vt_main) / r_main;
                (-f / (g_main + 1.0 / r_main)).clamp(-1.0, 1.0)
            } else { 0.0 };
            let dc = if r_ctrl > 0.0 {
                let f = term[2] - (vc_0 - vt_ctrl) / r_ctrl;
                (-f / (g_ctrl + 1.0 / r_ctrl)).clamp(-0.5, 0.5)
            } else { 0.0 };
            vt_main += dm;
            vt_ctrl += dc;
            gummel(&mut solver, [vt_main, vt_ctrl, 0.0], 14, 2.0e-3);
            if dm.abs() < 1.0e-4 && dc.abs() < 1.0e-4 { break; }
        }
    }
    solver.refresh_carriers();
    solver.btbt_scale = 1.0;
    let term0 = solver.terminal_currents();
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
    let mut dt = t_end / 2.0e5;
    let mut t = 0.0;
    while t < t_end && times.len() < 64 {
        t += dt;
        times.push(t.min(t_end));
        dt *= 1.55;
    }
    let n_steps = times.len();
    let snap_at: Vec<usize> = (0..8).map(|k| k * (n_steps - 1) / 7).collect();

    let mut out = DdTransientOutput {
        nx, ny,
        width_um: solver.g.width_um,
        height_um: solver.g.height_um,
        t_end,
        t: Vec::new(), i_main: Vec::new(), i_ctrl: Vec::new(), q_stored: Vec::new(),
        v_main_term: Vec::new(), v_ctrl_term: Vec::new(), r_main, r_ctrl,
        snapshots: Vec::new(),
        i_initial,
        i_final: 0.0, peak_reverse: 0.0, q_recovered: 0.0, t_half: 0.0,
    };
    let mut q_semi_prev = solver.semi_charge();
    for (k, &tk) in times.iter().enumerate() {
        if k > 0 {
            let dt_k = tk - times[k - 1];
            let frac = (tk / t_ramp).clamp(0.0, 1.0);
            let vs_main = vm0 + (vm1 - vm0) * frac;
            let vs_ctrl = vc_0 + (vc_1 - vc_0) * frac;
            if r_main <= 0.0 { vt_main = vs_main; }
            if r_ctrl <= 0.0 { vt_ctrl = vs_ctrl; }
            let psi_prev = solver.psi.clone();
            solver.n_prev.copy_from_slice(&solver.n);
            solver.p_prev.copy_from_slice(&solver.p);
            solver.dt_inv = 1.0 / dt_k;
            // Outer KCL iteration (mixed-mode): adjust terminal voltages
            // so device current equals current through series resistors.
            let outer = if r_main > 0.0 || r_ctrl > 0.0 { 6 } else { 1 };
            for oi in 0..outer {
                gummel(&mut solver, [vt_main, vt_ctrl, 0.0],
                       if oi + 1 == outer { 9 } else { 5 }, 3.0e-3);
                if oi + 1 < outer {
                    solver.refresh_carriers();
                    let term = solver.terminal_currents();
                    let disp = solver.displacement_flux_x(4, &psi_prev, dt_k);
                    let i_m = match device { Device::Mosfet => term[0], _ => term[0] + disp };
                    let i_c = match device {
                        Device::Mosfet | Device::Igbt => {
                            -(solver.semi_charge() - q_semi_prev) / dt_k
                        }
                        _ => term[2],
                    };
                    if prev_vm.is_finite() && (vt_main - prev_vm).abs() > 1.0e-6 {
                        g_main = ((i_m - prev_im) / (vt_main - prev_vm)).abs().clamp(1.0e-9, 10.0);
                    }
                    if prev_vc.is_finite() && (vt_ctrl - prev_vc).abs() > 1.0e-6 {
                        g_ctrl = ((i_c - prev_ic) / (vt_ctrl - prev_vc)).abs().clamp(1.0e-9, 10.0);
                    }
                    prev_im = i_m; prev_vm = vt_main;
                    prev_ic = i_c; prev_vc = vt_ctrl;
                    if r_main > 0.0 {
                        let f = i_m - (vs_main - vt_main) / r_main;
                        vt_main += (-f / (g_main + 1.0 / r_main)).clamp(-0.2, 0.2);
                    }
                    if r_ctrl > 0.0 {
                        let f = i_c - (vs_ctrl - vt_ctrl) / r_ctrl;
                        vt_ctrl += (-f / (g_ctrl + 1.0 / r_ctrl)).clamp(-0.1, 0.1);
                    }
                }
            }
            solver.dt_inv = 0.0;
            solver.refresh_carriers();
            let term = solver.terminal_currents();
            let disp = solver.displacement_flux_x(4, &psi_prev, dt_k);
            let i_main = match device {
                Device::Mosfet => term[0],
                _ => term[0] + disp,
            };
            let q_semi = solver.semi_charge();
            let i_ctrl_dev = match device {
                Device::Mosfet | Device::Igbt => -(q_semi - q_semi_prev) / dt_k,
                _ => term[2],
            };
            // With series resistance the true circuit current is the
            // resistor current (device plane-flux extraction is noisy).
            let i_main = if r_main > 0.0 { (vs_main - vt_main) / r_main } else { i_main };
            let i_ctrl = if r_ctrl > 0.0 { (vs_ctrl - vt_ctrl) / r_ctrl } else { i_ctrl_dev };
            q_semi_prev = q_semi;
            out.t.push(tk);
            out.i_main.push(i_main);
            out.i_ctrl.push(i_ctrl);
            out.q_stored.push(solver.stored_charge());
            out.v_main_term.push(vt_main);
            out.v_ctrl_term.push(vt_ctrl);
            if snap_at.contains(&k) {
                out.snapshots.push(solver.snapshot(tk));
            }
        } else {
            out.t.push(0.0);
            out.i_main.push(i_initial);
            out.i_ctrl.push(term0[2]);
            out.q_stored.push(solver.stored_charge());
            out.v_main_term.push(vt_main);
            out.v_ctrl_term.push(vt_ctrl);
            out.snapshots.push(solver.snapshot(0.0));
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
    flat
}
