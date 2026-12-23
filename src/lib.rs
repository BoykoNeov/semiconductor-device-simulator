//! Semiconductor device physics core.
//!
//! One zero-crate Rust core powers three front ends:
//!   * `semi`      — desktop CLI (I-V tables, profiles, validation anchors)
//!   * `semi-gui`  — desktop GUI executable (embedded UI, native core via HTTP)
//!   * WASM        — the interactive browser space (identical physics)
//!
//! Model level: analytic / compact-model device physics (depletion
//! approximation, Shockley + recombination + avalanche, Ebers-Moll/Gummel-Poon
//! flavour BJT, EKV-flavoured MOSFET, two-transistor SCR, thermionic
//! Schottky, Esaki tunnel diode) plus electrothermal self-heating and
//! failure-mechanism stress ratios (avalanche, thermal runaway, TDDB,
//! electromigration, hot carrier, latch-up, ESD, SOA/second breakdown).
//! It is a teaching / intuition simulator, not a TCAD replacement: every
//! simplification is documented in docs/PHYSICS.md and pinned by validation
//! anchors in `validate()` / the test suite.

pub mod circuit;
pub mod dd;
pub mod spice;
pub mod wasm;
pub use spice::{flatten_mc, monte_carlo, spice_model, spice_to_json};
pub use circuit::{circuit_to_json, flatten_circuit, solve_circuit, CircuitOutput, CircuitParams};
pub use dd::{
    fermi_half, fermi_half_deriv, fermi_half_inv, flatten_dd_transient, solve_dd,
    solve_dd_grid, solve_dd_transient, solve_dd_transient_ext, DdOutput, DdTransientOutput,
};

pub const N_PROFILE: usize = 96;
pub const N_IV: usize = 161;
pub const N_TRAN: usize = 96;
pub const N_HEADER: usize = 64;

pub const Q: f64 = 1.602_176_634e-19; // C
pub const K_B: f64 = 1.380_649e-23; // J/K
pub const EPS0: f64 = 8.854_187_8128e-14; // F/cm

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub enum Device {
    PnDiode = 0,
    Schottky = 1,
    Zener = 2,
    LedSolar = 3,
    Tunnel = 4,
    Bjt = 5,
    Mosfet = 6,
    Jfet = 7,
    Igbt = 8,
    Scr = 9,
}

impl Device {
    pub fn from_id(id: usize) -> Device {
        match id {
            1 => Device::Schottky,
            2 => Device::Zener,
            3 => Device::LedSolar,
            4 => Device::Tunnel,
            5 => Device::Bjt,
            6 => Device::Mosfet,
            7 => Device::Jfet,
            8 => Device::Igbt,
            9 => Device::Scr,
            _ => Device::PnDiode,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Device::PnDiode => "PN diode",
            Device::Schottky => "Schottky diode",
            Device::Zener => "Zener / avalanche diode",
            Device::LedSolar => "LED / solar cell",
            Device::Tunnel => "Tunnel (Esaki) diode",
            Device::Bjt => "BJT (NPN)",
            Device::Mosfet => "MOSFET (NMOS)",
            Device::Jfet => "JFET (N-channel)",
            Device::Igbt => "IGBT",
            Device::Scr => "Thyristor (SCR)",
        }
    }
    /// (main-bias min, main-bias max, control min, control max) for UIs.
    pub fn bias_ranges(self) -> (f64, f64, f64, f64) {
        match self {
            Device::PnDiode => (-30.0, 1.2, 0.0, 0.0),
            Device::Schottky => (-30.0, 1.0, 0.0, 0.0),
            Device::Zener => (-12.0, 1.2, 0.0, 0.0),
            Device::LedSolar => (-6.0, 4.5, 0.0, 0.0),
            Device::Tunnel => (-0.6, 1.0, 0.0, 0.0),
            Device::Bjt => (0.0, 30.0, 0.0, 1.0),
            Device::Mosfet => (0.0, 12.0, 0.0, 5.0),
            Device::Jfet => (0.0, 20.0, -5.0, 0.5),
            Device::Igbt => (0.0, 60.0, 0.0, 15.0),
            Device::Scr => (0.0, 60.0, 0.0, 50.0), // control = gate current, mA
        }
    }
    pub fn is_diode_like(self) -> bool {
        matches!(
            self,
            Device::PnDiode | Device::Schottky | Device::Zener | Device::LedSolar | Device::Tunnel
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Input {
    pub device: usize,
    pub era: usize, // 0..=6, generation within the device family
    pub v_main: f64, // diode V / Vce / Vds / Vak ...
    pub v_ctrl: f64, // Vbe / Vgs / Vge / Ig(mA for SCR)
    pub temp_c: f64, // ambient
    pub doping_scale: f64, // log10 multiplier, -1..=1
    pub geom_scale: f64, // area / W multiplier, 0.05..=1e5 (power parts)
    pub light: f64, // 0..=1 (suns for solar, normalised drive for LED view)
    pub stress_hours: f64, // operating time at this stress (ageing)
    pub esd_kv: f64, // human-body-model ESD pulse amplitude
    pub dvdt: f64, // V/us, for latch-up / SCR triggering
}

impl Default for Input {
    fn default() -> Self {
        Input {
            device: 0,
            era: 3,
            v_main: 0.7,
            v_ctrl: 0.75,
            temp_c: 25.0,
            doping_scale: 0.0,
            geom_scale: 1.0,
            light: 0.0,
            stress_hours: 1000.0,
            esd_kv: 0.0,
            dvdt: 1.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Output {
    pub device: usize,
    pub era: usize,
    pub current: f64,       // A, main terminal
    pub ctrl_current: f64,  // A, base/gate
    pub power_w: f64,
    pub tj_c: f64,
    pub vbi_or_vth: f64,
    pub depletion_um: f64,
    pub emax_kv_cm: f64,
    pub capacitance_pf: f64,
    pub gm_ms: f64,
    pub gds_ms: f64,
    pub ft_ghz: f64,
    pub gain: f64, // beta / gm-gds / rectification ratio, per device
    pub vbr: f64,
    pub leakage_a: f64,
    pub wavelength_nm: f64,
    pub optical_mw: f64,
    pub photocurrent_a: f64,
    pub verdict: usize, // 0 safe 1 stressed 2 failing 3 destroyed
    pub dominant_failure: usize,
    pub v_ratio: f64,
    pub tj_ratio: f64,
    pub soa_ratio: f64,
    pub em_ratio: f64,
    pub oxide_ratio: f64,
    pub latch_ratio: f64,
    pub esd_ratio: f64,
    pub runaway_ratio: f64,
    pub mttf_h: f64,
    pub degradation_pct: f64,
    pub delay_ns: f64,
    pub storage_ns: f64,
    pub rise_ns: f64,
    pub fall_ns: f64,
    pub drift_velocity_cm_s: f64,
    pub regime: usize,
    pub alpha_or_inversion: f64,
    pub eg_ev: f64,
    pub log10_ni: f64,
    pub mu_n: f64,
    pub feature_um: f64,
    pub area_cm2: f64,
    pub rs_ohm: f64,
    pub is_a: f64,
    pub ideality: f64,
    pub temp_eff_k: f64,
    pub iv_vmin: f64,
    pub iv_vmax: f64,
    pub charge_pc: f64,
    pub e_switch_pj: f64,
    pub efficiency_pct: f64,
    pub imax_a: f64,
    pub pmax_w: f64,
    pub j_a_cm2: f64,
    pub subthreshold_mv_dec: f64,
    pub early_or_lambda: f64,
    pub holding_a: f64,
    pub tran_window_ns: f64, // real time spanned by tran_t = 0..1
    // 1-D internal profiles, x in [-1, 1]
    pub x: Vec<f64>,
    pub phi: Vec<f64>,        // electrostatic potential, V
    pub ec: Vec<f64>,         // conduction band edge, eV (relative)
    pub ev: Vec<f64>,         // valence band edge, eV
    pub efn: Vec<f64>,        // electron quasi-Fermi level, eV
    pub efp: Vec<f64>,        // hole quasi-Fermi level, eV
    pub logn: Vec<f64>,       // log10 electron concentration, cm^-3
    pub logp: Vec<f64>,       // log10 hole concentration, cm^-3
    pub efield: Vec<f64>,     // kV/cm
    pub jn_frac: Vec<f64>,    // electron share of current density
    pub doping: Vec<f64>,     // signed log10 |N|, + donor / - acceptor
    pub iv_v: Vec<f64>,
    pub iv_i: Vec<f64>,
    pub tran_t: Vec<f64>, // normalised 0..1
    pub tran_in: Vec<f64>,
    pub tran_out: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
pub struct Material {
    pub name: &'static str,
    pub eg300: f64,     // eV
    pub d_eg_dt: f64,   // eV/K, approx linear
    pub ni300: f64,     // cm^-3
    pub eps_r: f64,
    pub mu_n: f64,      // cm^2/Vs, low doping, 300 K
    pub mu_p: f64,
    pub vsat: f64,      // cm/s
    pub ecrit: f64,     // V/cm
    pub tj_max: f64,    // degC, practical junction limit
    pub nc300: f64,     // conduction-band effective DOS, cm^-3 at 300 K
    pub nv300: f64,     // valence-band effective DOS, cm^-3 at 300 K
    pub k_th: f64,      // thermal conductivity, W/(cm K) at 300 K
}

pub const SI: Material = Material { name: "Silicon", eg300: 1.12, d_eg_dt: -2.7e-4, ni300: 1.0e10, eps_r: 11.7, mu_n: 1350.0, mu_p: 480.0, vsat: 1.0e7, ecrit: 3.0e5, tj_max: 150.0, nc300: 2.800e+19, nv300: 1.040e+19, k_th: 1.48 };
pub const GE: Material = Material { name: "Germanium", eg300: 0.66, d_eg_dt: -3.9e-4, ni300: 2.4e13, eps_r: 16.0, mu_n: 3900.0, mu_p: 1900.0, vsat: 6.0e6, ecrit: 1.0e5, tj_max: 85.0, nc300: 1.040e+19, nv300: 6.000e+18, k_th: 0.6 };
pub const GAAS: Material = Material { name: "GaAs", eg300: 1.42, d_eg_dt: -4.5e-4, ni300: 1.8e6, eps_r: 12.9, mu_n: 8500.0, mu_p: 400.0, vsat: 1.0e7, ecrit: 4.0e5, tj_max: 150.0, nc300: 4.700e+17, nv300: 7.000e+18, k_th: 0.46 };
pub const SIC: Material = Material { name: "4H-SiC", eg300: 3.26, d_eg_dt: -3.0e-4, ni300: 8.0e-9, eps_r: 9.7, mu_n: 900.0, mu_p: 115.0, vsat: 2.0e7, ecrit: 2.5e6, tj_max: 175.0, nc300: 1.700e+19, nv300: 2.500e+19, k_th: 3.7 };
pub const GAN: Material = Material { name: "GaN", eg300: 3.40, d_eg_dt: -6.0e-4, ni300: 1.0e-10, eps_r: 9.5, mu_n: 1200.0, mu_p: 30.0, vsat: 2.5e7, ecrit: 3.3e6, tj_max: 175.0, nc300: 2.300e+18, nv300: 1.800e+19, k_th: 1.3 };
pub const SELENIUM: Material = Material { name: "Selenium", eg300: 1.74, d_eg_dt: -2.0e-4, ni300: 2.4e4, eps_r: 6.0, mu_n: 10.0, mu_p: 10.0, vsat: 1.0e6, ecrit: 1.0e5, tj_max: 75.0, nc300: 1.000e+19, nv300: 1.000e+19, k_th: 0.005 };
pub const GALENA: Material = Material { name: "Galena (PbS)", eg300: 0.41, d_eg_dt: 4.0e-4, ni300: 1.0e15, eps_r: 17.0, mu_n: 600.0, mu_p: 600.0, vsat: 1.0e6, ecrit: 5.0e4, tj_max: 60.0, nc300: 2.000e+18, nv300: 2.000e+18, k_th: 0.025 };
pub const GAASP: Material = Material { name: "GaAsP", eg300: 1.90, d_eg_dt: -4.0e-4, ni300: 3.1e2, eps_r: 11.0, mu_n: 500.0, mu_p: 100.0, vsat: 8.0e6, ecrit: 4.0e5, tj_max: 125.0, nc300: 8.000e+17, nv300: 1.000e+19, k_th: 0.15 };
pub const GAP: Material = Material { name: "GaP", eg300: 2.26, d_eg_dt: -4.5e-4, ni300: 1.7, eps_r: 11.0, mu_n: 300.0, mu_p: 100.0, vsat: 8.0e6, ecrit: 5.0e5, tj_max: 125.0, nc300: 1.700e+19, nv300: 1.500e+19, k_th: 1.1 };
pub const ALGAINP: Material = Material { name: "AlGaInP", eg300: 2.0, d_eg_dt: -4.0e-4, ni300: 45.0, eps_r: 11.0, mu_n: 500.0, mu_p: 100.0, vsat: 8.0e6, ecrit: 5.0e5, tj_max: 125.0, nc300: 8.000e+17, nv300: 1.000e+19, k_th: 0.1 };
pub const INGAN: Material = Material { name: "InGaN", eg300: 2.75, d_eg_dt: -5.0e-4, ni300: 5.0e-5, eps_r: 9.5, mu_n: 300.0, mu_p: 10.0, vsat: 2.0e7, ecrit: 3.0e6, tj_max: 125.0, nc300: 2.000e+18, nv300: 2.000e+19, k_th: 0.5 };
pub const SIGE: Material = Material { name: "SiGe HBT", eg300: 1.0, d_eg_dt: -2.7e-4, ni300: 1.0e11, eps_r: 12.0, mu_n: 1800.0, mu_p: 600.0, vsat: 1.0e7, ecrit: 3.0e5, tj_max: 125.0, nc300: 2.800e+19, nv300: 1.040e+19, k_th: 0.6 };
pub const MOS2: Material = Material { name: "MoS2 (2D)", eg300: 1.80, d_eg_dt: -4.0e-4, ni300: 7.7e2, eps_r: 7.0, mu_n: 50.0, mu_p: 20.0, vsat: 5.0e6, ecrit: 1.0e6, tj_max: 125.0, nc300: 1.000e+18, nv300: 1.000e+18, k_th: 0.35 };

impl Material {
    pub fn eg(&self, t_k: f64) -> f64 {
        (self.eg300 + self.d_eg_dt * (t_k - 300.0)).max(0.1)
    }
    pub fn nc(&self, t_k: f64) -> f64 {
        self.nc300 * (t_k / 300.0).powf(1.5)
    }
    pub fn nv(&self, t_k: f64) -> f64 {
        self.nv300 * (t_k / 300.0).powf(1.5)
    }
    pub fn ni(&self, t_k: f64) -> f64 {
        // ni(T) anchored at 300 K: T^3/2 prefactor + Boltzmann gap term
        // exp(-Eg(T)/2kT + Eg(300)/2k300). The gap must be evaluated at
        // each end's own temperature, otherwise the dEg/dT contribution is
        // lost and hot ni (hence leakage) comes out low.
        let two_k = 2.0 * K_B / Q;
        let arg = self.eg300 / (two_k * 300.0) - self.eg(t_k) / (two_k * t_k);
        self.ni300 * (t_k / 300.0).powf(1.5) * arg.clamp(-120.0, 120.0).exp()
    }
    pub fn mobility_n(&self, t_k: f64, doping: f64) -> f64 {
        // Lattice scattering ~T^-3/2, impurity scattering roll-off with doping.
        let mu = self.mu_n * (300.0 / t_k).powf(1.5);
        let mu_min = 0.08 * self.mu_n;
        mu_min + (mu - mu_min) / (1.0 + (doping / 1.0e17).powf(0.7))
    }
    pub fn mobility_p(&self, t_k: f64, doping: f64) -> f64 {
        let mu = self.mu_p * (300.0 / t_k).powf(1.5);
        let mu_min = 0.08 * self.mu_p;
        mu_min + (mu - mu_min) / (1.0 + (doping / 1.0e17).powf(0.7))
    }
}

/// Era (generation) presets. The same seven slots mean different history for
/// each family; the UI labels them, the core applies the physics: material,
/// feature size, doping, leakage quality, speed, breakdown, package thermal.
#[derive(Clone, Copy, Debug)]
pub struct Era {
    pub feature_um: f64,
    pub doping_mult: f64,
    pub leakage_mult: f64,
    pub speed_mult: f64,
    pub vbr_mult: f64,
    pub rs_mult: f64,
    pub ideality: f64,
    pub rth_k_w: f64,
    pub imax_a: f64,
    pub tox_nm: f64, // gate oxide (MOS family)
    pub beta: f64,   // BJT family
    pub vth: f64,    // MOS family
}

pub const ERAS: [Era; 7] = [
    Era { feature_um: 1000.0, doping_mult: 0.02, leakage_mult: 100.0, speed_mult: 0.001, vbr_mult: 0.25, rs_mult: 200.0, ideality: 2.2, rth_k_w: 120.0, imax_a: 0.01, tox_nm: 500.0, beta: 12.0, vth: 6.0 },
    Era { feature_um: 300.0, doping_mult: 0.08, leakage_mult: 30.0, speed_mult: 0.01, vbr_mult: 0.4, rs_mult: 40.0, ideality: 1.9, rth_k_w: 90.0, imax_a: 0.1, tox_nm: 200.0, beta: 30.0, vth: 4.0 },
    Era { feature_um: 100.0, doping_mult: 0.3, leakage_mult: 10.0, speed_mult: 0.06, vbr_mult: 0.6, rs_mult: 8.0, ideality: 1.6, rth_k_w: 70.0, imax_a: 0.5, tox_nm: 100.0, beta: 60.0, vth: 3.0 },
    Era { feature_um: 10.0, doping_mult: 1.0, leakage_mult: 1.0, speed_mult: 0.35, vbr_mult: 1.0, rs_mult: 1.0, ideality: 1.15, rth_k_w: 50.0, imax_a: 1.0, tox_nm: 50.0, beta: 120.0, vth: 1.8 },
    Era { feature_um: 1.0, doping_mult: 2.5, leakage_mult: 0.25, speed_mult: 3.0, vbr_mult: 1.25, rs_mult: 0.35, ideality: 1.05, rth_k_w: 35.0, imax_a: 3.0, tox_nm: 12.0, beta: 200.0, vth: 0.9 },
    Era { feature_um: 0.05, doping_mult: 6.0, leakage_mult: 0.05, speed_mult: 40.0, vbr_mult: 2.2, rs_mult: 0.08, ideality: 1.01, rth_k_w: 20.0, imax_a: 10.0, tox_nm: 2.0, beta: 400.0, vth: 0.38 },
    Era { feature_um: 0.01, doping_mult: 10.0, leakage_mult: 0.02, speed_mult: 120.0, vbr_mult: 3.0, rs_mult: 0.03, ideality: 1.0, rth_k_w: 12.0, imax_a: 20.0, tox_nm: 1.6, beta: 320.0, vth: 0.30 },
];

pub fn material_for(device: Device, era: usize) -> Material {
    let e = era.min(6);
    match device {
        Device::PnDiode | Device::Schottky | Device::Zener | Device::Tunnel => match e {
            0 => GALENA,
            1 => SELENIUM,
            2 => GE,
            3 | 4 => SI,
            5 => SIC,
            _ => GAN,
        },
        Device::LedSolar => match e {
            0 => SI,      // 1954 Bell Labs silicon solar cell
            1 => GAASP,   // 1962 red LED
            2 => GAP,     // 1970s green LED
            3 => ALGAINP, // 1990 high-brightness red/amber
            4 => INGAN,   // 1993 blue LED -> white lighting
            _ => INGAN,   // micro-LED / modern high-efficiency
        },
        Device::Bjt => match e {
            0 | 1 => GE,
            2..=4 => SI,
            _ => SIGE,
        },
        Device::Igbt | Device::Scr => match e {
            0 | 1 => GE,
            2..=5 => SI,
            _ => SIC,
        },
        Device::Mosfet | Device::Jfet => match e {
            0 => GE,
            6 => MOS2,
            _ => SI,
        },
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub mat: Material,
    pub era: Era,
    pub na: f64,
    pub nd: f64,
    pub area_cm2: f64,
    pub rs: f64,
    pub vbr: f64,
    pub barrier_ev: f64, // Schottky
    pub vz: f64,         // Zener
}

pub fn params(input: &Input) -> Params {
    let device = Device::from_id(input.device);
    let era = ERAS[input.era.min(6)];
    let mat = material_for(device, input.era);
    let dscale = 10f64.powf(input.doping_scale.clamp(-1.5, 1.5)) * era.doping_mult;
    let (na0, nd0) = match device {
        Device::Tunnel => (1.0e20, 1.0e20), // degenerate: Fermi levels in bands
        Device::Zener => (5.0e18, 5.0e17),  // heavy doping -> tunnelling
        Device::LedSolar => (1.0e17, 1.0e16),
        Device::Bjt => (5.0e17, 2.0e16), // base / collector-ish
        Device::Mosfet | Device::Jfet => (1.0e16, 1.0e20), // body / S-D
        Device::Igbt | Device::Scr => (1.0e17, 1.0e14), // drift region light
        _ => (1.0e17, 1.0e16),
    };
    let na = (na0 * dscale).clamp(1.0e12, 2.0e20);
    let mut nd = (nd0 * dscale).clamp(1.0e12, 2.0e20);
    if input.era >= 5 && matches!(device, Device::PnDiode | Device::Schottky | Device::Igbt | Device::Scr) {
        nd = 2.0e15 * 10f64.powf(input.doping_scale.clamp(-1.5, 1.5)); // light drift region holds the volts
    }
    let era_area = [0.01, 0.2, 0.05, 1.0, 1.0, 2.0, 2.0][input.era.min(6)];
    let area = 3.0e-4 * era_area * input.geom_scale.clamp(0.05, 100000.0)
        * match device {
            Device::Igbt | Device::Scr => 30.0,
            Device::LedSolar => 100.0,
            Device::Mosfet => 0.001,
            Device::Bjt => 0.02,
            Device::Jfet => 0.01,
            _ => 1.0,
        };
    let rs = (match device {
        Device::LedSolar => 8.0,
        Device::Igbt | Device::Scr => 0.05,
        Device::Tunnel => 5.0,
        _ => 1.0,
    }) * era.rs_mult
        / input.geom_scale.clamp(0.05, 100000.0);
    // Empirical one-sided abrupt-junction breakdown (Sze-style scaling):
    // Vbr ~ Eg^1.5 / sqrt(N_light), normalised so Si @1e16 -> ~55 V.
    let n_light = na.min(nd);
    let vbr_era_mult = if mat.eg300 > 2.0 { 1.0 } else { era.vbr_mult };
    let mut vbr = 55.0 * (mat.eg300 / 1.12).powf(1.5) * (1.0e16 / n_light).sqrt() * vbr_era_mult;
    match device {
        Device::Zener => vbr = 5.6 * era.vbr_mult.max(0.5),
        Device::Tunnel => vbr = 0.5,
        Device::Mosfet => {
            // Logic generations trade voltage for speed; power eras keep volts.
            vbr = [30.0, 25.0, 20.0, 15.0, 7.0, 2.5, 1.8][input.era.min(6)];
        }
        Device::Bjt => vbr = (vbr * 0.7).clamp(4.0, 120.0),
        Device::Igbt | Device::Scr => vbr = (300.0 * era.vbr_mult).clamp(30.0, 1700.0),
        Device::LedSolar => vbr = 8.0 * era.vbr_mult,
        _ => {}
    }
    Params {
        mat,
        era,
        na,
        nd,
        area_cm2: area,
        rs,
        vbr: vbr.clamp(0.3, 3000.0),
        barrier_ev: (0.65 * mat.eg300 / 1.12).min(1.3),
        vz: 5.6 * era.vbr_mult.max(0.5),
    }
}

/// Junction-to-ambient thermal resistance (K/W), package Rth scaled with
/// die size. One definition for the compact and drift-diffusion layers.
pub fn rth_eff(input: &Input, p: &Params) -> f64 {
    p.era.rth_k_w / input.geom_scale.clamp(0.2, 10000.0).sqrt()
}

/// Gate oxide thickness: logic oxides scale with the era, but a power
/// device driven at 15 V keeps a thick one.
pub fn tox_nm(device: Device, p: &Params) -> f64 {
    if device == Device::Igbt { p.era.tox_nm.max(80.0) } else { p.era.tox_nm }
}

/// MOS / IGBT threshold voltage at temperature (about -0.8 mV/K).
pub fn vth_at(device: Device, p: &Params, t_k: f64) -> f64 {
    let v0 = if device == Device::Igbt { p.era.vth.max(3.5) } else { p.era.vth };
    v0 - 0.8e-3 * (t_k - 298.15)
}

/// Bias across the junction that holds the device's depletion region
/// (forward positive): the junction itself for diodes, base-collector for
/// the BJT, body-drain for the MOSFET, gate-drain for the JFET and the
/// blocking centre junction for IGBT / SCR.
pub fn junction_bias(input: &Input, regime: usize) -> f64 {
    let (v, vc) = (input.v_main, input.v_ctrl);
    match Device::from_id(input.device) {
        Device::Bjt => vc.min(0.8) - v,
        Device::Mosfet => -v.max(0.0),
        Device::Jfet => vc - v,
        Device::Igbt => -v.max(0.0),
        Device::Scr => if regime == 5 { 0.0 } else { -v.max(0.0) },
        _ => v,
    }
}

/// Photocurrent density (A/cm^2) of an ideal absorber of gap `eg` under one
/// sun: 5778 K blackbody normalised to 100 mW/cm^2, one pair per photon
/// above the gap (39 mA/cm^2 for silicon).
pub fn sun_photocurrent(eg: f64) -> f64 {
    let kt_sun = K_B / Q * 5778.0;
    let x = eg / kt_sun;
    // Integral of x^2/(e^x - 1) from x to infinity, as a series.
    let flux: f64 = (1..=12)
        .map(|k| {
            let k = k as f64;
            (-k * x).exp() * (x * x / k + 2.0 * x / (k * k) + 2.0 / (k * k * k))
        })
        .sum();
    0.1 / kt_sun * flux / (std::f64::consts::PI.powi(4) / 15.0)
}

/// JFET pinch-off voltage.
pub const JFET_VP: f64 = -3.0;
const MOS_N: f64 = 1.25; // subthreshold / body-effect factor

struct MosBias {
    qf: f64,  // normalised source inversion charge
    qr: f64,  // normalised drain inversion charge
    vp: f64,  // pinch-off voltage (= Vdsat in strong inversion)
    cox: f64, // F/cm^2
    l_cm: f64,
    w_cm: f64,
    id: f64, // A, before channel-length modulation
}

/// EKV charge-sheet MOSFET: one expression from weak to strong inversion,
/// I = 2 n k Vt^2 (qf^2 - qr^2), with Sodini velocity saturation using
/// Ec = 2 vsat / mu. Tends to W Cox Vov vsat for short channels.
fn mos_bias(input: &Input, p: &Params, t_k: f64, vgs: f64, vds: f64) -> MosBias {
    let vt = thermal_voltage(t_k);
    let cox = 3.9 * EPS0 / (p.era.tox_nm * 1.0e-7);
    let l_cm = (p.era.feature_um * 1.0e-4).max(5.0e-7);
    let w_cm = 2.0 * l_cm * input.geom_scale.clamp(0.05, 100000.0);
    let mu = p.mat.mobility_n(t_k, 1.0e17);
    let k = mu * cox * w_cm / l_cm; // A/V^2
    // DIBL: drain lowers the source barrier in short channels.
    let dibl = (0.004 / (p.era.feature_um + 0.02)).min(0.15);
    let vp = (vgs - vth_at(Device::Mosfet, p, t_k) + dibl * vds) / MOS_N;
    let q_of = |v: f64| {
        let a = (vp - v) / (2.0 * vt);
        if a > 40.0 { a } else { a.exp().ln_1p() }
    };
    let ec_l = 2.0 * p.mat.vsat / mu * l_cm;
    // Once carriers move at vsat the drain-end charge stops falling; it holds
    // at the value where the current below is largest.
    let qf = q_of(0.0);
    let b = 2.0 * vt / ec_l;
    let q_sat = (1.0 + b * qf - (1.0 + 2.0 * b * qf).sqrt()) / b;
    let qr = q_of(vds).max(q_sat);
    let id = 2.0 * MOS_N * k * vt * vt * (qf * qf - qr * qr)
        / (1.0 + b * (qf - qr));
    MosBias { qf, qr, vp, cox, l_cm, w_cm, id }
}

/// Drain current; antisymmetric in Vds (source and drain swap roles), so
/// circuit solvers can overshoot a rail without hitting a dead zone.
fn mos_id(input: &Input, p: &Params, t_k: f64, vgs: f64, vds: f64) -> f64 {
    if vds < 0.0 {
        return -mos_id(input, p, t_k, vgs - vds, -vds);
    }
    let lambda = 0.02 / p.era.feature_um.max(0.01).powf(0.35);
    let m = mos_bias(input, p, t_k, vgs, vds);
    // Pairs generated in the reverse-biased drain junction (2 L long, at
    // most 20 um, by W; lifetime 2 us) reach the
    // drain whatever the gate does; this sets the off current of long channels.
    let i_gen = Q * p.mat.ni(t_k) * depletion(p, t_k, -vds).0 / 2.0e-6
        * (2.0 * m.l_cm).min(2.0e-3) * m.w_cm
        * -(-vds / thermal_voltage(t_k)).exp_m1();
    (m.id * (1.0 + lambda * vds) + i_gen) * avalanche(vds, p.vbr).min(100.0)
}

pub fn thermal_voltage(t_k: f64) -> f64 {
    K_B * t_k / Q
}

/// Built-in potential of an abrupt PN junction.
pub fn v_bi(p: &Params, t_k: f64) -> f64 {
    let ni = p.mat.ni(t_k);
    (thermal_voltage(t_k) * (p.na * p.nd / (ni * ni)).ln()).clamp(0.0, p.mat.eg(t_k) + 0.3)
}

/// Depletion width (cm) and peak field (V/cm) at junction bias v (forward +).
pub fn depletion(p: &Params, t_k: f64, v: f64) -> (f64, f64) {
    abrupt_depletion(p.mat.eps_r, v_bi(p, t_k), v, 1.0 / p.na + 1.0 / p.nd)
}

fn abrupt_depletion(eps_r: f64, vbi: f64, v: f64, inv_n: f64) -> (f64, f64) {
    // Forward bias narrows the layer; keep 5 % of Vbi so it never vanishes
    // (beyond that the applied voltage drops across series resistance).
    let vtot = (vbi - v).max(0.05 * vbi).max(0.01);
    let w = (2.0 * eps_r * EPS0 * vtot / Q * inv_n).sqrt();
    (w, 2.0 * vtot / w)
}

/// Depletion for any device family; a Schottky contact is one-sided with
/// Vbi = barrier - Vt ln(Nc/Nd).
fn device_depletion(device: Device, p: &Params, t_k: f64, v: f64) -> (f64, f64) {
    if device == Device::Schottky {
        let vbi = schottky_vbi(p, t_k);
        abrupt_depletion(p.mat.eps_r, vbi, v, 1.0 / p.nd)
    } else {
        depletion(p, t_k, v)
    }
}

pub fn schottky_vbi(p: &Params, t_k: f64) -> f64 {
    (p.barrier_ev - thermal_voltage(t_k) * (p.mat.nc(t_k) / p.nd).ln()).max(0.05)
}

/// Saturation current of a PN junction (Shockley, long-base).
pub fn diode_is(p: &Params, t_k: f64) -> f64 {
    let ni = p.mat.ni(t_k);
    let vt = thermal_voltage(t_k);
    let dn = p.mat.mobility_n(t_k, p.na) * vt;
    let dp = p.mat.mobility_p(t_k, p.nd) * vt;
    let ln = 2.0e-3; // minority diffusion lengths, cm (teaching value)
    let lp = 1.0e-3;
    Q * p.area_cm2 * ni * ni * (dp / (lp * p.nd) + dn / (ln * p.na)) * p.era.leakage_mult
}

fn clamp_i(i: f64) -> f64 {
    if i.is_finite() {
        i.clamp(-1.0e4, 1.0e4)
    } else if i > 0.0 {
        1.0e4
    } else {
        -1.0e4
    }
}

/// Avalanche multiplication factor (Miller empirical form).
fn avalanche(v_abs: f64, vbr: f64) -> f64 {
    let r = (v_abs / vbr).clamp(0.0, 0.999);
    1.0 / (1.0 - r.powf(4.0)).max(1.0e-4)
}

/// Solve I = f(V - I*Rs) by bisection on the junction voltage. f must be
/// monotonic increasing in junction voltage (true for all diode flavours).
fn solve_series<F: Fn(f64) -> f64>(v: f64, rs: f64, f: F) -> f64 {
    if rs <= 1.0e-9 {
        return clamp_i(f(v));
    }
    let (mut lo, mut hi) = ((v - 100.0).min(-50.0), (v + 100.0).max(50.0));
    // g(vj) = vj + Rs*f(vj) - v ; increasing in vj.
    for _ in 0..90 {
        let mid = 0.5 * (lo + hi);
        let g = mid + rs * f(mid).clamp(-1.0e6, 1.0e6) - v;
        if g > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    clamp_i(f(0.5 * (lo + hi)))
}

pub struct Currents {
    pub i_main: f64,
    pub i_ctrl: f64,
    pub leakage: f64,
    pub photocurrent: f64,
    pub alpha: f64, // SCR regenerative alpha sum / MOS inversion factor
    pub regime: usize,
}

/// Terminal currents at a given (effective) junction temperature.
/// Regime codes: 0 off/leakage, 1 forward/active, 2 saturation,
/// 3 breakdown, 4 subthreshold, 5 latched, 6 negative resistance,
/// 7 emitting/photovoltaic, 8 pinch-off/linear-channel, 9 blocking.
pub fn currents(input: &Input, p: &Params, t_k: f64) -> Currents {
    let device = Device::from_id(input.device);
    let vt = thermal_voltage(t_k);
    let v = input.v_main;
    let vc = input.v_ctrl;
    let ni = p.mat.ni(t_k);
    let mut out = Currents { i_main: 0.0, i_ctrl: 0.0, leakage: 0.0, photocurrent: 0.0, alpha: 0.0, regime: 0 };
    match device {
        Device::PnDiode | Device::Zener | Device::LedSolar | Device::Tunnel => {
            let is = diode_is(p, t_k);
            let n = p.era.ideality;
            // Reverse generation current in the depletion region.
            let (w, _) = depletion(p, t_k, v.min(0.0));
            let i_gen = Q * p.area_cm2 * ni * w / 2.0e-6 * p.era.leakage_mult; // tau_g ~ 2 us
            let i_photo = if device == Device::LedSolar {
                // Photons above the gap only: 39 mA/cm2 for Si, ~2 for InGaN.
                input.light.clamp(0.0, 2.0) * sun_photocurrent(p.mat.eg(t_k)) * p.area_cm2
                    * (2.0 - p.era.ideality).clamp(0.2, 1.1)
            } else {
                0.0
            };
            out.photocurrent = i_photo;
            let vz = p.vz;
            let vbr = p.vbr;
            let is_rec = 1.0e-9 * (p.area_cm2 / 3.0e-4) * p.era.leakage_mult
                * (ni / 1.0e10).min(1.0e4);
            out.leakage = is + is_rec + i_gen;
            let f = |vj: f64| -> f64 {
                // Two-diode model: diffusion (n~1) + depletion recombination (n~2).
                let mut i = is * (((vj / (n * vt)).clamp(-80.0, 160.0)).exp() - 1.0)
                    + is_rec * (((vj / (2.0 * vt)).clamp(-80.0, 120.0)).exp() - 1.0);
                if vj < 0.0 {
                    i -= i_gen * avalanche(-vj, vbr);
                    if -vj > vbr {
                        // Past breakdown the junction clamps like a Zener;
                        // current is then set by series/external resistance.
                        let excess = -vj - vbr;
                        let r_lim = vbr / (10.0 * p.era.imax_a); // filament + external limiting
                        i -= 1.0e-4 * ((excess / (0.01 * vbr)).clamp(0.0, 12.0)).exp_m1()
                            + excess / r_lim;
                    }
                    if device == Device::Zener {
                        // Zener tunnelling: sharp, soft-kneed reverse conduction.
                        i -= 1.0e-3 * (((-vj - vz) / 0.12).clamp(-40.0, 20.0)).exp();
                    }
                }
                if device == Device::Tunnel {
                    // Esaki: band-to-band tunnelling peak then valley (NDR),
                    // plus ordinary diffusion current at higher bias.
                    let vp = 0.07;
                    let ip = 2.0e-3 * input.geom_scale.clamp(0.05, 100000.0);
                    if vj > 0.0 {
                        i += ip * (vj / vp) * (1.0 - vj / vp).clamp(-30.0, 1.0).exp();
                    } else {
                        // exp - 1, so the current is exactly zero at V = 0.
                        i -= ip * 0.03 * ((-vj / 0.05).clamp(0.0, 9.2)).exp_m1()
                            + ip * (-vj / vp);
                    }
                }
                i - i_photo
            };
            out.i_main = solve_series(v, p.rs, f);
            out.regime = if v < -0.92 * vbr && device != Device::Tunnel {
                3
            } else if device == Device::Tunnel && (0.07..0.45).contains(&v) {
                6
            } else if device == Device::LedSolar && (out.i_main > 1.0e-4 || i_photo > 1.0e-5) {
                7
            } else if out.i_main > 1.0e-6 {
                1
            } else if v < -0.1 {
                9
            } else {
                0
            };
        }
        Device::Schottky => {
            // Thermionic emission over the metal-semiconductor barrier,
            // with image-force barrier lowering in reverse.
            let a_star = 110.0; // A/cm2/K2, Si-like Richardson constant
            let is = p.area_cm2 * a_star * t_k * t_k
                * (-p.barrier_ev / vt).clamp(-120.0, 0.0).exp()
                * p.era.leakage_mult;
            out.leakage = is;
            let nd = p.nd;
            let eps = p.mat.eps_r * EPS0;
            let f = |vj: f64| -> f64 {
                let e_surf = (2.0 * Q * nd * (p.barrier_ev - vj).max(0.01) / eps).sqrt();
                let dphi = (Q * e_surf / (4.0 * std::f64::consts::PI * eps)).sqrt();
                let is_eff = is * (dphi / vt).clamp(0.0, 30.0).exp();
                let mut i = is_eff * (((vj / (p.era.ideality * vt)).clamp(-80.0, 80.0)).exp() - 1.0);
                if vj < 0.0 {
                    i *= avalanche(-vj, p.vbr).min(1.0e3);
                }
                i
            };
            out.i_main = solve_series(v, p.rs, f);
            out.regime = if v < -0.92 * p.vbr { 3 } else if out.i_main > 1.0e-6 { 1 } else if v < -0.1 { 9 } else { 0 };
        }
        Device::Bjt => {
            let is_b = diode_is(p, t_k) / p.era.leakage_mult * 12.5; // base Gummel-number scaling
            let beta0 = p.era.beta;
            let va = 60.0 * p.era.vbr_mult; // Early voltage
            let ikf = 0.05 * input.geom_scale.clamp(0.05, 100000.0);
            let sat = 1.0 - (-v.max(0.0) / 0.18).exp();
            // Emitter ballasting + base resistance: the internal Vbe is
            // less than the terminal Vbe, which is what keeps fixed-Vbe
            // bias from instant thermal runaway in real devices.
            let r_e = 0.5 / input.geom_scale.clamp(0.05, 100000.0);
            let r_b = 30.0 / input.geom_scale.clamp(0.05, 100000.0);
            // Solve vbe = vc - ic*r_e - ib*r_b by bisection (monotonic).
            let eval = |vbe: f64| -> (f64, f64, f64) {
                let ic_ideal = is_b * ((vbe / vt).clamp(-40.0, 40.0)).exp()
                    * (1.0 + v.max(0.0) / va);
                let beta = beta0 / (1.0 + ic_ideal / ikf).sqrt();
                let ic = ic_ideal * sat;
                let ib = ic_ideal / beta
                    + is_b * 10.0 * ((vbe / (2.0 * vt)).clamp(-40.0, 40.0)).exp();
                (ic, ib, beta)
            };
            let (mut lo, mut hi) = (-2.0f64, vc + 1.0);
            for _ in 0..70 {
                let mid = 0.5 * (lo + hi);
                let (ic_t, ib_t, _) = eval(mid);
                if mid + ic_t.clamp(0.0, 1.0e6) * r_e + ib_t.clamp(0.0, 1.0e6) * r_b > vc {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let (mut ic, ib, beta) = eval(0.5 * (lo + hi));
            let _ = beta;
            ic *= avalanche(v.max(0.0), p.vbr).min(50.0);
            out.i_main = clamp_i(ic);
            out.i_ctrl = clamp_i(ib);
            out.leakage = diode_is(p, t_k) / p.era.leakage_mult * beta0 * p.era.leakage_mult.sqrt(); // ICEO ~ beta * ICBO
            out.alpha = beta / (beta + 1.0);
            out.regime = if v > 0.92 * p.vbr {
                3
            } else if vc < 0.4 * p.mat.eg300 {
                0
            } else if v < 0.3 {
                2
            } else {
                1
            };
        }
        Device::Mosfet => {
            let vov = vc - vth_at(device, p, t_k);
            let id = mos_id(input, p, t_k, vc, v.max(0.0));
            // Gate tunnelling leakage (thin-oxide eras).
            let ig = p.area_cm2 * 0.02 * (-p.era.tox_nm * 1.4).exp()
                * (vc.abs() / 1.0).powi(2) * vc.signum();
            out.i_main = clamp_i(id);
            out.i_ctrl = clamp_i(ig);
            // Off-state leakage at Vgs = 0 (what the era table compares).
            out.leakage = mos_id(input, p, t_k, 0.0, v.max(0.05));
            out.alpha = (vov / (vov + vt)).clamp(0.0, 1.0) * f64::from(vov > 0.0); // inversion strength
            out.regime = if v > 0.92 * p.vbr {
                3
            } else if vov < -0.05 {
                4
            } else if v < vov.max(0.0) / MOS_N {
                8
            } else {
                1
            };
        }
        Device::Jfet => {
            let vp = JFET_VP;
            let idss = 8.0e-3 * input.geom_scale.clamp(0.05, 100000.0) * p.era.speed_mult.max(0.05);
            let x = (1.0 - vc / vp).clamp(0.0, 1.3);
            let vds_sat = (vc - vp).max(0.01);
            let shape = (v.max(0.0) / vds_sat).tanh();
            let mobility = (298.15 / t_k).powf(1.5); // lattice scattering
            let mut id = idss * mobility * x * x * shape * (1.0 + 0.01 * v.max(0.0));
            id *= avalanche(v.max(0.0), p.vbr).min(100.0);
            out.i_main = clamp_i(id);
            // Gate junction: -Is in reverse, exponential once forward biased.
            out.i_ctrl = clamp_i(diode_is(p, t_k) * (vc / vt).clamp(-40.0, 40.0).exp_m1());
            out.leakage = diode_is(p, t_k);
            out.alpha = x;
            out.regime = if v > 0.92 * p.vbr { 3 } else if vc <= vp { 0 } else if v < vds_sat { 8 } else { 1 };
        }
        Device::Igbt => {
            let vth = vth_at(device, p, t_k);
            let vov = (vc - vth).max(0.0);
            let k = 0.06 * input.geom_scale.clamp(0.05, 100000.0) * p.era.speed_mult.max(0.05);
            // Conductivity-modulated drift region: low Vce(sat) knee.
            let knee = 1.6 + 4.0 / (1.0 + vov);
            // The P+ collector junction must turn on first (0.7 V in Si, 2.8 V in SiC).
            let v_on = p.mat.eg300 - 0.42;
            let v_drift = 0.05 * ((v.max(0.0) - v_on) / 0.05).min(600.0).exp().ln_1p();
            let mut ic = k * vov.powf(1.6) * (v_drift / knee).tanh();
            ic *= avalanche(v.max(0.0), p.vbr).min(100.0);
            out.i_main = 0.0; // set below, once the leakage is known
            out.i_ctrl = 0.0; // insulated gate (charge only, see transient)
            out.leakage = (diode_is(p, t_k) * 1.0e3 * p.era.leakage_mult).min(0.01 * p.era.imax_a);
            out.i_main = clamp_i((ic + out.leakage) * -(-v.max(0.0) / thermal_voltage(t_k)).exp_m1());
            out.alpha = (vov / (vov + 2.0)).clamp(0.0, 1.0);
            out.regime = if v > 0.92 * p.vbr { 3 } else if vov <= 0.0 { 9 } else if v < knee + v_on { 2 } else { 1 };
        }
        Device::Scr => {
            // Two-transistor regenerative model: I = (I_leak*M + Ig*alpha2)
            // / (1 - (alpha1+alpha2)); alphas grow with current, temperature
            // and dv/dt displacement current through the centre junction.
            let ig_a = vc.max(0.0) * 1.0e-3;
            let i_leak = (diode_is(p, t_k) * 1.0e4 * p.era.leakage_mult).min(0.01 * p.era.imax_a);
            let m = avalanche(v.max(0.0), p.vbr).min(1.0e3);
            let dvdt_term = (input.dvdt.max(0.0) / 200.0).min(0.6);
            let temp_term = ((t_k - 300.0) / 600.0).clamp(0.0, 0.25);
            // Avalanche in the centre junction multiplies the loop gain, so
            // the device also breaks over near Vbr without a gate; about
            // 6 mA of gate current is enough to trigger it.
            let alpha = ((0.55 + 0.6 * (ig_a / (ig_a + 2.0e-3)) + dvdt_term + temp_term) * m)
                .clamp(0.0, 1.25);
            out.alpha = alpha;
            out.leakage = i_leak;
            out.i_ctrl = ig_a;
            // Nothing flows without a collecting field.
            let on = -(-v.max(0.0) / thermal_voltage(t_k)).exp_m1();
            if alpha >= 1.0 {
                // Latched: a forward diode drop plus the on-resistance.
                let drive = 0.05 * ((v.max(0.0) - p.mat.eg300) / 0.05).min(600.0).exp().ln_1p();
                out.i_main = clamp_i(on * drive / (2.0 * p.rs + 0.5));
                out.regime = if v > p.mat.eg300 - 0.3 { 5 } else { 9 };
            } else {
                out.i_main = clamp_i(on * (i_leak * m + ig_a * 0.5) / (1.0 - alpha).max(0.02));
                out.regime = if v > 0.92 * p.vbr { 3 } else { 9 };
            }
        }
    }
    out
}

/// Electrothermal iteration cap: a device pinned here has run away.
const T_RUNAWAY: f64 = 700.0;

fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Full simulation: electrothermal iteration, small-signal parameters,
/// failure stress ratios, 1-D internal profiles, I-V sweep, switching
/// transient. This is the single entry point every front end calls.
pub fn simulate(input: &Input) -> Output {
    let device = Device::from_id(input.device);
    let p = params(input);
    let t_amb = input.temp_c + 273.15;

    // Electrothermal loop: power heats the junction, temperature changes
    // leakage / mobility / Vth, which changes power. Damped fixed point;
    // failure to converge at high Rth*dP/dT is thermal runaway.
    // The SCR control input is a gate current in mA; its gate drops ~0.8 V.
    let gate_volts = if device == Device::Scr { 0.8 } else { input.v_ctrl };
    let mut t_eff = t_amb;
    let mut cur = currents(input, &p, t_eff);
    for _ in 0..24 {
        let power = (input.v_main * cur.i_main).abs()
            + (gate_volts * cur.i_ctrl).abs().min(10.0);
        let tj = (t_amb + power * rth_eff(input, &p)).min(T_RUNAWAY);
        if (tj - t_eff).abs() < 0.05 {
            t_eff = tj;
            break;
        }
        t_eff += 0.45 * (tj - t_eff);
        cur = currents(input, &p, t_eff);
    }
    cur = currents(input, &p, t_eff);
    let power = (input.v_main * cur.i_main).abs()
        + (gate_volts * cur.i_ctrl).abs().min(10.0);
    let tj_c = t_eff - 273.15;
    let vt = thermal_voltage(t_eff);

    // Small-signal derivatives (numeric, central difference).
    let deriv = |dv_main: f64, dv_ctrl: f64| -> f64 {
        let mut a = *input;
        a.v_main += dv_main;
        a.v_ctrl += dv_ctrl;
        let mut b = *input;
        b.v_main -= dv_main;
        b.v_ctrl -= dv_ctrl;
        (currents(&a, &p, t_eff).i_main - currents(&b, &p, t_eff).i_main)
            / (2.0 * (dv_main + dv_ctrl))
    };
    let gds = deriv(0.01, 0.0).abs();
    let gm = if device.is_diode_like() { gds } else { deriv(0.0, 0.005).abs() };

    let v_junction = junction_bias(input, cur.regime);
    let (w_dep, emax) = device_depletion(device, &p, t_eff, v_junction);
    let eps = p.mat.eps_r * EPS0;
    // Junction capacitance; SPICE-style limit at half Vbi in forward bias.
    let (w_cap, _) = device_depletion(device, &p, t_eff, v_junction.min(0.5 * v_bi(&p, t_eff)));
    let c_junction_pf = eps * p.area_cm2 / w_cap * 1.0e12;
    let capacitance_pf = match device {
        Device::Mosfet | Device::Igbt => {
            let tox_cm = tox_nm(device, &p) * 1.0e-7;
            let cox = 3.9 * EPS0 / tox_cm;
            let l_cm = (p.era.feature_um * 1.0e-4).max(5.0e-7);
            let w_cm = 2.0 * l_cm * input.geom_scale.clamp(0.05, 100000.0);
            (cox * w_cm * l_cm * 1.0e12 + c_junction_pf * 0.002).max(1.0e-5)
        }
        Device::Bjt => c_junction_pf * 0.05 + gm * (0.15e-9 / p.era.speed_mult.max(0.01)) * 1.0e12, // + diffusion cap
        _ => c_junction_pf,
    };
    let mut ft_ghz = if capacitance_pf > 0.0 {
        gm / (2.0 * std::f64::consts::PI * capacitance_pf * 1.0e-12) / 1.0e9
    } else {
        0.0
    };
    if device == Device::Mosfet {
        // Transit-time ceiling fT <= vsat / (2 pi L).
        let l_cm = (p.era.feature_um * 1.0e-4).max(5.0e-7);
        ft_ghz = ft_ghz.min(p.mat.vsat / (2.0 * std::f64::consts::PI * l_cm) / 1.0e9);
    }

    let gain = match device {
        Device::Bjt => {
            if cur.i_ctrl.abs() > 1.0e-15 { (cur.i_main / cur.i_ctrl).abs() } else { p.era.beta }
        }
        Device::Mosfet | Device::Jfet | Device::Igbt => {
            if gds > 1.0e-12 { (gm / gds).min(1.0e5) } else { 0.0 }
        }
        Device::Scr => (cur.alpha / (1.0 - cur.alpha).max(0.01)).min(1.0e3),
        _ => {
            // Rectification ratio at +/-0.5 V.
            let mut fwd = *input;
            fwd.v_main = 0.5;
            let mut rev = *input;
            rev.v_main = -0.5;
            let i_f = currents(&fwd, &p, t_eff).i_main.abs();
            // Below 1e-18 A the series-resistance solver only returns rounding.
            let mut i_r = currents(&rev, &p, t_eff).i_main.abs();
            if i_r < 1.0e-18 {
                i_r = cur.leakage.max(1.0e-60);
            }
            (i_f / i_r).min(1.0e12)
        }
    };

    // Optoelectronics.
    let eg = p.mat.eg(t_eff);
    let wavelength_nm = 1239.84 / eg;
    let (optical_mw, efficiency_pct) = if device == Device::LedSolar {
        if cur.i_main > 0.0 {
            // LED: external quantum efficiency peaks then droops at high J.
            let j = cur.i_main / p.area_cm2;
            // Indirect gaps recombine mostly without light.
            let radiative = match p.mat.name {
                "Silicon" => 1.0e-4,
                "GaP" => 0.05,
                _ => 1.0,
            };
            let eqe = 0.55 * radiative * (2.0 - p.era.ideality).clamp(0.1, 1.0)
                / (1.0 + (j / 50.0).powi(2)).sqrt();
            let p_opt = eqe * cur.i_main * eg; // photons/s * h*nu, in W
            (p_opt * 1.0e3, if power > 0.0 { 100.0 * p_opt / power } else { 0.0 })
        } else if input.light > 0.0 {
            // Solar: electrical power out vs 100 mW/cm2 * area in.
            let p_in = input.light * 0.1 * p.area_cm2;
            // Only the V > 0, I < 0 quadrant delivers power.
            (0.0, if p_in > 0.0 { (-100.0 * input.v_main * cur.i_main / p_in).max(0.0) } else { 0.0 })
        } else {
            (0.0, 0.0)
        }
    } else {
        (0.0, 0.0)
    };

    // Switching charge / timing estimates.
    let charge_pc = match device {
        Device::Bjt => cur.i_main.abs() * 80.0e-9 / p.era.speed_mult.max(0.01) * 1.0e12,
        Device::Mosfet | Device::Igbt => capacitance_pf * input.v_ctrl.abs().max(1.0),
        Device::Scr => cur.i_main.abs() * 2.0e-6 * 1.0e12,
        _ => capacitance_pf * input.v_main.abs().max(0.5)
            + cur.i_main.abs() * 20.0e-9 / p.era.speed_mult.max(0.01) * 1.0e12,
    };
    // Switching speed is set by the on-state drive, so a device that is
    // currently off is timed with its gate / base driven on.
    let gm_drive = if matches!(device, Device::Mosfet | Device::Igbt | Device::Bjt | Device::Jfet) {
        let mut on = *input;
        on.v_main = input.v_main.max(1.0);
        on.v_ctrl = input.v_ctrl.max(match device {
            Device::Bjt => 0.65 * p.mat.eg300,
            Device::Jfet => 0.0,
            _ => 1.8 * vth_at(device, &p, t_eff),
        });
        let mut hi = on;
        hi.v_ctrl += 0.01;
        ((currents(&hi, &p, t_eff).i_main - currents(&on, &p, t_eff).i_main) / 0.01).max(gm)
    } else {
        gm
    };
    let tau_ns = (capacitance_pf * 1.0e-12 / gm_drive.max(1.0e-6) * 1.0e9)
        .clamp(0.005, 1.0e6)
        / p.era.speed_mult.max(0.01).sqrt();
    let storage_ns = match device {
        Device::Bjt => 120.0 / p.era.speed_mult.max(0.01),
        Device::Igbt => 400.0 / p.era.speed_mult.max(0.01), // tail current
        Device::Scr => 5000.0 / p.era.speed_mult.max(0.01),
        Device::PnDiode | Device::Zener | Device::LedSolar => {
            60.0 / p.era.speed_mult.max(0.01) // reverse recovery
        }
        Device::Schottky => 0.5, // majority-carrier: almost no stored charge
        _ => tau_ns,
    };
    let e_switch_pj = charge_pc * input.v_main.abs().max(0.5);

    // ---- Failure mechanisms -------------------------------------------
    let imax = p.era.imax_a * input.geom_scale.clamp(0.05, 100000.0);
    let pmax = (p.mat.tj_max - input.temp_c).max(5.0) / rth_eff(input, &p);
    // Forward bias on a diode does not stress its breakdown voltage.
    let v_ratio = if matches!(device, Device::Zener | Device::Tunnel) {
        0.0 // built to conduct in reverse: only power and temperature limit them
    } else if device.is_diode_like() {
        (-input.v_main).max(0.0) / p.vbr
    } else {
        input.v_main.abs() / p.vbr
    };
    let tj_ratio = (tj_c - input.temp_c) / (p.mat.tj_max - input.temp_c).max(5.0);
    let soa_ratio = (power / pmax.max(1.0e-6)).max(cur.i_main.abs() / imax);
    let j_a_cm2 = cur.i_main.abs() / p.area_cm2;
    let em_ratio = j_a_cm2 / 1.0e6; // ~1 MA/cm2 metal electromigration onset
    let oxide_ratio = if matches!(device, Device::Mosfet | Device::Igbt) {
        // Eox vs ~10 MV/cm SiO2 breakdown.
        (input.v_ctrl.abs() / (tox_nm(device, &p) * 1.0e-7)) / 1.0e7
    } else {
        0.0
    };
    let latch_ratio = match device {
        // Latching on a gate pulse is the job; doing it without one is not.
        Device::Scr => if cur.i_ctrl > 1.0e-5 { 0.0 } else { cur.alpha },
        Device::Mosfet | Device::Igbt => {
            // Parasitic thyristor: dv/dt displacement + substrate current.
            (input.dvdt.max(0.0) / 500.0 + cur.i_main.abs() / (imax * 4.0)).min(2.0)
        }
        _ => 0.0,
    };
    // HBM ESD: 100 pF through 1.5 kohm; failure energy scales with era/area.
    let e_esd = 0.5 * 100.0e-12 * (input.esd_kv * 1.0e3).powi(2);
    let e_fail = 2.0e-4 * input.geom_scale.clamp(0.05, 100000.0) * (0.3 + p.era.speed_mult.min(3.0));
    let esd_ratio = e_esd / e_fail;
    // Thermal runaway: loop gain Rth * dP/dT >= 1, with dP/dT taken from
    // the device equations. MOSFETs have a negative coefficient in strong
    // inversion and are self-stabilising; leakage and Vbe-driven devices
    // are not. A solution pinned at the iteration cap has already run away.
    let power_at = |t: f64| (input.v_main * currents(input, &p, t).i_main).abs();
    let runaway_ratio = if t_eff >= T_RUNAWAY - 1.0 && t_amb < T_RUNAWAY - 1.0 {
        2.0
    } else {
        (rth_eff(input, &p) * (power_at(t_eff + 1.0) - power_at(t_eff - 1.0)) / 2.0).clamp(0.0, 2.0)
    };
    // Hot-carrier stress peaks at high Vds with channel current flowing.
    let hci_ratio = if device == Device::Mosfet {
        (cur.i_main.abs() / imax) * (input.v_main.abs() / p.vbr).powi(3) * 4.0
    } else {
        0.0
    };

    // Lifetime estimates (hours): Black electromigration, TDDB, HCI.
    let mttf_em = if j_a_cm2 > 1.0 {
        1.0e7 * (1.0e5 / j_a_cm2).powi(2) * (0.9 / (K_B / Q) * (1.0 / t_eff - 1.0 / 398.0)).clamp(-30.0, 30.0).exp()
    } else {
        1.0e12
    };
    let mttf_tddb = if oxide_ratio > 0.01 {
        1.0e6 * (-18.0 * (oxide_ratio - 0.35)).clamp(-30.0, 30.0).exp()
    } else {
        1.0e12
    };
    let mttf_hci = if hci_ratio > 0.01 {
        1.0e5 / hci_ratio.powi(3)
    } else {
        1.0e12
    };
    let mttf_h = mttf_em.min(mttf_tddb).min(mttf_hci).clamp(1.0e-3, 1.0e12);
    let degradation_pct = 100.0 * (1.0 - (-input.stress_hours.max(0.0) / mttf_h).exp());

    // Dominant failure: largest stress ratio wins.
    // Codes: 0 none 1 avalanche 2 thermal runaway 3 oxide TDDB
    // 4 electromigration 5 latch-up 6 SOA/2nd breakdown 7 ESD 8 hot carrier
    let stresses = [
        (1usize, v_ratio),
        (2, runaway_ratio.max(tj_ratio)),
        (3, oxide_ratio),
        (4, em_ratio),
        (5, latch_ratio),
        (6, soa_ratio),
        (7, esd_ratio),
        (8, hci_ratio),
    ];
    let (dominant_failure, worst) = stresses
        .iter()
        .fold((0usize, 0.0f64), |acc, &(code, r)| if r > acc.1 { (code, r) } else { acc });
    let verdict = if worst >= 1.6 || tj_c > p.mat.tj_max + 60.0 {
        3
    } else if worst >= 1.0 || tj_c > p.mat.tj_max {
        2
    } else if worst >= 0.65 {
        1
    } else {
        0
    };

    let mut out = Output {
        device: input.device,
        era: input.era.min(6),
        current: cur.i_main,
        ctrl_current: cur.i_ctrl,
        power_w: power,
        tj_c,
        vbi_or_vth: match device {
            Device::Mosfet | Device::Igbt => vth_at(device, &p, t_eff),
            Device::Schottky => p.barrier_ev,
            Device::Jfet => JFET_VP,
            _ => v_bi(&p, t_eff),
        },
        depletion_um: w_dep * 1.0e4,
        emax_kv_cm: emax / 1.0e3,
        capacitance_pf,
        gm_ms: gm * 1.0e3,
        gds_ms: gds * 1.0e3,
        ft_ghz,
        gain,
        vbr: p.vbr,
        leakage_a: cur.leakage,
        wavelength_nm,
        optical_mw,
        photocurrent_a: cur.photocurrent,
        verdict,
        dominant_failure: if verdict == 0 && worst < 0.3 { 0 } else { dominant_failure },
        v_ratio,
        tj_ratio,
        soa_ratio,
        em_ratio,
        oxide_ratio,
        latch_ratio,
        esd_ratio,
        runaway_ratio,
        mttf_h,
        degradation_pct,
        delay_ns: tau_ns,
        storage_ns,
        rise_ns: 2.2 * tau_ns,
        fall_ns: 2.2 * tau_ns + storage_ns * 0.4,
        drift_velocity_cm_s: (p.mat.mobility_n(t_eff, p.nd) * emax).min(p.mat.vsat),
        regime: cur.regime,
        alpha_or_inversion: cur.alpha,
        eg_ev: eg,
        log10_ni: p.mat.ni(t_eff).max(1.0e-30).log10(),
        mu_n: p.mat.mobility_n(t_eff, p.nd),
        feature_um: p.era.feature_um,
        area_cm2: p.area_cm2,
        rs_ohm: p.rs,
        is_a: diode_is(&p, t_eff),
        ideality: p.era.ideality,
        temp_eff_k: t_eff,
        tran_window_ns: 0.0,
        iv_vmin: 0.0,
        iv_vmax: 0.0,
        charge_pc,
        e_switch_pj,
        efficiency_pct,
        imax_a: imax,
        pmax_w: pmax,
        j_a_cm2,
        subthreshold_mv_dec: MOS_N * vt * 1000.0 * std::f64::consts::LN_10,
        early_or_lambda: match device {
            Device::Bjt => 60.0 * p.era.vbr_mult,
            Device::Mosfet => 0.02 / p.era.feature_um.max(0.01).powf(0.35),
            _ => 0.0,
        },
        holding_a: if device == Device::Scr { 0.02 * input.geom_scale.clamp(0.05, 100000.0) } else { 0.0 },
        ..Default::default()
    };

    build_profiles(input, &p, t_eff, &cur, &mut out);
    build_iv(input, &p, t_eff, &mut out);
    build_transient(device, &mut out);
    out
}

/// One neutral region of the 1-D cut: extent on the normalised axis, signed
/// net doping (donors positive) and the potential of its majority
/// quasi-Fermi level.
struct Region {
    end: f64,
    net: f64,
    v: f64,
}

/// 1-D profiles. Junction devices are assembled from the depletion
/// approximation: quasi-neutral regions joined by parabolic potential steps,
/// majority quasi-Fermi levels flat up to the far depletion edge, minority
/// carriers set by the law of the junction. n, p, bands and quasi-Fermi
/// levels therefore all follow from one potential and stay mutually
/// consistent (n p = ni^2 exp(split/Vt) everywhere).
fn build_profiles(input: &Input, p: &Params, t_k: f64, cur: &Currents, out: &mut Output) {
    let device = Device::from_id(input.device);
    let vt = thermal_voltage(t_k);
    let ni = p.mat.ni(t_k);
    let n = N_PROFILE;
    out.x = (0..n).map(|i| -1.0 + 2.0 * i as f64 / (n - 1) as f64).collect();
    for arr in [
        &mut out.phi, &mut out.ec, &mut out.ev, &mut out.efn, &mut out.efp,
        &mut out.logn, &mut out.logp, &mut out.efield, &mut out.jn_frac,
        &mut out.doping,
    ] {
        *arr = vec![0.0; n];
    }
    // psi, ln n and ln p per point; bands follow at the end.
    let mut ln_n = vec![0.0; n];
    let mut ln_p = vec![0.0; n];
    if matches!(device, Device::Mosfet | Device::Jfet) {
        channel_profile(input, p, t_k, cur, out, &mut ln_n, &mut ln_p);
    } else {
        junction_profile(input, p, t_k, cur, out, &mut ln_n, &mut ln_p);
    }
    let ec_offset = vt * (p.mat.nc(t_k) / ni).ln();
    let eg = p.mat.eg(t_k);
    for i in 0..n {
        out.ec[i] = ec_offset - out.phi[i];
        out.ev[i] = out.ec[i] - eg;
        out.efn[i] = vt * (ln_n[i] - ni.ln()) - out.phi[i];
        out.efp[i] = -out.phi[i] - vt * (ln_p[i] - ni.ln());
        out.logn[i] = (ln_n[i] / std::f64::consts::LN_10).clamp(0.0, 21.0);
        out.logp[i] = (ln_p[i] / std::f64::consts::LN_10).clamp(0.0, 21.0);
    }
}

fn junction_profile(
    input: &Input, p: &Params, t_k: f64, cur: &Currents, out: &mut Output,
    ln_n: &mut [f64], ln_p: &mut [f64],
) {
    let device = Device::from_id(input.device);
    let vt = thermal_voltage(t_k);
    let ni = p.mat.ni(t_k);
    let v = input.v_main;
    let vbi = |a: f64, b: f64| vt * (a.abs().ln() + b.abs().ln() - 2.0 * ni.ln());
    // Forward bias beyond ~0.9 Vbi drops across series resistance, not
    // the junction.
    let fwd = |bias: f64, a: f64, b: f64| bias.min(0.9 * vbi(a, b));
    let third = 1.0 / 3.0;
    let regions: Vec<Region> = match device {
        Device::Bjt => {
            let ne = p.nd.max(1.0e19);
            let vb = fwd(input.v_ctrl, ne, p.na);
            let vc = v.max(vb - 0.9 * vbi(p.na, p.nd));
            vec![
                Region { end: -third, net: ne, v: 0.0 },
                Region { end: third, net: -p.na, v: vb },
                Region { end: 1.0, net: p.nd, v: vc },
            ]
        }
        Device::Scr => {
            let (nb, nk) = (p.nd.max(1.0e16), 1.0e19);
            // Blocking: the centre junction takes all of Vak. Latched: all
            // three junctions forward biased, bases flooded.
            let (v_a, v_nb, v_pg) = if cur.regime == 5 {
                let vg = 0.9 * vbi(p.na, nk);
                let vn = vg - 0.8 * vbi(p.na, nb);
                (vn + 0.9 * vbi(p.na, nb), vn, vg)
            } else {
                (v, v, 0.0)
            };
            vec![
                Region { end: -0.5, net: -p.na, v: v_a },
                Region { end: 0.0, net: nb, v: v_nb },
                Region { end: 0.5, net: -p.na, v: v_pg },
                Region { end: 1.0, net: nk, v: 0.0 },
            ]
        }
        Device::Igbt => {
            let pc = p.na.max(1.0e18);
            let on = if cur.alpha > 0.0 { fwd(v.max(0.0), pc, p.nd) } else { 0.0 };
            vec![
                Region { end: -0.5, net: -pc, v: v.max(0.0) },
                Region { end: 0.0, net: p.nd, v: v.max(0.0) - on },
                Region { end: 0.5, net: -p.na, v: 0.0 },
                Region { end: 1.0, net: 1.0e19, v: 0.0 },
            ]
        }
        Device::Schottky => vec![
            Region { end: 0.0, net: 0.0, v: v.min(0.9 * schottky_vbi(p, t_k)) },
            Region { end: 1.0, net: p.nd, v: 0.0 },
        ],
        _ => vec![
            Region { end: 0.0, net: -p.na, v: fwd(v, p.na, p.nd) },
            Region { end: 1.0, net: p.nd, v: 0.0 },
        ],
    };
    let psi_eq = |r: &Region| {
        if r.net == 0.0 {
            // Metal: potential that puts Ec one barrier height above EF.
            r.v + vt * (p.mat.nc(t_k) / ni).ln() - p.barrier_ev
        } else {
            r.v + vt * (r.net / (2.0 * ni)).asinh()
        }
    };

    struct Junction {
        x: f64,
        left: f64,  // depletion edges on the normalised axis
        right: f64,
        dpsi: f64,
        emax: f64, // V/cm
        bias: f64, // V_P - V_N, forward positive
    }
    let inv = |net: f64| if net == 0.0 { 0.0 } else { 1.0 / net.abs() };
    let width_of = |i: usize| regions[i].end - if i == 0 { -1.0 } else { regions[i - 1].end };
    let junctions: Vec<Junction> = (0..regions.len() - 1)
        .map(|i| {
            let (a, b) = (&regions[i], &regions[i + 1]);
            let dpsi = psi_eq(b) - psi_eq(a);
            let w_cm = (2.0 * p.mat.eps_r * EPS0 * dpsi.abs() / Q * (inv(a.net) + inv(b.net))).sqrt();
            // Log-scaled total width: visible across doping/bias decades.
            let w = (0.30 + 0.16 * (w_cm * 1.0e4).max(1.0e-3).log10())
                .clamp(0.08, 0.7 * width_of(i).min(width_of(i + 1)));
            let share = if a.net == 0.0 {
                0.0
            } else {
                (inv(a.net) / (inv(a.net) + inv(b.net))).clamp(0.1, 0.9)
            };
            Junction {
                x: a.end,
                left: a.end - w * share,
                right: a.end + w * (1.0 - share),
                dpsi,
                emax: 2.0 * dpsi.abs() / w_cm.max(1.0e-9),
                bias: if b.net > 0.0 { a.v - b.v } else { b.v - a.v },
            }
        })
        .collect();

    // Electron injection efficiency of a diode (sets Jn/J at the junction).
    let (jn, jp) = (
        p.mat.mobility_n(t_k, p.na) / (2.0e-3 * p.na),
        p.mat.mobility_p(t_k, p.nd) / (1.0e-3 * p.nd),
    );
    let inj_n = jn / (jn + jp);

    for i in 0..out.x.len() {
        let x = out.x[i];
        let r = regions.iter().position(|r| x <= r.end).unwrap_or(regions.len() - 1);
        let reg = &regions[r];
        out.doping[i] = reg.net.signum() * reg.net.abs().max(1.0).log10();
        out.phi[i] = psi_eq(reg);
        let in_junction = junctions
            .iter()
            .enumerate()
            .find(|(_, j)| x > j.left && x < j.right);
        if let Some((ji, j)) = in_junction {
            let total = j.right - j.left;
            let psi_l = psi_eq(&regions[ji]);
            // Parabolic step with matched slope at the metallurgical junction.
            out.phi[i] = if x < j.x {
                psi_l + j.dpsi * (x - j.left).powi(2) / (total * (j.x - j.left))
            } else {
                psi_l + j.dpsi * (1.0 - (j.right - x).powi(2) / (total * (j.right - j.x)))
            };
            out.efield[i] = j.emax / 1.0e3
                * if x < j.x { (x - j.left) / (j.x - j.left) } else { (j.right - x) / (j.right - j.x) };
            let (v_p, v_n) = if regions[ji + 1].net > 0.0 {
                (regions[ji].v, regions[ji + 1].v)
            } else {
                (regions[ji + 1].v, regions[ji].v)
            };
            ln_n[i] = ni.ln() + (out.phi[i] - v_n) / vt;
            ln_p[i] = ni.ln() + (v_p - out.phi[i]) / vt;
            // Schottky: majority-carrier contact, holes stay in equilibrium.
            if device == Device::Schottky {
                ln_p[i] = 2.0 * ni.ln() - ln_n[i];
            }
        } else if reg.net == 0.0 {
            ln_n[i] = 21.0 * std::f64::consts::LN_10;
            ln_p[i] = 2.0 * ni.ln() - ln_n[i];
        } else {
            // Quasi-neutral: minority excess decays from each junction edge
            // (straight line across a base bounded by two junctions).
            let left = if r > 0 { Some(&junctions[r - 1]) } else { None };
            let right = junctions.get(r);
            let boost = |j: &Junction| {
                if device == Device::Schottky { 1.0 } else { (j.bias / vt).min(300.0).exp() }
            };
            let (factor, bias) = match (left, right) {
                (Some(l), Some(rj)) => {
                    let u = (x - l.right) / (rj.left - l.right).max(1.0e-6);
                    (boost(l) * (1.0 - u) + boost(rj) * u, l.bias.min(rj.bias))
                }
                (Some(l), None) => (1.0 + (boost(l) - 1.0) * (-(x - l.right) / 0.3).exp(), l.bias),
                (None, Some(rj)) => (1.0 + (boost(rj) - 1.0) * (-(rj.left - x) / 0.3).exp(), rj.bias),
                (None, None) => (1.0, 0.0),
            };
            let ln_factor = if factor > 1.0e-290 { factor.ln() } else { bias / vt };
            let ln_maj = reg.net.abs().ln();
            let ln_min = (2.0 * ni.ln() - ln_maj + ln_factor).min(ln_maj);
            if reg.net > 0.0 {
                ln_n[i] = ln_maj;
                ln_p[i] = ln_min;
            } else {
                ln_p[i] = ln_maj;
                ln_n[i] = ln_min;
            }
            if device == Device::Igbt && r == 1 && cur.alpha > 0.05 {
                // Conductivity modulation: the on-state drift region holds
                // an electron-hole plasma far above its light doping.
                let plasma = (14.0 + 2.5 * cur.alpha) * std::f64::consts::LN_10;
                ln_n[i] = ln_n[i].max(plasma);
                ln_p[i] = ln_p[i].max(plasma);
            }
        }
        out.jn_frac[i] = match device {
            Device::Schottky => 0.99,
            Device::Bjt => 0.97,
            Device::Igbt => 0.6,
            Device::Scr => 0.5,
            _ => {
                // Minority current recombines away from the junction, so
                // each contact ends up carrying majority carriers only.
                let j = &junctions[0];
                if x < j.left {
                    inj_n * (-(j.left - x) / 0.3).exp()
                } else if x > j.right {
                    1.0 - (1.0 - inj_n) * (-(x - j.right) / 0.3).exp()
                } else {
                    inj_n
                }
            }
        }
        .clamp(0.01, 0.99);
    }
}

/// Source-to-drain cut along the channel surface of a MOSFET / JFET.
fn channel_profile(
    input: &Input, p: &Params, t_k: f64, cur: &Currents, out: &mut Output,
    ln_n: &mut [f64], ln_p: &mut [f64],
) {
    let device = Device::from_id(input.device);
    let vt = thermal_voltage(t_k);
    let ni = p.mat.ni(t_k);
    let vds = input.v_main.max(0.0);
    let (j1, j2) = (-1.0 / 3.0, 1.0 / 3.0);
    let ln_nsd = p.nd.ln();
    let mos = mos_bias(input, p, t_k, input.v_ctrl, vds);
    let t_inv = 3.0e-7; // inversion-layer thickness, cm
    let n_floor = cur.i_main.abs() / (Q * mos.w_cm * t_inv * p.mat.vsat);
    let n_ch = 1.0e16 * 10f64.powf(input.doping_scale.clamp(-1.5, 1.5)) * p.era.doping_mult;
    // Local channel potential V(u) and electron density n(u), u = 0..1.
    let channel = |u: f64| -> (f64, f64) {
        if device == Device::Mosfet {
            // Constant current along the channel: q^2 falls linearly.
            let q = (mos.qf * mos.qf - u * (mos.qf * mos.qf - mos.qr * mos.qr)).max(1.0e-60).sqrt();
            let ln_em1 = if q > 40.0 { q } else { q.exp_m1().ln() };
            let n_inv = mos.cox * 2.0 * MOS_N * vt * q / (Q * t_inv);
            ((mos.vp - 2.0 * vt * ln_em1).clamp(0.0, vds), n_inv.max(n_floor).max(1.0))
        } else {
            let v_sat = (input.v_ctrl - JFET_VP).max(0.0);
            let v = vds.min(v_sat) * u.powf(1.5);
            let vbi = 0.8;
            let open = 1.0 - ((vbi - input.v_ctrl + v).max(0.0) / (vbi - JFET_VP)).sqrt();
            (v, n_ch * open.max(1.0e-3))
        }
    };
    let v_end = channel(1.0).0;
    // Pinch-off region length: sqrt(3 tox xj), xj ~ 0.3 L.
    let l_pinch = (3.0 * p.era.tox_nm * 1.0e-7 * 0.3 * mos.l_cm).sqrt();
    for i in 0..out.x.len() {
        let x = out.x[i];
        let u = ((x - j1) / (j2 - j1)).clamp(0.0, 1.0);
        let (v, nc) = channel(u);
        // Channel blended into the N+ source / drain over a few points.
        let w_s = 1.0 - smoothstep(j1 - 0.04, j1 + 0.04, x);
        let w_d = smoothstep(j2 - 0.04, j2 + 0.04, x);
        let mix = |s: f64, c: f64, d: f64| s * w_s + d * w_d + c * (1.0 - w_s - w_d);
        ln_n[i] = mix(ln_nsd, nc.ln(), ln_nsd);
        let v_n = mix(0.0, v, vds);
        out.phi[i] = v_n + vt * (ln_n[i] - ni.ln());
        // Body holes sit at the grounded body potential.
        ln_p[i] = ni.ln() - out.phi[i] / vt;
        out.doping[i] = if x > j1 && x < j2 {
            if device == Device::Mosfet { -p.na.log10() } else { n_ch.log10() }
        } else {
            p.nd.log10()
        };
        let dv_du = if u > 0.0 && u < 1.0 {
            (channel((u + 0.01).min(1.0)).0 - channel((u - 0.01).max(0.0)).0) / 0.02
        } else {
            0.0
        };
        let e_channel = dv_du / mos.l_cm;
        let e_pinch = (vds - v_end) / l_pinch * (-((x - j2) / 0.05).powi(2)).exp();
        out.efield[i] = (e_channel.max(0.0) + e_pinch.max(0.0)) / 1.0e3;
        out.jn_frac[i] = 0.99;
    }
}

fn build_iv(input: &Input, p: &Params, t_k: f64, out: &mut Output) {
    let device = Device::from_id(input.device);
    // Focus the sweep where the action is, keep breakdown reachable and
    // always include the operating point.
    let (lo, hi): (f64, f64) = match device {
        Device::PnDiode | Device::Schottky => (-p.vbr * 1.05, (p.mat.eg300 + 0.4).clamp(1.1, 4.5)),
        Device::Zener => (-p.vz * 1.3, (p.mat.eg300 + 0.2).clamp(1.1, 4.5)),
        Device::LedSolar => (-p.vbr.min(6.0), (p.mat.eg300 + 0.9).min(4.5)),
        Device::Tunnel => (-0.3, (0.9 * p.mat.eg300).clamp(0.5, 3.0)),
        Device::Bjt => (0.0, (p.vbr * 1.02).min(30.0)),
        Device::Mosfet => (0.0, p.vbr * 1.05),
        Device::Jfet => (0.0, 20.0),
        Device::Igbt | Device::Scr => (0.0, 60.0),
    };
    let lo = if input.v_main < lo { input.v_main * 1.05 } else { lo };
    let hi = if input.v_main > hi { input.v_main * 1.05 } else { hi };
    out.iv_vmin = lo;
    out.iv_vmax = hi;
    // Diodes: 40 % of the samples in reverse, 60 % in the forward knee.
    // Transistors: quadratic spacing resolves the knee near V = 0.
    let n_rev = if lo < 0.0 { (N_IV - 1) * 2 / 5 } else { 0 };
    out.iv_v = (0..N_IV)
        .map(|i| {
            if i < n_rev {
                lo * (1.0 - i as f64 / n_rev as f64)
            } else {
                let u = (i - n_rev) as f64 / (N_IV - 1 - n_rev) as f64;
                hi * if lo < 0.0 { u } else { u * u }
            }
        })
        .collect();
    out.iv_i = out
        .iv_v
        .iter()
        .map(|&v| currents(&Input { v_main: v, ..*input }, p, t_k).i_main)
        .collect();
}

/// Response to a square drive pulse in real time (tran_window_ns). Shapes:
/// BJT storage delay, diode reverse-recovery plateau, IGBT tail current,
/// SCR staying latched until commutated.
fn build_transient(device: Device, out: &mut Output) {
    let (tau, ts) = (out.delay_ns, out.storage_ns);
    let phase = (6.0 * tau).max(1.0e-3); // turn-on settles in 6 tau
    let window = (1.2 * phase + 1.6 * ts + 6.0 * tau).max(1.0e-3) * 1.25;
    let (t_on, t_off) = (0.08, 0.08 + (1.2 * phase / window).max(0.25));
    out.tran_window_ns = window;
    let decay = |t_ns: f64, tau_ns: f64| (-(t_ns.max(0.0) / tau_ns.max(1.0e-9))).exp();
    out.tran_t = (0..N_TRAN).map(|i| i as f64 / (N_TRAN - 1) as f64).collect();
    out.tran_in = out.tran_t.iter().map(|&t| f64::from(t >= t_on && t < t_off)).collect();
    out.tran_out = out
        .tran_t
        .iter()
        .map(|&t| {
            if t < t_on {
                0.0
            } else if t < t_off {
                1.0 - decay((t - t_on) * window, tau)
            } else {
                let dt = (t - t_off) * window;
                match device {
                    Device::PnDiode | Device::Zener | Device::LedSolar => {
                        // Current reverses at once and is carried by stored
                        // charge until that is gone, then the junction recovers.
                        if dt < 0.6 * ts { -0.35 } else { -0.35 * decay(dt - 0.6 * ts, 0.15 * ts + tau) }
                    }
                    // Channel current stops, stored plasma recombines slowly.
                    Device::Igbt => 0.75 * decay(dt, tau) + 0.25 * decay(dt, 0.4 * ts),
                    Device::Bjt | Device::Scr => decay(dt - 0.6 * ts, tau + 0.08 * ts),
                    _ => decay(dt, tau),
                }
            }
        })
        .collect();
}

/// Validation anchors: (name, model value, reference value, tolerance rel.)
pub fn validate() -> Vec<(&'static str, f64, f64, f64)> {
    let mut rows = Vec::new();
    let base = Input::default();
    let p = params(&base);
    rows.push(("Si built-in potential Na=1e17 Nd=1e16 (V)", v_bi(&p, 300.0), 0.79, 0.12));
    let (w, _) = depletion(&p, 300.0, 0.0);
    rows.push(("Si depletion width at 0 V (um)", w * 1.0e4, 0.32, 0.35));
    rows.push(("Thermal voltage at 300 K (mV)", thermal_voltage(300.0) * 1.0e3, 25.85, 0.01));
    rows.push((
        "60 mV/decade slope at 300 K (mV)",
        thermal_voltage(300.0) * 1000.0 * std::f64::consts::LN_10,
        59.6,
        0.01,
    ));
    rows.push(("Si ni at 300 K (cm^-3)", SI.ni(300.0), 1.0e10, 0.01));
    rows.push(("Si ni at 400 K (cm^-3)", SI.ni(400.0), 5.0e12, 0.25));
    rows.push(("Si one-sun photocurrent (mA/cm^2)", 1.0e3 * sun_photocurrent(1.12), 41.0, 0.1));
    rows.push(("Ge ni at 300 K (cm^-3)", GE.ni(300.0), 2.4e13, 0.01));
    // Diode forward drop at ~1 mA for the default Si diode.
    let mut d = base;
    d.v_main = 0.7;
    let i07 = simulate(&d).current;
    rows.push(("Si diode current at 0.70 V (A)", i07, 2.0e-3, 1.5));
    // BJT gm = Ic/Vt.
    let mut b = base;
    b.device = 5;
    b.v_main = 5.0;
    b.v_ctrl = 0.75;
    let bo = simulate(&b);
    rows.push((
        "BJT gm vs Ic/Vt (mS)",
        bo.gm_ms,
        bo.current / thermal_voltage(bo.temp_eff_k) * 1.0e3,
        0.25,
    ));
    // MOSFET subthreshold slope.
    let mut m = base;
    m.device = 6;
    m.era = 5;
    m.v_main = 1.0;
    m.v_ctrl = 0.1;
    let i1 = simulate(&m).current.abs().max(1.0e-18);
    m.v_ctrl = 0.1 + 0.0745; // n*59.6 mV with n=1.25
    let i2 = simulate(&m).current.abs().max(1.0e-18);
    rows.push(("MOSFET subthreshold decade ratio", i2 / i1, 10.0, 0.6));
    // LED wavelength from bandgap: InGaN blue.
    let mut led = base;
    led.device = 3;
    led.era = 4;
    led.v_main = 3.0;
    rows.push(("InGaN LED wavelength (nm)", simulate(&led).wavelength_nm, 451.0, 0.08));
    // GaAs LED would be 873 nm; check via material directly.
    rows.push(("GaAs bandgap wavelength (nm)", 1239.84 / GAAS.eg300, 873.0, 0.02));
    // Schottky turns on below PN.
    let mut s = base;
    s.device = 1;
    s.v_main = 0.35;
    let i_sch = simulate(&s).current;
    let mut pn = base;
    pn.v_main = 0.35;
    let i_pn = simulate(&pn).current;
    rows.push(("Schottky/PN current ratio at 0.35 V", i_sch / i_pn.max(1.0e-18), 6000.0, 1.5));
    // Tunnel diode negative resistance: I(0.07) > I(0.3).
    let mut t = base;
    t.device = 4;
    t.v_main = 0.07;
    let i_peak = simulate(&t).current;
    t.v_main = 0.3;
    let i_valley = simulate(&t).current;
    rows.push(("Tunnel peak/valley ratio", i_peak / i_valley.max(1.0e-12), 5.0, 1.5));
    // SiC breakdown far above Si at same doping class.
    let mut sic = base;
    sic.era = 5;
    rows.push(("SiC diode Vbr (V)", simulate(&sic).vbr, 600.0, 0.8));
    rows
}

/// Flatten to the fixed f64 layout shared with the WASM/JS wrapper.
/// Header (N_HEADER scalars, order below), then profile arrays
/// (x, phi, ec, ev, efn, efp, logn, logp, efield, jn_frac, doping),
/// then iv_v, iv_i, tran_t, tran_in, tran_out.
pub fn flatten(out: &Output) -> Vec<f64> {
    let mut v = vec![0.0; N_HEADER];
    let header = [
        out.device as f64, out.era as f64, out.current, out.ctrl_current,
        out.power_w, out.tj_c, out.vbi_or_vth, out.depletion_um,
        out.emax_kv_cm, out.capacitance_pf, out.gm_ms, out.gds_ms,
        out.ft_ghz, out.gain, out.vbr, out.leakage_a, out.wavelength_nm,
        out.optical_mw, out.photocurrent_a, out.verdict as f64,
        out.dominant_failure as f64, out.v_ratio, out.tj_ratio, out.soa_ratio,
        out.em_ratio, out.oxide_ratio, out.latch_ratio, out.esd_ratio,
        out.runaway_ratio, out.mttf_h, out.degradation_pct, out.delay_ns,
        out.storage_ns, out.rise_ns, out.fall_ns, out.drift_velocity_cm_s,
        out.regime as f64, out.alpha_or_inversion, out.eg_ev, out.log10_ni,
        out.mu_n, out.feature_um, out.area_cm2, out.rs_ohm, out.is_a,
        out.ideality, out.temp_eff_k, out.iv_vmin, out.iv_vmax,
        out.charge_pc, out.e_switch_pj, out.efficiency_pct, out.imax_a,
        out.pmax_w, out.j_a_cm2, out.subthreshold_mv_dec,
        out.early_or_lambda, out.holding_a, out.tran_window_ns,
    ];
    v[..header.len()].copy_from_slice(&header);
    for arr in [
        &out.x, &out.phi, &out.ec, &out.ev, &out.efn, &out.efp, &out.logn,
        &out.logp, &out.efield, &out.jn_frac, &out.doping, &out.iv_v,
        &out.iv_i, &out.tran_t, &out.tran_in, &out.tran_out,
    ] {
        v.extend_from_slice(arr);
    }
    v
}

pub fn to_json(out: &Output) -> String {
    let flat = flatten(out);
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
