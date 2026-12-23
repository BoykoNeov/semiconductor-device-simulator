//! Hand-written WASM exports: zero imports, no wasm-bindgen.
//! The browser calls `semi_sim(...)`, then reads `semi_len()` f64 values
//! from the returned pointer (layout: see `flatten` in lib.rs).

use crate::circuit::{flatten_circuit, solve_circuit, CircuitParams};
use crate::dd::{flatten_dd, flatten_dd_transient, solve_dd, solve_dd_transient_ext};
use crate::spice::{flatten_mc, monte_carlo, spice_model};
use crate::{flatten, simulate, Input};

static mut BUFFER: Vec<f64> = Vec::new();

/// Keep a result alive for the caller; it is valid until the next call.
fn publish(flat: Vec<f64>) -> *const f64 {
    // SAFETY: WASM here is single-threaded and no reference outlives this.
    unsafe {
        let buf = &mut *std::ptr::addr_of_mut!(BUFFER);
        *buf = flat;
        buf.as_ptr()
    }
}

#[no_mangle]
pub extern "C" fn semi_sim(
    device: f64,
    era: f64,
    v_main: f64,
    v_ctrl: f64,
    temp_c: f64,
    doping_scale: f64,
    geom_scale: f64,
    light: f64,
    stress_hours: f64,
    esd_kv: f64,
    dvdt: f64,
) -> *const f64 {
    let input = Input {
        device: device as usize,
        era: era as usize,
        v_main,
        v_ctrl,
        temp_c,
        doping_scale,
        geom_scale,
        light,
        stress_hours,
        esd_kv,
        dvdt,
    };
    publish(flatten(&simulate(&input)))
}

/// 2-D drift-diffusion solve; same arguments, DD layout (see dd.rs).
#[no_mangle]
pub extern "C" fn semi_dd(
    device: f64,
    era: f64,
    v_main: f64,
    v_ctrl: f64,
    temp_c: f64,
    doping_scale: f64,
    geom_scale: f64,
    light: f64,
) -> *const f64 {
    let input = Input {
        device: device as usize,
        era: era as usize,
        v_main,
        v_ctrl,
        temp_c,
        doping_scale,
        geom_scale,
        light,
        ..Default::default()
    };
    publish(flatten_dd(&solve_dd(&input)))
}

#[no_mangle]
pub extern "C" fn semi_len() -> usize {
    unsafe { (*std::ptr::addr_of!(BUFFER)).len() }
}

/// Fermi-Dirac integral F1/2(eta), exported for verification.
#[no_mangle]
pub extern "C" fn semi_fermi(eta: f64) -> f64 {
    crate::dd::fermi_half(eta)
}

/// Transient DD: bias steps (v0,vc0) -> (v1,vc1); layout in dd.rs.
#[no_mangle]
pub extern "C" fn semi_dd_transient(
    device: f64, era: f64,
    v0: f64, vc0: f64, v1: f64, vc1: f64,
    temp_c: f64, doping_scale: f64, geom_scale: f64, light: f64,
    r_main: f64, r_ctrl: f64,
) -> *const f64 {
    let input = Input {
        device: device as usize, era: era as usize,
        v_main: v0, v_ctrl: vc0, temp_c, doping_scale, geom_scale, light,
        ..Default::default()
    };
    publish(flatten_dd_transient(&solve_dd_transient_ext(&input, v0, vc0, v1, vc1, r_main, r_ctrl)))
}

/// Circuit mode; layout in circuit.rs.
#[no_mangle]
pub extern "C" fn semi_circuit(
    kind: f64, device: f64, era: f64, amp: f64, freq: f64,
    r_load: f64, c_filt: f64, temp_c: f64,
) -> *const f64 {
    publish(flatten_circuit(&solve_circuit(&CircuitParams {
        kind: kind as usize, device: device as usize, era: era as usize,
        amp, freq, r_load, c_filt, temp_c,
    })))
}

#[no_mangle]
pub extern "C" fn semi_spice(device: f64, era: f64) -> *const f64 {
    let text = spice_model(device as usize, era as usize);
    let flat: Vec<f64> = text.bytes().map(|b| b as f64).collect();
    publish(flat)
}

#[no_mangle]
pub extern "C" fn semi_mc(device: f64, era: f64, v: f64, vc: f64, seed: f64) -> *const f64 {
    publish(flatten_mc(&monte_carlo(
        device as usize, era as usize, v, vc, seed as u64,
    )))
}
