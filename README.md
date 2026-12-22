# Semiconductor Devices — Electrons Inside

Interactive simulator of how charge carriers move inside semiconductor
devices, how the devices conduct electricity and signals, how they fail,
and how the same device changed across a century of eras.

**One zero-crate Rust core** (`src/lib.rs`) powers every front end, so the
physics can never drift between them:

| Front end | What | How |
|---|---|---|
| `semi-gui.exe` | Desktop GUI (Windows, offline) | Double-click. Serves the embedded UI on 127.0.0.1 and answers it with the native Rust core. Close the console to stop. |
| `semi.exe` | Desktop CLI | `semi sim --device mosfet --era 5 --v 1 --vc 1`, `semi iv`, `semi eras`, `semi validate` |
| `web/index.html` | Interactive browser app | Single file, Rust core compiled to WebAssembly (embedded base64). Open it in any browser, offline. |
| Muse space | Hosted interactive version | Same UI + same WASM core. |

## Devices

PN diode · Schottky diode · Zener/avalanche diode · LED / solar cell ·
tunnel (Esaki) diode · BJT · MOSFET · JFET · IGBT · thyristor (SCR).

For each: animated electron/hole transport in the cross-section, energy-band
diagram, carrier-concentration and field profiles from a 1-D cut, I–V
characteristic with operating point (and control-bias family curves),
switching transient with delay/storage/tail and reverse recovery,
small-signal gm/gds/gain/fT, electrothermal self-heating, and a failure
panel with stress ratios for avalanche, thermal runaway, gate-oxide TDDB,
electromigration, latch-up, SOA/second breakdown, ESD and hot-carrier
degradation — including MTTF and ageing estimates.

## Eras

Every device family has seven generations, from the 1906 cat-whisker crystal
detector and 1947 point-contact transistor through silicon planar, CMOS,
FinFET/gate-all-around, SiC and GaN. Era presets change the material
(bandgap, ni, mobility, critical field), feature size, doping, leakage
quality, speed, breakdown, package thermal resistance and gate oxide.
The era table compares all seven at era-typical bias — or all at the same
bias, which shows why a germanium transistor dies at silicon bias voltages
and why a SiC diode ignores 0.7 V.

## Build

```sh
cargo build --release          # semi + semi-gui for your OS
cargo test                     # physics tests + validation anchors
./build-wasm.sh                # web/index.html (single-file browser app)
build-windows.bat              # on Windows: semi.exe + semi-gui.exe
```

No external crates: after installing Rust once, everything builds offline.

## 2-D drift-diffusion layer (v0.2)

Under the compact models sits a steady-state 2-D solver (`src/dd.rs`):
coupled Poisson + electron/hole continuity on a 48×24 grid (surface-stretched
rows for MOS/IGBT so the oxide interval is era-scale), Scharfetter–Gummel
exponential fitting, Gummel iteration with bias ramping, direct banded
linear solves, SRH recombination, photogeneration, velocity saturation and
Chynoweth impact ionisation. Geometry templates for all 10 devices
(lateral BJT/JFET/IGBT/SCR, MOS with gate oxide, Schottky barrier contact).
The UI heatmaps ψ, log n, log p, |E| and log |J| with current-flow arrows,
integrates terminal currents across interior control planes, and compares
them with the compact model. CLI: `semi dd --device mosfet --era 5 --v 1 --vc 1`.
Transient DD (v0.4): backward-Euler continuity + displacement current;
turn-on/turn-off buttons run diode reverse recovery, BJT storage, MOS
gate charge and IGBT tail on the grid, with snapshot scrubbing of the
carrier maps. CLI: `semi dd-transient --device diode --era 3 --v 0.75 --v1 -5`.
Carrier animation is profile-driven: dot density/brightness follow
log n / log p (accumulation zones, emptied depletion region with fixed
ion signs), speed follows local field and current share. Device/era
defaults are audited safe operating points (no device starts destroyed).
Circuit mode (v0.5): half-wave and bridge rectifiers with filter cap
(Vavg, ripple, efficiency), CMOS inverter VTC (PMOS = mirrored NMOS
model), common-emitter and common-source amplifiers with auto-sized
bias resistors and measured gain — node equations by Newton iteration
over the compact device currents. CLI: `semi circuit --kind bridge
--device diode --era 3 --amp 10 --cfilt 0.001`. Carrier profiles use
majority = doping level, minority = ni^2/majority with injection tail,
depletion zone emptied toward ni. Mixed-mode transient (v0.6): series
load/base/gate resistors with KCL-solved terminal voltages
(`semi dd-transient --rmain 1000 --rctrl 10000`). Electrothermal DD
(v0.7): temperature field tab, Tj avg/max in stats, Joule heating
normalized to terminal power + package Rth, Tj feedback re-solve.
Logic circuits (v0.8): 5-stage ring oscillator (capacitive nodes,
period/stage delay/power; 147 kHz 1970s CMOS -> 48 GHz FinFET) and
2-input NAND VTC (series NMOS mid-node solved). Real-part overlays
(v0.9): 1N4148 / 2N2222A / IRF540 datasheet typical points on the I-V
chart with model/datasheet current ratio and area-scale hint.
SPICE + Monte Carlo (v0.10): .model extraction per device/era
(diode/BJT/MOSFET/JFET), copy/download .lib; seeded Monte Carlo
(200 runs, doping/geometry/temperature variation) with current
percentiles, leakage p95, safe fraction, log-current histogram.
CLI: semi spice / semi mc. Real-part presets (v0.11): one-click
1N4148 (geom x4), 2N2222 (x13), IRF540 (x40000) calibrated so model
curve lands on datasheet points; geometry scale now log slider to 1e5. SRAM cell (v0.12): butterfly
curves, SNM by largest-inscribed-square grid search, write margin
vs PMOS keeper (0.5x). Quantum + nonlocal (v0.13): confinement shift
dE=h^2/(8m*W^2) near gate for era>=4 MOS/IGBT (FinFET 40 meV, GAA
79 meV), nonlocal BTBT with WKB path-averaged field over Lt=Eg/qE.
SRAM read disturb (v0.14): access/pull-down divider Vread vs cell
ratio beta=0.5..3 sweep, read SNM approx hold SNM - Vread(1.5).
DRAM (v0.15): 1T1C charge sharing Cs25fF/Cbl250fF, sense-amp latch
transient, refresh estimate from access leakage. UI regroup (v0.16):
six labelled section groups + hover/hold help titles on controls.
Sense-amp offset MC (v0.17): Pelgrom sigma by era, seeded n=2000,
read-fail fraction vs analytic Phi(-dV/sigma). Flash (v0.18):
floating-gate FN program/erase, self-limiting window, retention.
Endurance (v0.19): logarithmic window closure + SILC retention
degradation vs P/E cycles. DD BGN+TAT (v0.20): Slotboom bandgap
narrowing via ni_eff and Kane B; Hurkx-flavoured trap-assisted
tunnelling generation in reverse bias. Scenario save/load +
share link (v0.21): state in URL hash / JSON file. Guided tour
(v0.22): six-section walkthrough with scroll + highlight.
Latch-up (v0.23): CMOS parasitic PNPN trigger vs injection,
well resistance by era, Vhold clamp. Switching+SOA (v0.24):
double-pulse Eon/Eoff by era (Si IGBT tail -> SiC -> GaN),
SOA peak/margin. Ageing/noise/ESD/thermal (v0.25): NBTI/HCI
dVth(t), thermal+shot+1/f noise, HBM clamp pulse, Foster Zth(t).
DVFS/SQ/SET/Josephson (v0.26): energy-delay optimum, Shockley-
Queisser limit, Coulomb staircase, Shapiro steps.
RRAM/Hall/thermoelectric/MEMS (v0.27): pinched hysteresis,
Hall voltage, ZT optimum, resonator Q. Desktop GUI serves the same panel via
/api/spice (v0.10.1; before that the panel silently did nothing in
semi-gui.exe because it only called the embedded-WASM exports). Four-layer profiles
(v0.6.1): SCR drawn/profiled as P-N-P-N and IGBT as P+ collector /
N- drift / P body / N+ emitter (gate over the P body, on-state drift
plasma = conductivity modulation); blocking SCR injects nothing.
Typical solve 0.1–0.7 s native. DD tests (`tests/dd.rs`) pin equilibrium,
rectification >10⁴, MOS on/off >100 and DD/compact agreement within 5×
(FinFET era: 89 µA vs 113 µA), BJT gain, JFET pinch-off, grid refinement.

## Model honesty

Analytic/compact-model physics (see `docs/PHYSICS.md`): depletion
approximation, Shockley two-diode model, thermionic emission,
Ebers–Moll-flavour BJT with emitter ballasting, square-law + subthreshold
MOSFET with velocity saturation and DIBL, two-transistor SCR,
electrothermal iteration, empirical failure-stress ratios. Validation
anchors (built-in potential, depletion width, 59.6 mV/decade, gm = Ic/Vt,
LED wavelength from Eg, SiC breakdown, tunnel peak/valley…) are pinned in
`validate()` and the test suite — run `semi validate`. It teaches mechanisms and orders of magnitude; the 2-D solver is TCAD-flavoured
but with simplified geometry, local Kane BTBT, no gate tunnelling,
quantum confinement or self-heating in the DD layer, and representative
slice widths — not a datasheet.
