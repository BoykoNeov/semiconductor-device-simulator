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
./build-wasm.sh                # web/index.html and index.html (single-file browser app)
```

No external crates: after installing Rust once, everything builds offline.

## The interface

Six views share one device, era and bias, set in the left column:

- **Device**: animated cross-section, bands, carriers and field, I–V curve
  with the operating point, and the switching pulse.
- **2-D solver**: potential, electrons, holes, field, current and temperature
  solved on a grid, plus a switching run you can step through.
- **Circuits**: 24 circuits and small physics experiments.
- **Stress and lifetime**: how close each failure limit is, and the typical life.
- **Eras**: seven generations of the same device side by side.
- **SPICE and variation**: a `.model` card and 200 Monte Carlo samples.

Every chart has a hover readout and a table. The page address holds the whole
state, so a copied link reopens the same view. Solving runs in a background
worker, so the page stays responsive.

## Command line

```sh
semi sim --device mosfet --era 5 --v 1 --vc 1
semi dd --device mosfet --era 5 --v 1 --vc 1             # 2-D solver
semi dd-transient --device diode --v 0.75 --v1 -5 --rmain 1000
semi circuit --kind bridge --amp 10 --cfilt 1e-3
semi spice --device mosfet --era 5
semi mc --device mosfet --era 5 --v 1 --vc 1
semi validate
```

`semi help` lists every device, circuit and option. Devices and circuits can
be named or numbered; an unknown name is an error.

## How far to trust it

It teaches mechanisms and orders of magnitude. It is not TCAD and not a
datasheet. Era values and stress limits are representative, not measured.

- `semi validate` compares 16 results with textbook values.
- The compact model and the 2-D solver are separate calculations. MOSFET and
  JFET currents normally agree within a factor of a few. A diode driven hard
  carries about ten times more in the 2-D solver, whose regions are short.
- The 2-D BJT, IGBT and thyristor are thin slices: compare shapes, not amperes.
  The 2-D thyristor does not latch.

The equations and their limits are in [docs/PHYSICS.md](docs/PHYSICS.md).
