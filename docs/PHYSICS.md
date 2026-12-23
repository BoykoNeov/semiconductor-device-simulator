# Physics model

Compact/analytic device physics, chosen so every mechanism is visible and
every number can be checked against a textbook anchor. This first part covers
the compact model that answers instantly; the 2-D solver is a separate
calculation, described below.

## Materials

Si, Ge, GaAs, GaP, GaAsP, AlGaInP, InGaN, SiC, GaN, SiGe, selenium,
galena (PbS), MoS2. Each carries Eg(300 K) with linear dEg/dT, ni(300 K)
anchored and extrapolated as ni ∝ T^3/2 · exp(−Eg/2kT), permittivity,
low-doping mobilities with T^−3/2 lattice scattering and impurity roll-off,
saturation velocity, critical field and a practical Tj limit.

## Junctions

- Built-in potential Vbi = Vt·ln(Na·Nd/ni²), depletion width and peak field
  from the abrupt-junction depletion approximation.
- PN diode: two-diode Shockley model (diffusion n≈1 + depletion
  recombination n≈2, Is from ni²·(Dp/LpNd + Dn/LnNa)), reverse generation
  current ∝ ni·W, Miller avalanche multiplication, post-breakdown clamp
  with filament/external limiting resistance, series resistance solved
  implicitly by bisection.
- Schottky: thermionic emission Is = A·A*·T²·exp(−φB/Vt) with image-force
  barrier lowering in reverse. Majority-carrier only → no storage time.
- Zener: tunnelling term at Vz with soft knee + avalanche above ~5.6 V.
- Tunnel diode: Esaki peak/valley tunnelling term + diffusion current →
  negative-resistance region.
- LED/solar: diode + photocurrent. The photocurrent counts the photons of a
  5778 K black body above the gap (39 mA/cm² for silicon). Photon energy from
  Eg (λ = 1240/Eg nm), EQE with high-injection droop.
- Breakdown voltage: empirical Vbr ∝ Eg^1.5/√N_light, normalised to
  Si @ 1e16 cm⁻³ ≈ 55 V; wide-bandgap eras use a light drift region.

## Transistors

- BJT: Ic = Is·exp(Vbe/Vt)(1+Vce/VA), high-injection beta fall-off,
  saturation collapse, avalanche multiplication, emitter ballasting +
  base resistance solved implicitly (this is what stops fixed-Vbe bias
  from instant thermal runaway), ICEO ≈ β·ICBO.
- MOSFET: EKV charge model, one expression from weak to strong inversion:
  I = 2nk·Vt²·(qf² − qr²) / (1 + 2Vt(qf − qr)/(Ec·L)), Ec = 2vsat/µ. The drain
  charge qr stops falling where carriers reach vsat, so the output curve never
  turns down. Subthreshold slope n·59.6 mV/dec at 300 K with n = 1.25, DIBL,
  channel-length modulation, gate tunnelling for thin oxides, fT capped by
  vsat/(2πL). Generation in the drain junction sets the off current of long
  channels and the refresh time of the DRAM cell.
- JFET: square-law channel with pinch-off.
- IGBT: MOS gate (oxide at least 80 nm, whatever the era's logic oxide) and a
  conductivity-modulated drift region. The collector junction must turn on
  first: about 0.7 V in Si, 2.8 V in SiC. Tail current in the transient.
- SCR: two-transistor regenerative model, I ∝ 1/(1−(α1+α2)). The loop gain
  grows with gate current (about 6 mA triggers it), dv/dt and temperature, and
  is multiplied by avalanche, so it also breaks over near Vbr with no gate.
- Avalanche multiplies every transistor current by 1/(1−(V/Vbr)⁴), without a
  threshold, so the output curves have no step.

## Electrothermal + failure

Power → Tj via package Rth (era/area scaled), temperature feeds back into
ni/mobility/leakage, damped fixed-point iteration. Failure panel stress
ratios (1.0 = limit): voltage/breakdown, Tj, SOA (power & current),
thermal runaway Rth·dP/dT, gate-oxide field vs ~10 MV/cm, electromigration
J vs ~1 MA/cm² (Black MTTF ∝ J⁻²exp(Ea/kT)), latch-up, HBM ESD energy vs
era/area failure energy, hot-carrier stress. TDDB/HCI/EM lifetimes combine
into an MTTF and a degradation percentage over the chosen stress duration.

## Profiles

1-D cut across the device: electrostatic potential from junction band
bending (forward flattens, reverse steepens), Ec/Ev, quasi-Fermi levels
split by bias, n(x)/p(x) from band-edge/quasi-Fermi separation (with the
BJT base minority gradient and MOSFET inversion channel imposed
explicitly), E-field peak in the depletion/pinch-off region, and the
electron share of current Jn/(Jn+Jp).

## Eras

Seven generations per family (diode, optoelectronic, bipolar, FET). An era
preset sets material, feature size, doping multiplier, leakage quality,
speed multiplier, breakdown multiplier, series resistance, ideality,
package Rth, current rating, gate-oxide thickness, beta and Vth. The UI
labels each era with its history; the core only sees physics parameters.

## Validation anchors (`semi validate`, tests/physics.rs)

Si Vbi ≈ 0.78 V (Na 1e17/Nd 1e16), depletion width ≈ 0.33 µm, Vt = 25.85 mV
and 59.6 mV/decade at 300 K, Si/Ge ni, Si diode ≈ 1 mA class at 0.70 V,
BJT gm ≈ Ic/Vt, MOSFET subthreshold decade per n·59.6 mV, InGaN LED
λ ≈ 451 nm, GaAs λ = 873 nm, Schottky/PN current ratio at 0.35 V,
tunnel peak/valley ratio, SiC Vbr ≈ 600 V class. Plus behavioural tests:
rectification, breakdown, Zener knee, NDR, LED emission, solar
photocurrent sign, BJT gain/saturation/Early, MOS regimes, JFET pinch-off,
IGBT gate control, SCR latch by gate and by dv/dt, failure triggers,
smooth, rising output curves in every era, zero current at zero bias,
era ordering (SiC Vbr ≫ Si, Ge leakage ≫ Si, FinFET fT ≫ 1960s MOS),
and finiteness across the whole device×era×bias space.

## 2-D drift-diffusion solver (`src/dd.rs`, v0.2; Fermi-Dirac + BTBT v0.3; transient v0.4)

Steady-state system on a rectangular grid (48×24 default, variable spacing;
MOS/IGBT rows stretch toward the surface with exp(3t) mapping so the first
interval is oxide-thickness scale):

- Poisson: div(eps grad psi) = -q(p-n+Nd-Na) with Fermi-Dirac carrier
  statistics n = Nc F1/2(eta_n), p = Nv F1/2(eta_p) (normalised Fermi
  integral via precomputed table + series/asymptotic tails; Nc/Nv per
  material, T^3/2 scaling); Newton iteration with direct banded solves.
  Degenerate regions (tunnel junction, MOS source/drain, emitters) have
  the Fermi level inside the bands; eta_max is reported.
- Continuity: div Jn = q(R-G), div Jp = -q(R-G), Scharfetter-Gummel edge
  fluxes with FD effective potentials psi_eff = psi + Vt ln(F(eta)/e^eta)
  (so Jn vanishes exactly at constant phin even when degenerate) and the
  generalised Einstein relation Dn/mu_n = Vt F(eta)/F'(eta);
  field-dependent mobility mu/(1+mu|E|/vsat). Columns stretch toward the
  junction (atanh mapping) so depletion fields are resolved.
- SRH recombination with FD mass action np_eq = ni² γn γp, trap-assisted
  tunnelling, Slotboom band-gap narrowing, photogeneration for LED/solar,
  impact ionisation driven by the local current density, and non-local
  band-to-band tunnelling: electrons and holes are generated at the two ends
  of the tunnelling path, and forward bias gives the Esaki peak and valley.
- Gummel iteration (Poisson -> electrons -> holes -> damped quasi-Fermi
  update) with bias ramping in <=0.3 V steps and warm starts; convergence
  reported as max quasi-Fermi update. A coupled Newton solve of all three
  equations finishes each steady state, falling back to Gummel.
- Self-heating: a heat equation driven by Joule heating gives the temperature
  map; its power-weighted mean feeds back into the electrical solve.
- Boundary conditions: ohmic contacts pin psi from FD charge neutrality and
  phin=phip=V; Schottky metal pins psi by barrier height minus band bending;
  MOS/IGBT gate pins psi only (oxide carries no carrier flux).
- Terminal currents integrate Jn+Jp across interior control planes offset
  from contacts (contact-adjacent integration amplifies quasi-Fermi noise
  by majority conductivity q*mu*N). MOS drain current crosses a vertical
  plane under the gate; BJT base current a horizontal plane over the base.

Transient DD: backward-Euler time stepping of the continuity
equations, div Jn = q(R-G+dn/dt), div Jp = -q(R-G+dp/dt), all three
equations solved together by Newton iteration, log-spaced time steps from a
steady initial state, bias ramped over 2% of the window. Terminal
currents add displacement current eps dE/dt across the measurement
plane; MOS/IGBT gate current is -dQ_semi/dt by charge neutrality.
Outputs I_main(t), I_ctrl(t), stored minority charge q*int(min(n,p))dV,
peak reverse current, recovered charge Qrr, half-crossing time and
8 field snapshots. This reproduces diode reverse recovery (peak
reverse current, Qrr ~ I_F * tau), BJT storage delay (Ic persists
while base charge is extracted) and MOS gate displacement current.
CLI: `semi dd-transient --device diode --era 3 --v 0.75 --v1 -5`.
Mixed-mode external circuit: source voltages reach the device through series
r_main / r_ctrl. The resistors are part of the coupled Newton system, so the
terminal voltages are solved together with the carriers. Recorded currents are
the resistor currents.

Limits: no gate tunnelling, isothermal transients, simplified lateral
geometry and representative slice widths. A hard-driven PN diode carries about
ten times the compact current because its regions are short. BJT, IGBT and SCR
are thin slices, and the SCR slice does not latch. The gate of the SCR is
voltage-pinned. Solver bias is clamped to a sane range and the clamp is
reported.

## Circuit mode (`src/circuit.rs`, v0.5)

Rectifiers (half-wave, bridge), CMOS inverter VTC and CE/CS amplifiers
solve node KCL by damped Newton iteration over the compact device
currents at ambient temperature (lightweight `currents()` path, no
electrothermal loop), capacitors by backward Euler. PMOS is the
mirrored NMOS compact model. Amplifier collector/drain resistors are
auto-sized for mid-rail bias; gain is measured from the simulated
100 mVpp response, not a small-signal formula. Caveats: no parasitic
capacitances in circuits (inverter is DC VTC), no transformer/source
resistance in rectifiers, ideal bias sources. Logic supplies are held at
0.6·Vbr, because 5 V would destroy a FinFET.

## Four-layer carrier profiles (v0.6.1)

The 1-D profile layout is per-device signed log doping. SCR is four
quarters P-N-P-N and IGBT is P+ collector / N- drift / P body / N+
emitter, matching the drawn region blocks; earlier versions profiled
both as three regions (SCR cathode showed hole majority, IGBT
emitter/collector labels were swapped). Blocking SCR injects no
minority carriers (centre junction reverse); only the latched regime
floods the middle regions. On-state IGBT drift carries an
electron-hole plasma above its light doping (conductivity modulation).
Regression: `four_layer_profiles_scr_igbt` in tests/circuit.rs.

Ring oscillator: 5 inverters, node cap = 2x compact capacitance
(fanout-1 gate + self), backward-Euler + Gauss-Seidel Newton,
period from node-0 crossings, stage delay = period/10. NAND: PMOS
parallel, NMOS series with mid-node Newton solve, VTC sweep A, B=1.
PMOS remains mirrored NMOS; no wire capacitance/interconnect.

Real-part overlays: typical datasheet points (25 C, approx. digitised
from manufacturer typical curves; 1N4148 Vf<=1.0V@10mA IR<=25nA@20V;
2N2222A hFE 100-300@150mA; IRF540 Vth 2-4V RDSon typ 49mohm@10V).
Model geometry is small-signal scale, so ratios <<1 are expected;
UI reports median ratio and area scale that would match.
