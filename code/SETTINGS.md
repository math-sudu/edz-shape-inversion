# Tunnel support monitoring and equivalent unloading boundary

## Field observations and reference geometry

The four series in [field_measurements.csv](../results/shaft_inputs/field_measurements.csv)
contain 84 cumulative displacements in millimetres. The upper, middle
and lower chords have 23, 23 and 17 readings, and the crown has 21.
The first survey of the section defines day 0. The lower chord starts on
day 7 and all four series end on day 51. Use the recorded observation
days of each channel, leaving gaps unfilled.

The primary ring closed on day 15 and the structural invert was cast
on day 38. All four channels were read on days 16, 27 and 30 within
this interval. The first and last complete surveys, on days 16 and 30,
span the longest common period under the closed primary support.
Subtract the earlier reading from the later one in each series to
cancel its datum offset. In order of decreasing elevation the three
chords shortened by 17.266, 34.532 and 71.942 mm. The crown settled
by 43.165 mm. We fit a relative stiffness and an equivalent load
distribution to these four changes at the design contour. The individual target
motions and rock fields in the recovery experiments come from
controlled calculations.

The reference length L0 is 5.127973538367138 m. Multiply the first six
shape coordinates by 0.02 and the seventh by 0.008 to obtain increments
in `Re(c1), Im(c2), Re(c3), Im(c1), Re(c2), Im(c3), log(R/L0)`.
For the boundary metric, pair points at 720 equally spaced angles starting
at zero. The RMS distance in millimetres also equals the Euclidean distance
between the complex coefficient vectors `1000 R (1, c0, …, c20)`.

The initial support exterior is a six-centre arc chain, width 9.458873351 m
and height 10.642852652 m, with the origin at the invert. The crown, wall,
foot and invert radii are 4.29, 7.57, 2.94 and 7.12 m. The two faces of
the 0.29 m support share their centres. The reference omits local bearing
seats. The nominal chord endpoints on the intrados lie 2.5, 6.0
and 9.5 m below its crown. The crown carries the seventh target.

Use the [survey catalogue](../results/shaft_inputs/wall_survey.json) for the
material positions, component definitions and independent validation subset.
The reference map in `results/geometry/geometry_map20.json`
describes the equivalent unloading boundary. The physical support and
its survey sections retain their design geometry throughout the fit.

## Observation geometry and response

The shape box is [-1,1] in each coordinate. The frame is fixed on the
half-thickness axis of the six-centre support. In the default calculation
512 subdivisions plus arc ends and survey sections give 554 nodes.
A label on the unit circle is assigned to each node by intersection along
its design normal at q=0. Hold this angle fixed at other q. Project both
components of the moving virtual trace through order 32. The displacement
at a target includes the rotation about the beam axis times the fixed
offset to the intrados. Use `field.targets(True)` for the complex motion
in metres per unit s and the trace and transfer parts of its derivative.
Multiply the three arrays by 1000 s for mm. Target order in
`wall_survey.json` and the entries of `ring.targets` agree.

The catalogue includes seven nominal targets, 28 candidate targets and
12 withheld targets. On each side, the 0.60 m arc grid extends to 9.6 m
from the crown. Candidates have at least 0.30 m of arc separation from
each nominal target and 0.50 m of clearance above the nominal floor.
The withheld pairs are at arc lengths 0.9, 2.7, 3.9, 5.7, 7.5 and 9.3 m.
The assumed instrument position is 1.50 m above the nominal floor,
4 m back from the section. The index `exposed_base` lists the seven
original targets, including the three chord pairs and the crown.

Displacements are interleaved x,y increments in mm. Positive
shortening projects the difference between endpoint displacements
onto the initial chord direction. For a finite length change use the
difference between initial and final Euclidean lengths. The section
has grade g = −0.107. Crown settlement GD is positive downward in the
world frame. Under plane strain the GD row multiplies the crown's
section-y component by −1/√(1+g²).

### Field accuracy and noiseless weighting

The monitoring plan specifies ±0.1 mm for chord and settlement readings.
It gives no confidence level or epoch convention. This specification
alone does not determine a covariance for optical target coordinates.

For the local spectra and noiseless recovery, `SurveyNoise()` defines a
relative weighting. It gives each independent coordinate unit weight
in the factor and scales the two common translation columns by 0.5
and the roll column by 0.05. The roll column uses the lever arm from
the instrument in metres. These factors set the units for comparing
responses. The noiseless calculations add no random errors.

The function `whiten` projects this factor through the observation
operator, retains the independent singular directions and removes any
specified free datum motions in that whitened space. W denotes the
resulting operator. Rigid motions cancel in the first-order chord
projection. The crown is on the station centreline, so a common
vertical shift affects settlement while station roll has no first-order
effect on it.

## Loads and scaling

Measure y in metres above the design invert. The outer foot arc starts
at a = 0.506233 m and spans D = 1.793941 m vertically. The normalized
weight W(y) of the lower horizontal release equals one over the invert
and falls to zero at height H. Set t = clip((y−a)/(H−a), 0, 1) and
W = (1−t)³(1+3t+6t²). The transition has mean weight 1/2, and its
first two derivatives vanish at both ends. On the right side nₓ ds = dy
from invert to crown. Matching the horizontal resultant to that of
the same extra stress acting uniformly on the foot arc gives
a + (H−a)/2 = D and H = 2D−a = 3.081649 m. Compute a and D from the
arc endpoints.

The transition sets the height of application of the extra horizontal
force. The resultant alone does not specify this height. The profile
represents the net effect of loading over the two surveys.

Use the relative stiffnesses η_A = EA/(2G r_e) and η_I = EI/(2G r_e³)
at reference radius r_e = 4.9 m. A homogeneous strip of thickness
t_s = 0.29 m gives η_I/η_A = (t_s/r_e)²/12. The two ratios vary together.
Scaling EA, EI, 2G and all released stresses by a common factor preserves
displacements and scales stresses and reactions by that factor.

For dimensional output use the design reference k_ref = 3.82 MPa/m
for the staged primary support and bolts. It sets the scale through
EA = k_ref r_e², without specifying a measured incremental ring stiffness.
Set ν = 0.30. The search uses the coordinate E* = (1+ν) k_ref r_e / η_A,
so 2G = E*/(1+ν). The design vertical and horizontal stress scales are
σᵥ = 5.62 MPa and K₀σᵥ with K₀ = 1.10.

For each trial η_A, solve the coupled Laurent and support model at the
design contour for each unit load in the table. The columns of M(η_A)
give the three chord projections and crown settlement in mm.

| Weight | Horizontal stress release | Vertical stress release |
| --- | --- | --- |
| h | K₀σᵥ (1−W) | 0 |
| v | 0 | σᵥ |
| b | K₀σᵥ W | 0 |

Fit x = (h, v, b) in [0, 1]³ by bounded least squares
(`lsq_linear`, method `bvls`), giving all four measured increments d
equal weight. Minimize ‖M(η_A)x − d‖₂ / 2 over E* with the bounded scalar
solver in SciPy (absolute tolerance 0.00001 MPa) and check both
endpoints. The limits on E* come from the lowest shaft specimen modulus
(4.91 MPa) and the design modulus (560 MPa). These and the weight
bounds apply in the chosen reference units.

The representative fit has η_A = 0.12766 and η_I = 3.7264 × 10⁻⁵.
The dimensional coordinate E* = 190.61 MPa and weights
(h, v, b) ≈ (0.05331, 0.22352, 0.73721) refer to the chosen scales.
Use the unrounded η_A in
[wall_model.json](../results/shaft_inputs/wall_model.json). Dividing
both stress releases by σᵥ v gives a unit vertical component and the
horizontal component `k + lower × W(y)`, with `k` = K₀ h/v and
`lower` = K₀ (b−h)/v. The generating amplitude is
s₀ = σᵥ v/(2G) = 0.00856759. Each inversion estimates its own s with
the same relative stiffnesses and normalized stress distribution. Evaluate W at the
physical height of each point on the current equivalent boundary.
For shape derivatives use W′(y) = −30 t²(1−t)²/(H−a) along with
the change in the unit normal.

To isolate the contribution of the lower horizontal increment at the
fitted stiffness, set B = [M_h + M_b, M_v] and d = B [h, v]ᵀ + M_b (b−h).
Eliminating the two columns of B gives
d_L − 0.44478 d_M + 0.06284 d_C = 86.70 (b−h) in mm.
The measured combination is 59.30 mm. The calculation uses the
unrounded coefficients in `calibration.json`. All four increments
enter the joint fit.

## Field training and inversion

Each shape uses four complex readouts of the fixed features
`w^j tanh(alpha_j w + bias_j)`, j=1,…,M, w=1/ζ. The standard width M
is 48. Initialize NumPy PCG64 with 2026122010 for the primary fits
and with 2026122011 and 2026122012 for the repeats. Draw the moduli of
`alpha_j`, their phases and the real biases in that order, uniformly
on [0.30, 0.55), [0, 2π) and [0.70, 1.20), respectively.

The wall, near-wall and exterior sets each have 288 nodes. Each set
has equally spaced angles with its own random offset. After drawing
the three offsets, use radii 1, 1−1/M and independent uniform draws
from [0.001, 1) in the compact coordinate w for the respective sets.
The 576 interior points contribute three real equations each, and the
288 boundary points contribute two each, giving 2304 rows and 8M
real output weights.
The equilibrium, constitutive and traction weights are 4, 4 and 20
on the scaled mean-square residuals. Solve the weighted linear
problem by QR and differentiate its stationarity equations at every
shape, including the residual term. Measurements enter only the outer fit.
The independent solution uses 96 terms per complex potential and 576
traction nodes. Reference order, grid, hidden width and interface
refinements are recorded separately. The map-order comparison holds
the physical frame and all verification coordinates fixed.

For coordinates or initial-direction projections the normalized
amplitude multiplier is the dot product of whitened prediction and data
divided by the squared norm of the whitened prediction. Clip the implied
amplitude to [0.000436,0.0625]. These broad numerical bounds do not
enforce a field release fraction. The noiseless trust-region reflective fit
uses the complete profiled derivative, exact subproblem solver,
tolerances of 1e-10 and a maximum of 200 function evaluations. The
seven-coordinate box and the amplitude have separate bounds.

## Validation outputs

The output directories below are relative to
`results/wall/`. The five shapes in
`wall_validation.SHAPES` test symmetry, mixed changes and proximity
to the box limits. Each has three files in `validation/`.

- `NAME.npz` contains q, amplitude, nominal and equivalent contours,
  full support motion, station indices, fixed rock coordinates, both
  solutions and their differences, partial derivatives, independent
  central differences and the readout weights, tangent weights, features,
  training nodes and Laurent coefficients. Complex values encode x+i y.
  Stress order is xx, yy, xy, positive in compression, normalized by
  `stress_scale_MPa`. Add `du_map_mm` to `du_transport_mm` at fixed rock
  positions. `dstress_map` is at fixed mapped coordinates. Add
  `dtarget_trace_mm` to `dtarget_transfer_mm` at fixed intrados targets.
- `NAME_transfer.npz` gives the target and exterior displacements on
  both interfaces. The nominal and refined calculations each use
  120 Laurent terms and 720 traction nodes for both sets of points.
- `NAME_fits.npz` stores each solution's predicted displacements and
  accepted path rows in q1,...,q7,s,cumulative solves,residual norm order.
  Use the endpoint q and amplitude with `edzshape.wall_case.network()`
  to recover the other field quantities. For any fixed rock locations
  in metres, call `field.evaluate(field.inverse(points))` and multiply
  displacement by 1000 s L0, stress by 2G s.

`width.csv` reports field and derivative convergence and separate times,
`derivatives.csv` the step and component checks, `reference.csv` the
independent solution and derivative contributions, `map.csv` and `transfer.csv` the
geometry and coupling sensitivity, and `fits.csv` the shape and prediction
errors. Boundary RMS averages squared vector lengths. Held-out and
rock RMS average squared scalar components. The 240 fixed physical
locations in `rock_checks.csv` never enter any survey or inverse fit.

Use `width.csv` for widths M of 24, 32, 40, 48 and 56 with 6M points
per set (grid 2). At width 48 also compare 144 and 576 points per
set (grids 1 and 4). For each of the five shapes and three seeds,
evaluate the fields at 8192 exterior Sobol points (scrambling seed
2026122114) and the traction residual at 769 offset boundary points.
The independent refinement uses
144 terms and 864 traction nodes. Central differences use increments
0.01, 0.002, 0.0005 and 0.0001 in q. The extrapolated reference
combines the 0.002 and 0.0005 differences with weights −1/15 and 16/15.

The five-shape transfer check compares the standard and refined
interfaces. The `true` starts test numerical consistency at a prescribed solution.
The `zero` starts use only the design contour.

In `reference.csv`, `transfer_norm_ratio` and `transport_norm_ratio`
divide the Frobenius norm of the change in load transfer at the
intrados or the coordinate correction in the rock by the norm of
the corresponding full Jacobian. The numerator and denominator use
the extrapolated central differences at the same contour.

## Reference layouts and noiseless targets

The local spectra and noiseless controls use the seven original
targets in a common station frame. The label `exposed` identifies
this set. The physical basis B satisfies Bᵀ G B = I, with G the
real Gram matrix of the seven derivatives of the complex Parseval
vector in mm. For a whitened array [a,J] at the reference amplitude,
the shape spectrum uses K = (I − aaᵀ/(aᵀa)) J B.

* `targets/shapes.csv` indexes `targets/truth.npz`. PCG64 seed 9352103
  generates standard normal rays in q and their symmetric parts. Retain
  a pair if both can reach 100 mm RMS within the box. Solve for 30 and
  100 mm RMS along each. Rows 0–31 are eight sets of four related targets,
  in even 30, even 100, mixed 30, mixed 100 order. Rows 32–63 are a
  separate scrambled Sobol sample (9352104). These populations have
  different distributions. The noiseless fits allow all seven coordinates
  to vary.
  Each row stores the physical contour coefficients, Laurent coefficients,
  reference wall displacements, exact and projected summaries, and the
  independent rock displacement and stress (MPa). `stations_m` and
  `rock_m` are common to all rows. The arrays are for the calibrated
  amplitude, with physical fields proportional to amplitude. Recompute
  exact lengths when scaling.

## Information and finite contrasts

Files in `information/` use the same layout names. `summary` uses the
initial chord projections and GD. `xy` uses both components, `x` and `y`
only one. `distances` projects all target pairs onto their initial
directions. `distances_GD` retains GD as well. The suffix `_free`
removes one common section-y translation, which removes GD in the
summary.

* `origin.csv` and `exposed_spectra.npz` contain the reference design and
  detailed local results. The latter has layout and state axes, with
  state 0 for the origin and states 1–64 for test rows 0–63. G and B
  use the state axis only. Each column of `directions` is a q increment
  per mm. `singular` and `fixed` are the free and known amplitude spectra
  in inverse mm for W. The local standard deviations use the same
  weighting. Declare a singular value resolved numerically above
  1e−7 of the leading projected value. Keep raw numerical values and
  pad missing directions by zero. For deficient data the condition on all
  seven coordinates is infinite and full parameter correlations and
  standard deviations are undefined. Their order is log s followed by
  q1 to q7. Response cosines concern columns, with numerically vanishing
  columns omitted. `null_mm` and `visible_mm` decompose the displacement
  in parameter space from the reference design to that target, linearized
  at the target. The `origin_` versions use the reference tangent.
* `finite.csv` uses both senses of a 50 mm departure along the first
  or seventh mode of `xy` at the design. Compare the summary and
  full coordinates for the same perturbations, fitting amplitude
  separately for each measurement set.
* `mechanics.npz` holds the local responses to relative frame stiffness
  and Poisson's ratio. The two columns use sensitivity units of 10% in
  EA/(2G × 4.9 m) and 0.02 in ν. Central differences use 0.02 times
  each unit, varying 2G for the stiffness ratio and holding it fixed
  for ν. The normalized release distribution is fixed.
  `nuisance.csv` gives spectra after projecting off amplitude alone or
  together with one material direction. The cutoff is 1e−7 times the
  largest physical shape singular value before projection.

## Noiseless recovery

The 64 Laurent solutions in `targets/truth.npz` supply the simulated
coordinates, withheld displacements and rock fields. Only the rows of
the chosen layout enter the inversion. Optimize q in its full box and
profile the unknown load amplitude, with no shape penalty. The suites
in `recovery/exposed_SUITE.npz` use the following starts.

| Suite | Start label | Initial q |
| --- | --- | --- |
| `clean` | `zero` | Design contour |
| `clean_plus` | `plus` | (0.5, −0.5, 0.5, −0.5, 0.5, −0.5, 0.5) |
| `clean_minus` | `minus` | Opposite of the positive start |

All three suites use `summary`, `xy` and `distances`. The
design start also includes `distances_GD`. Select a fit by target
index and layout. `q` and `amplitude` give the last accepted state.
The signed relative amplitude error is s/s₀ − 1. `s_min` and `s_max`
include rejected steps. A shape coordinate is at its bound if
|q| ≥ 1 − 10⁻⁶. `scale_bound` refers to q7 alone. The amplitude
bound tolerance is 10⁻¹². A nonpositive solver status signals an
unsuccessful termination. Every endpoint contributes to the summaries.

For run j, `path[offset[j]:offset[j+1]]` contains the initial state and
accepted updates. Columns 0–6 contain q, 7 contains s, 8 the W-weighted
residual norm, 9 the sum of squared training residuals, 10 cumulative
field solves, 11 elapsed seconds, 12 local data rank and 13–19 the
amplitude-projected spectrum for W at the current s. Final solve counts
include any subsequent rejected steps.

The field errors are evaluated after the fit. `boundary_mm` is the
matched-angle RMS distance between contours. `heldout_mm`, `rock_mm`
and `stress_MPa` are RMS errors per real component at the 12 withheld
intrados targets, the 240 fixed rock positions and the same 240
positions, respectively. Peak displacement errors are vector norms.

* `estimates.csv` gives the mean, maximum and sample SD of the errors
  for each start and layout. The `rays` and `box` groups each
  contain 32 shapes and retain their separate sampling distributions.
  The rank and seventh singular value ranges cover the accepted paths.
* `initial.csv` gives the three endpoints at each target. `spread_mm`
  is the largest RMS distance between any two fitted contours.
* `retraining.npz` contains two additional seeds for targets 0–3,
  16–19 and 32, 36, …, 60 with the design start. `seeds.csv` combines
  these with the first seed for `summary` and `xy`. The spread
  uses the same contour metric as the starting-point check.

## Spatial fields and derivatives

`wall_replay.py` uses complex x + i y positions in metres and
displacements in mm. Stress increments are positive in compression and
ordered xx, yy, xy in MPa. Errors equal prediction minus reference.
`target_ids` maps the catalogue to the beam, and `holdout` indexes
the catalogue. For each of the 240 rock locations the two solutions
use their own inverse images of the same physical point. The optional
dense arrays use a separate 32 by 192 grid in the common exterior of
the shape box.

Shape derivatives hold s and the load pattern fixed and use q on the
last axis. At an intrados target, add the trace and transfer terms.
At a fixed rock point, add the mapped-field derivative and the change
from the inverse coordinate. The arrays `du_mm` and `dstress_MPa`
include both contributions.

## Survey design and validation

### Measured quantities and common accuracy

The four field channels are three chord shortenings and crown settlement
GD over the observation window. The test specification is ±0.1 mm for
each quantity. The main model treats 0.10 mm as the upper RMS error for
each change between epochs, with zero-mean residuals after calibration.
The source gives no epoch or confidence convention. Use 0.05 mm for
a two-standard-error limit and √2 × 0.10 mm for independent epochs
with 0.10 mm single-epoch RMS. These two interpretations are sensitivity
checks with a common accuracy for all points.

The full observation uses two components per target after projecting
the surveyed three-dimensional coordinate changes into the section.
At each station-to-target vector (x,y,z) in world axes, set h = hypot(x,y),
r = hypot(h,z), d = √(1+g²) and v = (z−gy)/d. The columns in
`wall_estimation.ray_jacobian` differentiate with respect to range,
bearing from the horizontal run towards x and elevation angle. The rows
for transverse position, section up and true elevation are respectively

    x/r   y       −zx/h
    v/r   gx/d    (h+gzy/h)/d
    z/r   0       h

Use the first two rows for the proposed coordinates. The original GD
uses the third, with reversed sign. The deterministic motion at GD has
zero axial component in the model. Its observed elevation error need
not obey that constraint. Chord changes use the original horizontal
directions.

The four columns of the following list are the profile label, range
SD in mm, horizontal and zenith SDs in mgon per two-face set. Source
[Braunová et al. (2023), Table 2](https://actamont.tuke.sk/pdf/2023/n3/18braunova.pdf#page=9),
underground network. The labels identify variance ratios. Instrument
models and repetition counts at the monitored section are unknown.

    TS60   0.09  0.11  0.19
    MS60   0.11  0.10  0.16
    S9HP   0.21  0.27  0.26
    S6HP   0.21  0.37  0.22

For metre geometry, multiplying angular SDs by π/200 gives mm per
metre. Multiply all three columns by √2 for two equally precise,
independent epochs. A common scalar in each profile adjusts the
largest horizontal chord SD on the entire eligible catalogue to the
specified accuracy e. With local crown elevation variance V, set
both common section translation SDs to d√(e²−V). The common in-plane
rotation SD is 0.005 mrad at e = 0.10 mm and scales in proportion to e.
It cancels for the three chord projections and has zero elevation
lever arm at GD. These are conditional registration assumptions.
An observation factor contains three independent local errors per
target and three shared station errors. Cholesky whitening follows
projection through the selected observation operator.

For `limit` and `epoch`, keep the nine targets of P fixed under TS60 and scale all
measurement SDs together to e = 0.05 mm and e = √2 × 0.10 mm,
respectively.

### Response surface and estimator

Use 2⁷ scrambled Sobol points on the normalized shape box, seed 9352501,
plus the centre. At each point the mixed PINN supplies values and seven
shape derivatives. The wall output has 70 real components at the 35
eligible targets. The timed fit also includes displacements and derivatives
at fixed exterior coordinates on the reference map, with radii 1.24, 1.65
and 2.10 and 32 angles 2π(j+0.37)/32 per radius. At these points the
derivatives include the inverse-map correction. The 12 reserved wall
positions and 240 rock points are excluded from the fit, target selection
and inversion.

A polynomial of total degree four has 330 monomials in seven variables.
The intercept and first derivatives reproduce the reference state.
Least squares on the remaining columns gives equal weight to values
and derivatives per normalized coordinate. During estimation, the
polynomial supplies wall values and derivatives only. Each final q
gets a new mixed PINN solve, a fresh load fit and full spatial evaluation.

Let H be the contour Gram matrix at q = 0, and R = √(tr H / 3).
Use six equally weighted Gaussian components before observing the data.
The active coordinates are either 1, 2, 3, 7 or all seven. For an active
coordinate j the SD is fR/√(d Hjj) with d active coordinates and f equal
to 0.25, 0.60 or 1. Inactive coordinates have zero variance. Every
component conditions q7 on [−1,1]. The fractions refer to the scales
before truncation. Every fit uses the same mixture, without access to
the validation class, radius or direction.

For whitened data y, whitened response a at s₀ and its derivative A,
the relative amplitude β = (aᵀy)/(aᵀa) is restricted to the limits on
s divided by s₀. Within each update, linearize the joint response and
eliminate the linearized amplitude increment. With J = β(I−aaᵀ/aᵀa)A,
set z = y − βa + Jq. This is a local Gauss–Newton system. The full
derivative of a profiled residual at nonzero misfit also contains a
term parallel to a. The update uses the projected joint system.

For component SD matrix S, set B = I + SJᵀJS, C = SB⁻¹S, g = Jᵀz and
m = Cg. Weight each component by exp(mᵀg/2)/√det B times the ratio
of posterior to prior Gaussian mass on the allowed scale interval.
Shift m by C[:,7] times the difference between the truncated and
untruncated scale means divided by C[7,7], using one-based indices.
Normalize the weights, average the shifted means and clip to the box.
Start at q = 0 and perform three updates. The mixture and projection
define an estimator with fixed iteration count. These weights do not
constitute samples of the nonlinear posterior.

### Existing targets and nine-target placement

At the seven existing targets, `base` denotes the four original readings
and `xy` denotes the fourteen displacement components. Both use the
same angular, range and registration errors in each test.

For the count comparison, keep all seven original targets. From the
fourteen available pairs, apply the uniform rule U to one, two and
three added pairs, including all original positions in the spacings.
The resulting surveys add pairs at arc lengths of 2.4, 9.6 and 6.6 m
in succession. Each retains all targets from the preceding survey.
Compare each survey to its predecessor, starting with `xy`.

For a new nine-target installation retain the crown and the lowest
pair at 12.468 m. Choose the three intermediate pairs from the
fourteen additional pairs and the two other original pairs. This
gives 560 possible layouts. Each layout uses both components at
every target. The arc lengths below are measured from the crown
along either side.

* P has intermediate pairs at 1.2, 7.2 and 9.6 m, chosen in a
  [separate development sample](#nine-target-layout-p).
* U minimizes the standard deviation of successive arc intervals from
  crown to lowest target on one side, including every retained point.
  Ties within 10⁻¹² m follow catalogue order. The three pairs are at
  3.0, 6.0 and 9.0 m.
* R draws one layout uniformly from the 560 layouts for each shape
  and noise realization. Use the same assignments across all four
  instrument profiles.
* X minimizes a local estimate of parameter bias. The
  [selection calculation](#nine-target-layout-x) uses the reference
  displacements and their derivatives.

`wall_network.py` identifies U by spacing and reads the selected
rows from `wall_placement.py` for P and `wall_xiang.py` for X.
The three fixed layouts are the same for all four profiles.

### Nine-target layout P

`wall_placement.py` evaluates the 560 layouts at e = 0.10 mm using
two development samples of 768 shapes each (seeds 9352601 and 9352701).
Each sample contained
128 directions per shape class and radius, generated in the order
described below. The `development` array in `network/geometries.npz`
contains these shapes in generation order. With seed 9353001 we
drew 70 independent standard normals per shape, one for each component
in the full catalogue. For each nine-target layout we used the first
18 draws and their negatives. We shared the draws across layouts in the
orthogonal basis from a complete QR decomposition of the whitened
amplitude and shape response columns at the design contour, with
positive diagonal in the triangular factor.

The development simulations used the polynomial responses for the
three updates, final amplitude fit and displacement predictions.
We evaluated contour error and displacement errors at the same
14 candidate intrados pairs and 96 exterior design points for every
layout. The common intrados set includes any of these pairs used as
targets in the layout. We averaged the two errors for each shape
before computing paired standard errors across shapes.

To qualify, a layout had to reduce each of the three mean errors
relative to uniform spacing U by more than 1.96 paired standard
errors in all four profiles. Among the 70 qualifying layouts we
chose the one with the smallest maximum mean contour error across
profiles. Row 189 (zero-based) of `network/placement.npz` places the
three intermediate pairs at 1.2, 7.2 and 9.6 m from the crown.
The selected row supplies the target indices for both survey samples.

### Nine-target layout X

We apply the ordinary least-squares criterion of Xiang, Swoboda and
Cen (2003), [Optimal Layout of Displacement Measurements for Parameter
Identification Process in Geomechanics](https://doi.org/10.1061/%28ASCE%291532-3641%282003%293%3A2%28205%29),
pp. 205–216. Their search selected individual displacement components.
Here each candidate specifies three complete pairs of targets in
addition to the fixed crown and lower pair. Evaluate all 560 permitted
nine-target layouts.

Use `WallReference` to obtain the intrados displacements u in mm at the
design contour, with joint parameters p = (q₁, …, q₇, β), q = 0 and
β = s/s₀ = 1. Follow the second Munich calculation for the initial parameter
offset δp = 0, relative error ε = 0.001 and component threshold
uₘᵢₙ = 1 mm. The cutoff |uᵢ| ≥ 1 mm excludes only the horizontal motion
at the crown. Keep both sides because their responses to asymmetric
shape changes differ. This leaves 17 components for the placement
calculation.

Form the derivative matrix F = ∂u/∂p and the second derivatives of u.
Use central differences with step 0.002 in each shape coordinate,
three points for each pure second derivative and four for each mixed
shape derivative. Linearity in β gives ∂u/∂β = u at β = 1, zero second
derivative in β and ∂²u/(∂qⱼ ∂β) = ∂u/∂qⱼ there. The placement
criterion uses the local unweighted least-squares response of all
eight parameters jointly, without a prior. For Fⱼ = ∂F/∂pⱼ use the
same QR factorization of F to evaluate

    B = (FᵀF)⁻¹Fᵀ
    ∂B/∂pⱼ = (FᵀF)⁻¹ [Fⱼᵀ − (FⱼᵀF + FᵀFⱼ) B]

For each sign vector r with entries ±1 set wᵢ = rᵢuᵢ. Hold w fixed
when differentiating B. Compute

    L_A = ‖B w‖∞
    L_Ω = ε ‖[(∂B/∂pⱼ) w]ⱼ‖∞

The vector norm takes the largest absolute entry. The matrix in the
second expression has one column per parameter, and its norm is the
largest absolute row sum. In this study we take the worst value over
sign combinations for each layout. Reversing all signs preserves
both norms, leaving 2¹⁶ combinations to evaluate. Store the maximum
of L_Ω in `omega` and the maximum of ε L_A (1 + L_Ω) in `bias`,
forming the product for each sign vector before taking the maximum.

Of the 560 layouts, 559 satisfy `omega < 1`. The smallest `bias`
among them occurs at zero-based row 4 of `network/xiang_nine.npz`.
Its intermediate pairs are 0.6, 1.2 and 4.2 m from the crown.
Selection is independent of the four instrument error profiles.
For the independent tests of X, use all 18 displacement components
with the same covariance model and estimator as the other nine-target
surveys, at e = 0.10 mm for TS60, MS60, S9HP and S6HP.

### Independent field prediction and computation time

Generate directions by isotropic normal sampling in the contour metric
at the reference state. Draw the symmetric class first, then the
unrestricted class. Within each class use the physical radii 30, 60
and 100 mm in that order. For each survey sample generate 256
directions per class and radius. Reject a direction only if the
target radius lies outside the admissible box along that direction.
Solve for the exact radius with Brent's method. Check for repeats and
reflections among the 1,536 new geometries and against the polynomial
fit shapes, verification cases and the shape vectors in
`network/geometries.npz`, including those used to choose P.

| Sample | Geometry | Measurement error | Random layout | Use |
| --- | --- | --- | --- | --- |
| `network/` | 9353101 | 9353102 | — | Table 4, precision, support refinement and timings |
| `holdout/` | 9355101 | 9355102 | 9355103 | Table 5, fixed nine-target layouts and random placement |

For Table 5, fix P, U, X and the sampling rule for R before drawing
the test shapes. Exclude the shapes in `network/truth.npz` and their
reflections as well. For R, advance the PCG64 generator with the
indicated random layout seed by 1,536 steps, then draw 3,072 integers
uniformly from 0 to 559 with replacement.
Each test shape has two independent measurement realizations.
The 108 standard normals per realization
represent three local coordinates for each of the 35 eligible targets
and three station errors. Reuse the same innovations by target ID
across plans. Generate the exact fields with the independent Laurent
solver. Each final fitted shape gets a full retrained mixed field.
The 12 reserved wall targets and 240 fixed rock points enter the
prediction scores only. Spatial displacement errors are RMS over
both components and all corresponding points for each case.

Average both realizations within each shape and weight the six strata
equally. For the Table 5 comparisons let a and b be the paired errors
and A and B their respective overall means for the test and control
layouts. The percentage reduction is 100(1−A/B). To obtain the standard
error of the fraction, form (a−(A/B)b)/B for each shape, divide each
within-stratum sample variance by 256, sum the six terms and divide
the square root by six. The pointwise 95% interval uses 1.96 standard
errors on each side, converted to percentage points.

The offline times are in seconds. `network/response.npz` separates
preparation, the 129 field and derivative evaluations and polynomial
regression. To measure the cost of selecting P with the polynomial
already fitted, time `python code/wall_placement.py --workers 28`.
The reported 122.0 s includes generating the development sample,
evaluating the 560 layouts across all four instrument profiles and
comparing each with U.
Selecting X took 37.9 s on one thread.
In `network/xiang_nine.npz`, `selection_s`
includes preparing the reference model, computing its displacement
derivatives, evaluating the sign combinations and choosing X once for
all four profiles.

The online timing program uses the first two directions per stratum and
draw zero. After warm-up, shuffle jobs with seed 9353104 and measure
the three cumulative update times and total time through final field
solution and amplitude estimation. The fixed observation transforms,
layout selection and spatial scoring are outside this online time.
Each limit uses the last completed shape estimate, starting at the
design shape. The completion fraction includes the full field.
`iteration_check.csv` compares the same updates with repeated full
PINN linearizations at the original seven positions with both components
retained and at the nine positions of P and U for each profile.

### Support resolution and the nine-target comparison

Increase the frame from 554 to 1,062 nodes and the transfer from 32
to 64 harmonics. Keep the physical support properties, normalized
load, amplitude, measurement locations and shape metric fixed. For the
refined fields use 120 terms per Laurent potential and 720 traction
points. Compare the 48- and 72-feature solutions with this reference
at the five verification shapes.
Use 72 features and the same 288 points per set for the refined inversions.
Check derivatives by extrapolating the two central differences at
0.002 and 0.0005. Refit the polynomial at the same 129 shapes.

For the support refinement test keep the nine positions of P fixed at
e = 0.10 mm under TS60, MS60, S9HP and S6HP. Pair observations by
shape, noise draw, target and station using the first sample in
`network/truth.npz`. Use the support and rock fields in
`mesh/fields.npz` for both inversions.
For each inversion report the mean of each of the three RMS errors
in `mesh/predictions.csv`. For each of the four angular and range
profiles, repeat the three updates with full field solutions on the
finer frame for the first two directions in each stratum, draw zero.

## Free-cavity trials

`python code/reproduce_pinn.py cavity` uses the 36 readings in
`results/manuscript_inputs/channels.csv`. Channel indices start at zero.
The common readings B are 0–3. Layout I adds 8, 21, 24 and 28. Layout U
adds 4, 13, 22 and 31. Each random layout has three diagonal and one
offset reading in addition to B, with 13 survey positions and no boreholes.
Count coincident endpoints once, rounding their coordinates in metres
to ten decimal places. Sort the 192 eligible four-channel additions
lexicographically by their increasing channel indices.

The draw without replacement starts at word 607 (zero-based, 32-bit
words) of the NumPy PCG64 stream seeded with `2026122021`. The pool
indices in draw order, from R00 through R15, are
`191, 170, 97, 35, 151, 67, 79, 154, 168, 115, 2, 42, 102, 146, 137, 176`.
`results/cavity/layouts.csv` maps each index to its full set of readings.

Use PCG64 seed `2026122022` for a 4 by 7 array of independent standard
normal variates. For each row take the symmetric direction (coordinates
4–6 set to zero) followed by the full direction. Divide each direction by
its largest absolute component and scale it to RMS contour distances of
30 and 100 mm, in that order. The seven coordinate increments are 0.02
for each of the six coefficient components and 0.008 for the log radius.
The elastic solution uses a reference radius of 6.2824784631560995 m,
K₀ = 0.935, ν = 0.255 and amplitude 0.031468.

For each target i and draw j, both indexed 0–15, initialize PCG64 with
`[2026122023, i, j]`. Multiply 36 standard normal variates by the lower
Cholesky factor of `covariance_mm2.csv` in channel order. Add the result
to the elastic readings before taking any subset. Each fit uses the
corresponding principal submatrix of the covariance. All 16 matched
layouts use draws 0–3 for each target.

The mixed PINN uses 32 features, 96 points per collocation set and seed
`2026122010`. The reference amplitude is 0.025 and the admissible
interval is [0.000436, 0.0625]. Starting at the reference contour, one
SLSQP solve minimizes contour distance subject to the four readings
with a tolerance of 10⁻¹⁰ and a limit of 200 iterations. From this common
fit, each eight-channel inversion profiles amplitude and minimizes the
weighted residual without a shape penalty. The trust-region reflective
solver uses an exact subproblem solve, three tolerances of 10⁻¹⁰ and
a limit of 200 function evaluations.
