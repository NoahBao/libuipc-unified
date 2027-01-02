# Scene Configuration Reference

`Scene::default_config()` / `Scene.default_config()` provides the values for a
simulation scene. `Scene::config_schema()` / `Scene.config_schema()` is the
machine-readable contract for every registered key: defaults, storage and JSON
types, units, hard constraints, lifecycle, implementation status, descriptions,
and source-level consumers. The tables below present the same contract for
humans. A single typed declaration creates both the runtime defaults and schema
metadata, preventing the two views from drifting as keys evolve. It lives in
[`scene_default_config.cpp`](https://github.com/spiriMirror/libuipc/blob/main/src/core/core/scene_default_config.cpp),
while effective-value rules and selector values were checked against the CUDA
backend that consumes them.

!!! important

    Scene configuration is strict: unknown keys, wrong storage types, non-finite
    values, unsupported selectors, and values outside the documented hard
    constraints are rejected. Validation runs when constructing a `Scene` and
    again in `World::init(scene)`, after any mutable `scene.config()` edits.

## Querying the contract

The schema is available without reading backend source and can be consumed by
tools, agents, editors, and configuration generators.

=== "C++"

    ```cpp
    auto schema = uipc::core::Scene::config_schema();
    auto dt = schema["entries"]["dt"];
    std::cout << dt.dump(2) << '\n';
    ```

=== "Python"

    ```python
    from uipc import Scene

    schema = Scene.config_schema()
    print(schema["entries"]["dt"])
    ```

The installed command-line interface can dump either the complete schema or a
single slash-separated key:

```bash
python -m uipc config-schema
python -m uipc config-schema contact/d_hat
python -m uipc config-schema contact/d_hat_relative
```

## Creating and editing a configuration

The usual path is to copy the defaults, change only what the scene needs, and
then construct the scene.

The constructor also accepts a partial JSON object. Omitted entries keep
their defaults. Use nested keys, for example
`Scene({"extras": {"strict_mode": {"enable": True}}})` in Python.
The constructor rejects keys containing `/`, even inside a nested object.
Use slash-separated paths such as `extras/strict_mode/enable` when querying
the schema or calling `scene.config().find(...)`.

=== "C++"

    ```cpp
    auto config = uipc::core::Scene::default_config();
    config["dt"] = 0.01;
    config["gravity"] = uipc::Vector3{0.0, -9.8, 0.0};
    config["contact"]["friction"]["enable"] = true;

    uipc::core::Scene scene{config};
    ```

=== "Python"

    ```python
    from uipc.core import Scene

    config = Scene.default_config()
    config["dt"] = 0.01
    config["gravity"] = [[0.0], [-9.8], [0.0]]
    config["contact"]["friction"]["enable"] = True

    scene = Scene(config)
    ```

A scene also exposes its registered configuration as attributes. This is
useful when a scene has already been created or loaded. Make these changes
**before** `world.init(scene)`: several backend systems cache configuration
values during initialization, so `scene.config()` is not a general hot-reload
interface. Call `scene.validate_config()` for an earlier explicit check;
`world.init(scene)` calls it automatically.

In Python, `Scene.default_config()` returns a dictionary, but `scene.config()`
returns a **ConfigAttributes facade**, not a dictionary. Use `find("dt")` and
`uipc.view(slot)` for attribute access. The facade retains the owning `scene`.
Post-initialization attribute writes are not automatically revalidated by
every `world.advance()` call and are not a general backend reconfiguration API.

=== "C++"

    ```cpp
    auto config = scene.config();
    auto dt = config.find<uipc::Float>("dt");
    uipc::geometry::view(*dt)[0] = 0.02;
    ```

=== "Python"

    ```python
    from uipc import view

    dt = scene.config().find("dt")
    view(dt)[:] = 0.02
    ```

Do not use `scene.config().create(...)` as an application metadata store.
Unregistered values have no backend consumer; attach custom attributes to the
appropriate geometry instead.

### Changing the C++ examples' settings without recompiling

The `wrecking_ball` and `hello_affine_body` examples apply a JSON file on top of
the settings in their `main.cpp`. They read `config.json` from the example's
source folder (for example `apps/examples/wrecking_ball/config.json`), or the
file named by `--config <file>` on the command line. Keys in the file replace
the ones in `main.cpp`, and keys it leaves out keep their values. The file may
contain `//` comments:

```json
{
    // Settings for this run only.
    "integrator": { "type": "sdirk2" },
    "contact": { "d_hat": 0.005 },
    "gravity": [[0.0], [-9.8], [0.0]]
}
```

The file may also set `"friction"` at its top level: the coefficient of
friction of every contact, which the examples pass to
`contact_tabular().default_model()`. It is not a scene setting, so it does not
appear in the saved settings; the log prints the value used. The defaults are
0.01 in `wrecking_ball` and 0.5 in `hello_affine_body`, and the value must be a
number of at least 0. `contact/friction/enable = 0` still turns friction off.

Write vectors as columns, as `gravity` is above. The example prints the file it
applied, and `wrecking_ball` saves the resulting settings as `config.json` in
its output folder. An unknown key, an invalid value or an unreadable file stops
the example with an error that names the file. Without a file the example runs
with the settings in its `main.cpp`. The C++ helper is
`uipc::test::Scene::apply_config_file` in `apps/app/test_utils.h`.

## Types and units

- Flags accept `False` and `True` as well as the integers `0` and `1`.
  The schema marks these entries with `acceptsBoolean`. Storage uses
  integers.
- Integer entries require JSON integers in the signed 32-bit range and must
  also satisfy the limits in the tables below. A fractional iteration count
  or an oversized integer raises an error before conversion.
- Length, time, velocity, acceleration, pressure, and density use SI units:
  m, s, m/s, m/s², Pa, and kg/m³.
- Supply gravity as a three-row column vector `[[x], [y], [z]]` with one
  finite number per row. Flat and row vectors raise an error.
- A selector must match one of the documented strings exactly. An unsupported
  selector is rejected by scene configuration validation. Optional collision
  selectors additionally depend on the build options described below.
- Numeric hard constraints apply even when a subsystem is disabled or a relative
  override is active. For example, the stored absolute `contact/d_hat` must still
  be positive when `contact/d_hat_relative > 0`. All numeric values must be finite.

## Time integration

| Key | Type | Default | Valid domain / choices | Meaning |
| --- | --- | --- | --- | --- |
| `dt` | float, s | `0.01` | finite, `> 0` | Time represented by one call to `world.advance()`. |
| `gravity` | Vector3, m/s² | `[0, -9.8, 0]` | finite components | Global acceleration applied to dynamic bodies and FEM vertices. |
| `integrator/type` | string | `"bdf1"` | `"bdf1"`, `"bdf2"`, `"newmark"`, `"sdirk2"` | Time integrator, see below. Start with BDF1; the others are second-order accurate in smooth motion and damp it less. |
| `integrator/mode` | string | `"unified"` | `"unified"`, `"naive"` | How the higher-order integrators treat forces and contacts, see [naive mode](#naive-mode). Keep `"unified"`; `"naive"` is for comparisons. |
| `integrator/velocity_filter/mode` | string | `"auto"` | `"auto"`, `"on"`, `"off"` | Contact velocity filter, see below. `"auto"` enables it for every integrator but BDF1, and for BDF1 when the restitution is positive. With `contact/constitution = "al-ipc"` in unified mode it enables the [contact rules after every stage](#contact-rules-after-every-stage-al-ipc) for every integrator, BDF1 included. |
| `integrator/velocity_filter/restitution` | float | `0` | `[0, 1]` | Coefficient of restitution of all contacts. Used only while the filter is enabled. |
| `integrator/velocity_filter/sweeps` | integer | `16` | `>= 1` | Most parallel sweeps of the filter over all contacts per frame. The filter stops earlier once it converges (see `tolerance`); if a frame reaches this limit first, a warning is logged once. Many scenes do not converge within 16 sweeps; raising the limit costs time and has not always helped (see `tolerance`). |
| `integrator/velocity_filter/tolerance` | float, m/s | `0.001` | `> 0` | The sweeps stop once no contact changes its velocity by more than this in one sweep, checked every 4 sweeps. Each sweep updates every contact from the same velocities and divides a body's response among its contacts (mass splitting), so a body with many contacts, only a few of which push, converges slowly: at a fixed 16 sweeps, two colliding balls of `ball.msh` hanging from chains kept 49% of their kinetic energy at restitution 1, the same as at 0. |
| `integrator/velocity_filter/newton_velocity_tol` | float, m/s | `0.005` | `> 0` | While the filter runs in unified mode, Newton uses the smaller of this and `newton/velocity_tol` (or its relative form). The filter reads the solve's contact impulses from the contact gradient at the final positions, which matches the motion only once the forces are balanced. Near an almost-closed barrier a loose tolerance leaves a gradient far larger than the force that acted: in the `jenga` example at `0.05`, a settling 17 kg block got a 6,774 N·s impulse while moving under 1 mm, and the BDF2 history correction turned it into 67 m/s of false velocity. Naive mode is not limited. |
| `integrator/velocity_filter/affine_mass` | string | `"mass_and_stiffness"` | `"mass_and_stiffness"`, `"mass_and_diagonal_stiffness"`, `"mass"` | Matrix through which an affine body responds to the filter's impulses. `"mass_and_stiffness"` uses the matrix of the position solve, `M + tau^2 K` (`dt^2` in naive mode), so a stiff body responds rigidly. `"mass"` uses `M` alone: the filter can then reach its target velocity at a contact by setting the body's shape in motion instead of moving the whole body, which takes far less energy. A stiff body's position solve damps that shape motion within a frame, so the body keeps little of the restitution. The filter also reads the whole velocity, including stiff shape vibration. `"mass_and_diagonal_stiffness"` keeps only the diagonal of `K`, which splits the inverse into three 4x4 blocks, one per world axis. It matches `"mass_and_stiffness"` when the body does not rotate, but the diagonal also resists rotation, which `K` leaves free: a tetrahedron dropped onto one vertex at restitution 0.5 rebounded about twice as high as the restitution allows and kept tumbling. FEM vertices always use their mass. |
| `integrator/velocity_filter/friction_limit` | string | `"coulomb_and_solve_magnitude"` | `"coulomb_and_solve_magnitude"`, `"coulomb"`, `"solve_magnitude"` | Cap on the size of a contact's friction impulse in the filter. `"coulomb"` is the friction coefficient times the contact's normal impulse in the step. `"solve_magnitude"` is the size of the friction impulse the position solve applied. `"coulomb_and_solve_magnitude"` is the larger of the two. See the filter section below for why `"coulomb"` alone can kick bodies. With `"solve_magnitude"`, the filter adds no friction for the normal impulses it adds itself. |
| `integrator/velocity_filter/energy_tolerance` | float | `0.001` | `>= 0` | Relative tolerance of the energy limit (al-ipc pipeline, unified mode): a group is slowed only when its energy rises above the limit by more than this fraction of its kinetic plus absolute gravity energy and the limit. `0` slows it at any rise above round-off. The gravity energy depends on where gravity's zero is, so the tolerance does too. |
| `cfl/enable` | flag | `0` | `0`, `1` | Enables the contact-system CFL step filter. This is an advanced/experimental high-speed-contact control; leave it off unless a scene has been diagnosed to need it. |

Every integrator solves the same kind of position problem,
`M (x - x_tilde) / tau^2 = f(x)`, with `x_tilde = x_bar + tau * v_bar` and
`v = (x - x_bar) / tau`. They differ in the known state and the effective
step (`a` is the external acceleration, `xi = 1 - 1/sqrt(2)`):

| Type | `x_bar` | `v_bar` | `tau` |
| --- | --- | --- | --- |
| `bdf1` | `x[n]` | `v[n] + tau a` | `dt` |
| `bdf2` | `(4 x[n] - x[n-1]) / 3` | `(4 v[n] - v[n-1]) / 3 + tau a` | `2 dt / 3` |
| `newmark` | `x[n] + tau v[n]` | `v[n] + tau (a[n] + a)` | `dt / 2` |
| `sdirk2`, stage 1 | `x[n]` | `v[n] + tau a` | `xi dt` |
| `sdirk2`, stage 2 | `x1 + (1 - 2 xi) dt v1` | `(2 - 1/xi) v[n] + (1/xi - 1) v1 + tau a` | `xi dt` |

- `sdirk2` solves two position problems per frame, so a frame costs about
  twice as much. Newton and line-search counts in the frame statistics are the
  sums over both. `newton/max_iter` limits each of them.
- `newmark` is the average-acceleration method. It does not damp smooth motion,
  so stiff materials can keep ringing. Prefer `bdf2` or `sdirk2` for them, and
  for scenes with many lasting contacts between affine bodies, where `newmark`
  can gain energy until it diverges. Watch the `total` column of an
  `EnergyRecorder` when you try it.
- `bdf2` and `newmark` take one BDF1 step when they have no history: in the
  first frame and after an external state write. They require a constant `dt`
  otherwise. Checkpoint recovery uses the saved history.
- Differentiable simulation requires `bdf1` without the velocity filter.
  `ExternalArticulationConstraint` supports `bdf1` and `bdf2` only.

The affine predictor adds the acceleration from applied body forces to gravity.
For a FEM vertex with a world-axis `fixed_dofs` mask, locked components of
the predicted position stay at their current values and have zero step-end
velocity. Free components use the ordinary update of the integrator.

### Naive mode

With `integrator/mode = "naive"`, every integrator keeps its update rules from
the table above, but none of the corrections that make them work with contact
and elastic forces:

- The forces of each stage keep the factor `dt^2` of the potentials instead of
  `tau^2`: the position problem is `M (x - x_tilde) / dt^2 = f(x)`, while the
  velocity is still `(x - x_bar) / tau`. Materials then act stiffer by
  `(dt / tau)^2`: 9/4 with `bdf2`, 4 with `newmark`, about 11.7 per `sdirk2`
  stage. `bdf1` is unchanged.
- The velocity filter is the conventional one. After the last solve it sets
  the normal relative velocity of every contact loaded in that solve to
  `restitution` times the approach speed predicted from the start of the
  frame (start velocities plus gravity for one frame), or to zero when that
  speed is below `2 |gravity| dt`. It may pull a contact, it does not correct
  friction (the position solve applies it), and an affine body answers
  through the matrix of its solve, so a stiff body responds rigidly
  (`integrator/velocity_filter/affine_mass = "mass"` uses the mass alone).
  `integrator/velocity_filter/mode` and `restitution` apply as in unified
  mode; `"auto"` turns the filter on for every integrator but `bdf1`.
- No history is corrected: `bdf2` keeps the pre-impact state, `newmark`
  carries the contact into its next acceleration, and `sdirk2` carries a
  first-stage contact into its second stage. With the filter off, the
  higher-order integrators rebound even at zero restitution; with it on,
  they can gain energy at positive restitution.
- `newton/semi_implicit` keeps its setting.

This is the plain substitution of the update rules into a backward Euler
solver, for comparisons with `"unified"`. Use `"unified"` for simulations.

### Contact velocity filter

The position solve decides where bodies stop, but the velocity that a
higher-order integrator derives from those positions contains the contact
impulse in a form that depends on the integrator. The filter runs after the
last solve of a frame, at fixed positions. It

1. sets the normal relative velocity of every loaded contact to the value for
   `restitution`, without letting a contact pull,
2. limits the friction impulse of the frame by `friction_limit`: by default
   Coulomb's law with the coefficient of the contact tabular, but never below
   the friction that the position solve applied (see below), and
3. removes the velocity jump of the contact from the history that the next
   step extrapolates.

The position solve evaluates friction with the normal force at the start of
the frame. When a contact unloads within the frame, for example after a hard
landing, that friction exceeds the coefficient times the frame's normal
impulse. The filter keeps it: it can still change the friction to stop
sliding, up to the larger of the two, but does not cut it to the smaller
normal impulse. Cutting it would leave the bodies with the unbalanced push of
their contacts. `friction_limit = "coulomb"` cuts it, as the filter did before:
in `wrecking_ball` with SDIRK2 and friction 0.5, stacked cubes that had landed
hard were kicked to about 17 m/s in the next frame.

It works with the `ipc` and `al-ipc` contact constitutions. With `al-ipc`,
keep `contact/d_hat` small against the distance a body moves per frame: the
solver restores a gap of `d_hat` within one solve, and the shorter effective
step of the higher-order integrators turns that into a larger exit speed. Its
friction is also less accurate than that of `ipc`. An affine body answers an
impulse through its mass and shape stiffness: rigidly if `kappa` is high, also
by deforming if it is low. In the same way, the filter judges whether such a
body approaches a contact by how it moves over a frame, so a fast vibration of
a stiff body does not count as an approach. Joints and other constraints are not
part of the filter, so an impact on a jointed body reaches the other bodies of
the joint through the position solve of the next frame. With `"off"`, a higher-order
integrator rebounds from contacts by an amount that depends on `dt`.

The filter takes the contact impulses of a frame from the contact forces at the
end of the solve. These match the change of momentum only when the solve has
converged, so with the `ipc` constitution the filter turns off
`newton/semi_implicit`, and every solve runs until its tolerance checks pass.
In contact-dense scenes this costs more Newton iterations per frame: in
`wrecking_ball` with `bdf2` and `d_hat = 0.005`, 11.9 instead of 7.3. With the
early exit, a collision there gave the filter contact impulses a thousand
times the momentum change, and threw a cube out of the scene.

### Contact rules after every stage (`al-ipc`)

With `contact/constitution = "al-ipc"` in unified mode, the filter described
above is replaced by contact rules that run after every stage, also the first
stage of `sdirk2`, and use the AL solver itself instead of sweeps over the
contacts. After a stage has been solved:

1. **Without contact.** The stage is solved again from its solution with AL
   contact off. Its velocity `v_free` is what all other forces do.
2. **Filter.** The stage is solved again from its solution with each contact
   that pushed in the stage (positive multiplier) held at
   `J v >= target`, the contact Jacobian at the stage solution and a target
   normal velocity: `-restitution` times the normal velocity at the start of
   the stage if the contact separates there, otherwise `restitution` times the
   speed at which its gap closes, estimated from the start of the stage and the
   velocity one stage time earlier, and at most `-J v_free`. A contact
   may not pull. Friction measures slip from `x_bar` and is bounded by the
   contact's current multiplier. The result is the stage velocity, the closest
   to `v_free` in the metric `M + tau^2 K` of the stage that obeys the
   contacts; the positions stay those of the stage.
3. **Energy limit.** Bodies that touch, through a contact that pushed in any
   stage of the frame or at the end of the last one, form groups. If the
   kinetic plus gravity energy of a group exceeds the largest such energy of
   the same bodies at the ends of the last three frames by more than
   `energy_tolerance` times its kinetic plus absolute gravity energy and the
   limit, its velocities are scaled down to the limit. The shape energy of
   affine bodies is left out: they are nearly rigid, so the small
   deformations the solves leave swing it by far more than their kinetic
   energy. Only affine bodies
   are limited: a group with FEM vertices, or with a kinematic or externally
   driven body, keeps its velocity. A contact with a fixed body or a ground
   plane marks a body as touching but joins no group.
4. **History.** `bdf2` (after the frame) and `sdirk2` (after its first stage)
   correct the older state they extrapolate from, as if the new contacts had
   already existed then: the velocity is the closest to the start velocity that
   obeys the contacts still pushing after the filter, the position the same for
   the displacement over the frame or stage. `newmark` takes its next
   acceleration from the forces without contact plus the smallest contact
   forces with which the velocity one frame later still obeys the contacts.
   These are more AL solves of the stage, in the contact geometry at the start
   of the frame for the older state. `bdf1` needs no history.

Each extra solve stops when Newton converges and every held contact is within
`integrator/velocity_filter/newton_velocity_tol * tau` of its AL fixed point,
or at `newton/max_iter` with a warning. A frame with pushing contacts costs 2
to 5 more solves per stage, usually a few Newton iterations each. The keys
`sweeps`, `tolerance`, `affine_mass` and `friction_limit` do not apply.
Not included: the `sdirk2` rule that keeps friction carried from the first
stage from reversing a slip in the second.

## Newton solve

| Key | Type | Default | Valid domain / choices | Meaning |
| --- | --- | --- | --- | --- |
| `newton/max_iter` | integer | `1024` | `>= 1` | Maximum nonlinear iterations in one frame. Exhausting the budget without convergence warns, or records an engine error in strict mode. |
| `newton/min_iter` | integer | `0` | `0 <= value <= max_iter` | Minimum number of completed Newton iterations before convergence can end a frame. `0` disables the floor. |
| `newton/use_adaptive_tol` | reserved integer | `0` | exactly `0` | Reserved for compatibility. Because no adaptive-tolerance consumer exists, setting it to `1` is rejected rather than silently doing nothing. |
| `newton/velocity_tol` | float, m/s | `0.05` | `> 0` | Absolute velocity tolerance. The displacement test is `max_axis_displacement <= velocity_tol * dt`. While the unified-mode velocity filter runs, it is at most `integrator/velocity_filter/newton_velocity_tol`. |
| `newton/velocity_tol_relative` | float | `0.0` | `> 0` enables; `<= 0` disables | Scene-relative override. Effective velocity tolerance becomes `value * rest_scene_bbox_diagonal`. |
| `newton/ccd_tol` | float | `1.0` | `(0, 1]` | Newton convergence additionally requires the latest CCD step fraction to be at least this value. |
| `newton/transrate_tol` | float, 1/s | `0.1` | `>= 0` | ABD transform-rate tolerance. The per-step threshold is `transrate_tol * dt`; irrelevant when no affine bodies exist. |
| `newton/semi_implicit/enable` | flag | `1` | `0`, `1` | Enables cumulative-step termination in IPC and the configured `K_min` delay in AL-IPC. IPC ignores it while the [contact velocity filter](#contact-velocity-filter) runs. |
| `newton/semi_implicit/beta_tol` | float | `1e-3` | `[0, 1]` | Standard IPC early-exit threshold for accumulated beta. AL-IPC uses `contact/al-ipc/toi_threshold` instead. |
| `newton/semi_implicit/K_min` | integer | `6` | `>= 0` | Delays cumulative-progress attenuation until the configured step count. It is not a hard ordinary-Newton floor in IPC; in AL-IPC it prevents safe-path termination before that many completed outer steps. Values below `1` are treated as `1` by AL-IPC. |

See [Newton and Linear Solvers](scene_configs/newton.md) for the exact
termination logic and tuning guidance.

## Linear system

| Key | Type | Default | Valid domain / choices | Meaning |
| --- | --- | --- | --- | --- |
| `linear_system/tol_rate` | float | `1e-3` | `(0, 1)` | Relative PCG residual tolerance. Smaller is more accurate and usually more expensive. |
| `linear_system/solver` | string | `"fused_pcg"` | `"fused_pcg"`, `"linear_pcg"` | Global iterative solver. `fused_pcg` is the optimized default; `linear_pcg` supports detailed PCG vector dumps. |
| `linear_system/fem_preconditioner` | string | `"diag"` | `"diag"`, `"mas"` | FEM local preconditioner. MAS auto-partitions every non-empty FEM geometry into fixed-size clusters and is intended for stiff/ill-conditioned FEM scenes. |
| `linear_system/use_cuda_graph` | integer mode | `2` | `0`, `1`, `2` | Fused PCG supports plain launches (`0`), host-checked block replay (`1`), and a device-side while-loop graph (`2`). Mode 2 requires CUDA 12.4+ toolkit and driver support and falls back to mode 1 when conditional nodes are unavailable. Non-IPC pipelines use plain launches. |
| `linear_system/check_interval` | integer | `5` | `>= 1` | Number of fused-PCG iterations between host convergence checks in modes 0/1. Larger values reduce checks but make exit granularity coarser. |
| `linear_system/keep_preconditioner` | flag | `0` | `0`, `1` | Opt-in, off by default. `1`: every odd Newton iteration from the third on reuses the preconditioner of the previous iteration instead of assembling a new one (standard `ipc` pipeline only; `al-ipc` always assembles). This saves preconditioner assembly time but is not accuracy-neutral: it changes PCG's stopping threshold and can stop PCG and Newton early, so the scene can lose momentum (falling or stacked bodies). Keep `0` unless the scene has been checked with both values. |

## Line search

| Key | Type | Default | Valid domain / choices | Meaning |
| --- | --- | --- | --- | --- |
| `line_search/max_iter` | integer | `8` | `>= 1` | Maximum trials in IPC or halvings after the initial full step in AL-IPC, per Newton iteration. Both retain the last finite trial on exhaustion. |
| `line_search/report_energy` | flag | `0` | `0`, `1` | Logs the energy contribution of every line-search reporter. Useful for diagnosis, noisy for normal runs. |
| `line_search/cubic_refinement` | flag | `0` | `0`, `1` | Opt-in. `1`: after a backtrack, one more trial at the minimizer of a cubic fit of the energy along the Newton step; the lower-energy accepted step is kept (see [Newton and Linear Solvers](scene_configs/newton.md)). Standard `ipc` pipeline only: with `contact/constitution = "al-ipc"` the key has no effect and a warning is logged. `0` is the plain halving line search. |

## Contact and friction

| Key | Type | Default | Valid domain / choices | Meaning |
| --- | --- | --- | --- | --- |
| `contact/enable` | flag | `1` | `0`, `1` | Builds contact detection and response systems. Disable for a deliberately contact-free scene. |
| `contact/d_hat` | float, m | `0.01` | `> 0` | Absolute IPC activation distance. Set `d_hat_relative = 0.0` to use it. A positive relative value takes precedence. |
| `contact/d_hat_relative` | float, dimensionless | `0.0` | `> 0` enables, `<= 0` disables | A positive value overrides `d_hat` with this fraction of the initial scene bounding box diagonal. [Switch modes](#contact-activation-distance). |
| `contact/friction/enable` | flag | `1` | `0`, `1` | Enables frictional contact terms. Normal non-penetration remains active when disabled. |
| `contact/eps_velocity` | float, m/s | `0.01` | `> 0` | Absolute friction transition velocity. |
| `contact/eps_velocity_relative` | float | `0.0` | `> 0` enables; `<= 0` disables | Overrides `eps_velocity` with `value * rest_scene_bbox_diagonal`. |
| `contact/constitution` | string | `"ipc"` | `"ipc"`, `"al-ipc"` | Selects the standard IPC or augmented-Lagrangian IPC pipeline. |

These global keys do not define pairwise material behavior. Friction and
contact resistance for geometry pairs are set through `ContactTabular`; see
[Contact and Collision](scene_configs/contact.md).

## AL-IPC parameters

The following keys are read only by the `"al-ipc"` pipeline. They are
algorithm parameters rather than material contact resistance.

| Key | Type | Default | Valid domain | Meaning |
| --- | --- | --- | --- | --- |
| `contact/al-ipc/mu_scale_mode` | string | `"per_vertex"` | `"per_vertex"`, `"diag_norm"` | Selects the stable mass-based per-vertex estimate or experimental uniform Hessian-diagonal scaling. |
| `contact/al-ipc/mu_scale_diag_norm` | float | `0.1` | `> 0` | In `diag_norm` mode, sets `mu = value * max_i(abs(H_E(i,i)))`, with AL contact excluded from `H_E`. |
| `contact/al-ipc/mu_scale_fem` | float | `5e7` | `> 0` | FEM scale used only in `per_vertex` mode: `mu_i = mass_i * value * dt²`. |
| `contact/al-ipc/mu_scale_abd` | float | `1e5` | `> 0` | ABD scale used only in `per_vertex` mode: `mu_i = body_mass * value * dt²`. |
| `contact/al-ipc/toi_threshold` | float | `0.1` | `(0, 1]` | Remaining cumulative safe-path weight tolerated by AL termination. Smaller values require more outer progress. |
| `contact/al-ipc/alpha_lower_bound` | float | `1e-6` | `(0, 1]` | CCD steps at or below this value do not advance the collision-free state or termination progress. |
| `contact/al-ipc/decay_factor` | float | `0.3` | `(0, 1)` | Multiplies an inactive constraint's weight after each outer AL update. The pair is removed once the accumulated weight is below `0.01`. |

`per_vertex` is the default because it remains stable when one scene mixes
cloth, volumetric FEM, affine bodies, and very different vertex masses.
`diag_norm` follows the conditioning-aware initialization in the AL-IPC paper,
but applies one uniform value to every vertex and is retained as an explicit
experimental comparison mode. Validate its trajectory and line-search status
before using it for production scenes. If its assembled diagonal norm is empty
or non-finite, the backend logs a warning and falls back to `per_vertex` for
that frame.

## Adaptive contact resistance

| Key | Type | Default | Valid domain | Meaning |
| --- | --- | --- | --- | --- |
| `contact/adaptive/min_kappa` | float, Pa | `1e8` (100 MPa) | `> 0` | Lower fallback bound and the effective default resistance when the user has not explicitly set the default pair. |
| `contact/adaptive/init_kappa` | float, Pa | `1e9` (1 GPa) | `> 0` | Initial resistance used by the adaptive-kappa strategy. |
| `contact/adaptive/max_kappa` | float, Pa | `1e11` (100 GPa) | `> 0` | Upper fallback bound. Keep `min <= init <= max`. |
| `contact/adaptive/kappa_eval_scale` | float | `1e-16` | `> 0` | Evaluation scale for the scene-adaptive kappa corridor. This is an expert parameter; keep the default unless reproducing a calibrated method. |

Both `default_model(...)` and `insert(default_element, default_element, ...)`
set the default pair explicitly. For a non-negative default resistance, the
backend clamps it into `[min_kappa, max_kappa]` and reports the range. A
negative resistance is the explicit opt-in marker for adaptive kappa and is
not clamped. When a scene-derived corridor is computable, it takes precedence
over the configured fallback bounds.

## Differentiable simulation

| Key | Type | Default | Valid domain / choices | Meaning |
| --- | --- | --- | --- | --- |
| `diff_sim/enable` | flag | `0` | `0`, `1` | Initializes differentiable-simulation state. Calling non-const `scene.diff_sim()` sets this flag automatically; do so before world initialization. |
| `diff_sim/linear_system/tol_rate` | float, unitless | `1e-14` | `(0, 1)` | Relative target for the preconditioned adjoint residual measure in each reverse frame. The test is described below. |
| `diff_sim/linear_system/max_iter` | integer, iterations | `30000` | `>= 1` | Iteration budget for the PCG adjoint solve of one frame. Backward raises an exception if the recomputed residual misses its target. |
| `diff_sim/linear_system/use_cuda_graph` | integer mode, unitless | `2` | `0`, `1`, `2` | Fused PCG uses plain launches (0), block replay (1), or a conditional WHILE graph (2). Mode 2 falls back to mode 1 when conditional graphs are unavailable. The plain `linear_pcg` solver runs without graph replay. |

For the adjoint equation $H\lambda=b$, the final check recomputes
$r=b-H\lambda$ and accepts the frame only when
$|r^T M^{-1}r|\leq\eta\, b^T M^{-1}b$, where $M^{-1}$ is the applied
preconditioner and $\eta$ is `diff_sim/linear_system/tol_rate`.
This is not an absolute tolerance on $\|r\|$.

## Collision detection, validation, and diagnostics { #collision-detection-validation-differentiation-and-diagnostics }

| Key | Type | Default | Valid domain / choices | Meaning |
| --- | --- | --- | --- | --- |
| `collision_detection/method` | string | `"info_stackless_bvh"` | `"info_stackless_bvh"`; optionally `"info_stackless_bvh_v0"`, `"stackless_bvh"`, `"linear_bvh"` | Broad-phase trajectory filter. Keep the default unless benchmarking or diagnosing the broad phase. |
| `sanity_check/enable` | flag | `1` | `0`, `1` | Runs pre-initialization intersection and distance checks. A failed check makes the world invalid. |
| `sanity_check/mode` | string | `"normal"` | `"normal"`, `"quiet"` | `normal` also writes diagnostic geometry when a check fails; `quiet` reports the failure without exporting that geometry. |
| `extras/debug/dump_surface` | flag | `0` | `0`, `1` | Dumps intermediate surface state during the nonlinear solve. Produces substantial output. |
| `extras/debug/dump_linear_system` | flag | `0` | `0`, `1` | Dumps assembled global linear systems for diagnosis. |
| `extras/debug/dump_linear_pcg` | flag | `0` | `0`, `1` | Dumps PCG vectors for `linear_pcg`. `fused_pcg` warns and ignores this option. |
| `extras/debug/dump_mas_matrices` | flag | `0` | `0`, `1` | Dumps MAS matrices when the MAS FEM preconditioner is active. |
| `extras/strict_mode/enable` | flag | `0` | `0`, `1` | With `1`, exhausting Newton iterations without convergence records an error in `engine.status()` and makes the world invalid. Line-search limits remain warnings at either setting. |

The three alternate collision selectors are compiled only when
`UIPC_WITH_CUDA_LEGACY_COLLISION=ON` (CMake, the default) or
`cuda_legacy_collision=true` (XMake). Builds with the option disabled omit the
filter implementations and remove their names from the schema enum, so scene
construction rejects a serialized or manually edited unavailable selector.
The machine-readable entry exposes this state in `conditionalValues`.

## Effective-value precedence

Three pairs of absolute/relative controls follow the same pattern. Let `L` be
the diagonal of the rest-scene bounding box:

| Effective quantity | Rule |
| --- | --- |
| Newton velocity tolerance | `velocity_tol_relative > 0 ? velocity_tol_relative * L : velocity_tol` |
| Contact activation distance | `d_hat_relative > 0 ? d_hat_relative * L : d_hat` |
| Friction transition velocity | `eps_velocity_relative > 0 ? eps_velocity_relative * L : eps_velocity` |

Relative controls are useful when the same scene recipe is run at different
scales. Absolute controls are easier to reason about when mesh units are known
and stable. Do not enable both with the expectation that they are added: a
positive relative value overrides the absolute value.

### Contact activation distance

**To use an absolute distance, set `d_hat_relative = 0.0` and set `d_hat` in meters.**
Changing only `d_hat` has no effect on the scene-wide activation distance
while `d_hat_relative` is positive. Configure both before `world.init(scene)`.

| Settings | Scene-wide activation distance for a 2 m initial diagonal |
| --- | --- |
| Defaults (`d_hat_relative = 0.0`, `d_hat = 0.01`) | 10 mm |
| `d_hat_relative = 0.001`, `d_hat = 0.001` | 2 mm (0.001 times 2 m) |
| `d_hat_relative = 0.0`, `d_hat = 0.001` | 1 mm |

The CUDA backend measures the initial scene bounding box once during
initialization. Keep `d_hat` positive even when the relative value overrides it.

## Source map

For audits and future documentation updates, the main implementation points
are:

- schema, defaults, and unknown-key rejection:
  [`src/core/core/scene_default_config.cpp`](https://github.com/spiriMirror/libuipc/blob/main/src/core/core/scene_default_config.cpp)
- scene construction and mutable config attributes:
  [`src/core/core/scene.cpp`](https://github.com/spiriMirror/libuipc/blob/main/src/core/core/scene.cpp)
- backend initialization and cached values:
  [`src/backends/cuda/engine/sim_engine_do_init.cu`](https://github.com/spiriMirror/libuipc/blob/main/src/backends/cuda/engine/sim_engine_do_init.cu)
- relative tolerances:
  [`max_translation_checker.cu`](https://github.com/spiriMirror/libuipc/blob/main/src/backends/cuda/newton_tolerance/max_translation_checker.cu)
  and
  [`global_contact_manager.cu`](https://github.com/spiriMirror/libuipc/blob/main/src/backends/cuda/contact_system/global_contact_manager.cu)
- solver modes:
  [`linear_fused_pcg.cu`](https://github.com/spiriMirror/libuipc/blob/main/src/backends/cuda/linear_system/linear_fused_pcg.cu)
