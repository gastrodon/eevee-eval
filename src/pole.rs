//! Shared abstractions for the cart-pole family of NEAT scenarios.
//!
//! These are the rungs between XOR and the game-playing scenarios. Each variant
//! adds exactly one capability over the one below it, so a failure localises to a
//! capability rather than to "evolution is broken":
//!
//! | rung | variant | inputs | new capability |
//! |------|---------|--------|----------------|
//! | 3 | [`CART_POLE`] | 4 | continuous control over time |
//! | 4 | [`CART_POLE_NV`] | 2 | recurrence must *infer* velocity |
//! | 5 | [`DOUBLE_POLE`] | 6 | two coupled timescales |
//! | 6 | [`DOUBLE_POLE_NV`] | 3 | recurrence + real speciation pressure |
//!
//! Physics follows Wieland (1991) as used by Stanley & Miikkulainen (2002), so
//! results are comparable with published NEAT numbers.

use eevee::{genome::Genome, network::ToNetwork, random::WyRng, Connection, Network, Scenario};
use rand::Rng;
use std::marker::PhantomData;

// ---------------------------------------------------------------------------
// Physical constants (Wieland 1991 / Stanley's cart_pole.cpp)
// ---------------------------------------------------------------------------

/// Note the sign: an inverted pendulum is destabilised by gravity, so the
/// equations below are written against a negative g.
const GRAVITY: f64 = -9.8;
const CART_MASS: f64 = 1.0;
const FORCE_MAG: f64 = 10.0;
const CART_FRICTION: f64 = 0.0005;
const POLE_FRICTION: f64 = 0.000002;

/// The most poles any variant carries; sizes the fixed state array.
const MAX_POLES: usize = 2;
/// `[x, ẋ, θ₁, θ̇₁, θ₂, θ̇₂]`
const STATE: usize = 2 + 2 * MAX_POLES;

/// Input scaling, so every sensory value lands in roughly [-1, 1].
const X_SCALE: f64 = 4.8;
const DX_SCALE: f64 = 2.0;
const THETA_SCALE: f64 = 0.52;
const DTHETA_SCALE: f64 = 2.0;

/// Steps the Gruau fitness averages cart movement over.
const GRUAU_WINDOW: usize = 100;

/// `f64::signum` yields 1.0 for +0.0, which would apply cart friction to a
/// stationary cart and push it off an equilibrium that should hold.
fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Canonical starting tilt of the long pole (radians), per the literature.
const START_THETA: f64 = 0.07;

/// Base seed for perturbed trials. Fixed so a scenario is reproducible run to
/// run and identical for every genome in the population.
const TRIAL_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

// ---------------------------------------------------------------------------
// Spec
// ---------------------------------------------------------------------------

pub struct Pole {
    /// Half-length, as the equations of motion expect.
    pub half_length: f64,
    pub mass: f64,
}

/// How a balancing run is scored.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FitnessKind {
    /// Fraction of the step budget survived. Fine when velocities are observable.
    Steps,
    /// Gruau's two-term fitness. Without it a non-Markov network learns to
    /// oscillate the cart violently, which balances the poles but is not a
    /// solution; the second term penalises exactly that.
    Gruau,
}

pub struct PoleSpec {
    pub name: &'static str,
    pub poles: &'static [Pole],
    /// False for the non-Markov variants, which withhold every velocity.
    pub velocities: bool,
    pub track_limit: f64,
    pub fail_angle: f64,
    pub dt: f64,
    pub fitness: FitnessKind,
    /// Step budget for one *fitness* episode. Gruau's fitness is defined over a
    /// 1000-step run, so the non-Markov variants keep that budget.
    pub eval_steps: usize,
    /// Steps a genome must hold to count as *solved*. Deliberately separate from
    /// [`PoleSpec::eval_steps`] and identical across every variant: grading the
    /// Markov rungs at 100k and the non-Markov rungs at their 1k fitness budget
    /// made "solved" mean two different things on the same ladder.
    pub solve_steps: usize,
}

impl PoleSpec {
    pub fn inputs(&self) -> usize {
        let per = if self.velocities { 2 } else { 1 };
        per * (1 + self.poles.len())
    }
}

pub static CART_POLE: PoleSpec = PoleSpec {
    name: "cart-pole",
    poles: &[Pole {
        half_length: 0.5,
        mass: 0.1,
    }],
    velocities: true,
    track_limit: 2.4,
    fail_angle: 0.2095, // 12°
    dt: 0.02,
    fitness: FitnessKind::Steps,
    eval_steps: 100_000,
    solve_steps: 100_000,
};

pub static CART_POLE_NV: PoleSpec = PoleSpec {
    name: "cart-pole-nv",
    poles: &[Pole {
        half_length: 0.5,
        mass: 0.1,
    }],
    velocities: false,
    track_limit: 2.4,
    fail_angle: 0.2095,
    dt: 0.02,
    fitness: FitnessKind::Gruau,
    eval_steps: 1_000,
    solve_steps: 100_000,
};

pub static DOUBLE_POLE: PoleSpec = PoleSpec {
    name: "double-pole",
    poles: &[
        Pole {
            half_length: 0.5,
            mass: 0.1,
        },
        Pole {
            half_length: 0.05,
            mass: 0.01,
        },
    ],
    velocities: true,
    track_limit: 2.4,
    fail_angle: 0.628, // 36°
    dt: 0.01,
    fitness: FitnessKind::Steps,
    eval_steps: 100_000,
    solve_steps: 100_000,
};

pub static DOUBLE_POLE_NV: PoleSpec = PoleSpec {
    name: "double-pole-nv",
    poles: &[
        Pole {
            half_length: 0.5,
            mass: 0.1,
        },
        Pole {
            half_length: 0.05,
            mass: 0.01,
        },
    ],
    velocities: false,
    track_limit: 2.4,
    fail_angle: 0.628,
    dt: 0.01,
    fitness: FitnessKind::Gruau,
    eval_steps: 1_000,
    solve_steps: 100_000,
};

// ---------------------------------------------------------------------------
// Simulation
// ---------------------------------------------------------------------------

/// One live balancing run. Holds no NEAT concepts — it is a plain simulator, so
/// it can be driven by a hand-written controller in tests.
pub struct CartPole {
    spec: &'static PoleSpec,
    state: [f64; STATE],
    steps: usize,
    /// Ring buffer of per-step cart movement, for [`FitnessKind::Gruau`].
    window: [f64; GRUAU_WINDOW],
}

impl CartPole {
    /// The canonical fixed start used by the literature: everything at rest with
    /// the long pole tilted slightly.
    pub fn canonical(spec: &'static PoleSpec) -> Self {
        let mut state = [0.0; STATE];
        state[2] = START_THETA;
        Self {
            spec,
            state,
            steps: 0,
            window: [0.0; GRUAU_WINDOW],
        }
    }

    /// A perturbed start, for averaging over several trials.
    pub fn randomized(spec: &'static PoleSpec, rng: &mut WyRng) -> Self {
        let mut me = Self::canonical(spec);
        me.state[0] = rng.random_range(-0.5..0.5);
        me.state[1] = rng.random_range(-0.5..0.5);
        me.state[2] = rng.random_range(-0.1..0.1);
        me.state[3] = rng.random_range(-0.2..0.2);
        me
    }

    pub fn from_state(spec: &'static PoleSpec, state: [f64; STATE]) -> Self {
        Self {
            spec,
            state,
            steps: 0,
            window: [0.0; GRUAU_WINDOW],
        }
    }

    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Raw `[x, ẋ, θ₁, θ̇₁, θ₂, θ̇₂]`, for hand-written controllers and tests.
    pub fn state(&self) -> &[f64; STATE] {
        &self.state
    }

    /// Fill `buf` with the normalised observation. `buf` must be
    /// [`PoleSpec::inputs`] long — the network's sensory count depends on it.
    pub fn sense(&self, buf: &mut [f64]) {
        let s = &self.state;
        let mut i = 0;
        buf[i] = s[0] / X_SCALE;
        i += 1;
        if self.spec.velocities {
            buf[i] = s[1] / DX_SCALE;
            i += 1;
        }
        for p in 0..self.spec.poles.len() {
            buf[i] = s[2 + 2 * p] / THETA_SCALE;
            i += 1;
            if self.spec.velocities {
                buf[i] = s[3 + 2 * p] / DTHETA_SCALE;
                i += 1;
            }
        }
    }

    /// Equations of motion. `s` is passed explicitly rather than read from
    /// `self` so RK4 can evaluate it at intermediate states.
    fn derivs(&self, s: &[f64; STATE], force: f64) -> [f64; STATE] {
        let mut sum_force = force - CART_FRICTION * sign(s[1]);
        let mut sum_mass = 0.0;

        for (i, p) in self.spec.poles.iter().enumerate() {
            let (sin, cos) = s[2 + 2 * i].sin_cos();
            let dth = s[3 + 2 * i];
            let friction = POLE_FRICTION * dth / (p.mass * p.half_length);
            sum_force += p.mass * p.half_length * dth * dth * sin
                + 0.75 * p.mass * cos * (friction + GRAVITY * sin);
            sum_mass += p.mass * (1.0 - 0.75 * cos * cos);
        }

        let ddx = sum_force / (sum_mass + CART_MASS);

        let mut out = [0.0; STATE];
        out[0] = s[1];
        out[1] = ddx;
        for (i, p) in self.spec.poles.iter().enumerate() {
            let (sin, cos) = s[2 + 2 * i].sin_cos();
            let dth = s[3 + 2 * i];
            let friction = POLE_FRICTION * dth / (p.mass * p.half_length);
            out[2 + 2 * i] = dth;
            out[3 + 2 * i] = -0.75 * (ddx * cos + GRAVITY * sin + friction) / p.half_length;
        }
        out
    }

    /// RK4. The two-pole system is stiff enough that Euler visibly changes the
    /// difficulty of the task, so both variants integrate the same way.
    fn integrate(&mut self, force: f64) {
        let dt = self.spec.dt;
        let offset = |s: &[f64; STATE], k: &[f64; STATE], h: f64| {
            let mut o = [0.0; STATE];
            for i in 0..STATE {
                o[i] = s[i] + k[i] * h;
            }
            o
        };

        let k1 = self.derivs(&self.state, force);
        let k2 = self.derivs(&offset(&self.state, &k1, dt / 2.0), force);
        let k3 = self.derivs(&offset(&self.state, &k2, dt / 2.0), force);
        let k4 = self.derivs(&offset(&self.state, &k3, dt), force);

        for i in 0..STATE {
            self.state[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }

    /// Advance one tick under `force` newtons. Returns true once the run has
    /// failed (off the track, or a pole past the fail angle).
    pub fn step(&mut self, force: f64) -> bool {
        self.integrate(force.clamp(-FORCE_MAG, FORCE_MAG));

        let s = &self.state;
        self.window[self.steps % GRUAU_WINDOW] = s[0].abs() + s[1].abs() + s[2].abs() + s[3].abs();
        self.steps += 1;

        s[0].abs() > self.spec.track_limit
            || (0..self.spec.poles.len()).any(|i| s[2 + 2 * i].abs() > self.spec.fail_angle)
    }

    /// Score this run. Always strictly positive: eevee's `population_alloc`
    /// divides by a species' mean fitness, so a zero would corrupt slot
    /// allocation for the whole generation.
    pub fn fitness(&self, eval_steps: usize) -> f64 {
        let raw = match self.spec.fitness {
            FitnessKind::Steps => self.steps as f64 / eval_steps as f64,
            FitnessKind::Gruau => {
                let f1 = self.steps as f64 / 1000.0;
                let f2 = if self.steps < GRUAU_WINDOW {
                    0.0
                } else {
                    let moved: f64 = self.window.iter().sum();
                    if moved <= 0.0 {
                        0.75
                    } else {
                        0.75 / moved
                    }
                };
                0.1 * f1 + 0.9 * f2
            }
        };
        raw.max(f64::EPSILON)
    }
}

// ---------------------------------------------------------------------------
// Driving a network
// ---------------------------------------------------------------------------

/// Maps a raw network output onto a force in [-10, 10] N.
///
/// `FeedForward` already emits an activated value in (0, 1) under
/// `steep_sigmoid`, while `Realtime` exposes raw CTRNN state — so each network
/// family needs its own squash before the standard `(out - 0.5) * 2F` mapping.
pub type Squash = fn(f64) -> f64;

pub fn force_of(output: &[f64], squash: Squash) -> f64 {
    let o = output.first().copied().unwrap_or(0.5);
    (squash(o) - 0.5) * 2.0 * FORCE_MAG
}

/// Run one episode to exhaustion, returning the finished simulator.
pub fn play<NN, A>(
    mut sim: CartPole,
    network: &mut NN,
    σ: &A,
    squash: Squash,
    max_steps: usize,
) -> CartPole
where
    NN: Network,
    A: Fn(f64) -> f64,
{
    let mut buf = vec![0.0; sim.spec.inputs()];
    while sim.steps < max_steps {
        sim.sense(&mut buf);
        network.step(&buf, σ);
        if sim.step(force_of(network.output(), squash)) {
            break;
        }
    }
    sim
}

// ---------------------------------------------------------------------------
// Scenario
// ---------------------------------------------------------------------------

/// Wraps any [`PoleSpec`] as an eevee `Scenario`.
///
/// `PhantomData<fn() -> NN>` keeps the struct unconditionally `Send + Sync`;
/// the network is only ever built inside `eval`, mirroring `TetrisScenario`.
pub struct PoleScenario<NN> {
    pub spec: &'static PoleSpec,
    pub trials: usize,
    /// Fitness-episode budget, not the solve criterion.
    pub eval_steps: usize,
    pub squash: Squash,
    _nn: PhantomData<fn() -> NN>,
}

impl<NN> PoleScenario<NN> {
    pub fn new(spec: &'static PoleSpec, trials: usize, eval_steps: usize, squash: Squash) -> Self {
        Self {
            spec,
            trials,
            eval_steps,
            squash,
            _nn: PhantomData,
        }
    }
}

impl<NN, C, G, A> Scenario<C, G, A> for PoleScenario<NN>
where
    NN: Network,
    C: Connection,
    G: Genome<C> + ToNetwork<NN, C>,
    A: Fn(f64) -> f64,
{
    fn io(&self) -> (usize, usize) {
        (self.spec.inputs(), 1)
    }

    fn eval(&self, genome: &G, σ: &A) -> f64 {
        // Trial 0 is the canonical fixed start, so a single-trial run reproduces
        // the published benchmark exactly; later trials perturb it.
        //
        // The trial seed depends only on the trial index, never on the genome:
        // every genome in every generation must face the *same* set of starting
        // conditions, or fitnesses aren't comparable and the ranking is noise.
        let total: f64 = (0..self.trials)
            .map(|t| {
                let sim = if t == 0 {
                    CartPole::canonical(self.spec)
                } else {
                    let mut rng = WyRng::seeded(TRIAL_SEED ^ t as u64);
                    CartPole::randomized(self.spec, &mut rng)
                };
                let mut network: NN = genome.network();
                play(sim, &mut network, σ, self.squash, self.eval_steps).fitness(self.eval_steps)
            })
            .sum();
        total / self.trials as f64
    }
}

// ---------------------------------------------------------------------------
// Solve criteria
// ---------------------------------------------------------------------------

/// Does this genome balance the full budget from the canonical start?
pub fn balances<C, G, NN, A>(
    genome: &G,
    σ: &A,
    squash: Squash,
    spec: &'static PoleSpec,
    steps: usize,
) -> bool
where
    C: Connection,
    G: Genome<C> + ToNetwork<NN, C>,
    NN: Network,
    A: Fn(f64) -> f64,
{
    let mut network: NN = genome.network();
    play(CartPole::canonical(spec), &mut network, σ, squash, steps).steps() >= steps
}

/// Gruau's generalisation test: replay the genome from 625 spread-out initial
/// conditions and count how many it holds for 1000 steps.
///
/// This is the criterion that separates a real solution from one overfitted to
/// a single start state — balancing once proves very little.
pub const GENERALIZATION_TRIALS: usize = 625;
pub const GENERALIZATION_PASS: usize = 200;
const GENERALIZATION_STEPS: usize = 1_000;

pub fn generalization<C, G, NN, A>(
    genome: &G,
    σ: &A,
    squash: Squash,
    spec: &'static PoleSpec,
) -> usize
where
    C: Connection,
    G: Genome<C> + ToNetwork<NN, C>,
    NN: Network,
    A: Fn(f64) -> f64,
{
    const GRID: [f64; 5] = [0.05, 0.25, 0.5, 0.75, 0.95];
    let mut passed = 0;

    for &sx in GRID.iter() {
        for &sdx in GRID.iter() {
            for &sth in GRID.iter() {
                for &sdth in GRID.iter() {
                    let mut state = [0.0; STATE];
                    state[0] = sx * 4.32 - 2.16;
                    state[1] = sdx * 2.70 - 1.35;
                    state[2] = sth * 0.12566 - 0.06283;
                    state[3] = sdth * 0.30 - 0.15;

                    let mut network: NN = genome.network();
                    let sim = play(
                        CartPole::from_state(spec, state),
                        &mut network,
                        σ,
                        squash,
                        GENERALIZATION_STEPS,
                    );
                    if sim.steps() >= GENERALIZATION_STEPS {
                        passed += 1;
                    }
                }
            }
        }
    }
    passed
}

// ---------------------------------------------------------------------------
// Rendering (--watch)
// ---------------------------------------------------------------------------

/// A one-line view of the track with the cart on it, plus a pole-angle readout.
/// `render_frame` is grid-shaped and doesn't suit a cart, so this is bespoke.
pub fn render_cart(sim: &CartPole) -> String {
    const WIDTH: usize = 61;
    let s = &sim.state;
    let norm = (s[0] / sim.spec.track_limit).clamp(-1.0, 1.0);
    let at = (((norm + 1.0) / 2.0) * (WIDTH - 1) as f64).round() as usize;

    let mut track: Vec<char> = vec!['─'; WIDTH];
    track[0] = '│';
    track[WIDTH - 1] = '│';
    track[at] = '█';

    let angles: Vec<String> = sim
        .spec
        .poles
        .iter()
        .enumerate()
        .map(|(i, _)| format!("θ{} {:+6.2}°", i + 1, s[2 + 2 * i].to_degrees()))
        .collect();

    format!(
        "{}\n  x {:+6.3}  {}  step {}\n",
        track.iter().collect::<String>(),
        s[0],
        angles.join("  "),
        sim.steps
    )
}

#[cfg(test)]
mod test {
    use super::*;

    /// Linear full-state feedback over `[x, ẋ, θ₁, θ̇₁, θ₂, θ̇₂]`.
    const SINGLE_GAINS: [f64; STATE] = [0.6, 1.4, 60.0, 12.0, 0.0, 0.0];
    /// Found by random search + hill climbing against this simulator; the short
    /// pole has much faster dynamics, so single-pole gains do not transfer.
    const DOUBLE_GAINS: [f64; STATE] = [
        -3.107_605_584_905_526,
        -58.339_036_694_263_775,
        -99.258_578_014_787_25,
        -91.850_296_832_853_25,
        65.703_503_238_324_88,
        8.334_092_674_682_41,
    ];

    const SPECS: [&PoleSpec; 4] = [&CART_POLE, &CART_POLE_NV, &DOUBLE_POLE, &DOUBLE_POLE_NV];

    fn gains_for(spec: &PoleSpec) -> [f64; STATE] {
        if spec.poles.len() == 1 {
            SINGLE_GAINS
        } else {
            DOUBLE_GAINS
        }
    }

    fn drive(sim: &mut CartPole, gains: &[f64; STATE], bias: impl Fn(usize) -> f64, steps: usize) {
        while sim.steps() < steps {
            let s = *sim.state();
            let force: f64 = (0..STATE).map(|i| gains[i] * s[i]).sum::<f64>() + bias(sim.steps());
            if sim.step(force.clamp(-FORCE_MAG, FORCE_MAG)) {
                break;
            }
        }
    }

    /// A hand-tuned controller on the fully observable state. If this cannot
    /// balance, the physics is wrong — and every failed evolution run that
    /// follows would be misattributed to speciation.
    fn pd_balances(spec: &'static PoleSpec, steps: usize) -> usize {
        let mut sim = CartPole::canonical(spec);
        drive(&mut sim, &gains_for(spec), |_| 0.0, steps);
        sim.steps()
    }

    #[test]
    fn pd_controller_balances_single_pole() {
        assert_eq!(100_000, pd_balances(&CART_POLE, 100_000));
    }

    #[test]
    fn pd_controller_balances_double_pole() {
        assert_eq!(100_000, pd_balances(&DOUBLE_POLE, 100_000));
    }

    /// Both non-Markov variants share their Markov twin's physics, so the same
    /// controller must clear their (shorter) evaluation budget.
    #[test]
    fn pd_controller_balances_non_markov_budgets() {
        assert_eq!(1_000, pd_balances(&CART_POLE_NV, 1_000));
        assert_eq!(1_000, pd_balances(&DOUBLE_POLE_NV, 1_000));
    }

    #[test]
    fn free_pole_falls() {
        let mut sim = CartPole::canonical(&DOUBLE_POLE);
        let mut fell = false;
        for _ in 0..10_000 {
            if sim.step(0.0) {
                fell = true;
                break;
            }
        }
        assert!(fell, "an unactuated pole must fall over");
    }

    #[test]
    fn perfectly_upright_does_not_drift() {
        let mut sim = CartPole::from_state(&DOUBLE_POLE, [0.0; STATE]);
        for _ in 0..1_000 {
            assert!(!sim.step(0.0));
        }
        assert!(sim.state[2].abs() < 1e-9, "θ₁ drifted to {}", sim.state[2]);
    }

    #[test]
    fn sense_is_normalized_and_sized() {
        for spec in SPECS {
            let sim = CartPole::canonical(spec);
            let mut buf = vec![0.0; spec.inputs()];
            sim.sense(&mut buf);
            assert!(
                buf.iter().all(|v| v.abs() <= 1.0),
                "{}: {:?}",
                spec.name,
                buf
            );
        }
        assert_eq!(4, CART_POLE.inputs());
        assert_eq!(2, CART_POLE_NV.inputs());
        assert_eq!(6, DOUBLE_POLE.inputs());
        assert_eq!(3, DOUBLE_POLE_NV.inputs());
    }

    /// The whole point of the Gruau term: a cart that thrashes must score below
    /// one that holds still, even when both survive the same number of steps.
    #[test]
    fn gruau_penalizes_oscillation() {
        let spec = &DOUBLE_POLE_NV;
        let gains = gains_for(spec);

        let mut smooth = CartPole::canonical(spec);
        drive(&mut smooth, &gains, |_| 0.0, 1_000);

        let mut wiggly = CartPole::canonical(spec);
        drive(
            &mut wiggly,
            &gains,
            |n| if n % 2 == 0 { 4.0 } else { -4.0 },
            1_000,
        );

        assert_eq!(
            1_000,
            smooth.steps(),
            "PD baseline should survive the budget"
        );
        assert_eq!(1_000, wiggly.steps(), "the wiggler should also survive it");
        assert!(
            smooth.fitness(1_000) > wiggly.fitness(1_000),
            "smooth {} should beat wiggly {}",
            smooth.fitness(1_000),
            wiggly.fitness(1_000)
        );
    }

    /// Every rung must be graded at the same bar, and a fitness episode must
    /// never be allowed to run past the budget its fitness is defined over.
    #[test]
    fn every_spec_is_graded_at_the_same_bar() {
        for spec in SPECS {
            assert!(
                spec.eval_steps <= spec.solve_steps,
                "{}: eval budget {} exceeds solve bar {}",
                spec.name,
                spec.eval_steps,
                spec.solve_steps
            );
            assert_eq!(
                100_000, spec.solve_steps,
                "{}: solve bar must match every other rung",
                spec.name
            );
        }
    }

    /// Steps fitness is a fraction of the budget, so it must land in (0, 1].
    #[test]
    fn steps_fitness_is_normalized() {
        let spec = &DOUBLE_POLE;
        let mut sim = CartPole::canonical(spec);
        drive(&mut sim, &gains_for(spec), |_| 0.0, 500);
        let f = sim.fitness(spec.eval_steps);
        assert!(f > 0.0 && f <= 1.0, "fitness {f} outside (0, 1]");

        let mut full = CartPole::canonical(spec);
        drive(&mut full, &gains_for(spec), |_| 0.0, spec.eval_steps);
        assert_eq!(1.0, full.fitness(spec.eval_steps));
    }

    #[test]
    fn fitness_is_strictly_positive() {
        for spec in SPECS {
            let sim = CartPole::canonical(spec);
            assert!(sim.fitness(1_000) > 0.0, "{}", spec.name);
        }
    }

    /// Force mapping must span the full actuator range and sit at rest mid-scale.
    #[test]
    fn force_mapping_spans_actuator_range() {
        assert!((force_of(&[0.5], |x| x) - 0.0).abs() < 1e-12);
        assert!((force_of(&[1.0], |x| x) - FORCE_MAG).abs() < 1e-12);
        assert!((force_of(&[0.0], |x| x) + FORCE_MAG).abs() < 1e-12);
    }
}
