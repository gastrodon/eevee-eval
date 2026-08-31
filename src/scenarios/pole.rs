//! The cart-pole rungs: four independently runnable scenarios that sit between
//! XOR and the game-playing scenarios.
//!
//! ```text
//! eevee-eval config/cart-pole.yaml       # rung 3 — 4 inputs, feedforward
//! eevee-eval config/cart-pole-nv.yaml    # rung 4 — 2 inputs, needs recurrence
//! eevee-eval config/double-pole.yaml     # rung 5 — 6 inputs
//! eevee-eval config/double-pole-nv.yaml  # rung 6 — 3 inputs, EVA-10
//! ```

use crate::{
    pole::{
        balances, generalization, render_cart, CartPole, PoleScenario, PoleSpec, Squash, CART_POLE,
        CART_POLE_NV, DOUBLE_POLE, DOUBLE_POLE_NV, GENERALIZATION_PASS, GENERALIZATION_TRIALS,
    },
    CommonArgs, Hook, Stats, WatchFn,
};
use clap::Parser;
use core::ops::ControlFlow;
use eevee::{
    activate::steep_sigmoid,
    genome::{NonRecurrent, Recurrent, WConnection},
    network::{FeedForward, Realtime},
    population::population_init,
    random::default_rng,
    scenario::{evolve, EvolutionHooks},
    Connection, Genome, Network, SerializeFile, ToNetwork,
};
use std::{
    cell::Cell,
    sync::atomic::{AtomicUsize, Ordering},
};

type C = WConnection;

// ---------------------------------------------------------------------------
// Scenario-specific CLI args
// ---------------------------------------------------------------------------

#[derive(Parser)]
struct PoleArgs {
    /// Episodes per evaluation. Trial 0 is always the canonical fixed start, so
    /// the default of 1 reproduces the published benchmark exactly.
    #[arg(long, default_value_t = 1)]
    trials: usize,
    /// Step budget for one episode. Defaults to the variant's own budget.
    #[arg(long)]
    max_steps: Option<usize>,
    /// Repeat the whole evolution N times and report success rate and median
    /// generations-to-solution. A single run says very little about a
    /// stochastic algorithm; this is the regression signal.
    #[arg(long, default_value_t = 1)]
    runs: usize,
    /// Skip the 625-condition generalisation test on a solved champion.
    #[arg(long, default_value_t = false)]
    no_generalize: bool,
}

// ---------------------------------------------------------------------------
// Solve reporting
// ---------------------------------------------------------------------------

/// Generation a run solved on, or `usize::MAX` while unsolved. Written by the
/// solve hook, read once the run returns.
static SOLVED_AT: AtomicUsize = AtomicUsize::new(usize::MAX);

/// A hook that replays the champion from the canonical start each generation and
/// stops as soon as it holds the full budget.
///
/// Deliberately not `until_fitness`: under the Gruau fitness a short but very
/// smooth run can outscore a long one, so a fitness threshold is not a
/// trustworthy stand-in for "balanced".
fn solve_hook<G, NN>(spec: &'static PoleSpec, squash: Squash, steps: usize) -> Hook<C, G>
where
    G: Genome<C> + ToNetwork<NN, C>,
    NN: Network,
{
    Box::new(move |stats: &mut Stats<C, G>| {
        let Some((genome, _)) = stats.fittest() else {
            return ControlFlow::Continue(());
        };
        if balances::<C, G, NN, _>(genome, &steep_sigmoid, squash, spec, steps) {
            SOLVED_AT.store(stats.generation, Ordering::Relaxed);
            eprintln!(
                "{}: balanced {} steps in generation {}",
                spec.name, steps, stats.generation
            );
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    })
}

// ---------------------------------------------------------------------------
// Exhibition (--watch)
// ---------------------------------------------------------------------------

fn run_exhibition<C2, G, NN>(genome: &G, spec: &'static PoleSpec, squash: Squash, steps: usize)
where
    C2: Connection,
    G: Genome<C2> + ToNetwork<NN, C2>,
    NN: Network,
{
    let mut sim = CartPole::canonical(spec);
    let mut network: NN = genome.network();
    let mut buf = vec![0.0; spec.inputs()];

    while sim.steps() < steps {
        sim.sense(&mut buf);
        network.step(&buf, &steep_sigmoid);
        print!("\x1b[H");
        println!("{}\n", spec.name);
        print!("{}", render_cart(&sim));
        if sim.step(crate::pole::force_of(network.output(), squash)) {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Benchmark mode (--runs N)
// ---------------------------------------------------------------------------

/// Run the whole evolution `runs` times from a fresh population and summarise.
///
/// Bypasses [`crate::run`] on purpose: that path resumes from checkpointed
/// genomes, which would make run N+1 a continuation of run N rather than an
/// independent sample.
fn benchmark<G, NN>(
    spec: &'static PoleSpec,
    squash: Squash,
    args: &PoleArgs,
    common: &CommonArgs,
    steps: usize,
) where
    G: Genome<C> + ToNetwork<NN, C> + Clone + Send + 'static,
    NN: Network,
{
    let mut solved = Vec::new();

    for run in 0..args.runs {
        SOLVED_AT.store(usize::MAX, Ordering::Relaxed);
        let generation = Cell::new(0usize);

        let cap: Hook<C, G> = {
            let limit = common.until_generation;
            Box::new(move |stats: &mut Stats<C, G>| {
                generation.set(stats.generation);
                if stats.generation >= limit {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
        };

        let (species, _) = evolve(
            PoleScenario::<NN>::new(spec, args.trials, steps, squash),
            |(i, o)| population_init::<C, G>(i, o, common.population),
            steep_sigmoid as fn(f64) -> f64,
            default_rng(),
            EvolutionHooks::new(vec![solve_hook::<G, NN>(spec, squash, steps), cap]),
            common.evolution_config(),
        );

        let at = SOLVED_AT.load(Ordering::Relaxed);
        if at == usize::MAX {
            eprintln!("run {}/{}: unsolved", run + 1, args.runs);
            continue;
        }
        solved.push(at);

        let general = if args.no_generalize {
            None
        } else {
            species
                .iter()
                .flat_map(|s| s.members.iter())
                .max_by(|(_, l), (_, r)| l.total_cmp(r))
                .map(|(g, _)| generalization::<C, G, NN, _>(g, &steep_sigmoid, squash, spec))
        };
        match general {
            Some(n) => eprintln!(
                "run {}/{}: solved at generation {}  generalisation {}/{} ({})",
                run + 1,
                args.runs,
                at,
                n,
                GENERALIZATION_TRIALS,
                if n >= GENERALIZATION_PASS {
                    "pass"
                } else {
                    "FAIL"
                }
            ),
            None => eprintln!("run {}/{}: solved at generation {}", run + 1, args.runs, at),
        }
    }

    solved.sort_unstable();
    let median = solved
        .get(solved.len() / 2)
        .map(|n| n.to_string())
        .unwrap_or_else(|| "-".into());
    eprintln!(
        "\n{}: solved {}/{} runs  median generations {}",
        spec.name,
        solved.len(),
        args.runs,
        median
    );
}

// ---------------------------------------------------------------------------
// Shared entry point
// ---------------------------------------------------------------------------

fn launch<G, NN>(
    spec: &'static PoleSpec,
    squash: Squash,
    dir: &str,
    common: CommonArgs,
    extra: Vec<String>,
) where
    G: Genome<C> + ToNetwork<NN, C> + SerializeFile + Clone + Send + 'static,
    NN: Network,
{
    let args =
        PoleArgs::parse_from(std::iter::once(spec.name).chain(extra.iter().map(String::as_str)));
    let steps = args.max_steps.unwrap_or(spec.max_steps);

    if args.runs > 1 {
        return benchmark::<G, NN>(spec, squash, &args, &common, steps);
    }

    SOLVED_AT.store(usize::MAX, Ordering::Relaxed);
    let watch_fn: Option<Box<WatchFn<G>>> = common.watch.then(|| {
        Box::new(move |genome: &G| run_exhibition::<C, G, NN>(genome, spec, squash, steps))
            as Box<WatchFn<G>>
    });

    crate::run(
        PoleScenario::<NN>::new(spec, args.trials, steps, squash),
        dir,
        common,
        steep_sigmoid as fn(f64) -> f64,
        watch_fn,
        vec![solve_hook::<G, NN>(spec, squash, steps)],
    );
}

// ---------------------------------------------------------------------------
// The four rungs
// ---------------------------------------------------------------------------
//
// Markov variants observe every velocity, so a feedforward network suffices.
// The non-Markov variants withhold them and must recover velocity internally,
// which only a recurrent network can do — that step is what makes rungs 4 and 6
// meaningfully harder than the rungs below them.
//
// `FeedForward` already emits an activated value in (0, 1); `Realtime` exposes
// raw CTRNN state, so it needs squashing before the force mapping.

fn identity(x: f64) -> f64 {
    x
}

pub fn cart_pole(dir: &str, common: CommonArgs, extra: Vec<String>) {
    launch::<NonRecurrent<C>, FeedForward>(&CART_POLE, identity, dir, common, extra)
}

pub fn cart_pole_nv(dir: &str, common: CommonArgs, extra: Vec<String>) {
    launch::<Recurrent<C>, Realtime>(&CART_POLE_NV, steep_sigmoid, dir, common, extra)
}

pub fn double_pole(dir: &str, common: CommonArgs, extra: Vec<String>) {
    launch::<NonRecurrent<C>, FeedForward>(&DOUBLE_POLE, identity, dir, common, extra)
}

pub fn double_pole_nv(dir: &str, common: CommonArgs, extra: Vec<String>) {
    launch::<Recurrent<C>, Realtime>(&DOUBLE_POLE_NV, steep_sigmoid, dir, common, extra)
}
