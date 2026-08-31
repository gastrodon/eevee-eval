//! The cart-pole rungs: four independently runnable scenarios that sit between
//! XOR and the game-playing scenarios.
//!
//! ```text
//! eevee-eval config/cart-pole.yaml       # rung 3 — 4 inputs, feedforward
//! eevee-eval config/cart-pole-nv.yaml    # rung 4 — 2 inputs, needs recurrence
//! eevee-eval config/double-pole.yaml     # rung 5 — 6 inputs
//! eevee-eval config/double-pole-nv.yaml  # rung 6 — 3 inputs, EVA-10
//! ```
//!
//! Every rung is graded at the same bar — [`PoleSpec::solve_steps`] — regardless
//! of the budget its fitness happens to be defined over.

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
    cell::{Cell, RefCell},
    fs::{create_dir_all, File, OpenOptions},
    io::{BufWriter, Write},
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
};

type C = WConnection;

/// Sentinel for "not recorded" in the atomics below.
const UNSET: usize = usize::MAX;

// ---------------------------------------------------------------------------
// Scenario-specific CLI args
// ---------------------------------------------------------------------------

#[derive(Parser)]
struct PoleArgs {
    /// Episodes per evaluation. Trial 0 is always the canonical fixed start, so
    /// the default of 1 reproduces the published benchmark exactly.
    #[arg(long, default_value_t = 1)]
    trials: usize,
    /// Step budget for one *fitness* episode. Defaults to the variant's own —
    /// 1000 for the Gruau variants, whose fitness is defined over that length.
    #[arg(long)]
    eval_steps: Option<usize>,
    /// Steps a genome must hold to count as solved. Defaults to 100_000 for
    /// every variant; overriding it makes results incomparable across rungs.
    #[arg(long)]
    solve_steps: Option<usize>,
    /// Repeat the whole evolution N times and report success rate and median
    /// generations-to-solution. A single run says very little about a
    /// stochastic algorithm; this is the regression signal.
    #[arg(long, default_value_t = 1)]
    runs: usize,
    /// Skip the 625-condition generalisation test on a solved champion.
    #[arg(long, default_value_t = false)]
    no_generalize: bool,
    /// Skip writing per-generation trace CSVs.
    #[arg(long, default_value_t = false)]
    no_trace: bool,
}

// ---------------------------------------------------------------------------
// Trace output
// ---------------------------------------------------------------------------

/// Per-generation CSV, one file per run.
///
/// Flushed every row on purpose: these runs take hours, and a job that is killed
/// partway through should still leave analysable data behind.
struct Trace(RefCell<Option<BufWriter<File>>>);

impl Trace {
    fn new(dir: &str, run: usize, enabled: bool) -> Self {
        if !enabled {
            return Self(RefCell::new(None));
        }
        let path = Path::new(dir).join(format!("trace-run{run}.csv"));
        let file = create_dir_all(dir)
            .and_then(|_| File::create(&path))
            .map(BufWriter::new);
        match file {
            Ok(mut w) => {
                let _ = writeln!(
                    w,
                    "run,generation,best_fitness,species_live,species_total,champ_nodes,champ_conns"
                );
                Self(RefCell::new(Some(w)))
            }
            Err(e) => {
                eprintln!(
                    "could not open {}: {e} — continuing without a trace",
                    path.display()
                );
                Self(RefCell::new(None))
            }
        }
    }

    fn row(&self, run: usize, gen: usize, fit: f64, live: usize, total: usize, n: usize, c: usize) {
        if let Some(w) = self.0.borrow_mut().as_mut() {
            let _ = writeln!(w, "{run},{gen},{fit},{live},{total},{n},{c}");
            let _ = w.flush();
        }
    }
}

/// One row per run, appended as each finishes.
#[allow(clippy::too_many_arguments)]
fn write_summary_row(
    dir: &str,
    run: usize,
    solved: bool,
    generation: Option<usize>,
    evaluations: Option<usize>,
    general: Option<usize>,
    nodes: usize,
    conns: usize,
) {
    let path = Path::new(dir).join("summary.csv");
    let fresh = !path.exists();
    let Ok(mut w) =
        create_dir_all(dir).and_then(|_| OpenOptions::new().create(true).append(true).open(&path))
    else {
        eprintln!("could not open {}", path.display());
        return;
    };
    if fresh {
        let _ = writeln!(
            w,
            "run,solved,generation,evaluations,generalization,generalization_pass,champ_nodes,champ_conns"
        );
    }
    let fmt = |v: Option<usize>| v.map(|n| n.to_string()).unwrap_or_default();
    let pass = general
        .map(|n| (n >= GENERALIZATION_PASS).to_string())
        .unwrap_or_default();
    let _ = writeln!(
        w,
        "{run},{solved},{},{},{},{pass},{nodes},{conns}",
        fmt(generation),
        fmt(evaluations),
        fmt(general)
    );
}

// ---------------------------------------------------------------------------
// Solve reporting
// ---------------------------------------------------------------------------

/// Generation a run solved on, and its generalisation score. Written by the
/// solve hook, read once the run returns.
static SOLVED_AT: AtomicUsize = AtomicUsize::new(UNSET);
static GENERALIZED: AtomicUsize = AtomicUsize::new(UNSET);
static CHAMP_NODES: AtomicUsize = AtomicUsize::new(0);
static CHAMP_CONNS: AtomicUsize = AtomicUsize::new(0);

fn reset_run_state() {
    SOLVED_AT.store(UNSET, Ordering::Relaxed);
    GENERALIZED.store(UNSET, Ordering::Relaxed);
    CHAMP_NODES.store(0, Ordering::Relaxed);
    CHAMP_CONNS.store(0, Ordering::Relaxed);
}

fn live_species<C2: Connection, G: Genome<C2>>(stats: &Stats<'_, C2, G>) -> (usize, usize) {
    let total = stats.species.len();
    let live = stats
        .species
        .iter()
        .filter(|s| !s.members.is_empty())
        .count();
    (live, total)
}

/// Records one CSV row per generation.
fn trace_hook<G>(trace: Trace, run: usize) -> Hook<C, G>
where
    G: Genome<C>,
{
    Box::new(move |stats: &mut Stats<C, G>| {
        if let Some((genome, fit)) = stats.fittest() {
            let (live, total) = live_species(stats);
            // Recorded every generation, not just on solve: how large the
            // topology grew before stalling is the interesting part of a run
            // that never solves.
            CHAMP_NODES.store(genome.node_count(), Ordering::Relaxed);
            CHAMP_CONNS.store(genome.connections().len(), Ordering::Relaxed);
            trace.row(
                run,
                stats.generation,
                *fit,
                live,
                total,
                genome.node_count(),
                genome.connections().len(),
            );
        }
        ControlFlow::Continue(())
    })
}

/// Replays the champion from the canonical start each generation and stops as
/// soon as it holds `solve_steps`, then reports generalisation.
///
/// Deliberately not `until_fitness`: under the Gruau fitness a short but very
/// smooth run can outscore a long one, so a fitness threshold is not a
/// trustworthy stand-in for "balanced".
fn solve_hook<G, NN>(
    spec: &'static PoleSpec,
    squash: Squash,
    solve_steps: usize,
    generalize: bool,
) -> Hook<C, G>
where
    G: Genome<C> + ToNetwork<NN, C>,
    NN: Network,
{
    Box::new(move |stats: &mut Stats<C, G>| {
        let Some((genome, _)) = stats.fittest() else {
            return ControlFlow::Continue(());
        };
        if !balances::<C, G, NN, _>(genome, &steep_sigmoid, squash, spec, solve_steps) {
            return ControlFlow::Continue(());
        }

        SOLVED_AT.store(stats.generation, Ordering::Relaxed);

        if generalize {
            let n = generalization::<C, G, NN, _>(genome, &steep_sigmoid, squash, spec);
            GENERALIZED.store(n, Ordering::Relaxed);
            eprintln!(
                "{}: balanced {} steps in generation {}  generalisation {}/{} ({})",
                spec.name,
                solve_steps,
                stats.generation,
                n,
                GENERALIZATION_TRIALS,
                if n >= GENERALIZATION_PASS {
                    "pass"
                } else {
                    "FAIL"
                }
            );
        } else {
            eprintln!(
                "{}: balanced {} steps in generation {}",
                spec.name, solve_steps, stats.generation
            );
        }
        ControlFlow::Break(())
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
    dir: &str,
    eval_steps: usize,
    solve_steps: usize,
) where
    G: Genome<C> + ToNetwork<NN, C> + Clone + Send + 'static,
    NN: Network,
{
    let mut solved = Vec::new();
    let mut generalised = 0usize;

    for run in 0..args.runs {
        eprintln!("--- {} run {}/{} ---", spec.name, run + 1, args.runs);
        reset_run_state();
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

        // Trace before solve, so the solving generation is still recorded.
        let hooks = vec![
            trace_hook::<G>(Trace::new(dir, run, !args.no_trace), run),
            solve_hook::<G, NN>(spec, squash, solve_steps, !args.no_generalize),
            cap,
        ];

        evolve(
            PoleScenario::<NN>::new(spec, args.trials, eval_steps, squash),
            |(i, o)| population_init::<C, G>(i, o, common.population),
            steep_sigmoid as fn(f64) -> f64,
            default_rng(),
            EvolutionHooks::new(hooks),
            common.evolution_config(),
        );

        let at = SOLVED_AT.load(Ordering::Relaxed);
        let general = match GENERALIZED.load(Ordering::Relaxed) {
            UNSET => None,
            n => Some(n),
        };
        let nodes = CHAMP_NODES.load(Ordering::Relaxed);
        let conns = CHAMP_CONNS.load(Ordering::Relaxed);

        if at == UNSET {
            eprintln!("run {}/{}: unsolved", run + 1, args.runs);
            write_summary_row(dir, run, false, None, None, None, nodes, conns);
            continue;
        }
        solved.push(at);
        if general.is_some_and(|n| n >= GENERALIZATION_PASS) {
            generalised += 1;
        }
        write_summary_row(
            dir,
            run,
            true,
            Some(at),
            Some((at + 1) * common.population),
            general,
            nodes,
            conns,
        );
    }

    solved.sort_unstable();
    let stat = |v: Option<&usize>| v.map(|n| n.to_string()).unwrap_or_else(|| "-".into());
    eprintln!(
        "\n{}: solved {}/{}  generalised {}/{}\n  generations min {} median {} max {}\n  traces in {}",
        spec.name,
        solved.len(),
        args.runs,
        generalised,
        args.runs,
        stat(solved.first()),
        stat(solved.get(solved.len() / 2)),
        stat(solved.last()),
        dir,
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
    let eval_steps = args.eval_steps.unwrap_or(spec.eval_steps);
    let solve_steps = args.solve_steps.unwrap_or(spec.solve_steps);

    if args.runs > 1 {
        return benchmark::<G, NN>(spec, squash, &args, &common, dir, eval_steps, solve_steps);
    }

    reset_run_state();
    let watch_fn: Option<Box<WatchFn<G>>> = common.watch.then(|| {
        Box::new(move |genome: &G| run_exhibition::<C, G, NN>(genome, spec, squash, solve_steps))
            as Box<WatchFn<G>>
    });

    crate::run(
        PoleScenario::<NN>::new(spec, args.trials, eval_steps, squash),
        dir,
        common,
        steep_sigmoid as fn(f64) -> f64,
        watch_fn,
        vec![
            trace_hook::<G>(Trace::new(dir, 0, !args.no_trace), 0),
            solve_hook::<G, NN>(spec, squash, solve_steps, !args.no_generalize),
        ],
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
