mod continuation;
mod evaluate;
mod rollout;
mod training;

use anyhow::Result;
use burn::tensor::Device;
use clap::{Parser, Subcommand};
use nabla_engine::Engine;
use nabla_mimic::{MotionLibrary, TrackingTask};
use nabla_po::Learner;
use nabla_train::{assets, checkpoint::put_json};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Parser)]
#[command(
    name = "nabla",
    version,
    about = "Train and evaluate the G1 with Burn and CubeCL"
)]
struct Options {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Download and verify the forty LAFAN1 motions.
    Prepare {
        #[arg(long, default_value = "data")]
        data: PathBuf,
    },
    /// Train a differentiable G1 tracking policy on Apple Metal.
    Train {
        #[arg(long, default_value = "data")]
        data: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value_t = 1024)]
        chunk_rows: usize,
        #[arg(long)]
        resume: Option<PathBuf>,
        /// Start a fresh run with the live and EMA actors initialized from a policy NPZ.
        #[arg(long, conflicts_with = "resume")]
        init_policy: Option<PathBuf>,
        /// Save and exit after this absolute update number.
        #[arg(long)]
        until_update: Option<usize>,
        /// Parallel environments (2048 for a fresh run).
        #[arg(long)]
        worlds: Option<usize>,
        /// Control steps per window (64 for a fresh run).
        #[arg(long)]
        horizon: Option<usize>,
        /// Samples per actor regression step (16384 for a fresh run).
        #[arg(long)]
        regression_rows: Option<u32>,
    },
    /// Evaluate an exported FP32 EMA actor from the start of every clip.
    Evaluate {
        #[arg(long, default_value = "data")]
        data: PathBuf,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long, value_enum, default_value = "cubecl")]
        physics: EvalPhysics,
        #[arg(long)]
        output: PathBuf,
    },
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum EvalPhysics {
    Cubecl,
    #[cfg(feature = "warp-oracle")]
    WarpCpu,
}

fn runtime(data: &Path) -> Result<(Device, Arc<Engine>, TrackingTask)> {
    anyhow::ensure!(
        cfg!(target_os = "macos"),
        "G1 physics requires an Apple Metal GPU"
    );
    let device = Engine::default_device()?;
    let engine = Arc::new(Engine::new(&device)?);
    let task = TrackingTask::new(MotionLibrary::load(data, &device)?, &device)?;
    #[cfg(target_os = "macos")]
    let task = task.with_engine(engine.clone());
    Ok((device, engine, task))
}

fn main() -> Result<()> {
    match Options::parse().command {
        Command::Prepare { data } => {
            assets::prepare(&data, true)?;
            println!("Verified all 40 G1 LAFAN1 motions");
        }
        Command::Train {
            data,
            output,
            seed,
            chunk_rows,
            resume,
            init_policy,
            until_update,
            worlds,
            horizon,
            regression_rows,
        } => {
            let (device, engine, task) = runtime(&data)?;
            training::run(
                &task,
                &engine,
                &device,
                &output,
                training::Schedule {
                    seed,
                    chunk_rows,
                    resume: resume.as_deref(),
                    init_policy: init_policy.as_deref(),
                    until_update,
                    worlds,
                    horizon,
                    regression_rows,
                },
            )?;
        }
        Command::Evaluate {
            data,
            checkpoint,
            physics,
            output,
        } => {
            let (scores, backend, device, protocol) = match physics {
                EvalPhysics::Cubecl => {
                    let (device, engine, task) = runtime(&data)?;
                    let mut learner = Learner::new(0, &device)?;
                    learner.load_policy(&checkpoint)?;
                    let scores =
                        evaluate::all(evaluate::Backend::CubeCl(&engine), &task, &learner)?;
                    (
                        scores,
                        "NablaEngine G1 CubeCL",
                        "metal",
                        "lafan1_nominal_origin_metal",
                    )
                }
                #[cfg(feature = "warp-oracle")]
                EvalPhysics::WarpCpu => {
                    let device = Device::flex();
                    let task = TrackingTask::new(MotionLibrary::load(&data, &device)?, &device)?;
                    let mut learner = Learner::new(0, &device)?;
                    learner.load_policy(&checkpoint)?;
                    let model = assets::oracle_model(&data)?;
                    let mut oracle =
                        nabla_engine::WarpOracle::new(&model, task.library().clips.len())?;
                    let scores =
                        evaluate::all(evaluate::Backend::WarpCpu(&mut oracle), &task, &learner)?;
                    (scores, "MuJoCo Warp CPU", "cpu", "lafan1_nominal_origin")
                }
            };
            put_json(
                &output,
                &serde_json::json!({
                    "backend": backend, "device": device,
                    "solver_iterations": 10, "protocol": protocol,
                    "checkpoint": checkpoint.file_name().and_then(|p|p.to_str()), "scores": scores
                }),
            )?;
        }
    }
    Ok(())
}
