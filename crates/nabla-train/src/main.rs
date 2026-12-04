mod assets;
mod evaluate;
mod prefetch;
mod rollout;
mod sampler;
mod training;

use anyhow::Result;
use candle_core::Device;
use clap::{Parser, Subcommand};
use nabla_engine::Engine;
use nabla_mimic::{MotionLibrary, TrackingTask};
use nabla_po::Learner;
use std::path::PathBuf;

pub fn scope<T>(f: impl FnOnce() -> T) -> T {
    #[cfg(target_os = "macos")]
    {
        objc2::rc::autoreleasepool(|_| f())
    }
    #[cfg(not(target_os = "macos"))]
    {
        f()
    }
}

#[derive(Parser)]
#[command(
    name = "nabla",
    version,
    about = "Train a G1 policy through differentiable physics"
)]
struct Options {
    #[command(subcommand)]
    action: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Download and verify the forty G1 LAFAN1 motions.
    Prepare {
        #[arg(long, default_value = "data")]
        data: PathBuf,
    },
    /// Train the released 24,000-update LAFAN1 configuration on Metal.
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
        /// Save and exit after this absolute update number.
        #[arg(long)]
        until_update: Option<usize>,
    },
    /// Evaluate the EMA actor from the start of every full clip.
    Evaluate {
        #[arg(long, default_value = "data")]
        data: PathBuf,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long, value_enum, default_value = "metal")]
        physics: EvalPhysics,
        #[arg(long)]
        output: PathBuf,
    },
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum EvalPhysics {
    Metal,
    #[cfg(feature = "warp-oracle")]
    WarpCpu,
}

fn main() -> Result<()> {
    match Options::parse().action {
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
            until_update,
        } => {
            assets::prepare(&data, false)?;
            let device = Device::new_metal(0)?;
            let engine = std::sync::Arc::new(Engine::new(&device)?);
            let task = TrackingTask::new(MotionLibrary::load(&data)?, &device)?
                .with_engine(engine.clone());
            training::run(
                &task,
                &engine,
                &device,
                &output,
                seed,
                chunk_rows,
                training::Schedule {
                    resume: resume.as_deref(),
                    until: until_update,
                },
            )?;
        }
        Command::Evaluate {
            data,
            checkpoint,
            physics,
            output,
        } => {
            assets::prepare(&data, false)?;
            let device = Device::new_metal(0)?;
            let engine = std::sync::Arc::new(Engine::new(&device)?);
            let task = TrackingTask::new(MotionLibrary::load(&data)?, &device)?
                .with_engine(engine.clone());
            let mut policy = Learner::new(0, &device)?;
            policy.load_policy(&checkpoint)?;
            let (backend, protocol, scores) = match physics {
                EvalPhysics::Metal => (
                    "NablaEngine G1 Metal",
                    "lafan1_nominal_origin_metal",
                    evaluate::all(evaluate::Backend::Metal(&engine), &task, &policy)?,
                ),
                #[cfg(feature = "warp-oracle")]
                EvalPhysics::WarpCpu => {
                    let model = assets::oracle_model(&data)?;
                    let mut oracle =
                        nabla_engine::WarpOracle::new(&model, task.library().clips.len())?;
                    (
                        "MuJoCo Warp CPU",
                        "lafan1_nominal_origin",
                        evaluate::all(evaluate::Backend::WarpCpu(&mut oracle), &task, &policy)?,
                    )
                }
            };
            training::put_json(
                &output,
                &serde_json::json!({"backend":backend,"solver_iterations":10,"protocol":protocol,"checkpoint":checkpoint.file_name().and_then(|p|p.to_str()),"scores":scores}),
            )?;
        }
    }
    Ok(())
}
