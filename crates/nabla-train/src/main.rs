mod assets;
mod cpu_scores;
mod evaluate;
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
        /// Score saved policies in the background with a warp-oracle build of nabla.
        #[arg(long)]
        cpu_evaluator: Option<PathBuf>,
    },
    /// Evaluate the EMA actor from the start of every full clip.
    Evaluate {
        #[arg(long, default_value = "data")]
        data: PathBuf,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(
            long,
            value_enum,
            default_value = "metal",
            default_value_if("device", "cpu", "warp-cpu")
        )]
        physics: EvalPhysics,
        /// Device for the FP32 policy, observations and rewards.
        #[arg(long, value_enum, default_value = "metal")]
        device: EvalDevice,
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

#[derive(Clone, Copy, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum EvalDevice {
    Metal,
    #[cfg(feature = "warp-oracle")]
    Cpu,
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
            cpu_evaluator,
        } => {
            let cpu_evaluator = cpu_evaluator
                .as_deref()
                .map(cpu_scores::resolve_evaluator)
                .transpose()?;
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
                    cpu_evaluation: cpu_evaluator
                        .as_deref()
                        .map(|binary| (binary, data.as_path())),
                },
            )?;
        }
        Command::Evaluate {
            data,
            checkpoint,
            physics,
            device: eval_device,
            output,
        } => {
            let device = match eval_device {
                EvalDevice::Metal => Device::new_metal(0)?,
                #[cfg(feature = "warp-oracle")]
                EvalDevice::Cpu => {
                    anyhow::ensure!(
                        matches!(physics, EvalPhysics::WarpCpu),
                        "CPU evaluation requires --physics warp-cpu"
                    );
                    Device::Cpu
                }
            };
            assets::prepare(&data, false)?;
            let task = TrackingTask::new(MotionLibrary::load(&data)?, &device)?;
            let mut policy = Learner::new(0, &device)?;
            policy.load_policy(&checkpoint)?;
            let (backend, protocol, scores) = match physics {
                EvalPhysics::Metal => {
                    let engine = std::sync::Arc::new(Engine::new(&device)?);
                    let task = task.with_engine(engine.clone());
                    (
                        "NablaEngine G1 Metal",
                        "lafan1_nominal_origin_metal",
                        evaluate::all(evaluate::Backend::Metal(&engine), &task, &policy)?,
                    )
                }
                #[cfg(feature = "warp-oracle")]
                EvalPhysics::WarpCpu => {
                    let task = if device.is_metal() {
                        task.with_engine(std::sync::Arc::new(Engine::new(&device)?))
                    } else {
                        task
                    };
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
                &serde_json::json!({"backend":backend,"device":eval_device,"solver_iterations":10,"protocol":protocol,"checkpoint":checkpoint.file_name().and_then(|p|p.to_str()),"scores":scores}),
            )?;
        }
    }
    Ok(())
}
