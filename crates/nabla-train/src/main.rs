mod continuation;
mod evaluate;
mod rollout;
mod training;

use burn::tensor::Device;
use nabla_engine::Engine;
use nabla_mimic::{MotionLibrary, TrackingTask};
use nabla_po::Learner;
use nabla_train::{Error, Result};
use nabla_train::{assets, checkpoint::put_json};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};
use usage_rs::{Args, Cli, Subcommands, ValueEnum};

#[derive(Cli)]
#[usage(
    bin = "nabla",
    unknown_flags = "error",
    version,
    about = "Train and evaluate the G1 with Burn and CubeCL"
)]
struct Options {
    #[usage(subcommand)]
    command: Command,
}

#[derive(Subcommands)]
enum Command {
    /// Download missing LAFAN1 motions.
    Prepare(Prepare),
    /// Train a differentiable G1 tracking policy on Apple Metal.
    Train(Train),
    /// Evaluate an exported FP32 EMA actor from the start of every clip.
    Evaluate(Evaluate),
    /// Record nominal reference and EMA-policy poses through the first fall or clip end.
    Record(Record),
}

#[derive(Args)]
#[usage(unknown_flags = "error", args_override_self = false)]
struct Prepare {
    #[usage(long, default = "data")]
    data: PathBuf,
}

#[derive(Args)]
#[usage(unknown_flags = "error", args_override_self = false)]
struct Train {
    #[usage(long, default = "data")]
    data: PathBuf,
    #[usage(long)]
    output: PathBuf,
    #[usage(long, default = "0")]
    seed: u64,
    #[usage(long, default = "1024")]
    chunk_rows: usize,
    #[usage(long)]
    resume: Option<PathBuf>,
    /// Start a fresh run with the live and EMA actors initialized from a policy NPZ.
    #[usage(long, conflicts = "--resume")]
    init_policy: Option<PathBuf>,
    /// Save and exit after this absolute update number.
    #[usage(long)]
    until_update: Option<usize>,
    /// Save full checkpoints at these cumulative training seconds, then stop at the last one.
    #[usage(long, conflicts = "--until-update")]
    checkpoint_seconds: Option<String>,
    /// Parallel environments (2048 for a fresh run).
    #[usage(long)]
    worlds: Option<usize>,
    /// Control steps per window (64 for a fresh run).
    #[usage(long)]
    horizon: Option<usize>,
    /// Samples per actor regression step (16384 for a fresh run).
    #[usage(long)]
    regression_rows: Option<u32>,
}

#[derive(Args)]
#[usage(unknown_flags = "error", args_override_self = false)]
struct Evaluate {
    #[usage(long, default = "data")]
    data: PathBuf,
    #[usage(long)]
    checkpoint: PathBuf,
    #[usage(long, value_enum, default = "cubecl")]
    physics: EvalPhysics,
    #[usage(long)]
    output: PathBuf,
}

#[derive(Args)]
#[usage(unknown_flags = "error", args_override_self = false)]
struct Record {
    #[usage(long, default = "data")]
    data: PathBuf,
    #[usage(long)]
    checkpoint: PathBuf,
    /// Comma-separated names from the motion manifest.
    #[usage(long)]
    clips: String,
    #[usage(long)]
    output: PathBuf,
}

#[derive(Clone, Copy, ValueEnum)]
enum EvalPhysics {
    Cubecl,
    #[cfg(feature = "warp-oracle")]
    WarpCpu,
}

fn runtime(data: &Path) -> Result<(Device, Arc<Engine>, TrackingTask)> {
    if !cfg!(target_os = "macos") {
        return Err(Error::Invalid(
            "G1 physics requires an Apple Metal GPU".into(),
        ));
    }
    let device = Engine::default_device()?;
    let engine = Arc::new(Engine::new(&device)?);
    let task = TrackingTask::new(MotionLibrary::load(data, &device)?, &device)?;
    #[cfg(target_os = "macos")]
    let task = task.with_engine(engine.clone());
    Ok((device, engine, task))
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Error: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    match Options::parse().command {
        Command::Prepare(Prepare { data }) => {
            assets::prepare(&data, true)?;
            println!("All 40 G1 LAFAN1 motion files are present");
        }
        Command::Train(Train {
            data,
            output,
            seed,
            chunk_rows,
            resume,
            init_policy,
            until_update,
            checkpoint_seconds,
            worlds,
            horizon,
            regression_rows,
        }) => {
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
                    checkpoint_seconds: checkpoint_seconds.as_deref(),
                    worlds,
                    horizon,
                    regression_rows,
                },
            )?;
        }
        Command::Record(Record {
            data,
            checkpoint,
            clips,
            output,
        }) => {
            let (device, engine, task) = runtime(&data)?;
            let mut learner = Learner::new(0, &device)?;
            learner.load_policy(&checkpoint)?;
            evaluate::record(&engine, &task, &learner, &clips, &output)?;
        }
        Command::Evaluate(Evaluate {
            data,
            checkpoint,
            physics,
            output,
        }) => {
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

#[cfg(test)]
mod cli_tests {
    use super::Options;
    use std::ffi::OsStr;

    #[test]
    fn train_rejects_repeated_output_and_conflicting_checkpoints() {
        let parse = |args: &[&str]| {
            let argv = args.iter().map(OsStr::new).collect::<Vec<_>>();
            Options::try_parse_from(&argv).is_ok()
        };
        assert!(parse(&[
            "nabla", "train", "--output", "run", "--resume", "full"
        ]));
        assert!(!parse(&[
            "nabla", "train", "--output", "a", "--output", "b"
        ]));
        assert!(!parse(&[
            "nabla",
            "train",
            "--output",
            "run",
            "--resume",
            "full",
            "--init-policy",
            "actor.npz"
        ]));
    }
}
