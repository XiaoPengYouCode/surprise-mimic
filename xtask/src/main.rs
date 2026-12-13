use nabla_train::{RobotConfig, Schedule};
use std::{
    collections::BTreeSet,
    env,
    ffi::{OsStr, OsString},
    path::Path,
    process::ExitCode,
    str::FromStr,
};

const HELP: &str = "Usage: cargo x <tasks|prepare|export|codegen|train|evaluate|record>
  tasks     List registered Isaac Lab-style RL tasks and manager presets
  prepare   Download missing G1 motion files
  export    Export known robot models (g1|rp1|rpo|dr02_std|dr02_pro|a3|pm01|beni|all)
  codegen   Emit a standalone per-model CubeCL solver module (.rs)
  train     Train or resume a policy on any registered task
  evaluate  Score a saved policy on a task's motion clips
  record    Record reference and policy poses for selected clips

Use -h, --help for task options or -V, --version for the version.";

fn usage(task: &str) -> Option<&'static str> {
    Some(match task {
        "tasks" => "Usage: cargo x tasks",
        "prepare" => "Usage: cargo x prepare [--data DIR]",
        "export" => {
            "Usage: cargo x export --robot ID|all [--assets DIR] [--output DIR]\n\nDefaults: assets assets/robots, output runs/models."
        }
        "codegen" => {
            "Usage: cargo x codegen [--robot ID] [--model JSON] [--robot-config TOML] --output FILE.rs"
        }
        "evaluate" => {
            "Usage: cargo x evaluate --checkpoint FILE --output FILE [--data DIR] [--task ID] [--task-config TOML] [--robot ID] [--model JSON] [--robot-config TOML]\n\n--data is optional/unused for zero-mocap VelocityLocomotion tasks."
        }
        "record" => {
            "Usage: cargo x record --checkpoint FILE --clips NAME[,NAME...] --output DIR [--data DIR] [--follow] [--task ID] [--task-config TOML] [--robot ID] [--model JSON] [--robot-config TOML]"
        }
        "train" => {
            "Usage: cargo x train [--task ID] [--task-config TOML] [--output DIR] [--data DIR]
  [--robot ID] [--model JSON] [--robot-config TOML] [--base-policy ONNX]
  [--seed N] [--chunk-rows N] [--resume FILE | --init-policy FILE]
  [--until-update N]
  [--worlds N] [--horizon N] [--regression-rows N]

Defaults: task auto (Beni->Nabla-Mimic-Beni-Stunts-v0, others->Nabla-Mimic-Humanoid-Flat-v0),
data directory data (unused for zero-mocap VelocityLocomotion tasks), output root logs, robot g1, seed 0, chunk rows 1024.
Use `cargo x tasks` to inspect registered tasks and their default runner settings.
--until-update is an absolute update number."
        }
        _ => return None,
    })
}

type ArgsResult<T> = Result<T, String>;

fn number<T: FromStr>(flag: &str, value: &OsStr) -> ArgsResult<T> {
    value
        .to_str()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("invalid value for {flag}: {}", value.display()))
}

enum Task<'a> {
    Help(&'static str),
    Version,
    ListTasks,
    Prepare {
        data: &'a Path,
    },
    Export {
        robot: &'a str,
        assets: &'a Path,
        output: &'a Path,
    },
    Codegen {
        robot: RobotConfig<'a>,
        output: &'a Path,
    },
    Train {
        data: &'a Path,
        output: &'a Path,
        schedule: Schedule<'a>,
    },
    Evaluate {
        data: &'a Path,
        checkpoint: &'a Path,
        output: &'a Path,
        robot: RobotConfig<'a>,
    },
    Record {
        data: &'a Path,
        checkpoint: &'a Path,
        clips: &'a str,
        output: &'a Path,
        follow: bool,
        robot: RobotConfig<'a>,
    },
}

fn split_flag(arg: &OsStr) -> ArgsResult<(&str, Option<&OsStr>)> {
    let bytes = arg.as_encoded_bytes();
    let (key, value) = match bytes.iter().position(|&b| b == b'=') {
        Some(i) => {
            // SAFETY: this suffix comes from the same OsStr, immediately after ASCII '='.
            let value = unsafe { OsStr::from_encoded_bytes_unchecked(&bytes[i + 1..]) };
            (&bytes[..i], Some(value))
        }
        None => (bytes, None),
    };
    let name = std::str::from_utf8(key)
        .ok()
        .filter(|s| s.starts_with("--") && s.len() > 2)
        .ok_or_else(|| format!("unexpected argument {}", arg.display()))?;
    Ok((name, value))
}

fn parse(args: &[OsString]) -> ArgsResult<Task<'_>> {
    let Some((command, args)) = args.split_first() else {
        return Err(HELP.into());
    };
    let command = command.to_str().ok_or("invalid task name")?;
    match command {
        "--version" | "-V" => return Ok(Task::Version),
        "--help" | "-h" => return Ok(Task::Help(HELP)),
        "help" => {
            return Ok(Task::Help(
                args.first()
                    .and_then(|s| s.to_str())
                    .and_then(usage)
                    .unwrap_or(HELP),
            ));
        }
        _ => {}
    }
    let help = usage(command).ok_or_else(|| format!("unknown task {command}\n{HELP}"))?;
    let mut data = Path::new("data");
    let mut assets = Path::new("assets/robots");
    let mut output = None;
    let mut checkpoint = None;
    let mut clips = None;
    let mut follow = false;
    let mut robot = RobotConfig::default();
    let mut schedule = Schedule {
        seed: 0,
        chunk_rows: 1024,
        resume: None,
        init_policy: None,
        until_update: None,
        worlds: None,
        horizon: None,
        regression_rows: None,
        robot,
    };
    let mut seen = BTreeSet::new();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if arg == "--help" || arg == "-h" {
            return Ok(Task::Help(help));
        }
        if arg == "--" && args.len() == 0 {
            break;
        }
        let (key, inline) = split_flag(arg)?;
        if command == "record" && key == "--follow" {
            if inline.is_some() {
                return Err("--follow takes no value".into());
            }
            follow = true;
            continue;
        }
        let value = match inline {
            Some(v) => v,
            None => args
                .next()
                .filter(|v| *v == "-" || !v.as_encoded_bytes().starts_with(b"-"))
                .ok_or_else(|| format!("{key} requires a value"))?
                .as_os_str(),
        };
        if !seen.insert(key) {
            return Err(format!("repeated {key}"));
        }
        match (command, key) {
            (_, "--data") => data = Path::new(value),
            ("export", "--assets") => assets = Path::new(value),
            ("export" | "codegen" | "train" | "evaluate" | "record", "--output") => {
                output = Some(Path::new(value))
            }
            ("export" | "codegen" | "train" | "evaluate" | "record", "--robot") => {
                robot.robot = Some(value.to_str().ok_or("--robot requires UTF-8 text")?);
            }
            ("train" | "evaluate" | "record", "--task") => {
                robot.task = Some(value.to_str().ok_or("--task requires UTF-8 text")?);
            }
            ("train" | "evaluate" | "record", "--task-config") => {
                robot.task_config = Some(Path::new(value));
            }
            ("codegen" | "train" | "evaluate" | "record", "--model") => {
                robot.model_json = Some(Path::new(value));
            }
            ("codegen" | "train" | "evaluate" | "record", "--robot-config") => {
                robot.robot_config = Some(Path::new(value));
            }
            ("train" | "evaluate" | "record", "--base-policy") => {
                robot.base_policy = Some(Path::new(value));
            }
            ("evaluate" | "record", "--checkpoint") => checkpoint = Some(Path::new(value)),
            ("record", "--clips") => {
                clips = Some(value.to_str().ok_or("--clips requires UTF-8 text")?)
            }
            ("train", "--seed") => schedule.seed = number(key, value)?,
            ("train", "--chunk-rows") => schedule.chunk_rows = number(key, value)?,
            ("train", "--resume") => schedule.resume = Some(Path::new(value)),
            ("train", "--init-policy") => schedule.init_policy = Some(Path::new(value)),
            ("train", "--until-update") => schedule.until_update = Some(number(key, value)?),
            ("train", "--worlds") => schedule.worlds = Some(number(key, value)?),
            ("train", "--horizon") => schedule.horizon = Some(number(key, value)?),
            ("train", "--regression-rows") => schedule.regression_rows = Some(number(key, value)?),
            _ => return Err(format!("unexpected {key} for {command}")),
        }
    }
    schedule.robot = robot;
    match command {
        "tasks" => Ok(Task::ListTasks),
        "prepare" => Ok(Task::Prepare { data }),
        "export" => Ok(Task::Export {
            robot: robot.robot.unwrap_or("all"),
            assets,
            output: output.unwrap_or(Path::new("runs/models")),
        }),
        "codegen" => Ok(Task::Codegen {
            robot,
            output: output.ok_or("missing --output")?,
        }),
        "evaluate" => Ok(Task::Evaluate {
            data,
            checkpoint: checkpoint.ok_or("missing --checkpoint")?,
            output: output.ok_or("missing --output")?,
            robot,
        }),
        "record" => Ok(Task::Record {
            data,
            checkpoint: checkpoint.ok_or("missing --checkpoint")?,
            clips: clips.ok_or("missing --clips")?,
            output: output.ok_or("missing --output")?,
            follow,
            robot,
        }),
        "train" => {
            if schedule.resume.is_some() && schedule.init_policy.is_some() {
                return Err("--resume conflicts with --init-policy".into());
            }
            Ok(Task::Train {
                data,
                output: output.unwrap_or(Path::new("logs")),
                schedule,
            })
        }
        _ => Err(format!("unknown task {command}")),
    }
}

impl Task<'_> {
    fn run(self) -> nabla_train::Result<()> {
        match self {
            Self::Help(text) => println!("{text}"),
            Self::Version => println!("cargo x {}", env!("CARGO_PKG_VERSION")),
            Self::ListTasks => {
                for t in nabla_train::list_tasks() {
                    let family = match t.family {
                        nabla_train::TaskFamily::MotionTracking => "motion_tracking",
                        nabla_train::TaskFamily::VelocityLocomotion => "velocity_locomotion",
                        _ => "other",
                    };
                    let pushes = if t.interval_events.is_empty() {
                        "none".to_owned()
                    } else {
                        t.interval_events.join(", ")
                    };
                    let rewards = if t.extra_rewards.is_empty() {
                        "standard".to_owned()
                    } else {
                        format!("standard + {}", t.extra_rewards.join(", "))
                    };
                    println!(
                        "{}  [{family}]\n  robot: {} | worlds={} horizon={} reg_rows={}\n  obs: {} | events(interval): {} | rewards: {}\n  {}\n",
                        t.id,
                        t.default_robot,
                        t.runner.worlds,
                        t.runner.horizon,
                        t.runner.regression_rows,
                        t.obs_groups.join(", "),
                        pushes,
                        rewards,
                        t.description,
                    );
                }
            }
            Self::Prepare { data } => {
                nabla_train::assets::prepare(data, true)?;
                println!("All 40 G1 LAFAN1 motion files are present");
            }
            Self::Export {
                robot,
                assets,
                output,
            } => {
                let exported = nabla_train::export_robots(robot, assets, output)?;
                for line in exported {
                    println!("Exported {line} -> {}", output.display());
                }
            }
            Self::Codegen { robot, output } => {
                let summary = nabla_train::codegen_solver(robot, output)?;
                println!("Generated {summary} -> {}", output.display());
            }
            Self::Train {
                data,
                output,
                schedule,
            } => nabla_train::train(data, output, schedule)?,
            Self::Evaluate {
                data,
                checkpoint,
                output,
                robot,
            } => nabla_train::evaluate_with_robot(data, checkpoint, output, robot)?,
            Self::Record {
                data,
                checkpoint,
                clips,
                output,
                follow,
                robot,
            } => nabla_train::record_with_robot(data, checkpoint, clips, output, follow, robot)?,
        }
        Ok(())
    }
}

fn main() -> ExitCode {
    let argv: Vec<_> = env::args_os().skip(1).collect();
    let task = match parse(&argv) {
        Ok(task) => task,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };
    match task.run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn train_rejects_repeated_output_and_conflicting_checkpoints() {
        let valid =
            |args: &[&str]| parse(&args.iter().map(OsString::from).collect::<Vec<_>>()).is_ok();
        assert!(valid(&["train", "--output", "run", "--resume", "full"]));
        assert!(!valid(&["train", "--output", "a", "--output", "b"]));
        assert!(!valid(&[
            "train",
            "--output",
            "a",
            "--resume",
            "full",
            "--init-policy",
            "model_0.bpk"
        ]));
        assert!(valid(&[
            "train",
            "--robot",
            "rp1",
            "--model",
            "rp1.json",
            "--robot-config",
            "configs/robots/rp1.toml",
            "--output",
            "run"
        ]));
        assert!(!valid(&["train", "--engine", "legacy"]));
        assert!(valid(&[
            "export",
            "--robot",
            "all",
            "--assets",
            "assets/robots",
            "--output",
            "runs/models"
        ]));
        assert!(valid(&["tasks"]));
        assert!(valid(&[
            "train",
            "--task",
            "Nabla-Mimic-Humanoid-Push-v0",
            "--robot",
            "g1",
            "--output",
            "run"
        ]));
        assert!(valid(&[
            "evaluate",
            "--task-config",
            "custom_task.toml",
            "--checkpoint",
            "model.bpk",
            "--output",
            "eval.json"
        ]));
        assert!(valid(&[
            "train",
            "--task",
            "Nabla-Velocity-Flat-v0",
            "--robot",
            "g1",
            "--output",
            "run"
        ]));
        assert!(valid(&[
            "evaluate",
            "--task",
            "Nabla-Velocity-WheelLegged-v0",
            "--robot",
            "beni",
            "--checkpoint",
            "model.bpk",
            "--output",
            "eval.json"
        ]));
        assert!(valid(&[
            "codegen",
            "--robot",
            "g1",
            "--output",
            "g1_solver.rs"
        ]));
    }
}
