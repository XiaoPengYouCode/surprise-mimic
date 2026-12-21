use std::{
    collections::BTreeSet,
    env,
    ffi::{OsStr, OsString},
    path::Path,
    process::ExitCode,
    str::FromStr,
};
use surprise_train::RobotConfig;
use surprise_train::on_policy_runner::{Schedule, evaluate_task, record_task, train_task};
use surprise_train::registry::list_tasks;

const HELP: &str = "Usage: cargo x <tasks|export|codegen|train|evaluate|record>
  tasks     List registered Surprise Lab RL tasks and manager presets
  export    Export known robot models (g1|rp1|rpo|dr02_std|dr02_pro|a3|pm01|beni|serialleg|all)
  codegen   Emit a standalone per-model CubeCL solver module (.rs)
  train     Train or resume a policy on any registered task
  evaluate  Score a saved policy on a task's motion clips
  record    Record reference and policy poses for selected clips

Use -h, --help for task options or -V, --version for the version.";

fn usage(task: &str) -> Option<&'static str> {
    Some(match task {
        "tasks" => "Usage: cargo x tasks",
        "export" => {
            "Usage: cargo x export --robot ID|all [--assets DIR] [--output DIR]\n\nDefaults: assets assets/robots, output runs/models."
        }
        "codegen" => {
            "Usage: cargo x codegen [--robot ID] [--model JSON] [--robot-config TOML] --output FILE.rs"
        }
        "evaluate" => {
            "Usage: cargo x evaluate --checkpoint FILE --output FILE [--data DIR] [--task ID] [--robot ID] [--model JSON] [--robot-config TOML] [--base-policy ONNX]
  [--mirror | --mirror-prob P]
  [--recurrent-hidden N] [--obs-norm | --no-obs-norm]
  [--actor-hidden H1[,H2[,H3]]] [--critic-hidden H1[,H2[,H3]]]

--data is optional/unused for zero-mocap tasks. --mirror evaluates 100% sagittal-mirrored clips."
        }
        "record" => {
            "Usage: cargo x record --checkpoint FILE --clips NAME[,NAME...] --output DIR [--data DIR] [--follow] [--task ID] [--robot ID] [--model JSON] [--robot-config TOML] [--base-policy ONNX]
  [--mirror | --mirror-prob P]
  [--recurrent-hidden N] [--obs-norm | --no-obs-norm]
  [--actor-hidden H1[,H2[,H3]]] [--critic-hidden H1[,H2[,H3]]]

--mirror records 100% sagittal-mirrored reference and actual trajectories."
        }
        "train" => {
            "Usage: cargo x train [--task ID] [--output DIR] [--data DIR]
  [--robot ID] [--model JSON] [--robot-config TOML] [--base-policy ONNX]
  [--seed N] [--chunk-rows N] [--resume FILE | --init-policy FILE]
  [--until-update N]
  [--worlds N] [--horizon N] [--regression-rows N]
  [--mirror | --mirror-prob P]
  [--recurrent-hidden N] [--obs-norm | --no-obs-norm]
  [--actor-hidden H1[,H2[,H3]]] [--critic-hidden H1[,H2[,H3]]]

Defaults: robot, data directory, output root (logs/<experiment_name>), updates, and batch dims all come from the task's RunnerCfg; CLI flags override them.
--mirror enables 50% on-the-fly sagittal-plane trajectory mirroring (1x MotionLibrary VRAM, robot-agnostic); --mirror-prob sets an explicit probability in [0, 1].
Use `cargo x tasks` to inspect registered Surprise Lab tasks and their baked-in defaults.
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

fn hidden_widths(flag: &str, value: &OsStr) -> ArgsResult<[usize; 3]> {
    let raw = value
        .to_str()
        .ok_or_else(|| format!("{flag} requires UTF-8 text"))?;
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.is_empty() || parts.len() > 3 {
        return Err(format!(
            "invalid value for {flag}: expected 1 to 3 comma-separated widths, got {raw:?}"
        ));
    }
    let mut widths = [0usize; 3];
    for (slot, part) in widths.iter_mut().zip(parts) {
        *slot = part
            .parse::<usize>()
            .map_err(|_| format!("invalid width in {flag}: {part:?}"))?;
    }
    if widths[0] == 0 {
        return Err(format!(
            "invalid value for {flag}: first hidden layer width must be > 0"
        ));
    }
    if widths[1] == 0 && widths[2] > 0 {
        return Err(format!(
            "invalid value for {flag}: zero width cannot precede a non-zero layer ({raw:?})"
        ));
    }
    Ok(widths)
}

enum Task<'a> {
    Help(&'static str),
    Version,
    ListTasks,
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
        data: Option<&'a Path>,
        output: Option<&'a Path>,
        schedule: Schedule<'a>,
    },
    Evaluate {
        data: Option<&'a Path>,
        checkpoint: &'a Path,
        output: &'a Path,
        robot: RobotConfig<'a>,
    },
    Record {
        data: Option<&'a Path>,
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
    let mut data: Option<&Path> = None;
    let mut assets = Path::new("assets/robots");
    let mut output = None;
    let mut checkpoint = None;
    let mut clips = None;
    let mut follow = false;
    let mut robot = RobotConfig::default();
    let mut schedule = Schedule {
        seed: 0,
        chunk_rows: None,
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
        if key == "--mirror" {
            if !matches!(command, "train" | "evaluate" | "record") {
                return Err(format!("unexpected {key} for {command}"));
            }
            if inline.is_some() {
                return Err(
                    "--mirror takes no value; use --mirror-prob P for an explicit probability"
                        .into(),
                );
            }
            if !seen.insert(key) {
                return Err("repeated --mirror".into());
            }
            if robot.runner_overrides.mirror_prob.is_some() {
                return Err("--mirror conflicts with --mirror-prob".into());
            }
            let prob = if command == "train" { 0.5 } else { 1.0 };
            robot.runner_overrides.mirror_prob = Some(prob);
            continue;
        }
        if matches!(key, "--obs-norm" | "--no-obs-norm") {
            if !matches!(command, "train" | "evaluate" | "record") {
                return Err(format!("unexpected {key} for {command}"));
            }
            if inline.is_some() {
                return Err(format!("{key} takes no value"));
            }
            if !seen.insert(key) {
                return Err(format!("repeated {key}"));
            }
            let enable = key == "--obs-norm";
            if robot
                .runner_overrides
                .obs_normalization
                .is_some_and(|prev| prev != enable)
            {
                return Err("--obs-norm conflicts with --no-obs-norm".into());
            }
            robot.runner_overrides.obs_normalization = Some(enable);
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
            (_, "--data") => data = Some(Path::new(value)),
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
            ("codegen" | "train" | "evaluate" | "record", "--model") => {
                robot.model_json = Some(Path::new(value));
            }
            ("codegen" | "train" | "evaluate" | "record", "--robot-config") => {
                robot.robot_config = Some(Path::new(value));
            }
            ("train" | "evaluate" | "record", "--base-policy") => {
                robot.base_policy = Some(Path::new(value));
            }
            ("train" | "evaluate" | "record", "--mirror-prob") => {
                if robot.runner_overrides.mirror_prob.is_some() {
                    return Err("--mirror-prob conflicts with --mirror".into());
                }
                let p: f32 = number(key, value)?;
                if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                    return Err(format!(
                        "invalid value for {key}: expected finite probability in [0.0, 1.0], got {p}"
                    ));
                }
                robot.runner_overrides.mirror_prob = Some(p);
            }
            ("train" | "evaluate" | "record", "--recurrent-hidden") => {
                robot.runner_overrides.recurrent_hidden = Some(number(key, value)?);
            }
            ("train" | "evaluate" | "record", "--actor-hidden") => {
                robot.runner_overrides.actor_hidden = Some(hidden_widths(key, value)?);
            }
            ("train" | "evaluate" | "record", "--critic-hidden") => {
                robot.runner_overrides.critic_hidden = Some(hidden_widths(key, value)?);
            }
            ("evaluate" | "record", "--checkpoint") => checkpoint = Some(Path::new(value)),
            ("record", "--clips") => {
                clips = Some(value.to_str().ok_or("--clips requires UTF-8 text")?)
            }
            ("train", "--seed") => schedule.seed = number(key, value)?,
            ("train", "--chunk-rows") => schedule.chunk_rows = Some(number(key, value)?),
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
                output,
                schedule,
            })
        }
        _ => Err(format!("unknown task {command}")),
    }
}

impl Task<'_> {
    fn run(self) -> surprise_train::Result<()> {
        match self {
            Self::Help(text) => println!("{text}"),
            Self::Version => println!("cargo x {}", env!("CARGO_PKG_VERSION")),
            Self::ListTasks => {
                for t in list_tasks() {
                    let commands = if t.commands.is_empty() {
                        "none".to_owned()
                    } else {
                        t.commands.join(", ")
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
                    let recurrent_hidden = match t.runner.recurrent_hidden {
                        Some(h) if h > 0 => h.to_string(),
                        _ => "none".to_owned(),
                    };
                    let exp_name = t.runner.experiment_name.as_deref().unwrap_or(t.id.as_str());
                    let data_suffix = t
                        .runner
                        .default_data
                        .as_deref()
                        .map(|d| format!(" | data={d}"))
                        .unwrap_or_default();
                    println!(
                        "{}  [commands: {commands}]\n  robot: {} | updates={} worlds={} horizon={} reg_rows={} obs_norm={} recurrent_hidden={recurrent_hidden} | exp={exp_name}{data_suffix}\n  obs: {} | events(interval): {} | rewards: {}\n  {}\n",
                        t.id,
                        t.default_robot,
                        t.runner.updates,
                        t.runner.worlds,
                        t.runner.horizon,
                        t.runner.regression_rows,
                        t.runner.obs_normalization,
                        t.obs_groups.join(", "),
                        pushes,
                        rewards,
                        t.description,
                    );
                }
            }
            Self::Export {
                robot,
                assets,
                output,
            } => {
                let exported = surprise_train::export_robots(robot, assets, output)?;
                for line in exported {
                    println!("Exported {line} -> {}", output.display());
                }
            }
            Self::Codegen { robot, output } => {
                let summary = surprise_train::codegen_solver(robot, output)?;
                println!("Generated {summary} -> {}", output.display());
            }
            Self::Train {
                data,
                output,
                schedule,
            } => train_task(data, output, schedule)?,
            Self::Evaluate {
                data,
                checkpoint,
                output,
                robot,
            } => evaluate_task(data, checkpoint, output, robot)?,
            Self::Record {
                data,
                checkpoint,
                clips,
                output,
                follow,
                robot,
            } => record_task(data, checkpoint, clips, output, follow, robot)?,
        }
        Ok(())
    }
}

fn main() -> ExitCode {
    let _signal_guard = surprise_train::signal::install();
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
        Err(surprise_train::Error::Interrupted { signal }) => {
            eprintln!("Interrupted by {signal}; exiting.");
            ExitCode::from(signal.exit_code())
        }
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
            "Surprise-Mimic-Unitree-G1-Grounded-v0",
            "--robot",
            "g1",
            "--output",
            "run"
        ]));
        assert!(valid(&[
            "evaluate",
            "--task",
            "Surprise-Jump-SerialLeg-Rough-v0",
            "--checkpoint",
            "model.bpk",
            "--output",
            "eval.json"
        ]));
        assert!(valid(&[
            "train",
            "--task",
            "Surprise-Velocity-Flat-v0",
            "--robot",
            "g1",
            "--output",
            "run"
        ]));
        assert!(valid(&[
            "evaluate",
            "--task",
            "Surprise-Velocity-WheelLegged-v0",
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

    #[test]
    fn runner_override_flags_parse_and_validate() {
        let parse_args = |args: &[&str]| {
            let owned: Vec<OsString> = args.iter().map(OsString::from).collect();
            parse(&owned).map(|t| match t {
                Task::Train { schedule, .. } => schedule.robot.runner_overrides,
                Task::Evaluate { robot, .. } | Task::Record { robot, .. } => robot.runner_overrides,
                _ => panic!("expected train/evaluate/record task"),
            })
        };

        let ov = parse_args(&[
            "train",
            "--task",
            "Surprise-StandUp-SerialLeg-v0",
            "--recurrent-hidden",
            "128",
            "--obs-norm",
            "--actor-hidden",
            "256,128",
            "--critic-hidden",
            "512,256,128",
        ])
        .expect("train runner overrides");
        assert_eq!(ov.recurrent_hidden, Some(128));
        assert_eq!(ov.obs_normalization, Some(true));
        assert_eq!(ov.actor_hidden, Some([256, 128, 0]));
        assert_eq!(ov.critic_hidden, Some([512, 256, 128]));

        let ev = parse_args(&[
            "evaluate",
            "--checkpoint",
            "model.bpk",
            "--output",
            "eval.json",
            "--recurrent-hidden",
            "0",
            "--no-obs-norm",
            "--actor-hidden",
            "128",
        ])
        .expect("evaluate runner overrides");
        assert_eq!(ev.recurrent_hidden, Some(0));
        assert_eq!(ev.obs_normalization, Some(false));
        assert_eq!(ev.actor_hidden, Some([128, 0, 0]));
        assert_eq!(ev.critic_hidden, None);

        let rec = parse_args(&[
            "record",
            "--checkpoint",
            "model.bpk",
            "--clips",
            "showcase",
            "--output",
            "out",
            "--recurrent-hidden=64",
            "--obs-norm",
            "--critic-hidden=256,128",
        ])
        .expect("record runner overrides");
        assert_eq!(rec.recurrent_hidden, Some(64));
        assert_eq!(rec.obs_normalization, Some(true));
        assert_eq!(rec.critic_hidden, Some([256, 128, 0]));

        assert!(parse_args(&["train", "--obs-norm", "--no-obs-norm"]).is_err());
        assert!(parse_args(&["train", "--obs-norm=true"]).is_err());
        assert!(parse_args(&["train", "--actor-hidden", "1,2,3,4"]).is_err());
        assert!(parse_args(&["train", "--actor-hidden", "0,128"]).is_err());
        assert!(parse_args(&["train", "--actor-hidden", "128,0,64"]).is_err());
    }

    #[test]
    fn chunk_rows_defaults_to_none_and_parses_override() {
        let parse_chunk_rows = |args: &[&str]| {
            let owned: Vec<OsString> = args.iter().map(OsString::from).collect();
            parse(&owned).map(|t| match t {
                Task::Train { schedule, .. } => schedule.chunk_rows,
                _ => panic!("expected train task"),
            })
        };

        assert_eq!(parse_chunk_rows(&["train"]).expect("default train"), None);
        assert_eq!(
            parse_chunk_rows(&["train", "--chunk-rows", "512"]).expect("override chunk-rows"),
            Some(512)
        );
        assert_eq!(
            parse_chunk_rows(&["train", "--chunk-rows=2048"]).expect("inline chunk-rows"),
            Some(2048)
        );
    }

    #[test]
    fn mirror_flags_parse_and_validate() {
        let parse_mirror = |args: &[&str]| {
            let owned: Vec<OsString> = args.iter().map(OsString::from).collect();
            parse(&owned).map(|t| match t {
                Task::Train { schedule, .. } => schedule.robot.runner_overrides.mirror_prob,
                Task::Evaluate { robot, .. } | Task::Record { robot, .. } => {
                    robot.runner_overrides.mirror_prob
                }
                _ => panic!("expected train/evaluate/record task"),
            })
        };

        assert_eq!(parse_mirror(&["train"]).expect("default"), None);
        assert_eq!(
            parse_mirror(&["train", "--mirror"]).expect("train mirror"),
            Some(0.5)
        );
        assert_eq!(
            parse_mirror(&["train", "--mirror-prob", "0.25"]).expect("train mirror prob"),
            Some(0.25)
        );
        assert_eq!(
            parse_mirror(&[
                "evaluate",
                "--checkpoint",
                "m.bpk",
                "--output",
                "e.json",
                "--mirror"
            ])
            .expect("eval mirror"),
            Some(1.0)
        );
        assert_eq!(
            parse_mirror(&[
                "record",
                "--checkpoint",
                "m.bpk",
                "--clips",
                "walk1",
                "--output",
                "out",
                "--mirror"
            ])
            .expect("record mirror"),
            Some(1.0)
        );
        assert!(parse_mirror(&["train", "--mirror", "--mirror-prob", "0.5"]).is_err());
        assert!(parse_mirror(&["train", "--mirror=true"]).is_err());
        assert!(parse_mirror(&["train", "--mirror-prob", "-0.1"]).is_err());
        assert!(parse_mirror(&["train", "--mirror-prob", "1.5"]).is_err());
    }
}
