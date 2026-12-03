use anyhow::{Context, Result, ensure};
use std::{fs, path::Path, process::Command};

const REVISION: &str = "840e95946493900770f1259d23995fee6b8032c2";
const ROBOT_REVISION: &str = "379c55e88b1dec73f93943e524a879b2ebbf45c5";
const ROBOT_DIR: &str = "upstream/mjlab_research";
const ROBOT_PATH: &str = "src/mjlab/asset_zoo/robots/unitree_g1";
const MANIFEST: &str = include_str!("../lafan1-g1.blobs");

fn run(cmd: &mut Command) -> Result<()> {
    let status = cmd
        .status()
        .with_context(|| format!("launch {}", cmd.get_program().to_string_lossy()))?;
    ensure!(
        status.success(),
        "{} exited with {status}",
        cmd.get_program().to_string_lossy()
    );
    Ok(())
}
fn blob_matches(file: &Path, oid: &str) -> Result<bool> {
    if !file.exists() {
        return Ok(false);
    }
    let result = Command::new("git").arg("hash-object").arg(file).output()?;
    ensure!(result.status.success(), "cannot hash {}", file.display());
    Ok(std::str::from_utf8(&result.stdout)?.trim() == oid)
}
fn main() -> Result<()> {
    ensure!(
        std::env::args().skip(1).eq(["prepare"]),
        "usage: cargo run -p xtask -- prepare"
    );
    fs::create_dir_all("data")?;
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open("data/.prepare.lock")?;
    lock.try_lock().context("another preparation is active")?;
    for line in MANIFEST.lines() {
        let (oid, name) = line.split_once(' ').context("invalid corpus manifest")?;
        let file = Path::new("data").join(name);
        if blob_matches(&file, oid)? {
            continue;
        }
        ensure!(
            !file.exists(),
            "existing motion differs from the pinned data: {}",
            file.display()
        );
        let part = file.with_extension("csv.part");
        let url = format!(
            "https://huggingface.co/datasets/wty-yy/LAFAN1_g1/resolve/{REVISION}/g1/{name}"
        );
        run(Command::new("curl")
            .args([
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--retry",
                "3",
                "--output",
            ])
            .arg(&part)
            .arg(url))?;
        ensure!(blob_matches(&part, oid)?, "content mismatch for {name}");
        fs::rename(part, file)?;
    }
    if !Path::new(ROBOT_DIR).exists() {
        fs::create_dir_all("upstream")?;
        let staging = Path::new("upstream").join(format!(".prepare-{}", std::process::id()));
        fs::create_dir(&staging)?;
        let prepared = (|| -> Result<()> {
            run(Command::new("git")
                .args([
                    "clone",
                    "--filter=blob:none",
                    "--no-checkout",
                    "https://github.com/HybridRobotics/mjlab_research",
                ])
                .arg(&staging))?;
            run(Command::new("git").arg("-C").arg(&staging).args([
                "sparse-checkout",
                "set",
                ROBOT_PATH,
            ]))?;
            run(Command::new("git").arg("-C").arg(&staging).args([
                "checkout",
                "--detach",
                ROBOT_REVISION,
            ]))?;
            fs::rename(&staging, ROBOT_DIR)?;
            Ok(())
        })();
        if prepared.is_err() {
            fs::remove_dir_all(&staging)?;
        }
        prepared?;
    }
    let rev = Command::new("git")
        .args(["-C", ROBOT_DIR, "rev-parse", "HEAD"])
        .output()?;
    ensure!(
        rev.status.success() && std::str::from_utf8(&rev.stdout)?.trim() == ROBOT_REVISION,
        "G1 model checkout must be at {ROBOT_REVISION}"
    );
    run(Command::new("git").args(["-C", ROBOT_DIR, "diff", "--quiet", "HEAD", "--", ROBOT_PATH]))
        .context("local G1 assets differ from the pinned revision")?;
    let model = Path::new(ROBOT_DIR).join(ROBOT_PATH).join("xmls/g1.xml");
    ensure!(model.is_file(), "missing model {}", model.display());
    println!("Verified 40 G1 motions and model {}", model.display());
    Ok(())
}
