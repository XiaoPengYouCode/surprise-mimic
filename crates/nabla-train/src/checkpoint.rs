//! Atomic publication and retention of training checkpoints.
use anyhow::{Context, Result};
use serde::Serialize;
use std::{fs, io::Write, path::Path};

pub fn put_json(path: &Path, object: &impl Serialize) -> Result<()> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer_pretty(tmp.as_file_mut(), object)?;
    writeln!(tmp)?;
    tmp.persist(path)?;
    Ok(())
}

/// Stage all files together before publishing a full checkpoint and its standalone policy.
pub fn publish(
    out: &Path,
    update: usize,
    write: impl FnOnce(&Path, &str) -> Result<()>,
) -> Result<()> {
    let dir = out.join("ckpt");
    let stage = tempfile::Builder::new()
        .prefix(".pending-")
        .tempdir_in(&dir)?;
    let name = format!("actor_{update:06}.npz");
    write(stage.path(), &name)?;
    let to = dir.join(format!("full_{:06}", update));
    fs::rename(stage.path(), &to)?;
    fs::hard_link(to.join(&name), dir.join(&name))?;
    let mut previous = fs::read_dir(&dir)?.collect::<std::io::Result<Vec<_>>>()?;
    previous.retain(|e| e.file_name().to_string_lossy().starts_with("full_") && e.path().is_dir());
    previous.sort_by_key(|e| e.file_name());
    let remove = previous.len().saturating_sub(2);
    for entry in previous.into_iter().take(remove) {
        let filename = entry.file_name();
        let number: usize = filename
            .to_str()
            .and_then(|s| s.strip_prefix("full_"))
            .context("invalid full checkpoint name")?
            .parse()?;
        if number != 1 && !number.is_multiple_of(250) {
            fs::remove_file(dir.join(format!("actor_{number:06}.npz")))?;
        }
        fs::remove_dir_all(entry.path())?;
    }
    Ok(())
}
