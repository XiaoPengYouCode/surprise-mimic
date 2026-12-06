//! Atomic publication and retention of training checkpoints.
use crate::{Error, Result};
use burn::store::{bridge, burn_pack::Tensor as PackTensor};
use burn::tensor::{Element, TensorData};
use std::{collections::BTreeMap, fs, io::Write, path::Path};

pub fn pack_vector<E: Element>(name: &str, values: Vec<E>) -> PackTensor {
    let len = values.len();
    bridge::from_data(TensorData::new(values, [len]), name.into(), None)
}

pub fn vector_from_tensors<E: Element>(
    tensors: &BTreeMap<String, PackTensor>,
    name: &str,
) -> Result<Vec<E>> {
    let tensor = tensors
        .get(name)
        .ok_or_else(|| Error::Checkpoint(format!("missing checkpoint tensor {name}")))?;
    if tensor.shape.num_dims() != 1 {
        return Err(Error::Checkpoint(format!(
            "invalid checkpoint vector {name}"
        )));
    }
    Ok(bridge::to_data(tensor)?.try_into_vec::<E>()?)
}

pub fn put_json(path: &Path, object: &serde_json::Value) -> Result<()> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer_pretty(tmp.as_file_mut(), object)?;
    writeln!(tmp)?;
    tmp.persist(path)
        .map_err(|e| Error::file("publishing", path, e.error))?;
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
            .ok_or_else(|| Error::Checkpoint("invalid full checkpoint name".into()))?
            .parse()
            .map_err(Error::CheckpointNumber)?;
        if number != 1 && !number.is_multiple_of(250) {
            fs::remove_file(dir.join(format!("actor_{number:06}.npz")))?;
        }
        fs::remove_dir_all(entry.path())?;
    }
    Ok(())
}
