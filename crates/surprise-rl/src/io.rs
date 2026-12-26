//! Checkpoint tensors and atomic JSON output.
use crate::{Error, Result};
use burn::store::{bridge, burn_pack::Tensor as PackTensor};
use burn::tensor::{Element, TensorData};
use std::{collections::BTreeMap, io::Write, path::Path};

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

pub fn put_json<T: serde::Serialize + ?Sized>(path: &Path, object: &T) -> Result<()> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer_pretty(tmp.as_file_mut(), object)?;
    writeln!(tmp)?;
    tmp.persist(path)
        .map_err(|e| Error::file("publishing", path, e.error))?;
    Ok(())
}
