use crate::{Error, Result};
use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::Path;
use std::process::Command;

use nabla_mimic::LAFAN1_G1_MANIFEST;
const DATASET: &str = "https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/07ff8845a94d59d4195a8ac04fe918d4e6338239/g1";

fn download_missing(path: &Path, url: &str) -> Result<()> {
    if !path.exists() {
        let dir = path
            .parent()
            .ok_or_else(|| Error::Invalid("asset path has no parent".into()))?;
        let tmp = tempfile::NamedTempFile::new_in(dir)?;
        let status = Command::new("curl")
            .args([
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--retry",
                "3",
                "--output",
            ])
            .arg(tmp.path())
            .arg(url)
            .status()
            .map_err(Error::StartDownload)?;
        if !status.success() {
            return Err(Error::Invalid(format!(
                "download failed for {}",
                path.display()
            )));
        }
        if let Err(e) = tmp.persist_noclobber(path)
            && e.error.kind() != io::ErrorKind::AlreadyExists
        {
            return Err(e.error.into());
        }
    }
    if !path.is_file() {
        return Err(Error::Invalid(format!(
            "expected a file at {}",
            path.display()
        )));
    }
    Ok(())
}

pub fn prepare(folder: &Path, download: bool) -> Result<()> {
    if download {
        fs::create_dir_all(folder)?;
    }
    let expected: BTreeSet<_> = LAFAN1_G1_MANIFEST.lines().collect();
    if expected.len() != 40 {
        return Err(Error::Invalid("invalid embedded LAFAN1 manifest".into()));
    }
    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.ends_with(".csv") && !expected.contains(name.as_ref()) {
            return Err(Error::Invalid(format!("unexpected motion file {name}")));
        }
    }
    for name in expected {
        let path = folder.join(name);
        if download {
            download_missing(&path, &format!("{DATASET}/{name}"))?;
        } else {
            if !path.is_file() {
                return Err(Error::Invalid(format!(
                    "missing motion file {}",
                    path.display()
                )));
            }
        }
    }
    Ok(())
}

#[cfg(feature = "warp-oracle")]
pub fn oracle_model(data: &Path) -> Result<std::path::PathBuf> {
    let path = data.join("g1_train.mjb");
    download_missing(
        &path,
        "https://raw.githubusercontent.com/sailab-ai/NablaEngine/8050a65daa71fbbcfe84b1b74d85443c2db960fa/fixtures/mjlab/g1_train.mjb",
    )?;
    Ok(path)
}
