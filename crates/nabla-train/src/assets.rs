use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io;
use std::path::Path;
use std::process::Command;

use nabla_mimic::LAFAN1_G1_MANIFEST;
const DATASET: &str = "https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/07ff8845a94d59d4195a8ac04fe918d4e6338239/g1";

fn entries() -> impl Iterator<Item = (&'static str, &'static str)> {
    LAFAN1_G1_MANIFEST.lines().filter_map(|line| {
        let (hash, file) = line.split_once("  ")?;
        (hash.len() == 64).then_some((hash, file))
    })
}

fn verify(path: &Path, expected: &str) -> Result<()> {
    let mut file = File::open(path).with_context(|| path.display().to_string())?;
    let mut digest = Sha256::new();
    io::copy(&mut file, &mut digest)?;
    ensure!(
        format!("{:x}", digest.finalize()) == expected,
        "checksum mismatch at {}",
        path.display()
    );
    Ok(())
}

fn download_verified(path: &Path, url: &str, expected: &str) -> Result<()> {
    if !path.exists() {
        let dir = path.parent().context("asset path has no parent")?;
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
            .context("starting curl")?;
        ensure!(status.success(), "download failed for {}", path.display());
        verify(tmp.path(), expected)?;
        if let Err(e) = tmp.persist_noclobber(path)
            && e.error.kind() != io::ErrorKind::AlreadyExists
        {
            return Err(e.error.into());
        }
    }
    verify(path, expected)
}

pub fn prepare(folder: &Path, download: bool) -> Result<()> {
    if download {
        fs::create_dir_all(folder)?;
    }
    let expected: BTreeSet<_> = entries().map(|(_, file)| file).collect();
    ensure!(expected.len() == 40, "invalid embedded LAFAN1 manifest");
    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        ensure!(
            !name.ends_with(".csv") || expected.contains(name.as_ref()),
            "unexpected motion file {name}"
        );
    }
    for (hash, name) in entries() {
        let path = folder.join(name);
        if download {
            download_verified(&path, &format!("{DATASET}/{name}"), hash)?;
        } else {
            verify(&path, hash)?;
        }
    }
    Ok(())
}

#[cfg(feature = "warp-oracle")]
pub fn oracle_model(data: &Path) -> Result<std::path::PathBuf> {
    let path = data.join("g1_train.mjb");
    const HASH: &str = "757b0997d992073b645732a1daaeab92587f00e29691b93aa76094a3f02ef379";
    download_verified(
        &path,
        "https://raw.githubusercontent.com/sailab-ai/NablaEngine/8050a65daa71fbbcfe84b1b74d85443c2db960fa/fixtures/mjlab/g1_train.mjb",
        HASH,
    )?;
    Ok(path)
}
