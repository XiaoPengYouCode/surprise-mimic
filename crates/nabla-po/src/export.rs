use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

use candle_core::{DType, Error, Result, Tensor};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use crate::network::{DECODER_DIMS, ENCODER_DIMS};

const SPEC: &str = include_str!("../assets/g1-policy.json");

pub fn export_tracking_policy(
    checkpoint: impl AsRef<Path>,
    directory: impl AsRef<Path>,
) -> Result<()> {
    let mut arrays: HashMap<_, _> = Tensor::read_npz(checkpoint)?.into_iter().collect();
    let encoded = arrays
        .remove("__meta__")
        .ok_or_else(|| Error::Msg("missing checkpoint metadata".into()))?;
    let meta: Value = serde_json::from_slice(&encoded.to_vec1::<u8>()?).map_err(Error::wrap)?;
    if meta["format"] != "nablapo.ckpt/1" {
        candle_core::bail!("expected a NablaPO light checkpoint")
    }
    let update = meta["update"]
        .as_u64()
        .ok_or_else(|| Error::Msg("missing checkpoint update".into()))?;
    let actor = meta["actor"].as_str().unwrap_or("live");
    if !matches!(actor, "ema" | "live") {
        candle_core::bail!("unknown checkpoint actor {actor}")
    }
    let mut flat = Vec::with_capacity(36);
    for (part, dims) in [("enc", ENCODER_DIMS), ("dec", DECODER_DIMS)] {
        for (i, shape) in dims.windows(2).enumerate() {
            let names = if i == dims.len() - 2 {
                &["w", "b"][..]
            } else {
                &["w", "b", "g", "beta"][..]
            };
            for (j, name) in names.iter().enumerate() {
                let key = format!("actor/['{part}'][{i}][{j}]");
                let value = arrays
                    .remove(&key)
                    .ok_or_else(|| Error::Msg(format!("missing {key}")))?;
                let expected = if j == 0 { shape } else { &shape[1..] };
                if value.dims() != expected || value.dtype() != DType::F32 {
                    candle_core::bail!("invalid policy tensor {key}")
                }
                flat.push((format!("{part}/{i}/{name}"), value));
            }
        }
    }
    if arrays.keys().any(|k| k.starts_with("actor/")) {
        candle_core::bail!("checkpoint has parameters outside the G1 LAFAN1 actor")
    }

    let dir = directory.as_ref();
    fs::create_dir_all(dir)?;
    let weights = NamedTempFile::new_in(dir)?;
    crate::npz::write(&flat, weights.path())?;
    let mut hash = Sha256::new();
    io::copy(&mut File::open(weights.path())?, &mut hash)?;
    let mut spec: Value = serde_json::from_str(SPEC).map_err(Error::wrap)?;
    let provenance = &mut spec["provenance"];
    provenance["weights_sha256"] = json!(format!("{:x}", hash.finalize()));
    provenance["update"] = json!(update);
    provenance["actor"] = json!(actor);
    provenance["exporter"] = json!(concat!("nabla-po/", env!("CARGO_PKG_VERSION"), " (Rust)"));
    provenance["nablapo_commit"] = json!("55ba53a86121ddcceec908cc233bd3335ce92a48");
    provenance["menagerie_commit"] = json!("f3b6013629c7b94f8ee93fd977b161fa8350f9bc");
    let mut spec_file = NamedTempFile::new_in(dir)?;
    serde_json::to_writer_pretty(&mut spec_file, &spec).map_err(Error::wrap)?;
    writeln!(spec_file)?;
    let path = dir.join("actor.npz");
    weights
        .persist_noclobber(&path)
        .map_err(|e| Error::wrap(e.error))?;
    if let Err(e) = spec_file.persist_noclobber(dir.join("policy_spec.json")) {
        fs::remove_file(path)?;
        return Err(Error::wrap(e.error));
    }
    Ok(())
}
