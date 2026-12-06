use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

use burn::tensor::DType;
use digest_io::IoWrapper;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use crate::network::{ACTOR_HIDDEN, DECODER_DIMS, ENCODER_DIMS};
use crate::{Error, Result, npz};

const SPEC: &str = include_str!("../assets/g1-policy.json");

/// Keep the standard ten-frame deployment interface by placing the learned
/// knot rows at frames 0, 3, 6, 9. The middle frames have zero coefficients.
#[cfg(feature = "linear-frames")]
fn deployment_weight(
    mut weight: npz::StoredTensor,
    prefix: usize,
    channels: usize,
    suffix: usize,
) -> npz::StoredTensor {
    let stride = weight.shape[1] * size_of::<f32>();
    let rows = prefix + 10 * channels + suffix;
    let mut bytes = vec![0; rows * stride];
    let mut src = weight.bytes.chunks_exact(stride);
    for (row, dest) in bytes.chunks_exact_mut(stride).enumerate() {
        if row < prefix || row >= rows - suffix || ((row - prefix) / channels).is_multiple_of(3) {
            dest.copy_from_slice(src.next().expect("validated compact first layer shape"));
        }
    }
    weight.shape[0] = rows;
    weight.bytes = bytes;
    weight
}

/// Exports the policy weights and deployment specification from a light checkpoint.
pub fn export_tracking_policy(
    checkpoint: impl AsRef<Path>,
    directory: impl AsRef<Path>,
) -> Result<()> {
    let mut arrays = npz::read(checkpoint.as_ref())?;
    let encoded = arrays
        .remove("__meta__")
        .ok_or_else(|| Error::Invalid("missing checkpoint metadata".into()))?;
    if encoded.dtype != DType::U8 || encoded.shape.len() != 1 {
        return Err(Error::Invalid("invalid checkpoint metadata tensor".into()));
    }
    let meta: Value = serde_json::from_slice(&encoded.bytes)?;
    if meta["format"] != "nablapo.ckpt/1" {
        return Err(Error::Invalid("expected a NablaPO light checkpoint".into()));
    }
    let update = meta["update"]
        .as_u64()
        .ok_or_else(|| Error::Invalid("missing checkpoint update".into()))?;
    let actor = meta["actor"].as_str().unwrap_or("live");
    if !matches!(actor, "ema" | "live") {
        return Err(Error::Invalid(format!("unknown checkpoint actor {actor}")));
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
                    .ok_or_else(|| Error::Invalid(format!("missing {key}")))?;
                let expected = if j == 0 { shape } else { &shape[1..] };
                if value.shape != expected || value.dtype != DType::F32 {
                    return Err(Error::Invalid(format!("invalid policy tensor {key}")));
                }
                #[cfg(feature = "linear-frames")]
                let value = match (part, i, j) {
                    ("enc", 0, 0) => deployment_weight(value, 0, 68, 0),
                    ("dec", 0, 0) => {
                        deployment_weight(value, crate::network::LATENT, 93, crate::network::TAIL)
                    }
                    _ => value,
                };
                flat.push((format!("{part}/{i}/{name}"), value));
            }
        }
    }
    if arrays.keys().any(|k| k.starts_with("actor/")) {
        return Err(Error::Invalid(
            "checkpoint has parameters outside the G1 LAFAN1 actor".into(),
        ));
    }

    let dir = directory.as_ref();
    fs::create_dir_all(dir)?;
    let weights = NamedTempFile::new_in(dir)?;
    npz::write(&flat, weights.path())?;
    let mut hash = IoWrapper(Sha256::new());
    io::copy(&mut File::open(weights.path())?, &mut hash)?;
    let mut spec: Value = serde_json::from_str(SPEC)?;
    spec["network"]["hidden"] = json!(ACTOR_HIDDEN);
    let provenance = &mut spec["provenance"];
    provenance["weights_sha256"] = json!(hex::encode(hash.0.finalize()));
    provenance["update"] = json!(update);
    provenance["actor"] = json!(actor);
    provenance["exporter"] = json!(concat!("nabla-po/", env!("CARGO_PKG_VERSION"), " (Rust)"));
    provenance["nablapo_commit"] = json!("55ba53a86121ddcceec908cc233bd3335ce92a48");
    provenance["menagerie_commit"] = json!("f3b6013629c7b94f8ee93fd977b161fa8350f9bc");
    let mut spec_file = NamedTempFile::new_in(dir)?;
    serde_json::to_writer_pretty(&mut spec_file, &spec)?;
    writeln!(spec_file)?;
    let path = dir.join("actor.npz");
    weights
        .persist_noclobber(&path)
        .map_err(|e| Error::Io(e.error))?;
    if let Err(e) = spec_file.persist_noclobber(dir.join("policy_spec.json")) {
        fs::remove_file(path)?;
        return Err(Error::Io(e.error));
    }
    Ok(())
}
