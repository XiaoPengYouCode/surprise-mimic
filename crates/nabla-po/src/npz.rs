use std::{
    collections::HashMap,
    fmt::Write as _,
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};

use safetensors::{Dtype, tensor::TensorView};
use zip::{CompressionMethod, ZipArchive, ZipWriter, write::SimpleFileOptions};

use crate::{Error, Result};

const MAGIC: &[u8; 6] = b"\x93NUMPY";

pub(crate) struct StoredTensor {
    pub(crate) dtype: Dtype,
    pub(crate) shape: Vec<usize>,
    pub(crate) bytes: Vec<u8>,
}

impl StoredTensor {
    pub(crate) fn view(&self) -> Result<TensorView<'_>> {
        Ok(TensorView::new(
            self.dtype,
            self.shape.clone(),
            &self.bytes,
        )?)
    }
}

pub(crate) fn read(path: &Path) -> Result<HashMap<String, StoredTensor>> {
    let mut archive = ZipArchive::new(BufReader::new(File::open(path)?))?;
    let mut arrays = HashMap::new();
    for entry in 0..archive.len() {
        let mut file = archive.by_index(entry)?;
        let entry_name = file.name()?;
        let name = entry_name
            .strip_suffix(".npy")
            .ok_or_else(|| Error::Invalid(format!("invalid policy entry {entry_name}")))?
            .to_owned();
        let size = file.size();
        let array = read_array(&mut file, size)
            .map_err(|error| Error::Invalid(format!("invalid policy tensor {name}: {error}")))?;
        if arrays.insert(name.clone(), array).is_some() {
            return Err(Error::Invalid(format!("duplicate policy tensor {name}")));
        }
    }
    Ok(arrays)
}

fn read_array(mut file: impl Read, size: u64) -> Result<StoredTensor> {
    let mut prefix = [0; 8];
    file.read_exact(&mut prefix)?;
    if &prefix[..6] != MAGIC {
        return Err(Error::Invalid("missing NPY magic".into()));
    }
    let (prefix_len, header_len) = match prefix[6] {
        1 => {
            let mut n = [0; 2];
            file.read_exact(&mut n)?;
            (10, usize::from(u16::from_le_bytes(n)))
        }
        2 | 3 => {
            let mut n = [0; 4];
            file.read_exact(&mut n)?;
            let len = usize::try_from(u32::from_le_bytes(n))
                .map_err(|_| Error::Invalid("NPY header length overflow".into()))?;
            (12, len)
        }
        version => {
            return Err(Error::Invalid(format!("unsupported NPY version {version}")));
        }
    };
    let size =
        usize::try_from(size).map_err(|_| Error::Invalid("NPY entry size overflow".into()))?;
    let payload_len = size
        .checked_sub(prefix_len)
        .and_then(|n| n.checked_sub(header_len))
        .ok_or_else(|| Error::Invalid("truncated NPY header".into()))?;

    // Read only available bytes before reserving the payload implied by the shape.
    let mut header = String::new();
    file.by_ref()
        .take(u64::try_from(header_len).map_err(|_| Error::Invalid("NPY header overflow".into()))?)
        .read_to_string(&mut header)?;
    if header.len() != header_len {
        return Err(Error::Invalid("truncated NPY header".into()));
    }
    let (dtype, shape) = parse_header(&header)?;
    let elements = shape
        .iter()
        .try_fold(1usize, |size, &dim| size.checked_mul(dim));
    let expected = elements.and_then(|count| count.checked_mul(dtype.bitsize() / 8));
    if expected != Some(payload_len) {
        return Err(Error::Invalid("NPY shape and payload length differ".into()));
    }
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    if bytes.len() != payload_len {
        return Err(Error::Invalid("truncated NPY payload".into()));
    }
    Ok(StoredTensor {
        dtype,
        shape,
        bytes,
    })
}

fn parse_header(header: &str) -> Result<(Dtype, Vec<usize>)> {
    fn malformed() -> Error {
        Error::Invalid("malformed NPY header".into())
    }
    fn unquote(value: &str) -> &str {
        value.trim_matches(['\'', '"'])
    }
    let mut fields = header
        .trim()
        .strip_prefix('{')
        .and_then(|header| header.strip_suffix('}'))
        .ok_or_else(malformed)?
        .trim();
    let mut dtype = None;
    let mut shape = None;
    let mut fortran_order = None;
    while !fields.is_empty() {
        let (key, field) = fields.split_once(':').ok_or_else(malformed)?;
        let field = field.trim_start();
        let key = unquote(key.trim());
        let (value, remaining) = if key == "shape" {
            let (value, tail) = field
                .strip_prefix('(')
                .and_then(|field| field.split_once(')'))
                .ok_or_else(malformed)?;
            (value, tail.trim_start().strip_prefix(',').unwrap_or(tail))
        } else {
            field.split_once(',').unwrap_or((field, ""))
        };
        fields = remaining.trim();
        match key {
            "descr" if dtype.is_none() => {
                let descr = unquote(value.trim());
                if descr.starts_with('>') {
                    return Err(Error::Invalid(format!("unsupported NPY dtype {descr}")));
                }
                dtype = Some(match descr.trim_start_matches(['<', '=', '|']) {
                    "f" | "f4" => Dtype::F32,
                    "B" | "u1" | "?" | "b1" => Dtype::U8,
                    _ => return Err(Error::Invalid(format!("unsupported NPY dtype {descr}"))),
                });
            }
            "fortran_order" if fortran_order.is_none() => {
                fortran_order = Some(match value.trim() {
                    "False" => false,
                    "True" => true,
                    _ => return Err(malformed()),
                });
            }
            "shape" if shape.is_none() => {
                let dims = value.trim().trim_end_matches(',');
                shape = Some(if dims.is_empty() {
                    Vec::new()
                } else {
                    dims.split(',')
                        .map(|dim| dim.trim().parse::<usize>().map_err(|_| malformed()))
                        .collect::<Result<Vec<_>>>()?
                });
            }
            _ => return Err(malformed()),
        }
    }
    if fortran_order == Some(true) {
        return Err(Error::Invalid("NPY Fortran order is unsupported".into()));
    }
    Ok((dtype.ok_or_else(malformed)?, shape.ok_or_else(malformed)?))
}

// Keep the initial NPZ member order and NPY v1.0 header byte layout for existing exports.
pub(crate) fn write(arrays: &[(String, StoredTensor)], path: &Path) -> Result<()> {
    let mut archive = ZipWriter::new(File::create(path)?);
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    for (name, tensor) in arrays {
        let dtype = match tensor.dtype {
            Dtype::F32 => "<f4",
            Dtype::U8 => "<u1",
            other => {
                return Err(Error::Invalid(format!(
                    "unsupported policy tensor dtype {other:?}"
                )));
            }
        };
        archive.start_file(format!("{name}.npy"), options)?;
        let mut header = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': (");
        for dim in &tensor.shape {
            write!(header, "{dim},")
                .map_err(|error| Error::Invalid(format!("invalid NPY dimension: {error}")))?;
        }
        header.push_str("), }");
        let padding = (16 - (10 + header.len() + 1) % 16) % 16;
        header.extend(std::iter::repeat_n(' ', padding));
        header.push('\n');
        let size = u16::try_from(header.len())
            .map_err(|_| Error::Invalid("NPY header does not fit version 1".into()))?;
        let mut entry = BufWriter::with_capacity(64 * 1024, &mut archive);
        entry.write_all(MAGIC)?;
        entry.write_all(&[1, 0])?;
        entry.write_all(&size.to_le_bytes())?;
        entry.write_all(header.as_bytes())?;
        entry.write_all(&tensor.bytes)?;
        entry.flush()?;
    }
    archive.finish()?.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_float_and_byte_arrays() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("policy.npz");
        let arrays = vec![
            (
                "scalar".into(),
                StoredTensor {
                    dtype: Dtype::F32,
                    shape: vec![],
                    bytes: (-0f32).to_le_bytes().to_vec(),
                },
            ),
            (
                "enc/0/w".into(),
                StoredTensor {
                    dtype: Dtype::F32,
                    shape: vec![2, 2],
                    bytes: [3.7f32, -4.2, -1., f32::INFINITY]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect(),
                },
            ),
            (
                "__meta__".into(),
                StoredTensor {
                    dtype: Dtype::U8,
                    shape: vec![6],
                    bytes: b"sample".to_vec(),
                },
            ),
        ];
        write(&arrays, &path)?;
        let archive = read(&path)?;
        for (name, tensor) in arrays {
            let restored = &archive[&name];
            assert_eq!(restored.shape, tensor.shape);
            assert_eq!(restored.dtype, tensor.dtype);
            assert_eq!(restored.bytes, tensor.bytes);
        }
        Ok(())
    }
}
