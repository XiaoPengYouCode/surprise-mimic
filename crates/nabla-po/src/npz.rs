use candle_core::{DType, Error, Result, Tensor};
use std::{
    fmt::Write as _,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};

pub(super) fn write(arrays: &[(String, Tensor)], path: &Path) -> Result<()> {
    let mut archive = ZipWriter::new(File::create(path)?);
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    for (name, tensor) in arrays {
        archive.start_file(format!("{name}.npy"), options)?;
        let dtype = match tensor.dtype() {
            DType::F32 => "<f4",
            DType::U8 => "<u1",
            other => candle_core::bail!("unsupported policy tensor dtype {other:?}"),
        };
        let mut header = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': (");
        for dim in tensor.dims() {
            write!(header, "{dim},").map_err(Error::wrap)?;
        }
        header.push_str("), }");
        let padding = (16 - (10 + header.len() + 1) % 16) % 16;
        header.extend(std::iter::repeat_n(' ', padding));
        header.push('\n');
        let size = u16::try_from(header.len()).map_err(Error::wrap)?;
        let mut entry = BufWriter::with_capacity(64 * 1024, &mut archive);
        entry.write_all(b"\x93NUMPY\x01\x00")?;
        entry.write_all(&size.to_le_bytes())?;
        entry.write_all(header.as_bytes())?;
        tensor.write_bytes(&mut entry)?;
        entry.flush()?;
    }
    archive.finish()?.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn policy_archive_matches_candle_byte_for_byte() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let original = tmp.path().join("old.npz");
        let buffered = tmp.path().join("new.npz");
        let cpu = &Device::Cpu;
        let arrays = vec![
            ("scalar".into(), Tensor::new(-0f32, cpu)?),
            (
                "enc/0/w".into(),
                Tensor::new(&[[3.7f32, -1.], [-4.2, f32::INFINITY]], cpu)?.t()?,
            ),
            ("__meta__".into(), Tensor::from_slice(b"sample", 6, cpu)?),
        ];
        Tensor::write_npz(&arrays, &original)?;
        write(&arrays, &buffered)?;
        assert_eq!(std::fs::read(original)?, std::fs::read(buffered)?);
        Ok(())
    }
}
