//! Minimal protobuf wire reader for ONNX `float32` initializer tensors.
//!
//! Extracts named `TensorProto` initializers (`data_type == FLOAT` / `float_data`) from an
//! ONNX `ModelProto`'s `GraphProto` without pulling in a full protobuf or ONNX runtime stack.

use crate::{Error, Result};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// `onnx.TensorProto.DataType.FLOAT`
const ONNX_DATA_TYPE_FLOAT: u64 = 1;

fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let &b = buf
            .get(*pos)
            .ok_or_else(|| Error::OnnxParse("unexpected EOF reading ONNX varint".into()))?;
        *pos += 1;
        if shift == 63 && b > 1 {
            return Err(Error::OnnxParse("ONNX varint overflow".into()));
        }
        val |= u64::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}

fn read_bytes<'a>(buf: &'a [u8], pos: &mut usize) -> Result<&'a [u8]> {
    let len = usize::try_from(read_varint(buf, pos)?)
        .map_err(|_| Error::OnnxParse("ONNX length overflow".into()))?;
    let end = pos
        .checked_add(len)
        .ok_or_else(|| Error::OnnxParse("ONNX field length overflow".into()))?;
    let slice = buf
        .get(*pos..end)
        .ok_or_else(|| Error::OnnxParse("unexpected EOF reading ONNX bytes".into()))?;
    *pos = end;
    Ok(slice)
}

fn skip_field(buf: &[u8], pos: &mut usize, wire_type: u64) -> Result<()> {
    match wire_type {
        0 => {
            let _ = read_varint(buf, pos)?;
        }
        1 => {
            let end = pos
                .checked_add(8)
                .filter(|&e| e <= buf.len())
                .ok_or_else(|| Error::OnnxParse("unexpected EOF skipping fixed64".into()))?;
            *pos = end;
        }
        2 => {
            let _ = read_bytes(buf, pos)?;
        }
        5 => {
            let end = pos
                .checked_add(4)
                .filter(|&e| e <= buf.len())
                .ok_or_else(|| Error::OnnxParse("unexpected EOF skipping fixed32".into()))?;
            *pos = end;
        }
        other => {
            return Err(Error::OnnxParse(format!(
                "unsupported protobuf wire type {other}"
            )));
        }
    }
    Ok(())
}

fn decode_f32_le_slice(bytes: &[u8], context: &str, out: &mut Vec<f32>) -> Result<()> {
    let (chunks, rem) = bytes.as_chunks::<4>();
    if !rem.is_empty() {
        return Err(Error::OnnxParse(format!(
            "unaligned {context}: {} bytes is not a multiple of 4",
            bytes.len()
        )));
    }
    out.reserve(chunks.len());
    for &chunk in chunks {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(())
}

fn parse_tensor_proto(buf: &[u8]) -> Result<(String, Vec<f32>)> {
    let mut pos = 0;
    let mut name = String::new();
    let mut floats = Vec::new();
    let mut raw: Option<&[u8]> = None;
    let mut data_type = 0u64;

    while pos < buf.len() {
        let tag = read_varint(buf, &mut pos)?;
        let field = tag >> 3;
        let wire = tag & 7;
        match (field, wire) {
            // TensorProto.data_type (int32 varint)
            (2, 0) => data_type = read_varint(buf, &mut pos)?,
            // TensorProto.float_data (packed repeated float)
            (4, 2) => {
                let slice = read_bytes(buf, &mut pos)?;
                decode_f32_le_slice(slice, "packed float_data", &mut floats)?;
            }
            // TensorProto.float_data (unpacked fixed32)
            (4, 5) => {
                let end = pos
                    .checked_add(4)
                    .ok_or_else(|| Error::OnnxParse("ONNX float_data offset overflow".into()))?;
                let slice = buf
                    .get(pos..end)
                    .ok_or_else(|| Error::OnnxParse("unexpected EOF reading float_data".into()))?;
                let arr: [u8; 4] = slice
                    .try_into()
                    .map_err(|_| Error::OnnxParse("unexpected EOF reading float_data".into()))?;
                floats.push(f32::from_le_bytes(arr));
                pos = end;
            }
            // TensorProto.name (UTF-8 string)
            (8, 2) => {
                let bytes = read_bytes(buf, &mut pos)?;
                name = String::from_utf8(bytes.to_vec())
                    .map_err(|e| Error::OnnxParse(format!("invalid UTF-8 in ONNX name: {e}")))?;
            }
            // TensorProto.raw_data (bytes)
            (9, 2) => raw = Some(read_bytes(buf, &mut pos)?),
            _ => skip_field(buf, &mut pos, wire)?,
        }
    }

    if floats.is_empty()
        && data_type == ONNX_DATA_TYPE_FLOAT
        && let Some(raw_bytes) = raw
    {
        decode_f32_le_slice(raw_bytes, "float32 raw_data", &mut floats)?;
    }

    Ok((name, floats))
}

/// Parses all named `float32` initializer tensors from an in-memory ONNX `ModelProto`.
///
/// Non-float initializers (such as `INT64` shape tensors) and unnamed/empty tensors are skipped.
pub fn parse_onnx_f32_initializers(data: &[u8]) -> Result<HashMap<String, Vec<f32>>> {
    let mut pos = 0;
    let mut graph_bytes: Option<&[u8]> = None;

    while pos < data.len() {
        let tag = read_varint(data, &mut pos)?;
        let field = tag >> 3;
        let wire = tag & 7;
        // ModelProto.graph (field 7, length-delimited)
        if field == 7 && wire == 2 {
            graph_bytes = Some(read_bytes(data, &mut pos)?);
        } else {
            skip_field(data, &mut pos, wire)?;
        }
    }

    let graph =
        graph_bytes.ok_or_else(|| Error::OnnxParse("ONNX file missing GraphProto".into()))?;
    let mut gpos = 0;
    let mut tensors = HashMap::new();

    while gpos < graph.len() {
        let tag = read_varint(graph, &mut gpos)?;
        let field = tag >> 3;
        let wire = tag & 7;
        // GraphProto.initializer (field 5, length-delimited TensorProto)
        if field == 5 && wire == 2 {
            let tbuf = read_bytes(graph, &mut gpos)?;
            let (name, values) = parse_tensor_proto(tbuf)?;
            if !name.is_empty() && !values.is_empty() {
                tensors.insert(name, values);
            }
        } else {
            skip_field(graph, &mut gpos, wire)?;
        }
    }

    Ok(tensors)
}

/// Reads an ONNX file from disk and extracts all named `float32` initializer tensors.
pub fn load_onnx_f32_initializers(path: &Path) -> Result<HashMap<String, Vec<f32>>> {
    let bytes = fs::read(path)?;
    parse_onnx_f32_initializers(&bytes)
}

/// Removes initializer `key` from `map` and verifies that it has `expected_len` elements.
pub fn take_onnx_tensor(
    map: &mut HashMap<String, Vec<f32>>,
    key: &str,
    expected_len: usize,
) -> Result<Vec<f32>> {
    let values = map.remove(key).ok_or_else(|| Error::OnnxTensor {
        name: key.to_owned(),
        reason: "missing ONNX initializer".into(),
    })?;
    if values.len() != expected_len {
        return Err(Error::OnnxTensor {
            name: key.to_owned(),
            reason: format!("length {} != expected {expected_len}", values.len()),
        });
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn push_tag(out: &mut Vec<u8>, field: u64, wire: u64) {
        push_varint(out, (field << 3) | wire);
    }

    fn push_bytes_field(out: &mut Vec<u8>, field: u64, payload: &[u8]) {
        push_tag(out, field, 2);
        push_varint(out, payload.len() as u64);
        out.extend_from_slice(payload);
    }

    fn encode_model_with_tensors(tensors: &[Vec<u8>]) -> Vec<u8> {
        let mut graph = Vec::new();
        // Add an unrelated string field (GraphProto.name = field 2) to exercise skip_field.
        push_bytes_field(&mut graph, 2, b"test_graph");
        for t in tensors {
            push_bytes_field(&mut graph, 5, t);
        }
        let mut model = Vec::new();
        // ModelProto.ir_version (field 1, varint)
        push_tag(&mut model, 1, 0);
        push_varint(&mut model, 8);
        // ModelProto.graph (field 7, bytes)
        push_bytes_field(&mut model, 7, &graph);
        model
    }

    fn encode_raw_tensor(name: &str, data_type: u64, raw: &[u8]) -> Vec<u8> {
        let mut t = Vec::new();
        push_tag(&mut t, 2, 0);
        push_varint(&mut t, data_type);
        push_bytes_field(&mut t, 8, name.as_bytes());
        push_bytes_field(&mut t, 9, raw);
        t
    }

    fn encode_packed_float_tensor(name: &str, values: &[f32]) -> Vec<u8> {
        let mut t = Vec::new();
        push_tag(&mut t, 2, 0);
        push_varint(&mut t, ONNX_DATA_TYPE_FLOAT);
        let mut packed = Vec::with_capacity(values.len() * 4);
        for &v in values {
            packed.extend_from_slice(&v.to_le_bytes());
        }
        push_bytes_field(&mut t, 4, &packed);
        push_bytes_field(&mut t, 8, name.as_bytes());
        t
    }

    fn encode_unpacked_float_tensor(name: &str, values: &[f32]) -> Vec<u8> {
        let mut t = Vec::new();
        for &v in values {
            push_tag(&mut t, 4, 5);
            t.extend_from_slice(&v.to_le_bytes());
        }
        push_bytes_field(&mut t, 8, name.as_bytes());
        t
    }

    #[test]
    fn decodes_raw_data_packed_and_unpacked_float_data() {
        let raw_vals = [1.5f32, -2.25, 0.0, 42.0];
        let mut raw_bytes = Vec::new();
        for v in raw_vals {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let t_raw = encode_raw_tensor("layer.weight", ONNX_DATA_TYPE_FLOAT, &raw_bytes);
        let t_packed = encode_packed_float_tensor("layer.bias", &[0.25, -0.5]);
        let t_unpacked = encode_unpacked_float_tensor("scalar", &[3.5]);
        // Non-float tensor (BOOL = 9) with non-multiple-of-4 raw bytes must be skipped cleanly.
        let t_bool = encode_raw_tensor("flag", 9, &[1u8]);

        let model = encode_model_with_tensors(&[t_raw, t_packed, t_unpacked, t_bool]);
        let mut map = parse_onnx_f32_initializers(&model).expect("valid ONNX payload");

        assert_eq!(map.len(), 3);
        assert_eq!(
            take_onnx_tensor(&mut map, "layer.weight", 4).expect("layer.weight"),
            raw_vals
        );
        assert_eq!(
            take_onnx_tensor(&mut map, "layer.bias", 2).expect("layer.bias"),
            vec![0.25, -0.5]
        );
        assert_eq!(
            take_onnx_tensor(&mut map, "scalar", 1).expect("scalar"),
            vec![3.5]
        );
        assert!(map.is_empty());
    }

    #[test]
    fn take_onnx_tensor_reports_missing_key_and_length_mismatch() {
        let mut map = HashMap::from([("w".to_owned(), vec![1.0, 2.0, 3.0])]);

        let missing = take_onnx_tensor(&mut map, "absent", 3).unwrap_err();
        assert!(matches!(&missing, Error::OnnxTensor { name, .. } if name == "absent"));

        let mismatch = take_onnx_tensor(&mut map, "w", 4).unwrap_err();
        assert!(matches!(&mismatch, Error::OnnxTensor { name, .. } if name == "w"));
    }

    #[test]
    fn rejects_truncated_and_malformed_inputs() {
        // Empty input has no GraphProto.
        assert!(matches!(
            parse_onnx_f32_initializers(&[]),
            Err(Error::OnnxParse(_))
        ));

        // Truncated varint (continuation bit set on final byte).
        assert!(matches!(
            parse_onnx_f32_initializers(&[0x80]),
            Err(Error::OnnxParse(_))
        ));

        // Truncated length-delimited GraphProto.
        let mut truncated = Vec::new();
        push_tag(&mut truncated, 7, 2);
        push_varint(&mut truncated, 100);
        truncated.extend_from_slice(&[1, 2, 3]);
        assert!(matches!(
            parse_onnx_f32_initializers(&truncated),
            Err(Error::OnnxParse(_))
        ));

        // Unaligned float32 raw_data (5 bytes).
        let bad_raw = encode_raw_tensor("bad", ONNX_DATA_TYPE_FLOAT, &[0, 1, 2, 3, 4]);
        let model_bad_raw = encode_model_with_tensors(&[bad_raw]);
        assert!(matches!(
            parse_onnx_f32_initializers(&model_bad_raw),
            Err(Error::OnnxParse(_))
        ));

        // Unaligned packed float_data (3 bytes).
        let mut bad_packed = Vec::new();
        push_bytes_field(&mut bad_packed, 4, &[0, 1, 2]);
        push_bytes_field(&mut bad_packed, 8, b"bad_packed");
        let model_bad_packed = encode_model_with_tensors(&[bad_packed]);
        assert!(matches!(
            parse_onnx_f32_initializers(&model_bad_packed),
            Err(Error::OnnxParse(_))
        ));

        // Unsupported wire type (wire type 3 = legacy start group).
        let mut bad_wire = Vec::new();
        push_tag(&mut bad_wire, 1, 3);
        assert!(matches!(
            parse_onnx_f32_initializers(&bad_wire),
            Err(Error::OnnxParse(_))
        ));
    }
}
