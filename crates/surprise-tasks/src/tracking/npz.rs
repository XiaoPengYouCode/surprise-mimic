//! Zero-dependency pure-Rust reader for preprocessed 50 Hz `wxyz` `.npz` motion clips.
//!
//! Supports both uncompressed (`np.savez`, ZIP method 0) and DEFLATE-compressed
//! (`np.savez_compressed`, ZIP method 8) archives containing standard NumPy `.npy` (v1/v2/v3)
//! arrays.
//!
//! Expected `.npz` schema:
//! - `qpos` (required): 2D C-contiguous `float32` or `float64` array of shape `[T, nq]` (`T >= 2`,
//!   `nq = 7 + nj`) at **50 Hz** in MuJoCo `wxyz` quaternion order
//!   `[px, py, pz, qw, qx, qy, qz, j_0, ..., j_{nj-1}]`.
//! - `fps` (optional): scalar or 1-element numeric array; when present, must equal `50` Hz.
//! - `dt` (optional): scalar or 1-element numeric array; when present, must equal `0.02` s.

use crate::{Error, Result};
use std::collections::BTreeMap;

const EXPECTED_FPS: f64 = 50.0;
const EXPECTED_DT: f64 = 0.02;
const FPS_TOL: f64 = 1e-3;
const DT_TOL: f64 = 1e-4;

/// Decoded NumPy `.npy` array payload converted to `f64` values in row-major order.
#[derive(Clone, Debug)]
pub struct NpyArray {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

/// Loads a preprocessed 50 Hz `wxyz` motion clip (`Vec<Vec<f64>>`, shape `[T, expected_qpos]`)
/// from raw `.npz` archive bytes.
pub fn load_npz_motion(bytes: &[u8], expected_qpos: usize) -> Result<Vec<Vec<f64>>> {
    let entries = read_zip_entries(bytes)?;

    if let Some(fps_bytes) = entries.get("fps.npy") {
        let fps_arr = parse_npy(fps_bytes)?;
        if fps_arr.data.len() != 1 {
            return Err(Error::Invalid(format!(
                "npz `fps` must be scalar or 1-element, got shape {:?}",
                fps_arr.shape
            )));
        }
        let fps = fps_arr.data[0];
        if !fps.is_finite() || (fps - EXPECTED_FPS).abs() > FPS_TOL {
            return Err(Error::Invalid(format!(
                "npz motion must be preprocessed to 50 Hz (got fps={fps}); convert offline with tools/convert_csv_to_npz.py"
            )));
        }
    }

    if let Some(dt_bytes) = entries.get("dt.npy") {
        let dt_arr = parse_npy(dt_bytes)?;
        if dt_arr.data.len() != 1 {
            return Err(Error::Invalid(format!(
                "npz `dt` must be scalar or 1-element, got shape {:?}",
                dt_arr.shape
            )));
        }
        let dt = dt_arr.data[0];
        if !dt.is_finite() || (dt - EXPECTED_DT).abs() > DT_TOL {
            return Err(Error::Invalid(format!(
                "npz motion must be preprocessed to dt=0.02s (50 Hz), got dt={dt}"
            )));
        }
    }

    let qpos_bytes = entries.get("qpos.npy").ok_or_else(|| {
        Error::Invalid(
            "npz motion file is missing required `qpos` array (`[T, nq]` at 50 Hz in wxyz order)"
                .into(),
        )
    })?;
    let qpos_arr = parse_npy(qpos_bytes)?;
    if qpos_arr.shape.len() != 2 {
        return Err(Error::Invalid(format!(
            "npz `qpos` must be 2D [T, {expected_qpos}], got shape {:?}",
            qpos_arr.shape
        )));
    }
    let frames = qpos_arr.shape[0];
    let width = qpos_arr.shape[1];
    if frames < 2 {
        return Err(Error::Invalid(format!(
            "npz `qpos` needs at least 2 frames, got {frames}"
        )));
    }
    if width != expected_qpos {
        return Err(Error::ShapeMismatch {
            context: "npz qpos",
            expected: format!("[{frames}, {expected_qpos}]"),
            actual: format!("[{frames}, {width}]"),
        });
    }

    let mut poses = Vec::with_capacity(frames);
    for (row_idx, chunk) in qpos_arr.data.chunks_exact(width).enumerate() {
        if chunk.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid(format!(
                "npz `qpos` contains non-finite value at frame {row_idx}"
            )));
        }
        let mut row = chunk.to_vec();
        let norm = (row[3] * row[3] + row[4] * row[4] + row[5] * row[5] + row[6] * row[6]).sqrt();
        if !(0.95..=1.05).contains(&norm) {
            return Err(Error::Invalid(format!(
                "npz `qpos` frame {row_idx} root quaternion norm {norm:.4} is out of range (expected unit wxyz quaternion)"
            )));
        }
        let inv = 1.0 / norm;
        row[3] *= inv;
        row[4] *= inv;
        row[5] *= inv;
        row[6] *= inv;
        poses.push(row);
    }
    Ok(poses)
}

// ---------------------------------------------------------------------------
// ZIP reader (Central Directory, ZIP_STORED + RFC 1951 ZIP_DEFLATED)
// ---------------------------------------------------------------------------

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or_else(|| Error::Invalid("truncated zip archive".into()))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| Error::Invalid("truncated zip archive".into()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Result<u64> {
    let slice = bytes
        .get(off..off + 8)
        .ok_or_else(|| Error::Invalid("truncated zip archive".into()))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_zip_entries(bytes: &[u8]) -> Result<BTreeMap<String, Vec<u8>>> {
    if bytes.len() < 22 {
        return Err(Error::Invalid(
            "file is too small to be a valid .npz".into(),
        ));
    }
    // Locate End of Central Directory (EOCD, signature 0x06054b50) within last 64 KiB + 22 bytes.
    let search_start = bytes.len().saturating_sub(65_557);
    let mut eocd_off = None;
    for pos in (search_start..=bytes.len() - 22).rev() {
        if bytes[pos..pos + 4] == [0x50, 0x4b, 0x05, 0x06] {
            let comment_len = usize::from(read_u16_le(bytes, pos + 20)?);
            if pos + 22 + comment_len == bytes.len() {
                eocd_off = Some(pos);
                break;
            }
        }
    }
    let eocd = eocd_off.ok_or_else(|| {
        Error::Invalid("invalid .npz: ZIP end-of-central-directory record not found".into())
    })?;

    let mut entry_count = u64::from(read_u16_le(bytes, eocd + 10)?);
    let mut cd_offset = u64::from(read_u32_le(bytes, eocd + 16)?);

    // Handle ZIP64 EOCD locator (0x07064b50) when archive uses ZIP64 extensions.
    if (entry_count == 0xffff || cd_offset == 0xffff_ffff)
        && eocd >= 20
        && bytes[eocd - 20..eocd - 16] == [0x50, 0x4b, 0x06, 0x07]
    {
        let z64_off = usize::try_from(read_u64_le(bytes, eocd - 12)?)?;
        if bytes
            .get(z64_off..z64_off + 4)
            .is_some_and(|sig| sig == [0x50, 0x4b, 0x06, 0x06])
        {
            entry_count = read_u64_le(bytes, z64_off + 32)?;
            cd_offset = read_u64_le(bytes, z64_off + 48)?;
        }
    }

    let mut cursor = usize::try_from(cd_offset)?;
    let mut out = BTreeMap::new();
    for _ in 0..entry_count {
        if bytes.get(cursor..cursor + 4) != Some(&[0x50, 0x4b, 0x01, 0x02]) {
            return Err(Error::Invalid(
                "invalid .npz: malformed ZIP central directory header".into(),
            ));
        }
        let method = read_u16_le(bytes, cursor + 10)?;
        let mut comp_size = u64::from(read_u32_le(bytes, cursor + 20)?);
        let mut uncomp_size = u64::from(read_u32_le(bytes, cursor + 24)?);
        let name_len = usize::from(read_u16_le(bytes, cursor + 28)?);
        let extra_len = usize::from(read_u16_le(bytes, cursor + 30)?);
        let comment_len = usize::from(read_u16_le(bytes, cursor + 32)?);
        let mut local_hdr_off = u64::from(read_u32_le(bytes, cursor + 42)?);

        let name_start = cursor + 46;
        let name_bytes = bytes
            .get(name_start..name_start + name_len)
            .ok_or_else(|| Error::Invalid("truncated ZIP entry name".into()))?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| Error::Invalid("non-UTF-8 ZIP entry name".into()))?
            .to_owned();

        let extra_start = name_start + name_len;
        let extra = bytes
            .get(extra_start..extra_start + extra_len)
            .ok_or_else(|| Error::Invalid("truncated ZIP extra field".into()))?;
        if uncomp_size == 0xffff_ffff || comp_size == 0xffff_ffff || local_hdr_off == 0xffff_ffff {
            parse_zip64_extra(extra, &mut uncomp_size, &mut comp_size, &mut local_hdr_off)?;
        }

        cursor = extra_start + extra_len + comment_len;

        // Read local file header to locate payload start.
        let lh = usize::try_from(local_hdr_off)?;
        if bytes.get(lh..lh + 4) != Some(&[0x50, 0x4b, 0x03, 0x04]) {
            return Err(Error::Invalid(format!(
                "invalid .npz: malformed ZIP local header for `{name}`"
            )));
        }
        let lh_name_len = usize::from(read_u16_le(bytes, lh + 26)?);
        let lh_extra_len = usize::from(read_u16_le(bytes, lh + 28)?);
        let data_start = lh + 30 + lh_name_len + lh_extra_len;
        let comp_len = usize::try_from(comp_size)?;
        let uncomp_len = usize::try_from(uncomp_size)?;
        let payload = bytes
            .get(data_start..data_start + comp_len)
            .ok_or_else(|| Error::Invalid(format!("truncated ZIP payload for `{name}`")))?;

        let decoded = match method {
            0 => payload.to_vec(),
            8 => inflate_raw(payload, uncomp_len)?,
            other => {
                return Err(Error::Invalid(format!(
                    "unsupported ZIP compression method {other} for `{name}` (expected 0=stored or 8=deflate)"
                )));
            }
        };
        if decoded.len() != uncomp_len {
            return Err(Error::Invalid(format!(
                "ZIP entry `{name}` decoded {} bytes, expected {uncomp_len}",
                decoded.len()
            )));
        }
        out.insert(name, decoded);
    }
    Ok(out)
}

fn parse_zip64_extra(
    extra: &[u8],
    uncomp_size: &mut u64,
    comp_size: &mut u64,
    local_hdr_off: &mut u64,
) -> Result<()> {
    let mut off = 0;
    while off + 4 <= extra.len() {
        let header_id = read_u16_le(extra, off)?;
        let field_len = usize::from(read_u16_le(extra, off + 2)?);
        off += 4;
        if header_id == 0x0001 {
            let mut pos = off;
            if *uncomp_size == 0xffff_ffff {
                *uncomp_size = read_u64_le(extra, pos)?;
                pos += 8;
            }
            if *comp_size == 0xffff_ffff {
                *comp_size = read_u64_le(extra, pos)?;
                pos += 8;
            }
            if *local_hdr_off == 0xffff_ffff {
                *local_hdr_off = read_u64_le(extra, pos)?;
            }
            return Ok(());
        }
        off = off.saturating_add(field_len);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// RFC 1951 raw DEFLATE inflater (supports stored, fixed Huffman, dynamic Huffman)
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bit_count: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn ensure(&mut self, n: u8) -> Result<()> {
        while self.bit_count < n {
            let b = *self
                .data
                .get(self.byte_pos)
                .ok_or_else(|| Error::Invalid("unexpected EOF inside DEFLATE stream".into()))?;
            self.byte_pos += 1;
            self.bit_buf |= u32::from(b) << self.bit_count;
            self.bit_count += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, n: u8) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let val = self.bit_buf & ((1u32 << n) - 1);
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    fn align_to_byte(&mut self) {
        let discard = self.bit_count & 7;
        self.bit_buf >>= discard;
        self.bit_count -= discard;
    }

    fn read_aligned_u16(&mut self) -> Result<u16> {
        let lo = self.read_bits(8)?;
        let hi = self.read_bits(8)?;
        Ok((lo | (hi << 8)) as u16)
    }

    fn read_aligned_bytes(&mut self, len: usize, out: &mut Vec<u8>) -> Result<()> {
        let mut remaining = len;
        while remaining > 0 && self.bit_count >= 8 {
            out.push((self.bit_buf & 0xff) as u8);
            self.bit_buf >>= 8;
            self.bit_count -= 8;
            remaining -= 1;
        }
        let slice = self
            .data
            .get(self.byte_pos..self.byte_pos + remaining)
            .ok_or_else(|| Error::Invalid("truncated stored DEFLATE block".into()))?;
        out.extend_from_slice(slice);
        self.byte_pos += remaining;
        Ok(())
    }
}

struct HuffmanTree {
    counts: [u16; 16],
    first_code: [u32; 16],
    first_sym: [usize; 16],
    symbols: Vec<u16>,
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len > 15 {
                return Err(Error::Invalid("invalid Huffman code length > 15".into()));
            }
            if len > 0 {
                counts[usize::from(len)] += 1;
            }
        }
        let mut first_code = [0u32; 16];
        let mut first_sym = [0usize; 16];
        let mut code = 0u32;
        let mut sym_off = 0usize;
        for bits in 1..=15 {
            code <<= 1;
            first_code[bits] = code;
            first_sym[bits] = sym_off;
            let cnt = u32::from(counts[bits]);
            code = code
                .checked_add(cnt)
                .ok_or_else(|| Error::Invalid("invalid Huffman tree".into()))?;
            sym_off += usize::from(counts[bits]);
        }

        let mut symbols = vec![0u16; sym_off];
        let mut next_slot = first_sym;
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let l = usize::from(len);
                symbols[next_slot[l]] = u16::try_from(sym)?;
                next_slot[l] += 1;
            }
        }
        Ok(Self {
            counts,
            first_code,
            first_sym,
            symbols,
        })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16> {
        let mut code = 0u32;
        for bits in 1..=15 {
            code = (code << 1) | reader.read_bits(1)?;
            let cnt = u32::from(self.counts[bits]);
            if cnt > 0 && code >= self.first_code[bits] {
                let diff = code - self.first_code[bits];
                if diff < cnt {
                    return Ok(self.symbols[self.first_sym[bits] + diff as usize]);
                }
            }
        }
        Err(Error::Invalid(
            "invalid Huffman code in DEFLATE stream".into(),
        ))
    }
}

fn inflate_raw(input: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut reader = BitReader::new(input);
    let mut out = Vec::with_capacity(expected_len);

    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;
        match btype {
            0 => {
                reader.align_to_byte();
                let len = reader.read_aligned_u16()?;
                let nlen = reader.read_aligned_u16()?;
                if len != !nlen {
                    return Err(Error::Invalid("corrupt stored DEFLATE block length".into()));
                }
                reader.read_aligned_bytes(usize::from(len), &mut out)?;
            }
            1 | 2 => {
                let (lit_tree, dist_tree) = if btype == 1 {
                    let mut lit_lens = [0u8; 288];
                    lit_lens[..=143].fill(8);
                    lit_lens[144..=255].fill(9);
                    lit_lens[256..=279].fill(7);
                    lit_lens[280..=287].fill(8);
                    let dist_lens = [5u8; 32];
                    (
                        HuffmanTree::from_lengths(&lit_lens)?,
                        HuffmanTree::from_lengths(&dist_lens)?,
                    )
                } else {
                    let hlit = (reader.read_bits(5)? + 257) as usize;
                    let hdist = (reader.read_bits(5)? + 1) as usize;
                    let hclen = (reader.read_bits(4)? + 4) as usize;
                    let mut cl_lens = [0u8; 19];
                    for &idx in &CL_ORDER[..hclen] {
                        cl_lens[idx] = reader.read_bits(3)? as u8;
                    }
                    let cl_tree = HuffmanTree::from_lengths(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut all_lens = Vec::with_capacity(total);
                    while all_lens.len() < total {
                        let sym = cl_tree.decode(&mut reader)?;
                        match sym {
                            0..=15 => all_lens.push(sym as u8),
                            16 => {
                                let prev = *all_lens.last().ok_or_else(|| {
                                    Error::Invalid("DEFLATE repeat code with no previous".into())
                                })?;
                                let repeat = (reader.read_bits(2)? + 3) as usize;
                                all_lens.extend(std::iter::repeat_n(prev, repeat));
                            }
                            17 => {
                                let repeat = (reader.read_bits(3)? + 3) as usize;
                                all_lens.extend(std::iter::repeat_n(0u8, repeat));
                            }
                            18 => {
                                let repeat = (reader.read_bits(7)? + 11) as usize;
                                all_lens.extend(std::iter::repeat_n(0u8, repeat));
                            }
                            _ => {
                                return Err(Error::Invalid(
                                    "invalid DEFLATE code-length symbol".into(),
                                ));
                            }
                        }
                    }
                    if all_lens.len() != total {
                        return Err(Error::Invalid("DEFLATE Huffman table overflow".into()));
                    }
                    (
                        HuffmanTree::from_lengths(&all_lens[..hlit])?,
                        HuffmanTree::from_lengths(&all_lens[hlit..])?,
                    )
                };

                loop {
                    let sym = lit_tree.decode(&mut reader)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let len_idx = usize::from(sym - 257);
                        if len_idx >= LEN_BASE.len() {
                            return Err(Error::Invalid("invalid DEFLATE length symbol".into()));
                        }
                        let length = usize::from(LEN_BASE[len_idx])
                            + reader.read_bits(LEN_EXTRA[len_idx])? as usize;
                        let dist_sym = usize::from(dist_tree.decode(&mut reader)?);
                        if dist_sym >= DIST_BASE.len() {
                            return Err(Error::Invalid("invalid DEFLATE distance symbol".into()));
                        }
                        let dist = usize::from(DIST_BASE[dist_sym])
                            + reader.read_bits(DIST_EXTRA[dist_sym])? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err(Error::Invalid(
                                "DEFLATE back-reference out of range".into(),
                            ));
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => return Err(Error::Invalid("invalid DEFLATE block type 3".into())),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// NumPy .npy (v1.0 / v2.0 / v3.0) parser
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum NpyDtype {
    F32,
    F64,
    I32,
    I64,
    U32,
    U64,
}

impl NpyDtype {
    fn from_descr(descr: &str) -> Result<Self> {
        match descr {
            "<f4" => Ok(Self::F32),
            "<f8" => Ok(Self::F64),
            "<i4" => Ok(Self::I32),
            "<i8" => Ok(Self::I64),
            "<u4" => Ok(Self::U32),
            "<u8" => Ok(Self::U64),
            other => Err(Error::Invalid(format!(
                "unsupported .npy dtype `{other}` (expected little-endian f32/f64/i32/i64/u32/u64)"
            ))),
        }
    }

    fn item_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }

    fn decode_one(self, chunk: &[u8]) -> f64 {
        match self {
            Self::F32 => f64::from(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])),
            Self::F64 => f64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]),
            Self::I32 => f64::from(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])),
            Self::I64 => i64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]) as f64,
            Self::U32 => f64::from(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])),
            Self::U64 => u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]) as f64,
        }
    }
}

pub fn parse_npy(bytes: &[u8]) -> Result<NpyArray> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(Error::Invalid("invalid .npy magic header".into()));
    }
    let major = bytes[6];
    let (header_len, data_start) = match major {
        1 => {
            let hlen = usize::from(read_u16_le(bytes, 8)?);
            (hlen, 10 + hlen)
        }
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(Error::Invalid("truncated .npy v2/v3 header".into()));
            }
            let hlen = usize::try_from(read_u32_le(bytes, 8)?)?;
            (hlen, 12 + hlen)
        }
        other => {
            return Err(Error::Invalid(format!("unsupported .npy version {other}")));
        }
    };
    let header_bytes = bytes
        .get(data_start - header_len..data_start)
        .ok_or_else(|| Error::Invalid("truncated .npy header dictionary".into()))?;
    let header = std::str::from_utf8(header_bytes)
        .map_err(|_| Error::Invalid("non-UTF-8 .npy header".into()))?;

    let descr = extract_quoted_field(header, "descr")?;
    let dtype = NpyDtype::from_descr(&descr)?;
    let fortran = extract_bool_field(header, "fortran_order")?;
    let shape = extract_shape_field(header)?;
    if fortran && shape.len() > 1 {
        return Err(Error::Invalid(
            "Fortran-ordered multi-dimensional .npy arrays are not supported; save C-contiguous"
                .into(),
        ));
    }

    let num_elems = shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| Error::Invalid(".npy shape overflow".into()))
    })?;
    let item_bytes = dtype.item_bytes();
    let expected_bytes = num_elems
        .checked_mul(item_bytes)
        .ok_or_else(|| Error::Invalid(".npy byte-size overflow".into()))?;
    let payload = bytes
        .get(data_start..data_start + expected_bytes)
        .ok_or_else(|| {
            Error::Invalid(format!(
                "truncated .npy data payload: expected {expected_bytes} bytes"
            ))
        })?;

    let mut data = Vec::with_capacity(num_elems);
    for chunk in payload.chunks_exact(item_bytes) {
        data.push(dtype.decode_one(chunk));
    }
    Ok(NpyArray { shape, data })
}

fn find_key_value<'a>(header: &'a str, key: &str) -> Result<&'a str> {
    let single = format!("'{key}'");
    let double = format!("\"{key}\"");
    let idx = header
        .find(&single)
        .or_else(|| header.find(&double))
        .ok_or_else(|| Error::Invalid(format!(".npy header missing key `{key}`")))?;
    let after_key = &header[idx + key.len() + 2..];
    let colon = after_key
        .find(':')
        .ok_or_else(|| Error::Invalid(format!(".npy header malformed after `{key}`")))?;
    Ok(after_key[colon + 1..].trim_start())
}

fn extract_quoted_field(header: &str, key: &str) -> Result<String> {
    let val = find_key_value(header, key)?;
    let quote = val
        .chars()
        .next()
        .filter(|&c| c == '\'' || c == '"')
        .ok_or_else(|| Error::Invalid(format!(".npy `{key}` must be a quoted string")))?;
    let rest = &val[1..];
    let end = rest
        .find(quote)
        .ok_or_else(|| Error::Invalid(format!("unterminated .npy `{key}` string")))?;
    Ok(rest[..end].to_owned())
}

fn extract_bool_field(header: &str, key: &str) -> Result<bool> {
    let val = find_key_value(header, key)?;
    if val.starts_with("True") {
        Ok(true)
    } else if val.starts_with("False") {
        Ok(false)
    } else {
        Err(Error::Invalid(format!(".npy `{key}` must be True/False")))
    }
}

fn extract_shape_field(header: &str) -> Result<Vec<usize>> {
    let val = find_key_value(header, "shape")?;
    let rest = val
        .strip_prefix('(')
        .ok_or_else(|| Error::Invalid(".npy `shape` must be a tuple".into()))?;
    let end = rest
        .find(')')
        .ok_or_else(|| Error::Invalid("unterminated .npy `shape` tuple".into()))?;
    let inner = rest[..end].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|tok| {
            tok.parse::<usize>()
                .map_err(|_| Error::Invalid(format!("invalid .npy shape dimension `{tok}`")))
        })
        .collect()
}

/// Writes an uncompressed `.npz` archive (ZIP_STORED) containing `qpos` (`<f4`, 50 Hz `wxyz`) and
/// `fps` (`<f4`, scalar `50.0`). Handy for unit tests and Rust-side fixtures.
#[cfg(test)]
pub(crate) fn encode_test_npz(qpos: &[Vec<f64>], fps: Option<f32>) -> Vec<u8> {
    let mut entries: Vec<(&str, Vec<u8>)> = Vec::new();
    let rows = qpos.len();
    let cols = qpos.first().map_or(0, Vec::len);
    let mut flat = Vec::with_capacity(rows * cols);
    for r in qpos {
        for &v in r {
            flat.push(v as f32);
        }
    }
    entries.push(("qpos.npy", encode_npy_f32(&flat, &[rows, cols])));
    if let Some(f) = fps {
        entries.push(("fps.npy", encode_npy_f32(&[f], &[])));
    }
    encode_zip_stored(&entries)
}

#[cfg(test)]
fn encode_npy_f32(data: &[f32], shape: &[usize]) -> Vec<u8> {
    let shape_str = match shape {
        [] => "()".to_owned(),
        [a] => format!("({a},)"),
        [a, b] => format!("({a}, {b})"),
        many => {
            let parts: Vec<String> = many.iter().map(ToString::to_string).collect();
            format!("({},)", parts.join(", "))
        }
    };
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
    let preamble = 10usize;
    let pad = (64 - (preamble + header.len() + 1) % 64) % 64;
    header.extend(std::iter::repeat_n(' ', pad));
    header.push('\n');

    let mut out = Vec::with_capacity(preamble + header.len() + data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(test)]
fn encode_zip_stored(entries: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, payload) in entries {
        let local_off = out.len() as u32;
        let name_b = name.as_bytes();
        let len = payload.len() as u32;
        // Local file header
        out.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // method=0 (stored)
        out.extend_from_slice(&0u16.to_le_bytes()); // time
        out.extend_from_slice(&0u16.to_le_bytes()); // date
        out.extend_from_slice(&0u32.to_le_bytes()); // crc32 (unused by reader)
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_b);
        out.extend_from_slice(payload);

        // Central directory header
        central.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&local_off.to_le_bytes());
        central.extend_from_slice(name_b);
    }
    let cd_off = out.len() as u32;
    let cd_size = central.len() as u32;
    out.extend_from_slice(&central);

    // EOCD
    out.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn loads_uncompressed_50hz_wxyz_npz_and_rejects_wrong_fps() -> Result<()> {
        let qpos = vec![
            vec![0.0, 0.1, 0.78, 1.0, 0.0, 0.0, 0.0, 0.25, -0.5],
            vec![0.02, 0.1, 0.78, 0.999, 0.0, 0.0447, 0.0, 0.30, -0.45],
        ];
        let bytes = encode_test_npz(&qpos, Some(50.0));
        let parsed = load_npz_motion(&bytes, 9)?;
        assert_eq!(parsed.len(), 2);
        assert!((parsed[0][2] - 0.78).abs() < 1e-6);
        assert!((parsed[1][7] - 0.30).abs() < 1e-6);

        // 30 Hz npz must be rejected fast.
        let bad_fps = encode_test_npz(&qpos, Some(30.0));
        assert!(load_npz_motion(&bad_fps, 9).is_err());

        // Shape mismatch must fail.
        assert!(load_npz_motion(&bytes, 10).is_err());

        // Missing fps (like any4hdmi native 50 Hz npz) is accepted cleanly.
        let no_fps = encode_test_npz(&qpos, None);
        assert_eq!(load_npz_motion(&no_fps, 9)?.len(), 2);
        Ok(())
    }

    #[test]
    fn loads_deflate_compressed_npz_written_by_python_zipfile() -> Result<()> {
        let tmp = std::env::temp_dir().join(format!(
            "surprise_mimic_deflate_test_{}.npz",
            std::process::id()
        ));
        let script = r#"
import struct, sys, zipfile
path = sys.argv[1]
def make_npy_f32(vals, shape):
    s = "()" if not shape else (f"({shape[0]},)" if len(shape)==1 else f"({shape[0]}, {shape[1]})")
    hdr = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {s}, }}"
    pad = (64 - (10 + len(hdr) + 1) % 64) % 64
    hdr = (hdr + " " * pad + "\n").encode("ascii")
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr + struct.pack(f"<{len(vals)}f", *vals)
rows = 60
cols = 9
vals = []
for i in range(rows):
    vals.extend([i*0.01, -0.02, 0.78, 1.0, 0.0, 0.0, 0.0, 0.1*(i%5), -0.2])
with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("qpos.npy", make_npy_f32(vals, (rows, cols)))
    zf.writestr("fps.npy", make_npy_f32([50.0], ()))
"#;
        let status = Command::new("python3")
            .args(["-c", script, tmp.to_str().unwrap()])
            .status()?;
        assert!(status.success(), "python3 test npz writer failed");
        let bytes = std::fs::read(&tmp)?;
        let _ = std::fs::remove_file(&tmp);

        let parsed = load_npz_motion(&bytes, 9)?;
        assert_eq!(parsed.len(), 60);
        assert!((parsed[35][0] - 0.35).abs() < 1e-5);
        assert!((parsed[35][7] - 0.0).abs() < 1e-5);
        assert!((parsed[36][7] - 0.1).abs() < 1e-5);
        Ok(())
    }
}
