// SPDX-License-Identifier: LGPL-2.1
// Copyright 2024 Daniel Vogelbacher <daniel@chaospixel.com>

// Originally written by LibRaw LLC
// Copyright (C) 2022-2024 Alex Tutubalin, LibRaw LLC
// Ported from C++ to Rust by Daniel Vogelbacher

use itertools::Itertools;
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};

use crate::{
  alloc_image_ok,
  bits::{Endian, clamp},
  decoders::{Result, rw2::PanasonicTag},
  formats::tiff::IFD,
  imgop::{Dim2, Point, Rect},
  pixarray::{PixU16, RectRowsMut, partition_rect_rows_mut, validate_rect_partition},
  pumps::{BitPump, BitPumpReverseBitsMSB, ByteStream},
  rawsource::RawSource,
};

/// Defines the offsets for the start of a strip.
#[derive(Clone, Debug)]
struct StripLineOffset {
  cols: u16,
  rows: u16,
}

#[derive(Clone, Debug)]
struct CF2Params {
  /// Unknown value, it's labeled as strip_height but don't match any height
  #[allow(dead_code)]
  strip_height: u32,

  /// Unknown value, it's labeled as strip_width but don't match any width
  #[allow(dead_code)]
  strip_width: u32,

  /// Gamma point and slope value.
  gamma_point: Vec<u32>,
  gamma_slope: Vec<u32>,

  /// Max data value
  gamma_clip_val: u16,

  /// Initial values (base) for huffman coding
  huf_init_val0: u16,

  /// Initial values (base) for huffman coding
  huf_init_val1: u16,

  /// Initial values (base) for huffman coding
  huf_init_val2: u16,

  /// Initial values (base) for huffman coding
  huf_init_val3: u16,

  /// Stored huffman table, usually 17 entries
  ///
  /// This is a pair of (bitcnt, symbol).
  ///
  /// Example table:
  /// 0000000     10   1022     11   2046      8    254      9    510
  /// 0000020      7    126      4     14      4     12      3      4
  /// 0000040      3      2      2      0      3      3      3      5
  /// 0000060      4     13      5     30      6     62     12   4094
  /// 0000100     12   4095
  /// 0000104
  huf_table: Vec<(u16, u16)>,

  /// Shift down (0 in all samples...)
  huf_shift_down: Vec<u16>,

  /// Number of H strips
  num_of_strips_h: u16,

  /// Number of V strips
  num_of_strips_v: u16,

  /// Offset to bitstream
  strip_byte_offsets: Vec<u32>,

  /// Starting column offset in a output line
  strip_line_offsets: Vec<StripLineOffset>,

  /// Size in bits of compressed bitstream
  strip_data_size: Vec<u32>,

  /// Strip widths in pixels
  strip_widths: Vec<u16>,

  /// Strip heights in pixels
  strip_heights: Vec<u16>,
}

impl CF2Params {
  fn new(ifd: &IFD) -> Result<Self> {
    let strip_height = fetch_tiff_tag!(ifd, PanasonicTag::CF2StripHeight).force_u32(0);
    let gamma_point = {
      let mut bs = ByteStream::new(fetch_tiff_tag!(ifd, PanasonicTag::CF2Unknown1).get_data(), Endian::Little);
      let count = bs.get_u16();
      (0..count).map(|_| bs.get_u32()).collect()
    };
    let gamma_slope = {
      let mut bs = ByteStream::new(fetch_tiff_tag!(ifd, PanasonicTag::CF2Unknown2).get_data(), Endian::Little);
      let count = bs.get_u16();
      (0..count).map(|_| bs.get_u32()).collect()
    };
    let gamma_clip_val = fetch_tiff_tag!(ifd, PanasonicTag::CF2ClipVal).force_u16(0);
    let huf_init_val0 = fetch_tiff_tag!(ifd, PanasonicTag::CF2HufInitVal0).force_u16(0);
    let huf_init_val1 = fetch_tiff_tag!(ifd, PanasonicTag::CF2HufInitVal1).force_u16(0);
    let huf_init_val2 = fetch_tiff_tag!(ifd, PanasonicTag::CF2HufInitVal2).force_u16(0);
    let huf_init_val3 = fetch_tiff_tag!(ifd, PanasonicTag::CF2HufInitVal3).force_u16(0);
    let huf_table = {
      let mut bs = ByteStream::new(fetch_tiff_tag!(ifd, PanasonicTag::CF2HufTable).get_data(), Endian::Little);
      let count = bs.get_u16();
      (0..count).map(|_| (bs.get_u16(), bs.get_u16())).collect()
    };
    let huf_shift_down = {
      let mut bs = ByteStream::new(fetch_tiff_tag!(ifd, PanasonicTag::CF2HufShiftDown).get_data(), Endian::Little);
      let count = bs.get_u16();
      (0..count).map(|_| bs.get_u16()).collect()
    };
    let num_of_strips_h = fetch_tiff_tag!(ifd, PanasonicTag::CF2NumberOfStripsH).force_u16(0);
    let num_of_strips_v = fetch_tiff_tag!(ifd, PanasonicTag::CF2NumberOfStripsV).force_u16(0);
    let strip_byte_offsets = {
      let mut bs = ByteStream::new(fetch_tiff_tag!(ifd, PanasonicTag::CF2StripByteOffsets).get_data(), Endian::Little);
      let count = bs.get_u16();
      (0..count).map(|_| bs.get_u32()).collect()
    };
    let strip_line_offsets = {
      let mut bs = ByteStream::new(fetch_tiff_tag!(ifd, PanasonicTag::CF2StripLineOffsets).get_data(), Endian::Little);
      let count = bs.get_u16();
      (0..count)
        .map(|_| StripLineOffset {
          cols: bs.get_u16(),
          rows: bs.get_u16(),
        })
        .collect()
    };
    let strip_data_size = {
      let mut bs = ByteStream::new(fetch_tiff_tag!(ifd, PanasonicTag::CF2StripDataSize).get_data(), Endian::Little);
      let count = bs.get_u16();
      (0..count).map(|_| bs.get_u32()).collect()
    };
    let strip_widths = {
      let mut bs = ByteStream::new(fetch_tiff_tag!(ifd, PanasonicTag::CF2StripWidths).get_data(), Endian::Little);
      let count = bs.get_u16();
      (0..count).map(|_| bs.get_u16()).collect()
    };
    let strip_heights = {
      let mut bs = ByteStream::new(fetch_tiff_tag!(ifd, PanasonicTag::CF2StripHeights).get_data(), Endian::Little);
      let count = bs.get_u16();
      (0..count).map(|_| bs.get_u16()).collect()
    };
    let strip_width = fetch_tiff_tag!(ifd, PanasonicTag::CF2StripWidth).force_u32(0);

    Ok(Self {
      strip_height,
      gamma_point,
      gamma_slope,
      gamma_clip_val,
      huf_init_val0,
      huf_init_val1,
      huf_init_val2,
      huf_init_val3,
      huf_table,
      huf_shift_down,
      num_of_strips_h,
      num_of_strips_v,
      strip_byte_offsets,
      strip_line_offsets,
      strip_data_size,
      strip_widths,
      strip_heights,
      strip_width,
    })
  }
}

#[derive(Clone, Debug, Default)]
struct HuffmanSymbol {
  /// Length of the symbol in bits
  bitcnt: u8,
  /// Actual Huffman symbol, right-padded with 0 bits
  symbol: u16,
  /// Pre-calculated bitmask, actually (-1) << (16-bits)
  mask: u16,
}

#[derive(Clone, Debug, Default)]
struct HuffmanDecoder {
  #[allow(dead_code)]
  huff_symbols: [HuffmanSymbol; 17],

  /// Lookup cache for all possible u16 values.
  /// If a 16 bit input value is invalid (the symbol is undefined), the
  /// value is None, otherwise it's (bitcnt, ssss)
  cache: Vec<Option<(u8, u8)>>,
}

impl HuffmanDecoder {
  fn new(symlens: impl Iterator<Item = u8>, mut symbols: impl Iterator<Item = u16>) -> Self {
    let mut huff_symbols: [HuffmanSymbol; 17] = Default::default();
    for (i, symlen) in symlens.enumerate() {
      let symbol = symbols.next().expect("symbol iterator is shorter than symlens iterator");
      let bitmask = 0xFFFFu16 >> (16 - symlen);
      debug_assert_eq!(symbol, symbol & bitmask);
      // Left-align symbol and mask
      huff_symbols[i] = HuffmanSymbol {
        bitcnt: symlen,
        symbol: (symbol) << (16 - symlen),
        mask: 0xFFFF << (16 - symlen),
      };
    }

    // Generate lookup cache for all possible 16 bit input values.
    let cache = (0..=0xFFFFu16)
      .map(|x| Self::slow_lookup(&huff_symbols, x).map(|ssss| (huff_symbols[ssss as usize].bitcnt, ssss)))
      .collect_vec();
    Self { huff_symbols, cache }
  }

  /// Slow lookup into Huffman symbol table
  fn slow_lookup(huff_symbols: &[HuffmanSymbol; 17], bits: u16) -> Option<u8> {
    for i in 0..17 {
      if (bits & huff_symbols[i].mask) == huff_symbols[i].symbol {
        return Some(i as u8);
      }
    }
    None
  }

  /// Extract Huffman symbol from bitstream pump and
  /// return index into symbol table.
  fn get_next(&self, pump: &mut dyn BitPump) -> u8 {
    let next_bits = pump.peek_bits(16);
    debug_assert_eq!(self.cache.len(), u16::MAX as usize + 1);
    if let Some((bits, ssss)) = unsafe { *self.cache.get_unchecked(next_bits as usize) } {
      pump.consume_bits(bits as u32);
      ssss
    } else {
      panic!("Input value {:016b} starts not with a valid huffman symbol", next_bits);
    }
  }
}

/// Immutable decode tables shared by every strip in one image.
struct DecodeTables {
  huffdec: HuffmanDecoder,
  gamma_table: Option<Vec<u16>>,
}

impl DecodeTables {
  fn new(params: &CF2Params) -> Self {
    Self {
      huffdec: HuffmanDecoder::new(
        params.huf_table.iter().map(|(bits, _symbol)| *bits as u8),
        params.huf_table.iter().map(|(_bits, symbol)| *symbol),
      ),
      gamma_table: make_gammatable(params),
    }
  }
}

/// Per-strip predictor state.
struct State<'a> {
  tables: &'a DecodeTables,
  datamax: i32,
  line_base: CoeffBase,
  current_base: CoeffBase,
}

impl<'a> State<'a> {
  fn new(params: &CF2Params, tables: &'a DecodeTables) -> Self {
    let initial = [params.huf_init_val0, params.huf_init_val1, params.huf_init_val2, params.huf_init_val3];

    let line_base = CoeffBase::new([initial[0], initial[1], initial[2], initial[3]]);
    let current_base = line_base;

    Self {
      tables,
      datamax: params.gamma_clip_val as i32,
      line_base,
      current_base,
    }
  }
}

#[derive(Clone, Copy, Debug)]
struct CoeffBase {
  coeff: [u16; 4],
}

impl CoeffBase {
  pub fn new(coeff: [u16; 4]) -> Self {
    Self { coeff }
  }

  pub fn update(&mut self, line: &[u16]) {
    self.coeff = [line[0], line[1], line[2], line[3]];
  }
}

fn calc_gamma(params: &CF2Params, idx: u32) -> u16 {
  let gamma_base = 0;
  let gamma_points = &params.gamma_point; // [65536, 65536, 65536, 65536, 65536, 65536]
  let gamma_slopes = &params.gamma_slope; // 0
  let clipping = params.gamma_clip_val;

  let mut x = {
    let mut tmp: u32 = idx | 0xFFFF0000;
    if (idx & 0x10000) == 0 {
      tmp = idx & 0x1FFFF;
    }
    u32::min(gamma_base + tmp, 0xFFFF)
  };

  let mut idx = 0;
  if (x & 0x80000000) != 0 {
    x = 0;
  }

  if x >= (0xFFFF & gamma_slopes[1]) {
    idx = 1;
    if x >= (0xFFFF & gamma_slopes[2]) {
      idx = 2;
      if x >= (0xFFFF & gamma_slopes[3]) {
        idx = 3;
        if x >= (0xFFFF & gamma_slopes[4]) {
          idx = (((x as u64 | 0x5_00000000u64) - (0xFFFF & gamma_slopes[5]) as u64) >> 32) as usize;
        }
      }
    }
  }

  let point = gamma_points[idx];
  let slope = gamma_slopes[idx];
  let mut tmp: u32 = x - (slope & 0xFFFF);
  let result: u16;

  if (point & 0x1F) == 31 {
    result = if idx == 5 { 0xFFFF } else { (gamma_slopes[idx + 1] >> 16) & 0xFFFF } as u16;
    return u16::min(result, clipping);
  }
  if (point & 0x10) == 0 {
    if (point & 0x1F) == 15 {
      let result = ((slope >> 16) & 0xFFFF) as u16;
      return u16::min(result, clipping);
    } else if (point & 0x1F) != 0 {
      tmp = (tmp + (1 << ((point & 0x1F) - 1))) >> (point & 0x1F);
    }
  } else {
    tmp <<= point & 0xF;
  }

  result = (tmp + ((slope >> 16) & 0xFFFF)) as u16;
  u16::min(result, clipping)
}

fn make_gammatable(params: &CF2Params) -> Option<Vec<u16>> {
  const LINEAR_POINTS: [u32; 6] = [65536; 6];
  const LINEAR_SLOPES: [u32; 6] = [0; 6];

  if params.gamma_point == LINEAR_POINTS && params.gamma_slope == LINEAR_SLOPES {
    None
  } else {
    let mut table = vec![0; 0x10000];
    let mut _linear = true;
    for idx in 0..0x10000 {
      table[idx] = calc_gamma(params, idx as u32);
      _linear = _linear && table[idx] == idx as u16;
    }
    Some(table)
  }
}

fn panasonic_v8_rectangles(params: &CF2Params, width: usize, height: usize) -> Result<Vec<Rect>> {
  let strips_horizontal = usize::from(params.num_of_strips_h);
  let strips_vertical = usize::from(params.num_of_strips_v);
  if strips_horizontal == 0 || strips_vertical == 0 {
    return Err("Panasonic V8 strip grid must be non-empty".into());
  }
  let Some(strip_count) = strips_horizontal.checked_mul(strips_vertical) else {
    return Err("Panasonic V8 strip count overflows".into());
  };
  let Some(image_len) = width.checked_mul(height) else {
    return Err("Panasonic V8 image dimensions overflow".into());
  };
  if width == 0 || height == 0 || strip_count > image_len / 4 {
    return Err("Panasonic V8 strip count cannot fit the image".into());
  }
  if [
    params.strip_byte_offsets.len(),
    params.strip_line_offsets.len(),
    params.strip_data_size.len(),
    params.strip_widths.len(),
    params.strip_heights.len(),
  ]
  .into_iter()
  .any(|count| count != strip_count)
  {
    return Err("Panasonic V8 strip metadata has inconsistent cardinality".into());
  }
  if params.gamma_point.len() < 6 || params.gamma_slope.len() < 6 {
    return Err("Panasonic V8 gamma tables are truncated".into());
  }
  if params.huf_table.len() != 17 || params.huf_shift_down.len() < 17 {
    return Err("Panasonic V8 Huffman metadata has invalid cardinality".into());
  }
  if params.huf_shift_down.iter().take(17).any(|value| value & 0x00ff != 0) {
    return Err("Panasonic V8 shifted Huffman samples are unsupported".into());
  }
  for (bit_count, symbol) in params.huf_table.iter().copied() {
    if !(1..=16).contains(&bit_count) {
      return Err("Panasonic V8 Huffman code length is invalid".into());
    }
    let max_symbol = if bit_count == 16 { u16::MAX } else { (1_u16 << bit_count) - 1 };
    if symbol > max_symbol {
      return Err("Panasonic V8 Huffman symbol exceeds its code length".into());
    }
  }
  for (left_index, (left_bits, left_symbol)) in params.huf_table.iter().copied().enumerate() {
    for (right_bits, right_symbol) in params.huf_table.iter().copied().skip(left_index + 1) {
      let (short_bits, short_symbol, long_bits, long_symbol) = if left_bits <= right_bits {
        (left_bits, left_symbol, right_bits, right_symbol)
      } else {
        (right_bits, right_symbol, left_bits, left_symbol)
      };
      if short_symbol == long_symbol >> (long_bits - short_bits) {
        return Err("Panasonic V8 Huffman codes are not prefix-free".into());
      }
    }
  }

  params
    .strip_line_offsets
    .iter()
    .zip(&params.strip_widths)
    .zip(&params.strip_heights)
    .map(|((offset, strip_width), strip_height)| {
      let strip_width = usize::from(*strip_width);
      let strip_height = usize::from(*strip_height);
      if strip_width == 0 || strip_height == 0 || !strip_width.is_multiple_of(2) || !strip_height.is_multiple_of(2) {
        return Err("Panasonic V8 strip dimensions must be non-zero and even".into());
      }
      Ok(Rect::new(
        Point::new(usize::from(offset.cols), usize::from(offset.rows)),
        Dim2::new(strip_width, strip_height),
      ))
    })
    .collect()
}

/// Decode Panasonic V8 bitstreams
pub(crate) fn decode_panasonic_v8(rawfile: &RawSource, width: usize, height: usize, _bps: u32, ifd: &IFD, dummy: bool) -> Result<PixU16> {
  // Preserve the decoder-wide dummy fast path: it deliberately avoids parsing
  // format metadata and leaves pixels uninitialized for dimension probing.
  if dummy {
    return Ok(PixU16::new_uninit(width, height));
  }

  let params = CF2Params::new(ifd)?;
  log::debug!("pana8: params: {:?}", params);
  let rectangles = panasonic_v8_rectangles(&params, width, height)?;
  validate_rect_partition(width, height, &rectangles).map_err(|error| format!("Panasonic V8 strip rectangles do not partition the image: {error:?}"))?;
  let mut out = alloc_image_ok!(width, height, false);
  let outputs = partition_rect_rows_mut(out.pixels_mut(), width, height, &rectangles)
    .map_err(|error| format!("Panasonic V8 strip rectangles do not partition the image: {error:?}"))?;

  let total_strip_count = rectangles.len();
  let mut bitstreams = Vec::with_capacity(total_strip_count);
  for strip_id in 0..total_strip_count {
    bitstreams.push(rawfile.subview(params.strip_byte_offsets[strip_id] as u64, (params.strip_data_size[strip_id] as u64 + 7) / 8)?);
  }
  let tables = DecodeTables::new(&params);

  outputs.into_par_iter().enumerate().for_each(|(strip_id, mut output)| {
    let buf = bitstreams[strip_id];
    decode_strip(buf, &params, &tables, strip_id, &mut output);
  });
  Ok(out)
}

/// Decode a single strip
fn decode_strip(buf: &[u8], params: &CF2Params, tables: &DecodeTables, strip_id: usize, out: &mut RectRowsMut<'_, u16>) {
  let mut pump = BitPumpReverseBitsMSB::new(buf);
  let width = params.strip_widths[strip_id] as usize;
  let height = params.strip_heights[strip_id] as usize;
  debug_assert_eq!((out.width(), out.height()), (width, height));
  let halfheight = height >> 1;
  let halfwidth = width >> 1;
  let doublewidth = halfwidth * 4;
  let mut linebuf = vec![0_u16; doublewidth];

  // for (i, item) in params.huf_table.iter().enumerate() {
  //   let fmt = format!("{:#032b}", item.1);
  //   log::debug!("Pana8 huf_table {i}: {} (bits: {})", fmt.split_at((32 - item.0) as usize).1, item.0);
  //   //log::debug!("Pana8: huf_table {:02}: {}, {}", i, item.0, item.1);
  // }

  let mut state = State::new(params, tables);

  // Data is encoded in RGRGRG..GBGBGB in a single line (like LJPEG92 4-7 predictors)
  for curr_row in 0..halfheight {
    state.current_base = state.line_base;
    for col in 0..doublewidth {
      // Calculate index
      let ssss = state.tables.huffdec.get_next(&mut pump);

      // Shiftdown seems to be the count of bits shifted to right during encoding.
      // It's 0 for all existing samples so far, highly interested in samples that has
      let shift_down: u8 = (params.huf_shift_down[ssss as usize] & 0x1F) as u8;
      assert_eq!(shift_down, 0, "CF2HufShiftDown samples required");

      // Calculate total required bits to read from bitstream.
      let req_bits: u32 = ssss.saturating_sub(shift_down as u8) as u32;
      let delta1: i32 = if req_bits == 0 {
        0
      } else {
        debug_assert_ne!(req_bits, 0);
        let rawbits: u32 = pump.get_bits(req_bits as u32); // Get additional bits
        let sign = rawbits >> (req_bits - 1); // Get leading sign bit
        let val = (rawbits << (params.huf_shift_down[ssss as usize] & 0xFF)) as i32;

        if sign == 1 {
          val
        } else if ssss > 0 {
          if shift_down != 0 { val + (-1 << ssss) } else { val + (-1 << ssss) + 1 }
        } else {
          0
        }
      };

      let delta2 = if shift_down != 0 { 1 << (shift_down - 1) } else { 0 };
      let delta = delta1 + delta2;

      // For each col iteration, we write to ONE pixel of of 4-pixel group.
      let destpixel = &mut linebuf[col & !0x3..];

      if col & 3 == 2 {
        let val = state.current_base.coeff[1] as i32 + delta;
        destpixel[1] = clamp(val, 0, state.datamax) as u16;
      } else if col & 3 == 1 {
        let val = state.current_base.coeff[2] as i32 + delta;
        destpixel[2] = clamp(val, 0, state.datamax) as u16;
      } else if col & 3 != 0 {
        let val = state.current_base.coeff[3] as i32 + delta;
        destpixel[3] = clamp(val, 0, state.datamax) as u16;
      } else {
        let val = state.current_base.coeff[0] as i32 + delta;
        destpixel[0] = clamp(val, 0, state.datamax) as u16;
      }

      if col & 3 == 3 {
        state.current_base.update(destpixel);
      }
      if col == 3 {
        // base for next line (col == 3 -> first 4 pixels are complete in current row)
        state.line_base.update(&linebuf);
      }
    }

    // Copy line buffer into output image.
    // Line buffer contains two rows packed into one row with double width.
    assert_eq!(linebuf.len(), 2 * width);
    for col in (0..width).step_by(2) {
      let dest_row = curr_row * 2;
      if let Some(gamma_table) = &state.tables.gamma_table {
        debug_assert!(!gamma_table.is_empty());
        *out.at_mut(dest_row + 0, col + 0) = gamma_table[linebuf[2 * col + 0] as usize];
        *out.at_mut(dest_row + 0, col + 1) = gamma_table[linebuf[2 * col + 1] as usize];
        *out.at_mut(dest_row + 1, col + 0) = gamma_table[linebuf[2 * col + 2] as usize];
        *out.at_mut(dest_row + 1, col + 1) = gamma_table[linebuf[2 * col + 3] as usize];
      } else {
        *out.at_mut(dest_row + 0, col + 0) = linebuf[2 * col + 0];
        *out.at_mut(dest_row + 0, col + 1) = linebuf[2 * col + 1];
        *out.at_mut(dest_row + 1, col + 0) = linebuf[2 * col + 2];
        *out.at_mut(dest_row + 1, col + 1) = linebuf[2 * col + 3];
      }
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn layout_params(offsets: &[(u16, u16)], widths: &[u16], heights: &[u16], strips_horizontal: u16, strips_vertical: u16) -> CF2Params {
    let strip_count = offsets.len();
    CF2Params {
      strip_height: 0,
      strip_width: 0,
      gamma_point: vec![65_536; 6],
      gamma_slope: vec![0; 6],
      gamma_clip_val: u16::MAX,
      huf_init_val0: 0,
      huf_init_val1: 0,
      huf_init_val2: 0,
      huf_init_val3: 0,
      huf_table: (0..17).map(|symbol| (5, symbol)).collect(),
      huf_shift_down: vec![0; 17],
      num_of_strips_h: strips_horizontal,
      num_of_strips_v: strips_vertical,
      strip_byte_offsets: vec![0; strip_count],
      strip_line_offsets: offsets.iter().map(|(cols, rows)| StripLineOffset { cols: *cols, rows: *rows }).collect(),
      strip_data_size: vec![8; strip_count],
      strip_widths: widths.to_vec(),
      strip_heights: heights.to_vec(),
    }
  }

  #[test]
  fn panasonic_v8_layout_maps_a_complete_grid_in_original_strip_order() {
    let params = layout_params(&[(4, 0), (0, 2), (0, 0), (4, 2)], &[4; 4], &[2; 4], 2, 2);
    let rectangles = panasonic_v8_rectangles(&params, 8, 4).unwrap();
    assert_eq!(rectangles[0], Rect::new(Point::new(4, 0), Dim2::new(4, 2)));
    assert_eq!(rectangles[1], Rect::new(Point::new(0, 2), Dim2::new(4, 2)));

    let mut pixels = vec![0_u16; 32];
    let partitions = partition_rect_rows_mut(&mut pixels, 8, 4, &rectangles).unwrap();
    assert_eq!(
      partitions.iter().map(|partition| (partition.width(), partition.height())).collect_vec(),
      vec![(4, 2); 4]
    );
  }

  #[test]
  fn panasonic_v8_layout_rejects_bad_counts_and_dimensions() {
    let valid = layout_params(&[(0, 0), (4, 0)], &[4, 4], &[2, 2], 2, 1);

    let mut zero_divisor = valid.clone();
    zero_divisor.num_of_strips_v = 0;
    assert!(panasonic_v8_rectangles(&zero_divisor, 8, 2).is_err());

    let mut wrong_cardinality = valid.clone();
    wrong_cardinality.strip_data_size.pop();
    assert!(panasonic_v8_rectangles(&wrong_cardinality, 8, 2).is_err());

    let odd_width = layout_params(&[(0, 0), (3, 0)], &[3, 3], &[2, 2], 2, 1);
    assert!(panasonic_v8_rectangles(&odd_width, 6, 2).is_err());

    let odd_height = layout_params(&[(0, 0)], &[4], &[3], 1, 1);
    assert!(panasonic_v8_rectangles(&odd_height, 4, 3).is_err());

    let mut short_gamma = valid.clone();
    short_gamma.gamma_slope.truncate(5);
    assert!(panasonic_v8_rectangles(&short_gamma, 8, 2).is_err());

    let mut short_huffman = valid.clone();
    short_huffman.huf_shift_down.truncate(16);
    assert!(panasonic_v8_rectangles(&short_huffman, 8, 2).is_err());

    let mut invalid_huffman_code = valid;
    invalid_huffman_code.huf_table[0] = (1, 2);
    assert!(panasonic_v8_rectangles(&invalid_huffman_code, 8, 2).is_err());
  }

  #[test]
  fn panasonic_v8_layout_rejects_shifted_and_ambiguous_huffman_codes() {
    let valid = layout_params(&[(0, 0), (4, 0)], &[4, 4], &[2, 2], 2, 1);

    let mut unsupported_shift = valid.clone();
    unsupported_shift.huf_shift_down[0] = 0x20;
    assert!(panasonic_v8_rectangles(&unsupported_shift, 8, 2).is_err());

    let mut duplicate_code = valid.clone();
    duplicate_code.huf_table[1] = duplicate_code.huf_table[0];
    assert!(panasonic_v8_rectangles(&duplicate_code, 8, 2).is_err());

    let mut prefix_conflict = valid;
    prefix_conflict.huf_table[0] = (1, 0);
    assert!(panasonic_v8_rectangles(&prefix_conflict, 8, 2).is_err());
  }

  #[test]
  fn panasonic_v8_layout_cannot_create_overlapping_gapped_or_out_of_bounds_partitions() {
    for (params, width) in [
      (layout_params(&[(0, 0), (2, 0)], &[4, 4], &[2, 2], 2, 1), 8),
      (layout_params(&[(0, 0), (4, 0)], &[2, 2], &[2, 2], 2, 1), 6),
      (layout_params(&[(0, 0), (6, 0)], &[4, 4], &[2, 2], 2, 1), 8),
    ] {
      let rectangles = panasonic_v8_rectangles(&params, width, 2).unwrap();
      let mut pixels = vec![0_u16; width * 2];
      assert!(partition_rect_rows_mut(&mut pixels, width, 2, &rectangles).is_err());
    }
  }

  fn decode_table_fingerprint(tables: &DecodeTables) -> u64 {
    let mut fingerprint = 0xcbf2_9ce4_8422_2325_u64;
    for value in tables.gamma_table.as_ref().unwrap() {
      for byte in value.to_le_bytes() {
        fingerprint = (fingerprint ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
      }
    }
    for entry in &tables.huffdec.cache {
      let bytes = entry.map_or([u8::MAX, 0, 0], |(bits, symbol)| [0, bits, symbol]);
      for byte in bytes {
        fingerprint = (fingerprint ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
      }
    }
    fingerprint
  }

  #[test]
  fn panasonic_v8_decode_tables_are_exact_and_shared_across_strips() {
    let mut params = layout_params(&[(0, 0)], &[4], &[2], 1, 1);
    params.gamma_point = vec![1; 6];
    let tables = DecodeTables::new(&params);
    let first = State::new(&params, &tables);
    let second = State::new(&params, &tables);

    assert!(std::ptr::eq(first.tables, second.tables));
    assert_eq!(decode_table_fingerprint(&tables), 0x1a75_c96b_131b_59a5);
    assert!(
      tables
        .gamma_table
        .as_ref()
        .unwrap()
        .iter()
        .copied()
        .enumerate()
        .all(|(index, value)| value == calc_gamma(&params, index as u32))
    );
    for bits in 0..=u16::MAX {
      let expected =
        HuffmanDecoder::slow_lookup(&tables.huffdec.huff_symbols, bits).map(|symbol| (tables.huffdec.huff_symbols[symbol as usize].bitcnt, symbol));
      assert_eq!(tables.huffdec.cache[bits as usize], expected);
    }
  }

  /// Reproduces the per-strip table rebuild that preceded `DecodeTables` and
  /// compares it with one shared build per image. Run with:
  ///
  /// `cargo test --manifest-path thirdparty/dnglab/rawler/Cargo.toml --release benchmark_panasonic_v8_table_sharing -- --ignored --nocapture`
  #[test]
  #[ignore = "manual release microbenchmark"]
  fn benchmark_panasonic_v8_table_sharing() {
    use std::{hint::black_box, time::Instant};

    fn measure(params: &CF2Params, strip_count: usize, share_tables: bool) -> std::time::Duration {
      let start = Instant::now();
      if share_tables {
        let tables = black_box(DecodeTables::new(black_box(params)));
        for _ in 0..strip_count {
          black_box(State::new(black_box(params), black_box(&tables)));
        }
        black_box(tables);
      } else {
        for _ in 0..strip_count {
          let tables = black_box(DecodeTables::new(black_box(params)));
          black_box(State::new(black_box(params), black_box(&tables)));
          black_box(tables);
        }
      }
      start.elapsed()
    }

    let linear = layout_params(&[(0, 0)], &[4], &[2], 1, 1);
    let mut nonlinear = linear.clone();
    nonlinear.gamma_point = vec![1; 6];
    let params = [&linear, &nonlinear];
    let cases = [
      (0, 1, false),
      (0, 1, true),
      (0, 16, false),
      (0, 16, true),
      (1, 1, false),
      (1, 1, true),
      (1, 16, false),
      (1, 16, true),
    ];
    let mut samples: Vec<Vec<std::time::Duration>> = cases.iter().map(|_| Vec::with_capacity(31)).collect();

    // Rotate all cases through every run position to counter setup order and
    // short-term thermal bias without adding a benchmark-only dependency.
    for sample in 0..31 {
      for offset in 0..cases.len() {
        let case_index = (sample + offset) % cases.len();
        let (params_index, strip_count, share_tables) = cases[case_index];
        samples[case_index].push(measure(params[params_index], strip_count, share_tables));
      }
    }
    for timings in &mut samples {
      timings.sort_unstable();
    }

    for (params_index, label) in ["linear", "nonlinear"].into_iter().enumerate() {
      let offset = params_index * 4;
      let medians: Vec<_> = samples[offset..offset + 4].iter().map(|timings| timings[timings.len() / 2]).collect();
      let reduction = 100.0 * (1.0 - medians[3].as_secs_f64() / medians[2].as_secs_f64());
      eprintln!(
        "Panasonic V8 {label}: rebuild 1={:?}, shared 1={:?}, rebuild 16={:?}, shared 16={:?}, 16-strip reduction={reduction:.1}%",
        medians[0], medians[1], medians[2], medians[3]
      );
    }
  }
}
