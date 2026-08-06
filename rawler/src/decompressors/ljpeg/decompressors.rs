use super::LjpegDecompressor;
use super::huffman::*;
use crate::decompressors::LineIteratorMut;
use crate::pumps::BitPumpJPEG;
use crate::pumps::BitPumpMSB32;

#[inline(always)]
fn finish_jpeg_entropy(pump: &BitPumpJPEG<'_>) -> Result<(), String> {
  if pump.consumed_padding() {
    Err("ljpeg: truncated entropy data".to_string())
  } else {
    Ok(())
  }
}

/// Decode the ljpeg stream to `out`.
/// `x` is the start of output in `out`, usually 0.
/// `stripwidth` is the count of pixels of a single output strip (may
/// be larger than width if each row has padding bytes).
/// `width` is the output image width in pixels.
#[allow(clippy::let_and_return)]
pub fn decode_ljpeg(ljpeg: &LjpegDecompressor, out: &mut [u16], x: usize, stripwidth: usize, width: usize, height: usize) -> Result<(), String> {
  let ncomp: usize = ljpeg.components();
  if ljpeg.sof.width * ncomp < width || ljpeg.sof.height < height {
    return Err(format!(
      "ljpeg: trying to decode {}x{} into {}x{}",
      ljpeg.sof.width, ljpeg.sof.height, width, height
    ));
  }

  let htable = |index: usize| -> &HuffTable { &ljpeg.dhts[ljpeg.sof.components[index].dc_tbl_num] };
  let mut pump = BitPumpJPEG::new(ljpeg.buffer);
  let base_prediction = 1 << (ljpeg.sof.precision - ljpeg.point_transform - 1);

  // initialize first pixel components
  for c in 0..ncomp {
    out[x + c] = (base_prediction + htable(c).huff_decode(&mut pump)?) as u16;
  }

  let skip_x = ljpeg.sof.width - width / ncomp;

  for row in 0..height {
    let startcol = if row == 0 { x + ncomp } else { x }; // skip first pixel in first row
    for col in (startcol..(width + x)).step_by(ncomp) {
      for c in 0..ncomp {
        let p: i32 = if col == x {
          // At start of line predictor starts with start of previous line
          out[(row - 1) * stripwidth + x + c] as i32
        } else {
          // All other cases use the two previous pixels in the same line
          match (row, ljpeg.predictor) {
            (row @ 0, _) | (row, 1) => {
              let a = out[row * stripwidth + (col - ncomp) + c] as i32;
              a
            }
            (row, 2) => {
              let b = out[(row - 1) * stripwidth + col + c] as i32;
              b
            }
            (row, 3) => {
              let c = out[(row - 1) * stripwidth + (col - ncomp) + c] as i32;
              c
            }
            (row, 4) => {
              let a = out[row * stripwidth + (col - ncomp) + c] as i32;
              let b = out[(row - 1) * stripwidth + col + c] as i32;
              let c = out[(row - 1) * stripwidth + (col - ncomp) + c] as i32;
              a + b - c
            }
            (row, 5) => {
              let a = out[row * stripwidth + (col - ncomp) + c] as i32;
              let b = out[(row - 1) * stripwidth + col + c] as i32;
              let c = out[(row - 1) * stripwidth + (col - ncomp) + c] as i32;
              a + ((b - c) >> 1)
            }
            (row, 6) => {
              let a = out[row * stripwidth + (col - ncomp) + c] as i32;
              let b = out[(row - 1) * stripwidth + col + c] as i32;
              let c = out[(row - 1) * stripwidth + (col - ncomp) + c] as i32;
              b + ((a - c) >> 1)
            }
            (row, 7) => {
              let a = out[row * stripwidth + (col - ncomp) + c] as i32;
              let b = out[(row - 1) * stripwidth + col + c] as i32;
              (a + b) >> 1 // Adobe DNG SDK uses int32 and shifts, so we will do, too.
            }
            _ => {
              panic!("Unsupported prediction in LJPEG")
            }
          }
        };

        let diff = htable(c).huff_decode(&mut pump)?;
        out[row * stripwidth + col + c] = (p + diff) as u16;
      }
    }
    for _ in 0..skip_x {
      for c in 0..ncomp {
        // Skip extra encoded differences if the ljpeg frame is wider than the output
        htable(c).huff_decode(&mut pump)?;
      }
    }
  }

  finish_jpeg_entropy(&pump)
}

#[inline(always)]
fn sony_arw_scattered_sample(rows: &[&mut [u16]], row: usize, pixel: usize, component: usize) -> u16 {
  let line: &[u16] = rows[row * 2 + component / 2];
  line[pixel * 2 + component % 2]
}

#[inline(always)]
fn set_sony_arw_scattered_sample(rows: &mut [&mut [u16]], row: usize, pixel: usize, component: usize, value: u16) {
  rows[row * 2 + component / 2][pixel * 2 + component % 2] = value;
}

/// Decode Sony's four-component 256x256 LJPEG tile representation directly
/// into its two-row Bayer layout. The destination rows are independent tile
/// rows, so callers do not need a contiguous temporary tile buffer.
pub(super) fn decode_sony_arw_scattered<'out>(
  ljpeg: &LjpegDecompressor,
  lines: impl LineIteratorMut<'out, u16>,
  output_width: usize,
  output_height: usize,
) -> Result<(), String> {
  if output_width == 0 || output_height == 0 || !output_width.is_multiple_of(2) || !output_height.is_multiple_of(2) {
    return Err(format!(
      "ljpeg: Sony ARW scatter output must have even dimensions, got {}x{}",
      output_width, output_height
    ));
  }

  let ncomp = ljpeg.components();
  let width = output_width
    .checked_mul(2)
    .ok_or_else(|| "ljpeg: Sony ARW scatter output width overflows".to_string())?;
  let height = output_height / 2;
  let encoded_width = output_width / 2;
  if ncomp != 4 {
    return Err(format!("ljpeg: Sony ARW scatter requires 4 components, got {ncomp}"));
  }
  if ljpeg.sof.components.iter().any(|component| component.super_h != 1 || component.super_v != 1) {
    return Err("ljpeg: Sony ARW scatter requires 1x1 sampling for all components".to_string());
  }
  if !matches!(ljpeg.predictor, 1..=7) {
    return Err(format!("ljpeg: predictor {} not supported", ljpeg.predictor));
  }
  if ljpeg.sof.width.checked_mul(ncomp).is_none_or(|source_width| source_width < width) || ljpeg.sof.height < height {
    return Err(format!(
      "ljpeg: trying to decode {}x{} into {}x{}",
      ljpeg.sof.width, ljpeg.sof.height, width, height
    ));
  }

  let mut rows: Vec<_> = lines.collect();
  if rows.len() != output_height || rows.iter().any(|row| row.len() < output_width) {
    return Err(format!(
      "ljpeg: Sony ARW scatter destination is smaller than {} rows of {} pixels",
      output_height, output_width
    ));
  }

  let htable = |index: usize| -> &HuffTable { &ljpeg.dhts[ljpeg.sof.components[index].dc_tbl_num] };
  let mut pump = BitPumpJPEG::new(ljpeg.buffer);
  let base_prediction = 1 << (ljpeg.sof.precision - ljpeg.point_transform - 1);

  let mut left = [0_u16; 4];
  for component in 0..ncomp {
    let value = (base_prediction + htable(component).huff_decode(&mut pump)?) as u16;
    set_sony_arw_scattered_sample(&mut rows, 0, 0, component, value);
    left[component] = value;
  }

  let skip_x = ljpeg.sof.width - encoded_width;
  // The first encoded row always uses predictor 1. Keep its left samples in
  // registers instead of rereading the scattered destination.
  for pixel in 1..encoded_width {
    for component in 0..ncomp {
      let value = (left[component] as i32 + htable(component).huff_decode(&mut pump)?) as u16;
      set_sony_arw_scattered_sample(&mut rows, 0, pixel, component, value);
      left[component] = value;
    }
  }
  for _ in 0..skip_x {
    for component in 0..ncomp {
      htable(component).huff_decode(&mut pump)?;
    }
  }

  let mut upper_left = [0_u16; 4];
  for row in 1..height {
    // At the first pixel of every encoded row, all predictors use the first
    // sample of the previous encoded row.
    for component in 0..ncomp {
      let above = sony_arw_scattered_sample(&rows, row - 1, 0, component);
      upper_left[component] = above;
      let value = (above as i32 + htable(component).huff_decode(&mut pump)?) as u16;
      set_sony_arw_scattered_sample(&mut rows, row, 0, component, value);
      left[component] = value;
    }

    for pixel in 1..encoded_width {
      for component in 0..ncomp {
        let a = left[component] as i32;
        let prediction = if ljpeg.predictor == 1 {
          a
        } else {
          let b = sony_arw_scattered_sample(&rows, row - 1, pixel, component) as i32;
          let c = upper_left[component] as i32;
          upper_left[component] = b as u16;
          match ljpeg.predictor {
            2 => b,
            3 => c,
            4 => a + b - c,
            5 => a + ((b - c) >> 1),
            6 => b + ((a - c) >> 1),
            7 => (a + b) >> 1,
            _ => unreachable!("predictor validated above"),
          }
        };

        let value = (prediction + htable(component).huff_decode(&mut pump)?) as u16;
        set_sony_arw_scattered_sample(&mut rows, row, pixel, component, value);
        left[component] = value;
      }
    }
    for _ in 0..skip_x {
      for component in 0..ncomp {
        htable(component).huff_decode(&mut pump)?;
      }
    }
  }

  finish_jpeg_entropy(&pump)
}

fn set_yuv_420(out: &mut [u16], row: usize, col: usize, width: usize, y1: i32, y2: i32, y3: i32, y4: i32, cb: i32, cr: i32) {
  let pix1 = row * width + col;
  let pix2 = pix1 + 3;
  let pix3 = (row + 1) * width + col;
  let pix4 = pix3 + 3;

  debug_assert!(!y1.is_negative());
  debug_assert!(!y2.is_negative());
  debug_assert!(!y3.is_negative());
  debug_assert!(!y4.is_negative());
  debug_assert!(!cb.is_negative());
  debug_assert!(!cr.is_negative());

  out[pix1 + 0] = y1 as u16;
  out[pix1 + 1] = cb as u16;
  out[pix1 + 2] = cr as u16;
  out[pix2 + 0] = y2 as u16;
  out[pix2 + 1] = cb as u16;
  out[pix2 + 2] = cr as u16;
  out[pix3 + 0] = y3 as u16;
  out[pix3 + 1] = cb as u16;
  out[pix3 + 2] = cr as u16;
  out[pix4 + 0] = y4 as u16;
  out[pix4 + 1] = cb as u16;
  out[pix4 + 2] = cr as u16;
}

pub fn decode_sony_ljpeg_420(ljpeg: &LjpegDecompressor, out: &mut [u16], width: usize, height: usize) -> Result<(), String> {
  if ljpeg.sof.width * 3 != width || ljpeg.sof.height != height {
    return Err(format!(
      "ljpeg: trying to decode {}x{} into {}x{}",
      ljpeg.sof.width * 3,
      ljpeg.sof.height,
      width,
      height
    ));
  }

  debug_assert_eq!(width % 2, 0);
  debug_assert_eq!(width % 6, 0); // Ensure we have enough samples for .step_by(6)
  debug_assert_eq!(height % 2, 0);

  let htable1 = &ljpeg.dhts[ljpeg.sof.components[0].dc_tbl_num];
  let htable2 = &ljpeg.dhts[ljpeg.sof.components[1].dc_tbl_num];
  let htable3 = &ljpeg.dhts[ljpeg.sof.components[2].dc_tbl_num];
  let mut pump = BitPumpJPEG::new(ljpeg.buffer);

  let base_prediction = 1 << (ljpeg.sof.precision - ljpeg.point_transform - 1);

  let y1 = base_prediction + htable1.huff_decode(&mut pump)?;
  let y2 = y1 + htable1.huff_decode(&mut pump)?;
  let y3 = y1 + htable1.huff_decode(&mut pump)?; // y1 is sample above current row, column 0
  let y4 = y3 + htable1.huff_decode(&mut pump)?;

  let cb = base_prediction + htable2.huff_decode(&mut pump)?;
  let cr = base_prediction + htable3.huff_decode(&mut pump)?;

  set_yuv_420(out, 0, 0, width, y1, y2, y3, y4, cb, cr);

  // first column|second column
  // | Y, Cb, Cr | py1, pcb, pcr | y1, cb, cr | y2, cb, cr |  <- first row
  // | Y, Cb, Cr | py3, pcb, pcr | y3, cb, cr | y4, cb, cr |  <- second row
  for row in (0..height).step_by(2) {
    let startcol = if row == 0 { 6 } else { 0 };
    for col in (startcol..width).step_by(6) {
      // Get previous values (for adding huff differnce)
      let (py1, py3, pcb, pcr) = if col == 0 {
        // This is possible broken 4:2:0 encoding by Sony, as the new row
        // has to use the sample from the second-previous row instead of the
        // first-previous row.
        let pos = (row - 2) * width; // reference is previous block, first row, first column
        (out[pos], 0, out[pos + 1], out[pos + 2]) // py3 is not required, instead py3 references to y1 on col == 0
      } else {
        let pos1 = row * width + col - 3; // reference is current block, first row, second column
        let pos3 = (row + 1) * width + col - 3; // reference current block, second row, second column
        (out[pos1], out[pos3], out[pos1 + 1], out[pos1 + 2])
      };
      // Calculate 4 Y samples, 1 Cb sample, 1 Cr sample
      let y1 = (py1 as i32) + htable1.huff_decode(&mut pump)?;
      let y2 = (y1 as i32) + htable1.huff_decode(&mut pump)?;
      let y3 = if col == 0 {
        // y1 is sample above current row, column 0
        (y1 as i32) + htable1.huff_decode(&mut pump)?
      } else {
        // py3 is previous sample in same line
        (py3 as i32) + htable1.huff_decode(&mut pump)?
      };
      let y4 = (y3 as i32) + htable1.huff_decode(&mut pump)?;

      // Cb and Cr components
      let cb = (pcb as i32) + htable2.huff_decode(&mut pump)?;
      let cr = (pcr as i32) + htable3.huff_decode(&mut pump)?;
      set_yuv_420(out, row, col, width, y1, y2, y3, y4, cb, cr);
    }
  }

  finish_jpeg_entropy(&pump)
}

pub fn decode_ljpeg_420(ljpeg: &LjpegDecompressor, out: &mut [u16], width: usize, height: usize) -> Result<(), String> {
  if ljpeg.sof.width * 3 != width || ljpeg.sof.height != height {
    return Err(format!(
      "ljpeg: trying to decode {}x{} into {}x{}",
      ljpeg.sof.width * 3,
      ljpeg.sof.height,
      width,
      height
    ));
  }

  debug_assert_eq!(width % 2, 0);
  debug_assert_eq!(width % 6, 0); // Ensure we have enough samples for .step_by(6)
  debug_assert_eq!(height % 2, 0);

  let htable1 = &ljpeg.dhts[ljpeg.sof.components[0].dc_tbl_num];
  let htable2 = &ljpeg.dhts[ljpeg.sof.components[1].dc_tbl_num];
  let htable3 = &ljpeg.dhts[ljpeg.sof.components[2].dc_tbl_num];
  let mut pump = BitPumpJPEG::new(ljpeg.buffer);

  let base_prediction = 1 << (ljpeg.sof.precision - ljpeg.point_transform - 1);
  let y1 = base_prediction + htable1.huff_decode(&mut pump)?;
  let y2 = y1 + htable1.huff_decode(&mut pump)?;
  let y3 = y2 + htable1.huff_decode(&mut pump)?;
  let y4 = y3 + htable1.huff_decode(&mut pump)?;
  let cb = base_prediction + htable2.huff_decode(&mut pump)?;
  let cr = base_prediction + htable3.huff_decode(&mut pump)?;
  set_yuv_420(out, 0, 0, width, y1, y2, y3, y4, cb, cr);

  for row in (0..height).step_by(2) {
    let startcol = if row == 0 { 6 } else { 0 };
    for col in (startcol..width).step_by(6) {
      let pos = if col == 0 {
        // At start of line predictor starts with first pixel of start of previous line
        (row - 2) * width
      } else {
        // All other cases use the last pixel in the same two lines
        (row + 1) * width + col - 3
      };
      let (py, pcb, pcr) = (out[pos], out[pos + 1], out[pos + 2]);

      let y1 = (py as i32) + htable1.huff_decode(&mut pump)?;
      let y2 = (y1 as i32) + htable1.huff_decode(&mut pump)?;
      let y3 = (y2 as i32) + htable1.huff_decode(&mut pump)?;
      let y4 = (y3 as i32) + htable1.huff_decode(&mut pump)?;
      let cb = (pcb as i32) + htable2.huff_decode(&mut pump)?;
      let cr = (pcr as i32) + htable3.huff_decode(&mut pump)?;
      set_yuv_420(out, row, col, width, y1, y2, y3, y4, cb, cr);
    }
  }

  finish_jpeg_entropy(&pump)
}

fn set_yuv_422(out: &mut [u16], row: usize, col: usize, width: usize, y1: i32, y2: i32, cb: i32, cr: i32) {
  let pix1 = row * width + col;
  let pix2 = pix1 + 3;

  debug_assert!(!y1.is_negative());
  debug_assert!(!y2.is_negative());
  debug_assert!(!cb.is_negative());
  debug_assert!(!cr.is_negative());

  out[pix1 + 0] = y1 as u16;
  out[pix1 + 1] = cb as u16;
  out[pix1 + 2] = cr as u16;
  out[pix2 + 0] = y2 as u16;
  out[pix2 + 1] = cb as u16;
  out[pix2 + 2] = cr as u16;
}

pub fn decode_ljpeg_422(ljpeg: &LjpegDecompressor, out: &mut [u16], width: usize, height: usize) -> Result<(), String> {
  if ljpeg.sof.width * 3 != width || ljpeg.sof.height != height {
    return Err(format!(
      "ljpeg: trying to decode {}x{} into {}x{}",
      ljpeg.sof.width * 3,
      ljpeg.sof.height,
      width,
      height
    ));
  }
  let htable1 = &ljpeg.dhts[ljpeg.sof.components[0].dc_tbl_num];
  let htable2 = &ljpeg.dhts[ljpeg.sof.components[1].dc_tbl_num];
  let htable3 = &ljpeg.dhts[ljpeg.sof.components[2].dc_tbl_num];
  let mut pump = BitPumpJPEG::new(ljpeg.buffer);

  let base_prediction = 1 << (ljpeg.sof.precision - ljpeg.point_transform - 1);
  let y1 = base_prediction + htable1.huff_decode(&mut pump)?;
  let y2 = y1 + htable1.huff_decode(&mut pump)?;
  let cb = base_prediction + htable2.huff_decode(&mut pump)?;
  let cr = base_prediction + htable3.huff_decode(&mut pump)?;
  set_yuv_422(out, 0, 0, width, y1, y2, cb, cr);

  for row in 0..height {
    let startcol = if row == 0 { 6 } else { 0 };
    for col in (startcol..width).step_by(6) {
      let pos = if col == 0 {
        // At start of line predictor starts with first pixel of start of previous line
        (row - 1) * width
      } else {
        // All other cases use the last pixel in the same two lines
        row * width + col - 3
      };
      let (py, pcb, pcr) = (out[pos], out[pos + 1], out[pos + 2]);

      let y1 = (py as i32) + htable1.huff_decode(&mut pump)?;
      let y2 = (y1 as i32) + htable1.huff_decode(&mut pump)?;
      let cb = (pcb as i32) + htable2.huff_decode(&mut pump)?;
      let cr = (pcr as i32) + htable3.huff_decode(&mut pump)?;

      set_yuv_422(out, row, col, width, y1, y2, cb, cr);
    }
  }

  finish_jpeg_entropy(&pump)
}

pub fn decode_hasselblad(ljpeg: &LjpegDecompressor, out: &mut [u16], width: usize) -> Result<(), String> {
  if width == 0 || width != ljpeg.sof.width || !width.is_multiple_of(2) || !out.len().is_multiple_of(width) || out.len() / width > ljpeg.sof.height {
    return Err(format!(
      "ljpeg: invalid Hasselblad output geometry: frame {}x{}, output width {width}, {} samples",
      ljpeg.sof.width,
      ljpeg.sof.height,
      out.len()
    ));
  }
  // Pixels are packed two at a time, not like LJPEG:
  // [p1_length_as_huffman][p2_length_as_huffman][p0_diff_with_length][p1_diff_with_length]|NEXT PIXELS
  let mut pump = BitPumpMSB32::new_checked(ljpeg.buffer);
  let htable = &ljpeg.dhts[ljpeg.sof.components[0].dc_tbl_num];

  for line in out.chunks_exact_mut(width) {
    let mut p1: i32 = 0x8000;
    let mut p2: i32 = 0x8000;
    for o in line.chunks_exact_mut(2) {
      let len1 = htable.huff_len(&mut pump)?;
      let len2 = htable.huff_len(&mut pump)?;
      p1 += htable.huff_diff(&mut pump, len1);
      p2 += htable.huff_diff(&mut pump, len2);
      o[0] = p1 as u16;
      o[1] = p2 as u16;
    }
  }

  if pump.consumed_padding() {
    Err("ljpeg: truncated entropy data".to_string())
  } else {
    Ok(())
  }
}

pub fn decode_leaf_strip(src: &[u8], out: &mut [u16], width: usize, height: usize, htable1: &HuffTable, htable2: &HuffTable, bpred: i32) -> Result<(), String> {
  let mut pump = BitPumpJPEG::new(src);
  out[0] = (bpred + htable1.huff_decode(&mut pump)?) as u16;
  out[1] = (bpred + htable2.huff_decode(&mut pump)?) as u16;
  for row in 0..height {
    let startcol = if row == 0 { 2 } else { 0 };
    for col in (startcol..width).step_by(2) {
      let pos = if col == 0 {
        // At start of line predictor starts with start of previous line
        (row - 1) * width
      } else {
        // All other cases use the two previous pixels in the same line
        row * width + col - 2
      };
      let (p1, p2) = (out[pos], out[pos + 1]);

      let diff1 = htable1.huff_decode(&mut pump)?;
      let diff2 = htable2.huff_decode(&mut pump)?;
      out[row * width + col] = ((p1 as i32) + diff1) as u16;
      out[row * width + col + 1] = ((p2 as i32) + diff2) as u16;
    }
  }

  finish_jpeg_entropy(&pump)
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::ljpeg92::LjpegCompressor;

  fn encoded_fixture(width: usize, height: usize, predictor: usize) -> Vec<u8> {
    let samples: Vec<u16> = (0..width * height * 4)
      .map(|index| {
        let row = index / (width * 4);
        let col = (index / 4) % width;
        let component = index % 4;
        (7000 + row * 37 + col * 11 + component * 101 + (row * col) % 23) as u16
      })
      .collect();
    LjpegCompressor::new(&samples, width, height, 4, 16, predictor as u8, 0, 0)
      .expect("valid Sony-shaped LJPEG fixture")
      .encode()
      .expect("fixture encodes")
  }

  fn legacy_scattered(jpeg: &[u8], width: usize, height: usize) -> Vec<u16> {
    let decoder = LjpegDecompressor::new(jpeg).expect("fixture parses");
    let mut packed = vec![0; width * height * 4];
    decoder
      .decode(&mut packed, 0, width * 4, width * 4, height, false)
      .expect("legacy decode succeeds");

    let output_width = width * 2;
    let mut scattered = vec![0; output_width * height * 2];
    for (row, packed_line) in packed.chunks_exact(width * 4).enumerate() {
      let output_row = row * 2;
      let (before_lower, lower_and_after) = scattered.split_at_mut((output_row + 1) * output_width);
      let upper = &mut before_lower[output_row * output_width..];
      let lower = &mut lower_and_after[..output_width];
      for (pixel, components) in packed_line.chunks_exact(4).enumerate() {
        upper[pixel * 2] = components[0];
        upper[pixel * 2 + 1] = components[1];
        lower[pixel * 2] = components[2];
        lower[pixel * 2 + 1] = components[3];
      }
    }
    scattered
  }

  #[test]
  fn sony_arw_scatter_matches_legacy_decode_for_all_predictors_and_a_crop() {
    let encoded_width = 9;
    let encoded_height = 7;
    let decoded_width = 7;
    let decoded_height = 5;

    for predictor in 1..=7 {
      let jpeg = encoded_fixture(encoded_width, encoded_height, predictor);
      let expected = legacy_scattered(&jpeg, decoded_width, decoded_height);
      let decoder = LjpegDecompressor::new(&jpeg).expect("fixture parses");
      let output_width = decoded_width * 2;
      let output_height = decoded_height * 2;
      let mut actual = vec![0; output_width * output_height];

      decode_sony_arw_scattered(&decoder, actual.chunks_exact_mut(output_width), output_width, output_height).expect("direct scatter succeeds");

      assert_eq!(actual, expected, "predictor {predictor} differs");
    }
  }

  #[test]
  fn sony_arw_scatter_stays_inside_each_destination_row() {
    const GUARD: usize = 3;
    const SENTINEL: u16 = 0xdead;
    let width = 5;
    let height = 4;
    let jpeg = encoded_fixture(width, height, 4);
    let expected = legacy_scattered(&jpeg, width, height);
    let decoder = LjpegDecompressor::new(&jpeg).expect("fixture parses");
    let output_width = width * 2;
    let output_height = height * 2;
    let stride = output_width + GUARD * 2;
    let mut guarded = vec![SENTINEL; stride * output_height];

    let rows = guarded.chunks_exact_mut(stride).map(|row| &mut row[GUARD..GUARD + output_width]);
    decode_sony_arw_scattered(&decoder, rows, output_width, output_height).expect("direct scatter succeeds");

    let mut actual = Vec::with_capacity(expected.len());
    for row in guarded.chunks_exact(stride) {
      assert_eq!(&row[..GUARD], &[SENTINEL; GUARD]);
      assert_eq!(&row[GUARD + output_width..], &[SENTINEL; GUARD]);
      actual.extend_from_slice(&row[GUARD..GUARD + output_width]);
    }
    assert_eq!(actual, expected);
  }

  #[test]
  fn ljpeg_parser_rejects_inconsistent_component_subsampling() {
    let width = 5;
    let height = 4;
    let mut jpeg = encoded_fixture(width, height, 1);
    let sof = jpeg.windows(2).position(|marker| marker == [0xff, 0xc3]).expect("fixture has an SOF3 marker");
    // SOF3 component records are three bytes (id, sampling, table). Keep
    // component 0 canonical but give component 1 horizontal subsampling.
    jpeg[sof + 14] = 0x21;
    let error = LjpegDecompressor::new(&jpeg).expect_err("inconsistent sampling must be rejected");
    assert!(error.contains("1x1 sampling"));
  }

  #[test]
  fn sony_arw_scatter_dummy_decode_does_not_touch_output() {
    const SENTINEL: u16 = 0xbeef;
    let width = 5;
    let height = 4;
    let jpeg = encoded_fixture(width, height, 1);
    let decoder = LjpegDecompressor::new(&jpeg).expect("fixture parses");
    let output_width = width * 2;
    let output_height = height * 2;
    let mut output = vec![SENTINEL; output_width * output_height];

    decoder
      .decode_sony_arw(output.chunks_exact_mut(output_width), output_width, output_height, true)
      .expect("dummy decode succeeds");

    assert!(output.iter().all(|&sample| sample == SENTINEL));
  }
}
