#[cfg(not(feature = "force-baseline"))]
use multiversion::multiversion;

use crate::{
  CFA,
  cfa::PlaneColor,
  imgop::Rect,
  pixarray::{Color2D, PixF32},
};

use super::Demosaic;

#[derive(Default)]
pub struct Bilinear4Channel {}

impl Bilinear4Channel {
  pub fn new() -> Self {
    Self {}
  }
}

impl Demosaic<f32, 4> for Bilinear4Channel {
  /// Debayer image by using bilinear method.
  fn demosaic(&self, pixels: &PixF32, cfa: &CFA, colors: &PlaneColor, roi: Rect) -> Color2D<f32, 4> {
    Self::demosaic_4ch(pixels, cfa, colors, roi)
  }
}

impl Bilinear4Channel {
  #[cfg_attr(not(feature = "force-baseline"), multiversion(targets("x86_64+avx+avx2", "x86+sse", "aarch64+neon")))]
  fn demosaic_4ch(pixels: &PixF32, cfa: &CFA, colors: &PlaneColor, roi: Rect) -> Color2D<f32, 4> {
    if colors.plane_count() != 4 {
      panic!("Demosaic for 4 channels needs 4 color planes, but {} given", colors.plane_count());
    }
    log::debug!("Bilinear debayer ROI: {:?}", roi);

    let cfa = cfa.shift(roi.p.x, roi.p.y);
    let plane_map = colors.plane_lookup_table();
    let ch = |row: usize, col: usize| -> usize { plane_map[cfa.color_at(row, col)] };

    let pixels = pixels.crop(roi);
    let dim = pixels.dim();
    let mut out = Color2D::new(pixels.dim().w, pixels.dim().h);

    // Process edges
    out.at_mut(0, 0)[ch(0, 0)] = *pixels.at(0, 0);
    out.at_mut(0, 0)[ch(0, 1)] = *pixels.at(0, 1);
    out.at_mut(0, 0)[ch(1, 0)] = *pixels.at(1, 0);
    out.at_mut(0, 0)[ch(1, 1)] = *pixels.at(1, 1);

    out.at_mut(0, dim.w - 1)[ch(0, dim.w - 1)] = *pixels.at(0, dim.w - 1);
    out.at_mut(0, dim.w - 1)[ch(0, dim.w - 2)] = *pixels.at(0, dim.w - 2);
    out.at_mut(0, dim.w - 1)[ch(1, dim.w - 1)] = *pixels.at(1, dim.w - 1);
    out.at_mut(0, dim.w - 1)[ch(1, dim.w - 2)] = *pixels.at(1, dim.w - 2);

    out.at_mut(dim.h - 1, 0)[ch(dim.h - 1, 0)] = *pixels.at(dim.h - 1, 0);
    out.at_mut(dim.h - 1, 0)[ch(dim.h - 1, 1)] = *pixels.at(dim.h - 1, 1);
    out.at_mut(dim.h - 1, 0)[ch(dim.h - 2, 0)] = *pixels.at(dim.h - 2, 0);
    out.at_mut(dim.h - 1, 0)[ch(dim.h - 2, 1)] = *pixels.at(dim.h - 2, 1);

    out.at_mut(dim.h - 1, dim.w - 1)[ch(dim.h - 1, dim.w - 1)] = *pixels.at(dim.h - 1, dim.w - 1);
    out.at_mut(dim.h - 1, dim.w - 1)[ch(dim.h - 1, dim.w - 2)] = *pixels.at(dim.h - 1, dim.w - 2);
    out.at_mut(dim.h - 1, dim.w - 1)[ch(dim.h - 2, dim.w - 1)] = *pixels.at(dim.h - 2, dim.w - 1);
    out.at_mut(dim.h - 1, dim.w - 1)[ch(dim.h - 2, dim.w - 2)] = *pixels.at(dim.h - 2, dim.w - 2);

    // Process borders
    for i in 1..out.width - 1 {
      // Top line
      out.at_mut(0, i)[ch(0, i)] = *pixels.at(0, i);
      out.at_mut(0, i)[ch(0, i + 1)] = (*pixels.at(0, i - 1) + *pixels.at(0, i + 1)) / 2.0;
      out.at_mut(0, i)[ch(1, i)] = *pixels.at(1, i);
      out.at_mut(0, i)[ch(1, i + 1)] = (*pixels.at(1, i - 1) + *pixels.at(1, i + 1)) / 2.0;
      // Bottom line
      out.at_mut(dim.h - 1, i)[ch(dim.h - 1, i)] = *pixels.at(dim.h - 1, i);
      out.at_mut(dim.h - 1, i)[ch(dim.h - 1, i + 1)] = (*pixels.at(dim.h - 1, i - 1) + *pixels.at(dim.h - 1, i + 1)) / 2.0;
      out.at_mut(dim.h - 1, i)[ch(dim.h - 2, i)] = *pixels.at(dim.h - 2, i);
      out.at_mut(dim.h - 1, i)[ch(dim.h - 2, i + 1)] = (*pixels.at(dim.h - 2, i - 1) + *pixels.at(dim.h - 2, i + 1)) / 2.0;
    }

    for i in 1..out.height - 1 {
      // Left
      out.at_mut(i, 0)[ch(i, 0)] = *pixels.at(i, 0);
      out.at_mut(i, 0)[ch(i + 1, 0)] = (*pixels.at(i - 1, 0) + *pixels.at(i + 1, 0)) / 2.0;
      out.at_mut(i, 0)[ch(i, 1)] = *pixels.at(i, 1);
      out.at_mut(i, 0)[ch(i + 1, 1)] = (*pixels.at(i - 1, 1) + *pixels.at(i + 1, 1)) / 2.0;
      // Right
      out.at_mut(i, dim.w - 1)[ch(i, dim.w - 1)] = *pixels.at(i, dim.w - 1);
      out.at_mut(i, dim.w - 1)[ch(i + 1, dim.w - 1)] = (*pixels.at(i - 1, dim.w - 1) + *pixels.at(i + 1, dim.w - 1)) / 2.0;
      out.at_mut(i, dim.w - 1)[ch(i, dim.w - 2)] = *pixels.at(i, dim.w - 2);
      out.at_mut(i, dim.w - 1)[ch(i + 1, dim.w - 2)] = (*pixels.at(i - 1, dim.w - 2) + *pixels.at(i + 1, dim.w - 2)) / 2.0;
    }

    /*
    A B A B
    C D C D
    A B A B
    C D C D
     */
    out.for_each_row(|row, pix| {
      if row == 0 || row == dim.h - 1 {
        return; // Skip border rows
      }
      let previous = pixels.row(row - 1);
      let current = pixels.row(row);
      let next = pixels.row(row + 1);
      for col in 1..dim.w - 1 {
        pix[col][ch(row, col)] = current[col];
        pix[col][ch(row + 1, col)] = (previous[col] + next[col]) / 2.0;
        pix[col][ch(row, col + 1)] = (current[col - 1] + current[col + 1]) / 2.0;
        pix[col][ch(row + 1, col + 1)] = (previous[col - 1] + previous[col + 1] + next[col - 1] + next[col + 1]) / 4.0;
      }
    });

    out
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::imgop::{Dim2, Point};

  #[test]
  fn bilinear_four_channel_output_is_bit_exact() {
    let width = 17;
    let height = 13;
    let data = (0..width * height)
      .map(|index| ((index * 37 + index / width * 11) % 4_093) as f32 / 4_092.0)
      .collect();
    let pixels = PixF32::new_with(data, width, height);
    let cfa = CFA::new("RGBE");
    let colors = PlaneColor::new("RGBE");
    let roi = Rect::new(Point::zero(), Dim2::new(width, height));

    let output = Bilinear4Channel::new().demosaic(&pixels, &cfa, &colors, roi);
    let fingerprint = output.pixels().iter().flatten().fold(0xcbf2_9ce4_8422_2325_u64, |hash, value| {
      value
        .to_bits()
        .to_le_bytes()
        .into_iter()
        .fold(hash, |hash, byte| hash.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(byte))
    });

    assert_eq!(fingerprint, 0x1886_ad62_79de_85ae);
  }
}
