// SPDX-License-Identifier: LGPL-2.1
// Copyright 2021 Daniel Vogelbacher <daniel@chaospixel.com>

pub mod bilinear;
pub mod ppg;
pub mod superpixel;

use multiversion::multiversion;
use rayon::prelude::*;

use crate::{
  cfa::{CFA, PlaneColor},
  imgop::{Dim2, Rect},
  pixarray::{Color2D, Pix2D, RgbF32, SubPixel},
};

pub trait Demosaic<T: SubPixel, const N: usize> {
  fn demosaic(&self, pixels: &Pix2D<T>, cfa: &CFA, colors: &PlaneColor, roi: Rect) -> Color2D<T, N>;
}

/// Inner-loop CFA lookup. Normal Bayer images use four cached color indices,
/// while unusual RGB layouts retain the generic CFA implementation.
#[derive(Clone, Copy)]
enum CfaLookup<'a> {
  Bayer([usize; 4]),
  Generic(&'a CFA),
}

impl<'a> CfaLookup<'a> {
  fn new(cfa: &'a CFA) -> Self {
    if cfa.width == 2 && cfa.height == 2 {
      Self::Bayer([cfa.color_at(0, 0), cfa.color_at(0, 1), cfa.color_at(1, 0), cfa.color_at(1, 1)])
    } else {
      Self::Generic(cfa)
    }
  }

  #[inline(always)]
  fn color_at(self, row: usize, col: usize) -> usize {
    match self {
      Self::Bayer(pattern) => pattern[(row & 1) * 2 + (col & 1)],
      Self::Generic(cfa) => cfa.color_at(row, col),
    }
  }
}

/// Extend a single pixel component from bayer pattern to RGB
///
/// The other channels (missing colors) are set to 0.0.
#[multiversion(targets("x86_64+avx+avx2", "x86+sse", "aarch64+neon"))]
fn expand_bayer_rgb(raw: &[f32], dim: Dim2, cfa: &CFA, roi: Rect) -> RgbF32 {
  // The ROI changes the pattern if not perfectly aligned on the origin pattern
  let cfa_roi = cfa.shift(roi.x(), roi.y());
  let lookup = CfaLookup::new(&cfa_roi);
  let mut out = RgbF32::new(roi.width(), roi.height());
  out.pixels_mut().par_chunks_exact_mut(roi.width()).enumerate().for_each(|(row_out, buf)| {
    let row_in = roi.p.y + row_out;
    let start_in = row_in * dim.w + roi.p.x;
    let line = &raw[start_in..start_in + roi.width()];
    for (col, (p_out, p_in)) in buf.iter_mut().zip(line.iter()).enumerate() {
      p_out[lookup.color_at(row_out, col)] = *p_in;
    }
  });
  out
}

/// Bayer matrix pattern
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RgbBayerPattern {
  RGGB,
  BGGR,
  GBRG,
  GRBG,
  //ERBG,
  //RGEB,
}

#[cfg(test)]
mod tests {
  use super::{CFA, CfaLookup};

  #[test]
  fn cached_bayer_and_generic_cfa_lookups_match_the_source_pattern() {
    for cfa in [CFA::new("RGGB"), CFA::new(&"RGB".repeat(12))] {
      for shifted in [cfa.clone(), cfa.shift(1, 1), cfa.shift(7, 5)] {
        let lookup = CfaLookup::new(&shifted);
        for row in 0..101 {
          for col in 0..103 {
            assert_eq!(lookup.color_at(row, col), shifted.color_at(row, col));
          }
        }
      }
    }
  }
}
