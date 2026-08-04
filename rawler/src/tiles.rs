// SPDX-License-Identifier: LGPL-2.1
// Copyright 2021 Daniel Vogelbacher <daniel@chaospixel.com>

use std::{iter, marker::PhantomData, ops::Range, ptr::NonNull};

use crate::pixarray::{LineMut, SubPixel};

#[derive(Debug)]
pub struct ErrorNotTileable;

/// Image tile generator
pub struct ImageTiler<'a, T> {
  data: &'a [T],
  width: usize,
  #[allow(dead_code)]
  height: usize,
  cpp: usize,
  tiles: Range<usize>,
  tw: usize,
  th: usize,
  tcols: usize,
  trows: usize,
}

impl<'a, T> ImageTiler<'a, T> {
  pub fn new(data: &'a [T], width: usize, height: usize, cpp: usize, tw: usize, th: usize) -> Self {
    assert!(data.len() >= height * width * cpp);
    let tcols = width.div_ceil(tw);
    let trows = height.div_ceil(th);
    Self {
      data,
      width,
      height,
      cpp,
      tiles: Range { start: 0, end: trows * tcols },
      tw,
      th,
      tcols,
      trows,
    }
  }

  pub fn tile_cols(&self) -> usize {
    self.tcols
  }

  pub fn tile_rows(&self) -> usize {
    self.trows
  }

  pub fn tile_count(&self) -> usize {
    self.tile_rows() * self.tile_cols()
  }

  fn needs_padding(&self) -> bool {
    self.width % self.tw > 0
  }
}

impl<'a, T> Iterator for ImageTiler<'a, T>
where
  T: Copy + Default,
{
  type Item = Vec<T>;

  fn next(&mut self) -> Option<Self::Item> {
    if let Some(i) = self.tiles.next() {
      let mut buf = Vec::with_capacity(self.th * self.tw * self.cpp);

      let tile_row = i / self.tile_cols();
      let tile_col = i % self.tile_cols();

      //println!("Tile row: {}, col: {}", tile_row, tile_col);

      for row in 0..self.th {
        let off_row = (tile_row * self.th) + row;
        let offset = off_row * self.width * self.cpp + (tile_col * self.tw * self.cpp);

        if offset < self.data.len() {
          //println!("Fill row: {}", row);
          if tile_col < self.tile_cols() - 1 || !self.needs_padding() {
            let sub = &self.data[offset..offset + self.tw * self.cpp];
            buf.extend_from_slice(sub);
          } else {
            buf.extend_from_slice(&self.data[offset..offset + (self.width % self.tw) * self.cpp]);
            let last_pix = buf.last().copied().unwrap_or_default();
            buf.extend(iter::repeat(last_pix).take((self.tw - (self.width % self.tw)) * self.cpp));
          };
        } else {
          //println!("extend row: {}", row);
          buf.extend_from_within((row - 1) * self.tw * self.cpp..((row - 1) * self.tw * self.cpp) + self.tw * self.cpp);
        }
      }
      Some(buf)
    } else {
      None
    }
  }

  fn size_hint(&self) -> (usize, Option<usize>) {
    (self.tile_count(), Some(self.tile_count()))
  }
}

/// A trait for types that can be partitioned into mutable tiles.
///
/// This trait allows splitting a collection or buffer of subpixels into
/// mutable tiles of specified dimensions, returning an iterator over the tiles.
///
/// # Type Parameters
/// - `'a`: Lifetime of the data being tiled.
/// - `T`: The subpixel type, which must implement the `SubPixel` trait.
///
/// # Required Methods
/// - `into_tiles_iter_mut`: Consumes `self` and returns a mutable iterator over tiles,
///   or an error if the data cannot be tiled with the given dimensions.
///
/// # Errors
/// Returns `ErrorNotTileable` if the data cannot be partitioned into tiles
/// with the specified width, tile width, or tile height.
pub trait TilesMut<'a, T>
where
  T: SubPixel,
{
  fn into_tiles_iter_mut(self, width: usize, cpp: usize, tile_width: usize, tile_height: usize) -> std::result::Result<IntoTilesIter<'a, T>, ErrorNotTileable>;
}

/// Implementation for mutable slices of T: SubPixel
impl<'a, T> TilesMut<'a, T> for &'a mut [T]
where
  T: SubPixel,
{
  fn into_tiles_iter_mut(self, width: usize, cpp: usize, tile_width: usize, tile_height: usize) -> std::result::Result<IntoTilesIter<'a, T>, ErrorNotTileable> {
    let Some(row_width) = width.checked_mul(cpp) else {
      return Err(ErrorNotTileable);
    };
    let Some(tile_line_len) = tile_width.checked_mul(cpp) else {
      return Err(ErrorNotTileable);
    };
    if row_width == 0 || tile_line_len == 0 || tile_height == 0 || self.is_empty() || !self.len().is_multiple_of(row_width) {
      return Err(ErrorNotTileable);
    }
    let height = self.len() / row_width;
    if !width.is_multiple_of(tile_width) || !height.is_multiple_of(tile_height) {
      return Err(ErrorNotTileable);
    }
    let Some(tile_count) = (width / tile_width).checked_mul(height / tile_height) else {
      return Err(ErrorNotTileable);
    };
    let Some(covered_len) = tile_count.checked_mul(tile_line_len).and_then(|len| len.checked_mul(tile_height)) else {
      return Err(ErrorNotTileable);
    };
    if covered_len != self.len() {
      return Err(ErrorNotTileable);
    }

    // Preserve the provenance of the complete allocation. Deriving this
    // pointer from a first-row subslice would make later strided rows
    // out-of-bounds under Rust's pointer model even when their addresses stay
    // inside the original allocation.
    let base = NonNull::new(self.as_mut_ptr()).ok_or(ErrorNotTileable)?;
    Ok(IntoTilesIter {
      count: 0,
      tile_count,
      width,
      cpp,
      tile_width,
      tile_height,
      len: self.len(),
      base,
      _borrow: PhantomData,
    })
  }
}

/// An iterator that splits a mutable slice into tiles of specified width and height.
///
/// # Type Parameters
/// - `T`: The type of elements in the slice.
///
/// This iterator yields mutable references to tiles within the original slice,
/// allowing in-place modification. It retains the provenance and exclusive
/// borrow of the complete allocation; each yielded tile owns one disjoint
/// rectangle of the validated exact grid.
pub struct IntoTilesIter<'a, T> {
  count: usize,
  tile_count: usize,
  width: usize,
  cpp: usize,
  tile_width: usize,
  tile_height: usize,
  len: usize,
  base: NonNull<T>,
  _borrow: PhantomData<&'a mut [T]>,
}

// SAFETY: construction consumes one exclusive slice and validates an exact
// rectangular tile grid. The iterator is the sole owner of its base pointer,
// and `next` yields every disjoint tile rectangle at most once. Moving that
// ownership to another thread is valid when the elements themselves are Send.
unsafe impl<T: Send> Send for IntoTilesIter<'_, T> {}

/// We know the exact amount of tiles that can be
/// produced, so we mark the iterator as ExactSizeIterator
impl<'a, T> ExactSizeIterator for IntoTilesIter<'a, T> where T: Send {}

// unsafe impl<'a, T> TrustedLen for IntoTilesIter<'a, T> where T: Send {}

/// A iterator that gives owned Tiles
impl<'a, T> Iterator for IntoTilesIter<'a, T> {
  type Item = Tile<'a, T>;

  fn next(&mut self) -> Option<Self::Item> {
    if self.count >= self.tile_count {
      return None;
    }
    let tile_cols = self.width / self.tile_width;
    let tile_x = self.count % tile_cols;
    let tile_y = self.count / tile_cols;
    self.count += 1;

    // Every multiplication was represented in the validated complete grid at
    // construction. Repeating it here cannot overflow, and the final row end
    // is bounded by `len`.
    let row_stride = self.width * self.cpp;
    let line_len = self.tile_width * self.cpp;
    let start_index = tile_y * self.tile_height * row_stride + tile_x * line_len;
    let last_end = start_index + (self.tile_height - 1) * row_stride + line_len;
    debug_assert!(last_end <= self.len);

    // SAFETY: `start_index < last_end <= len`, and `base` retains the
    // provenance of the complete exclusively borrowed allocation.
    let base = unsafe { NonNull::new_unchecked(self.base.as_ptr().add(start_index)) };
    Some(Tile {
      base,
      tile_height: self.tile_height,
      row_stride,
      line_len,
      _borrow: PhantomData,
    })
  }

  fn size_hint(&self) -> (usize, Option<usize>) {
    let remaining = self.tile_count - self.count;
    (remaining, Some(remaining))
  }
}

/// Represents a rectangular tile within an image buffer.
///
/// # Type Parameters
/// - `'a`: Lifetime of the data the tile references.
/// - `T`: Pixel type contained in the tile.
///
/// Its base pointer retains the provenance of the complete source allocation,
/// not only the first row. The private geometry was checked by
/// [`TilesMut::into_tiles_iter_mut`].
pub struct Tile<'a, T> {
  base: NonNull<T>,
  tile_height: usize,
  row_stride: usize,
  line_len: usize,
  _borrow: PhantomData<&'a mut [T]>,
}

impl<'a, T> Tile<'a, T> {
  pub fn into_iter_mut(self) -> TileIterMut<'a, T> {
    TileIterMut { tile: self, current_line: 0 }
  }
}

// SAFETY: `IntoTilesIter::next` yields each exact-grid rectangle once. A Tile
// owns that exclusive rectangle for `'a`, and its iterator creates only
// disjoint row slices within it. Moving the rectangle is valid for Send data.
unsafe impl<T: Send> Send for Tile<'_, T> {}

/// An iterator that allows mutable access to the lines of a `Tile`.
///
/// # Type Parameters
/// * `T` - The type of the elements contained in the tile.
///
/// # Fields
/// * `tile` - The tile being iterated over.
/// * `current_line` - The index of the current line in the tile.
pub struct TileIterMut<'a, T> {
  tile: Tile<'a, T>,
  current_line: usize,
}

impl<'a, T> Iterator for TileIterMut<'a, T>
where
  T: SubPixel + 'a,
{
  type Item = LineMut<'a, T>;

  fn next(&mut self) -> Option<Self::Item> {
    if self.current_line >= self.tile.tile_height {
      return None;
    }

    let offset = self.current_line * self.tile.row_stride;
    self.current_line += 1;

    // SAFETY: the exact grid check proves this complete line is in the
    // original allocation. Lines in one tile differ by `row_stride` and tiles
    // have disjoint x/y rectangles, so no live mutable row slices overlap.
    let line_ptr = unsafe { self.tile.base.as_ptr().add(offset) };
    Some(unsafe { std::slice::from_raw_parts_mut(line_ptr, self.tile.line_len) })
  }

  fn size_hint(&self) -> (usize, Option<usize>) {
    (self.tile.tile_height - self.current_line, Some(self.tile.tile_height - self.current_line))
  }
}

impl<'a, T> ExactSizeIterator for TileIterMut<'a, T> where T: SubPixel + 'a {}

#[cfg(test)]
mod tests {
  use super::*;

  use rayon::prelude::*;

  #[test]
  fn tile_1x1() -> std::result::Result<(), Box<dyn std::error::Error>> {
    crate::init_test_logger();
    let w = 1;
    let h = 1;
    let c = 3;
    let buf = vec![0_u16; w * h * c];

    let tiles: Vec<Vec<u16>> = ImageTiler::new(&buf, w, h, c, 20, 20).collect();

    assert_eq!(tiles.len(), 1);
    assert_eq!(tiles[0].len(), c * 20 * 20);

    Ok(())
  }

  #[test]
  fn test_par_bridge() {
    #[rustfmt::skip]
    let mut vec = vec![
      1,  2,    3,  4,   5,  6,
      7,  8,    9, 10,  11, 12,

      13, 14,  15, 16,  17, 18,
      19, 20,  21, 22,  23, 24,
    ];
    let cpp = 1;
    let tiles = vec.into_tiles_iter_mut(6, cpp, 2, 2);
    assert!(tiles.is_ok());
    let tiles = tiles.expect("Tiling failed");

    tiles.par_bridge().for_each(|tile| {
      tile.into_iter_mut().for_each(|line| {
        for p in line {
          *p *= 2;
        }
      });
    });
  }

  #[test]
  fn test_par_bridge_without_collect() {
    #[rustfmt::skip]
    let mut vec = vec![
      1,  2,    3,  4,   5,  6,
      7,  8,    9, 10,  11, 12,

      13, 14,  15, 16,  17, 18,
      19, 20,  21, 22,  23, 24,
    ];
    let expected_vec: Vec<u16> = vec.iter().map(|p| p * 2).collect();
    let cpp = 1;
    let tiles = vec.into_tiles_iter_mut(6, cpp, 2, 2);
    assert!(tiles.is_ok());

    let tiles = tiles.expect("Tiling failed");

    tiles.par_bridge().for_each(|tile| {
      tile.into_iter_mut().for_each(|line| {
        for p in line {
          *p *= 2;
        }
      });
    });

    assert_eq!(vec, expected_vec);
  }

  #[test]
  fn test_tiles_mut() {
    #[rustfmt::skip]
    let mut vec = vec![
      1,  2,    3,  4,   5,  6,
      7,  8,    9, 10,  11, 12,

      13, 14,  15, 16,  17, 18,
      19, 20,  21, 22,  23, 24,
    ];
    let cpp = 1;
    let tiles = vec.into_tiles_iter_mut(6, cpp, 2, 2);
    assert!(tiles.is_ok());
    let tiles = tiles.expect("Tiling failed");

    let tiles: Vec<Tile<u16>> = tiles.collect();

    assert_eq!(tiles.len(), 6);
  }

  #[test]
  fn tile_rows_retain_complete_allocation_provenance() {
    #[rustfmt::skip]
    let mut pixels = vec![
       0,  1,   2,  3,
       4,  5,   6,  7,
       8,  9,  10, 11,
      12, 13,  14, 15,
    ];
    let mut tiles = pixels.as_mut_slice().into_tiles_iter_mut(4, 1, 2, 2).expect("an exact 2x2 grid is tileable");

    // Keep two tile owners live simultaneously, and keep every row borrow
    // live until both iterators are exhausted. Miri's strict provenance model
    // catches a later-row pointer derived from only a first-row subslice.
    let left = tiles.next().expect("left tile");
    let right = tiles.next().expect("right tile");
    let left_rows: Vec<_> = left.into_iter_mut().collect();
    let right_rows: Vec<_> = right.into_iter_mut().collect();
    for row in left_rows {
      row.fill(100);
    }
    for row in right_rows {
      row.fill(200);
    }

    assert_eq!(pixels, vec![100, 100, 200, 200, 100, 100, 200, 200, 8, 9, 10, 11, 12, 13, 14, 15]);
  }

  #[test]
  fn tiles_reject_incomplete_or_overflowing_geometry_without_panicking() {
    let mut empty = Vec::<u16>::new();
    assert!(empty.as_mut_slice().into_tiles_iter_mut(0, 1, 1, 1).is_err());
    assert!(empty.as_mut_slice().into_tiles_iter_mut(1, 1, 1, 1).is_err());

    let mut pixels = vec![0_u16; 24];
    assert!(pixels.as_mut_slice().into_tiles_iter_mut(6, 0, 2, 2).is_err());
    assert!(pixels.as_mut_slice().into_tiles_iter_mut(6, 1, 0, 2).is_err());
    assert!(pixels.as_mut_slice().into_tiles_iter_mut(6, 1, 2, 0).is_err());
    assert!(pixels.as_mut_slice().into_tiles_iter_mut(5, 1, 1, 1).is_err());
    assert!(pixels.as_mut_slice().into_tiles_iter_mut(6, 1, 4, 2).is_err());
    assert!(pixels.as_mut_slice().into_tiles_iter_mut(6, usize::MAX, 2, 2).is_err());
    assert!(pixels.as_mut_slice().into_tiles_iter_mut(6, 1, usize::MAX, 2).is_err());
  }

  #[test]
  fn exhausted_tile_iterators_keep_exact_size_contracts() {
    let mut pixels = vec![0_u16; 16];
    let mut tiles = pixels.as_mut_slice().into_tiles_iter_mut(4, 1, 2, 2).expect("exact grid");
    assert_eq!(tiles.len(), 4);
    let tile = tiles.next().expect("first tile");
    assert_eq!(tiles.len(), 3);
    for _ in 0..3 {
      assert!(tiles.next().is_some());
    }
    assert_eq!(tiles.len(), 0);
    assert!(tiles.next().is_none());
    assert!(tiles.next().is_none());
    assert_eq!(tiles.len(), 0);

    let mut rows = tile.into_iter_mut();
    assert_eq!(rows.len(), 2);
    assert!(rows.next().is_some());
    assert_eq!(rows.len(), 1);
    assert!(rows.next().is_some());
    assert!(rows.next().is_none());
    assert!(rows.next().is_none());
    assert_eq!(rows.len(), 0);
  }
}
