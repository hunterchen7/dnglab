#[cfg(not(feature = "force-baseline"))]
use multiversion::multiversion;
use rayon::prelude::*;

use crate::{
  decoders::decode_threaded_prealloc,
  formats::tiff::Rational,
  imgop::{Dim2, Point, Rect},
};

pub trait SubPixel: Default + std::fmt::Debug + Clone + Copy + Send + Sync + Into<Rational> {
  fn as_f32(self) -> f32;
  fn as_u16(self) -> u16;
}

impl SubPixel for u16 {
  fn as_f32(self) -> f32 {
    self as f32
  }

  fn as_u16(self) -> u16 {
    self as u16
  }
}
impl SubPixel for f32 {
  fn as_f32(self) -> f32 {
    self as f32
  }

  fn as_u16(self) -> u16 {
    self as u16
  }
}

pub type LineMut<'a, T> = &'a mut [T];

pub type Line<'a, T> = &'a [T];

#[derive(Clone)]
pub struct Pix2D<T: SubPixel> {
  pub width: usize,
  pub height: usize,
  pub data: Vec<T>,
  pub initialized: bool,
}

pub type PixU16 = Pix2D<u16>;
pub type PixF32 = Pix2D<f32>;

impl<T> Pix2D<T>
where
  T: SubPixel,
{
  pub fn new_with(data: Vec<T>, width: usize, height: usize) -> Self {
    let len = height.checked_mul(width).expect("pixel dimensions overflow");
    assert_eq!(data.len(), len);
    Self {
      data,
      width,
      height,
      initialized: true,
    }
  }

  pub fn new(width: usize, height: usize) -> Self {
    let len = height.checked_mul(width).expect("pixel dimensions overflow");
    let data = vec![T::default(); len];
    Self {
      data,
      width,
      height,
      initialized: true,
    }
  }

  pub fn new_uninit(width: usize, height: usize) -> Self {
    let len = height.checked_mul(width).expect("pixel dimensions overflow");
    let data = Vec::with_capacity(len);
    Self {
      data,
      width,
      height,
      initialized: false,
    }
  }

  pub fn is_initialized(&self) -> bool {
    self.initialized
  }

  pub fn into_inner(self) -> Vec<T> {
    self.data
  }

  pub fn len(&self) -> usize {
    self.data.len()
  }

  pub fn dim(&self) -> Dim2 {
    Dim2::new(self.width, self.height)
  }

  pub fn rect(&self) -> Rect {
    Rect::new(Point::default(), Dim2::new(self.width, self.height))
  }

  pub fn update_dimension(&mut self, dim: Dim2) {
    let old_len = self.width.checked_mul(self.height).expect("old pixel dimensions overflow");
    let new_len = dim.w.checked_mul(dim.h).expect("new pixel dimensions overflow");
    if old_len == new_len {
      self.width = dim.w;
      self.height = dim.h;
    } else {
      panic!("Can not change dimension: mismatch with old dimension: {:?} vs. {:?}", self.dim(), dim);
    }
  }

  pub fn pixels(&self) -> &[T] {
    debug_assert!(self.initialized);
    &self.data
  }

  pub fn pixels_mut(&mut self) -> &mut [T] {
    debug_assert!(self.initialized);
    &mut self.data
  }

  pub fn pixel_rows(&self) -> std::slice::ChunksExact<'_, T> {
    debug_assert!(self.initialized);
    self.data.chunks_exact(self.width)
  }

  pub fn pixel_rows_mut(&mut self) -> std::slice::ChunksExactMut<'_, T> {
    debug_assert!(self.initialized);
    self.data.chunks_exact_mut(self.width)
  }

  pub fn par_pixel_rows_mut(&mut self) -> rayon::slice::ChunksExactMut<'_, T> {
    debug_assert!(self.initialized);
    self.data.par_chunks_exact_mut(self.width)
  }

  #[inline(always)]
  pub fn row(&self, row: usize) -> &[T] {
    debug_assert!(self.initialized);
    let start = row * self.width;
    &self.data[start..start + self.width]
  }

  #[inline(always)]
  pub fn row_mut(&mut self, row: usize) -> &mut [T] {
    debug_assert!(self.initialized);
    let start = row * self.width;
    &mut self.data[start..start + self.width]
  }

  #[inline(always)]
  pub fn at(&self, row: usize, col: usize) -> &T {
    assert!(self.initialized, "pixel storage is not initialized");
    assert!(
      row < self.height && col < self.width,
      "pixel ({row}, {col}) is outside {}x{}",
      self.width,
      self.height
    );
    let index = row
      .checked_mul(self.width)
      .and_then(|index| index.checked_add(col))
      .expect("pixel index overflow");
    self.data.get(index).expect("pixel dimensions and storage length are inconsistent")
  }

  #[inline(always)]
  pub fn at_mut(&mut self, row: usize, col: usize) -> &mut T {
    assert!(self.initialized, "pixel storage is not initialized");
    assert!(
      row < self.height && col < self.width,
      "pixel ({row}, {col}) is outside {}x{}",
      self.width,
      self.height
    );
    let index = row
      .checked_mul(self.width)
      .and_then(|index| index.checked_add(col))
      .expect("pixel index overflow");
    self.data.get_mut(index).expect("pixel dimensions and storage length are inconsistent")
  }

  #[inline(always)]
  pub fn for_each<F>(&mut self, op: F)
  where
    F: Fn(T) -> T + Send + Sync,
  {
    assert!(self.initialized);
    self.data.par_iter_mut().for_each(|v| *v = op(*v));
  }

  #[inline(always)]
  pub fn for_each_index<F>(&mut self, op: F)
  where
    F: Fn(T, usize, usize) -> T,
  {
    assert!(self.initialized);
    self
      .pixel_rows_mut()
      .enumerate()
      .for_each(|(row, rowbuf)| rowbuf.iter_mut().enumerate().for_each(|(col, v)| *v = op(*v, row, col)));
  }

  pub fn crop(&self, area: Rect) -> Self {
    assert!(self.initialized);
    crop(&self, area)
  }

  pub fn into_crop(self, area: Rect) -> Self {
    if self.dim() == area.d && area.p == Point::zero() {
      self // No-Op
    } else {
      crop(&self, area)
    }
  }
}

#[cfg_attr(not(feature = "force-baseline"), multiversion(targets("x86_64+avx+avx2", "x86+sse", "aarch64+neon")))]
fn crop<T>(pixbuf: &Pix2D<T>, area: Rect) -> Pix2D<T>
where
  T: SubPixel,
{
  let mut output;
  if pixbuf.initialized {
    output = Pix2D::<T>::new(area.width(), area.height());

    output.par_pixel_rows_mut().enumerate().for_each(|(row, line)| {
      let src_row = pixbuf.row(area.y() + row);
      line.copy_from_slice(&src_row[area.x()..area.x() + line.len()]);
    });
  } else {
    output = Pix2D::<T>::new_uninit(area.width(), area.height());
  }
  output
}

#[cfg_attr(not(feature = "force-baseline"), multiversion(targets("x86_64+avx+avx2", "x86+sse", "aarch64+neon")))]
pub(crate) fn deinterleave2x2<T>(pixbuf: &Pix2D<T>) -> crate::Result<Pix2D<T>>
where
  T: SubPixel,
{
  if pixbuf.initialized {
    let mut output = Pix2D::<T>::new(pixbuf.width, pixbuf.height);

    let line_width = pixbuf.width;

    let half_width = line_width / 2;
    let line_distance = line_width;
    let ch0 = &pixbuf[..];
    let ch1 = &pixbuf[half_width..];
    let ch2 = &pixbuf[pixbuf.len() / 2..];
    let ch3 = &pixbuf[pixbuf.len() / 2 + half_width..];

    decode_threaded_prealloc(&mut output, &|line, row| {
      let src_row = row / 2;
      let offset = src_row * line_distance;
      let ch_a;
      let ch_b;
      if row & 1 == 0 {
        // For even rows, we take top-left and top-right channel data.
        ch_a = &ch0[offset..offset + half_width];
        ch_b = &ch1[offset..offset + half_width];
      } else {
        // For odd rows, we take bottom-left and bottom-right channel data.
        ch_a = &ch2[offset..offset + half_width];
        ch_b = &ch3[offset..offset + half_width];
      }

      debug_assert_eq!(ch_a.len(), ch_b.len());
      debug_assert_eq!(ch_a.len() + ch_b.len(), line.len());
      debug_assert_eq!(line_width, line.len());
      line.chunks_exact_mut(2).zip(ch_a.iter().zip(ch_b.iter())).for_each(|(dst, (a, b))| {
        dst[0] = *a;
        dst[1] = *b;
      });
      Ok(())
    })?;
    Ok(output)
  } else {
    Ok(pixbuf.clone())
  }
}

/*
impl<T> Index<usize> for Pix2D<T> {
  type Output = T;
  fn index<'a>(&'a self, i: usize) -> &'a T {
    &self.data[i]
  }
}
 */

impl<I, T> std::ops::Index<I> for Pix2D<T>
where
  I: std::slice::SliceIndex<[T]>,
  T: SubPixel,
{
  type Output = I::Output;

  fn index(&self, index: I) -> &Self::Output {
    &self.data[index]
  }
}

impl<I, T> std::ops::IndexMut<I> for Pix2D<T>
where
  I: std::slice::SliceIndex<[T]>,
  T: SubPixel,
{
  fn index_mut<'a>(&mut self, index: I) -> &mut Self::Output {
    &mut self.data[index]
  }
}

/*
impl<T> Default for Pix2D<T>
where
  T: Default,
{
  fn default() -> Self {
    Self {
      width: 0,
      height: 0,
      data: Default::default(),
      initialized: false,
    }
  }
}
 */

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RectPartitionError {
  ImageGeometry,
  RectangleGeometry,
  Coverage,
}

/// One exclusively owned rectangular view into a pixel buffer.
///
/// Each row is a separate mutable slice because a strided rectangle is not
/// contiguous in the source allocation. Instances are constructed together by
/// [`partition_rect_rows_mut`], which proves that their rectangles cover the
/// image exactly once before it creates any mutable row slices.
pub(crate) struct RectRowsMut<'a, T> {
  width: usize,
  rows: Vec<&'a mut [T]>,
}

impl<T> RectRowsMut<'_, T> {
  pub(crate) fn width(&self) -> usize {
    self.width
  }

  pub(crate) fn height(&self) -> usize {
    self.rows.len()
  }

  #[inline(always)]
  pub(crate) fn at_mut(&mut self, row: usize, col: usize) -> &mut T {
    assert!(
      row < self.height() && col < self.width,
      "partition pixel ({row}, {col}) is outside {}x{}",
      self.width,
      self.height()
    );
    &mut self.rows[row][col]
  }
}

/// Validates that rectangles partition an image exactly once.
///
/// This does not inspect or allocate the image buffer, so decoders can reject
/// hostile strip metadata before committing memory for the decoded image.
pub(crate) fn validate_rect_partition(width: usize, height: usize, rects: &[Rect]) -> std::result::Result<(), RectPartitionError> {
  // Both current callers describe camera strips (at most a few hundred in
  // known files). Bound hostile metadata before validation work or retained
  // row-slice storage can scale with attacker-controlled u16 cardinalities.
  const MAX_RECT_PARTITIONS: usize = 4_096;
  const MAX_PAIRWISE_CHECKS: usize = 8_400_000;
  const MAX_ROW_RECT_SCANS: usize = 8_000_000;
  const MAX_PARTITION_ROW_REFS: usize = 1_000_000;
  let Some(image_len) = width.checked_mul(height) else {
    return Err(RectPartitionError::ImageGeometry);
  };
  if width == 0 || height == 0 || rects.is_empty() || rects.len() > MAX_RECT_PARTITIONS {
    return Err(RectPartitionError::ImageGeometry);
  }
  let Some(pairwise_checks) = rects.len().checked_mul(rects.len().saturating_sub(1)).map(|checks| checks / 2) else {
    return Err(RectPartitionError::ImageGeometry);
  };
  let Some(row_rect_scans) = height.checked_mul(rects.len()) else {
    return Err(RectPartitionError::ImageGeometry);
  };
  if pairwise_checks > MAX_PAIRWISE_CHECKS || row_rect_scans > MAX_ROW_RECT_SCANS {
    return Err(RectPartitionError::ImageGeometry);
  }

  let mut covered_area = 0_usize;
  let mut partition_row_refs = 0_usize;
  for rect in rects.iter().copied() {
    if rect.d.w == 0 || rect.d.h == 0 {
      return Err(RectPartitionError::RectangleGeometry);
    }
    let Some(right) = rect.p.x.checked_add(rect.d.w) else {
      return Err(RectPartitionError::RectangleGeometry);
    };
    let Some(bottom) = rect.p.y.checked_add(rect.d.h) else {
      return Err(RectPartitionError::RectangleGeometry);
    };
    if right > width || bottom > height {
      return Err(RectPartitionError::RectangleGeometry);
    }
    let Some(rect_area) = rect.d.w.checked_mul(rect.d.h) else {
      return Err(RectPartitionError::RectangleGeometry);
    };
    let Some(next_area) = covered_area.checked_add(rect_area) else {
      return Err(RectPartitionError::RectangleGeometry);
    };
    covered_area = next_area;
    let Some(next_row_refs) = partition_row_refs.checked_add(rect.d.h) else {
      return Err(RectPartitionError::RectangleGeometry);
    };
    partition_row_refs = next_row_refs;
  }
  if covered_area != image_len || partition_row_refs > MAX_PARTITION_ROW_REFS {
    return Err(RectPartitionError::Coverage);
  }
  for (left_index, left) in rects.iter().copied().enumerate() {
    let left_right = left.p.x + left.d.w;
    let left_bottom = left.p.y + left.d.h;
    for right in rects.iter().copied().skip(left_index + 1) {
      let right_right = right.p.x + right.d.w;
      let right_bottom = right.p.y + right.d.h;
      if left.p.x < right_right && right.p.x < left_right && left.p.y < right_bottom && right.p.y < left_bottom {
        return Err(RectPartitionError::Coverage);
      }
    }
  }

  Ok(())
}

/// Splits an image into an exact set of non-overlapping rectangular views.
///
/// The rectangles can be supplied in any order. They must be non-empty,
/// in-bounds, and cover every image pixel exactly once. The implementation uses
/// only safe slice splitting, so each returned view owns mutable access to
/// disjoint rows and can move to a worker thread safely.
pub(crate) fn partition_rect_rows_mut<'a, T>(
  data: &'a mut [T],
  width: usize,
  height: usize,
  rects: &[Rect],
) -> std::result::Result<Vec<RectRowsMut<'a, T>>, RectPartitionError> {
  let Some(image_len) = width.checked_mul(height) else {
    return Err(RectPartitionError::ImageGeometry);
  };
  if data.len() != image_len {
    return Err(RectPartitionError::ImageGeometry);
  }
  validate_rect_partition(width, height, rects)?;

  let mut rect_order: Vec<usize> = (0..rects.len()).collect();
  rect_order.sort_unstable_by_key(|rect_index| rects[*rect_index].p.x);
  let mut partition_rows: Vec<Vec<&'a mut [T]>> = rects.iter().map(|rect| Vec::with_capacity(rect.d.h)).collect();
  for (row_index, row) in data.chunks_exact_mut(width).enumerate() {
    let mut remainder = row;
    for rect_index in rect_order.iter().copied() {
      let rect = rects[rect_index];
      if row_index < rect.p.y || row_index >= rect.p.y + rect.d.h {
        continue;
      }
      let (partition_row, next) = remainder.split_at_mut(rects[rect_index].d.w);
      partition_rows[rect_index].push(partition_row);
      remainder = next;
    }
    debug_assert!(remainder.is_empty());
  }

  debug_assert!(partition_rows.iter().zip(rects).all(|(rows, rect)| rows.len() == rect.d.h));
  Ok(
    rects
      .iter()
      .zip(partition_rows)
      .map(|(rect, rows)| RectRowsMut { width: rect.d.w, rows })
      .collect(),
  )
}

#[derive(Clone)]
pub struct Color2D<T, const N: usize> {
  pub width: usize,
  pub height: usize,
  pub data: Vec<[T; N]>,
}

pub type RgbF32 = Color2D<f32, 3>;
pub type Ch4F32 = Color2D<f32, 4>;

impl<T, const N: usize> Color2D<T, N>
where
  T: Copy + Clone + Default + Send,
  [T; N]: Default,
{
  pub fn new_with(data: Vec<[T; N]>, width: usize, height: usize) -> Self {
    let len = height.checked_mul(width).expect("pixel dimensions overflow");
    assert_eq!(data.len(), len);
    Self { data, width, height }
  }

  pub fn new(width: usize, height: usize) -> Self {
    let len = height.checked_mul(width).expect("pixel dimensions overflow");
    let data = vec![<[T; N]>::default(); len];
    Self { data, width, height }
  }

  pub fn into_inner(self) -> Vec<[T; N]> {
    self.data
  }

  pub fn dim(&self) -> Dim2 {
    Dim2::new(self.width, self.height)
  }

  pub fn rect(&self) -> Rect {
    Rect::new(Point::default(), Dim2::new(self.width, self.height))
  }

  pub fn flatten(&self) -> Vec<T> {
    self.data.iter().flatten().copied().collect::<Vec<T>>()
  }

  pub fn data_mut_ptr(&mut self) -> Color2DPtr<T, N> {
    Color2DPtr::new(self)
  }

  pub fn pixels(&self) -> &[[T; N]] {
    &self.data
  }

  pub fn pixels_mut(&mut self) -> &mut [[T; N]] {
    &mut self.data
  }

  pub fn pixel_rows(&self) -> std::slice::ChunksExact<'_, [T; N]> {
    self.data.chunks_exact(self.width)
  }

  pub fn pixel_rows_mut(&mut self) -> std::slice::ChunksExactMut<'_, [T; N]> {
    self.data.chunks_exact_mut(self.width)
  }

  #[inline(always)]
  pub fn at(&self, row: usize, col: usize) -> &[T; N] {
    assert!(
      row < self.height && col < self.width,
      "pixel ({row}, {col}) is outside {}x{}",
      self.width,
      self.height
    );
    let index = row
      .checked_mul(self.width)
      .and_then(|index| index.checked_add(col))
      .expect("pixel index overflow");
    self.data.get(index).expect("pixel dimensions and storage length are inconsistent")
  }

  #[inline(always)]
  pub fn at_mut(&mut self, row: usize, col: usize) -> &mut [T; N] {
    assert!(
      row < self.height && col < self.width,
      "pixel ({row}, {col}) is outside {}x{}",
      self.width,
      self.height
    );
    let index = row
      .checked_mul(self.width)
      .and_then(|index| index.checked_add(col))
      .expect("pixel index overflow");
    self.data.get_mut(index).expect("pixel dimensions and storage length are inconsistent")
  }

  #[inline(always)]
  pub fn for_each<F>(&mut self, op: F)
  where
    F: Fn([T; N]) -> [T; N] + Send + Sync,
  {
    self.data.par_iter_mut().for_each(|v| *v = op(*v));
  }

  #[inline(always)]
  pub fn for_each_row<F>(&mut self, op: F)
  where
    F: Fn(usize, &mut [[T; N]]) + Send + Sync,
  {
    self.data.par_chunks_exact_mut(self.width).enumerate().for_each(|(row, data)| op(row, data));
  }

  // TODO: use par_iterator
  #[inline(always)]
  pub fn for_each_index<F>(&mut self, op: F)
  where
    F: Fn([T; N], usize, usize) -> [T; N],
  {
    self
      .pixel_rows_mut()
      .enumerate()
      .for_each(|(row, rowbuf)| rowbuf.iter_mut().enumerate().for_each(|(col, v)| *v = op(*v, row, col)));
  }

  pub fn crop(&self, area: Rect) -> Self {
    let mut output = Vec::with_capacity(area.d.h * area.d.w);
    assert!(area.p.y + area.d.h <= self.height);
    assert!(area.p.x + area.d.w <= self.width);
    output.extend(
      self
        .pixels()
        .chunks_exact(self.width)
        .skip(area.p.y)
        .take(area.d.h)
        .flat_map(|row| row[area.p.x..area.p.x + area.d.w].iter())
        .cloned(),
    );
    Self::new_with(output, area.d.w, area.d.h)
  }
}

impl<T, const N: usize> Default for Color2D<T, N>
where
  T: Default,
{
  fn default() -> Self {
    Self {
      width: 0,
      height: 0,
      data: Default::default(),
    }
  }
}

#[derive(Clone, Debug)]
pub struct Color2DPtr<T, const N: usize> {
  ptr: *mut T,
  pub width: usize,
  pub height: usize,
}
impl<T, const N: usize> Color2DPtr<T, N>
where
  T: Copy + Clone,
{
  fn new(orig: &mut Color2D<T, N>) -> Self {
    Self {
      ptr: orig.data.as_mut_ptr().cast::<T>(),
      width: orig.width,
      height: orig.height,
    }
  }

  /// Copies one component through the shared raw pointer.
  ///
  /// # Safety
  ///
  /// `row`, `col`, and `component` must be in bounds. The source [`Color2D`]
  /// allocation must remain alive and must not move. No thread may write the
  /// same component while this read executes; writes to distinct components
  /// are permitted.
  #[inline(always)]
  pub unsafe fn read_component(&self, row: usize, col: usize, component: usize) -> T {
    unsafe {
      debug_assert!(row < self.height && col < self.width && component < N);
      self.ptr.add((row * self.width + col) * N + component).read()
    }
  }

  /// Writes one component through the raw pointer.
  ///
  /// # Safety
  ///
  /// `row`, `col`, and `component` must be in bounds. The source [`Color2D`]
  /// allocation must remain alive and must not move. No other thread may read
  /// or write the same component while this write executes.
  #[inline(always)]
  pub unsafe fn write_component(&self, row: usize, col: usize, component: usize, value: T) {
    unsafe {
      debug_assert!(row < self.height && col < self.width && component < N);
      self.ptr.add((row * self.width + col) * N + component).write(value);
    }
  }
}

// SAFETY: every dereference remains behind an unsafe method whose caller must
// guarantee that concurrent writes are disjoint from all reads and writes.
// Sharing the handle is valid only when the copied element can itself cross
// and be referenced across threads.
unsafe impl<T: Send + Sync, const N: usize> Sync for Color2DPtr<T, N> {}

#[macro_export]
macro_rules! alloc_image_f32_plain {
  ($width:expr, $height:expr, $dummy: expr) => {{
    if $width * $height > 500000000 || $width > 50000 || $height > 50000 {
      panic!("rawler: surely there's no such thing as a >500MP or >50000 px wide/tall image!");
    }
    if $dummy {
      $crate::pixarray::PixF32::new_uninit($width, $height)
    } else {
      $crate::pixarray::PixF32::new($width, $height)
    }
  }};
}

#[macro_export]
macro_rules! alloc_image_plain {
  ($width:expr, $height:expr, $dummy: expr) => {{
    if $width * $height > 500000000 || $width > 50000 || $height > 50000 {
      panic!("rawler: surely there's no such thing as a >500MP or >50000 px wide/tall image!");
    }
    if $dummy {
      $crate::pixarray::PixU16::new_uninit($width, $height)
    } else {
      $crate::pixarray::PixU16::new($width, $height)
    }
  }};
}

#[macro_export]
macro_rules! alloc_image {
  ($width:expr, $height:expr, $dummy: expr) => {{
    if $dummy {
      return $crate::pixarray::PixU16::new_uninit($width, $height);
    } else {
      $crate::alloc_image_plain!($width, $height, $dummy)
    }
  }};
}

#[macro_export]
macro_rules! alloc_image_ok {
  ($width:expr, $height:expr, $dummy: expr) => {{
    if $dummy {
      return Ok($crate::pixarray::PixU16::new_uninit($width, $height));
    } else {
      $crate::alloc_image_plain!($width, $height, $dummy)
    }
  }};
}

#[cfg(test)]
mod tests {
  use super::{Color2D, PixU16, partition_rect_rows_mut};
  use crate::imgop::{Dim2, Point, Rect};
  #[cfg(not(miri))]
  use rayon::prelude::*;

  #[test]
  #[should_panic(expected = "outside 2x2")]
  fn pix2d_safe_access_rejects_a_column_that_wraps_into_the_next_row() {
    let pixels = PixU16::new_with(vec![0; 4], 2, 2);
    let _ = pixels.at(0, 2);
  }

  #[test]
  #[should_panic(expected = "outside 2x2")]
  fn color2d_safe_access_rejects_a_row_at_the_height() {
    let pixels = Color2D::<u16, 3>::new_with(vec![[0; 3]; 4], 2, 2);
    let _ = pixels.at(2, 0);
  }

  #[test]
  #[should_panic]
  fn color2d_rejects_inconsistent_safe_construction() {
    let _ = Color2D::<u16, 3>::new_with(vec![[0; 3]; 3], 2, 2);
  }

  #[test]
  fn disjoint_rect_partitions_match_sequential_and_parallel_writes() {
    let width = 8;
    let height = 6;
    let rects = [
      Rect::new(Point::new(3, 0), Dim2::new(5, 2)),
      Rect::new(Point::new(0, 0), Dim2::new(3, 6)),
      Rect::new(Point::new(3, 2), Dim2::new(2, 4)),
      Rect::new(Point::new(5, 2), Dim2::new(3, 4)),
    ];
    let mut sequential = vec![0_u16; width * height];
    let mut parallel = sequential.clone();

    for (partition_index, mut partition) in partition_rect_rows_mut(&mut sequential, width, height, &rects).unwrap().into_iter().enumerate() {
      for row in 0..partition.height() {
        for col in 0..partition.width() {
          *partition.at_mut(row, col) = (partition_index * 1_000 + row * 100 + col) as u16;
        }
      }
    }
    let parallel_partitions = partition_rect_rows_mut(&mut parallel, width, height, &rects).unwrap();
    #[cfg(not(miri))]
    parallel_partitions
      .into_par_iter()
      .enumerate()
      .for_each(|(partition_index, mut partition)| fill_partition(partition_index, &mut partition));
    #[cfg(miri)]
    parallel_partitions
      .into_iter()
      .enumerate()
      .for_each(|(partition_index, mut partition)| fill_partition(partition_index, &mut partition));

    fn fill_partition(partition_index: usize, partition: &mut super::RectRowsMut<'_, u16>) {
      for row in 0..partition.height() {
        for col in 0..partition.width() {
          *partition.at_mut(row, col) = (partition_index * 1_000 + row * 100 + col) as u16;
        }
      }
    }

    assert_eq!(parallel, sequential);
    assert_eq!(&parallel[..8], &[1_000, 1_001, 1_002, 0, 1, 2, 3, 4]);
    assert_eq!(&parallel[2 * width..3 * width], &[1_200, 1_201, 1_202, 2_000, 2_001, 3_000, 3_001, 3_002]);
  }

  #[test]
  fn rect_partitions_reject_malformed_geometry() {
    let mut pixels = vec![0_u16; 16];
    // The total area still equals the image area. This reaches the pairwise
    // overlap proof instead of failing the earlier area check.
    let overlap = [Rect::new(Point::zero(), Dim2::new(3, 4)), Rect::new(Point::new(2, 0), Dim2::new(1, 4))];
    assert!(partition_rect_rows_mut(&mut pixels, 4, 4, &overlap).is_err());

    let gap = [Rect::new(Point::zero(), Dim2::new(1, 4)), Rect::new(Point::new(2, 0), Dim2::new(2, 4))];
    assert!(partition_rect_rows_mut(&mut pixels, 4, 4, &gap).is_err());

    let out_of_bounds = [Rect::new(Point::new(3, 0), Dim2::new(2, 4))];
    assert!(partition_rect_rows_mut(&mut pixels, 4, 4, &out_of_bounds).is_err());

    let overflow = [Rect::new(Point::new(usize::MAX, 0), Dim2::new(2, 4))];
    assert!(partition_rect_rows_mut(&mut pixels, 4, 4, &overflow).is_err());

    let empty = [Rect::new(Point::zero(), Dim2::new(0, 4))];
    assert!(partition_rect_rows_mut(&mut pixels, 4, 4, &empty).is_err());

    let full = [Rect::new(Point::zero(), Dim2::new(4, 4))];
    assert!(partition_rect_rows_mut(&mut pixels[..15], 4, 4, &full).is_err());

    let too_many = vec![Rect::new(Point::zero(), Dim2::new(1, 1)); 4_097];
    let mut wide_pixels = vec![0_u16; 4_097];
    assert!(partition_rect_rows_mut(&mut wide_pixels, 4_097, 1, &too_many).is_err());

    let too_many_row_scans = vec![Rect::new(Point::zero(), Dim2::new(1, 1)); 4_000];
    let mut tall_pixels = vec![0_u16; 2_001];
    assert!(partition_rect_rows_mut(&mut tall_pixels, 1, 2_001, &too_many_row_scans).is_err());

    let too_many_row_refs: Vec<_> = (0..1_000).map(|col| Rect::new(Point::new(col, 0), Dim2::new(1, 1_001))).collect();
    let mut unit_pixels = vec![(); 1_001_000];
    assert!(partition_rect_rows_mut(&mut unit_pixels, 1_000, 1_001, &too_many_row_refs).is_err());
  }
}
