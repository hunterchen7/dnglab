use crate::bits::Endian;
use crate::decoders::decode_threaded_multiline;
use crate::decompressors::ljpeg::decompressors::*;
use crate::decompressors::ljpeg::huffman::*;
use crate::pixarray::PixU16;
use crate::pumps::ByteStream;
use std::sync::Arc;

mod decompressors;
pub mod huffman;

enum Marker {
  Stuff = 0x00,
  SOF3 = 0xc3, // lossless
  DHT = 0xc4,  // huffman tables
  SOI = 0xd8,  // start of image
  EOI = 0xd9,  // end of image
  SOS = 0xda,  // start of scan
  DQT = 0xdb,  // quantization tables
  Fill = 0xff,
}

fn m(marker: Marker) -> u8 {
  marker as u8
}

fn read_u8(input: &mut ByteStream<'_>, context: &str) -> Result<u8, String> {
  input.try_get_u8().ok_or_else(|| format!("ljpeg: truncated {context}"))
}

fn read_segment<'a>(input: &mut ByteStream<'a>, name: &str) -> Result<ByteStream<'a>, String> {
  let length = input.try_get_u16().ok_or_else(|| format!("ljpeg: truncated {name} length"))? as usize;
  let payload_length = length.checked_sub(2).ok_or_else(|| format!("ljpeg: invalid {name} length {length}"))?;
  let payload = input
    .try_take_bytes(payload_length)
    .ok_or_else(|| format!("ljpeg: truncated {name} segment (declared {length} bytes)"))?;
  Ok(ByteStream::new(payload, Endian::Big))
}

#[derive(Debug, Copy, Clone)]
struct JpegComponentInfo {
  // These values are fixed over the whole image, read from the SOF marker.
  id: usize, // identifier for this component (0..255)
  #[allow(dead_code)]
  index: usize, // its index in SOF or cPtr->compInfo[]

  // Huffman table selector (0..3). The value may vary between scans.
  // It is read from the SOS marker.
  dc_tbl_num: usize,
  super_h: usize, // Horizontal Supersampling
  super_v: usize, // Vertical Supersampling
}

#[derive(Debug, Clone)]
struct SOFInfo {
  width: usize,
  height: usize,
  cps: usize,
  precision: usize,
  components: Vec<JpegComponentInfo>,
  csfix: bool,
}

impl SOFInfo {
  fn empty(csfix: bool) -> SOFInfo {
    SOFInfo {
      width: 0,
      height: 0,
      cps: 0,
      precision: 0,
      components: Vec::new(),
      csfix,
    }
  }

  fn parse_sof(&mut self, input: &mut ByteStream) -> Result<(), String> {
    let mut segment = read_segment(input, "SOF")?;
    let payload_length = segment.remaining_bytes();
    let precision = read_u8(&mut segment, "SOF precision")? as usize;
    let height = segment.try_get_u16().ok_or_else(|| "ljpeg: truncated SOF height".to_string())? as usize;
    let width = segment.try_get_u16().ok_or_else(|| "ljpeg: truncated SOF width".to_string())? as usize;
    let cps = read_u8(&mut segment, "SOF component count")? as usize;

    if !(1..=16).contains(&precision) {
      return Err(format!("ljpeg: invalid sample precision {precision}"));
    }
    if width == 0 || height == 0 {
      return Err(format!("ljpeg: invalid frame dimensions {width}x{height}"));
    }
    if !(1..=4).contains(&cps) {
      return Err("ljpeg: Only from 1 to 4 components are supported.".to_string());
    }
    let expected_payload_length = 6 + cps * 3;
    if payload_length != expected_payload_length {
      return Err("ljpeg: Header size mismatch.".to_string());
    }

    let mut components = Vec::with_capacity(cps);
    let mut component_ids = [false; 256];
    for i in 0..cps {
      let id = read_u8(&mut segment, "SOF component identifier")? as usize;
      let sampling = read_u8(&mut segment, "SOF sampling factors")? as usize;
      let _quantization_table = read_u8(&mut segment, "SOF quantization selector")?;
      if component_ids[id] {
        return Err(format!("ljpeg: duplicate component identifier {id}"));
      }
      component_ids[id] = true;
      let super_v = sampling & 0xf;
      let super_h = sampling >> 4;
      if !(1..=4).contains(&super_h) || !(1..=4).contains(&super_v) {
        return Err(format!("ljpeg: invalid sampling factors {super_h}x{super_v} for component {id}"));
      }

      components.push(JpegComponentInfo {
        id,
        index: i,
        dc_tbl_num: 0,
        super_v,
        super_h,
      });
    }
    self.width = width;
    self.height = height;
    self.cps = cps;
    self.precision = precision;
    self.components = components;
    Ok(())
  }

  fn parse_sos(&mut self, input: &mut ByteStream) -> Result<(usize, usize), String> {
    if self.width == 0 {
      return Err("ljpeg: Trying to parse SOS before SOF".to_string());
    }
    let mut segment = read_segment(input, "SOS")?;
    let payload_length = segment.remaining_bytes();
    let soscps = read_u8(&mut segment, "SOS component count")? as usize;
    if self.cps != soscps {
      return Err("ljpeg: component number mismatch in SOS".to_string());
    }
    if payload_length != 4 + soscps * 2 {
      return Err("ljpeg: SOS header size mismatch".to_string());
    }
    let mut selected_components = vec![false; self.cps];
    for component_order in 0..self.cps {
      // At least some MOS cameras have this broken
      let read_selector = read_u8(&mut segment, "SOS component selector")? as usize;
      let selector = if self.csfix { component_order } else { read_selector };
      let component_index = self
        .components
        .iter()
        .position(|component| component.id == selector)
        .ok_or_else(|| format!("ljpeg: invalid component selector {selector}"))?;
      if selected_components[component_index] {
        return Err(format!("ljpeg: duplicate component selector {selector}"));
      }
      selected_components[component_index] = true;
      let table_selectors = read_u8(&mut segment, "SOS Huffman table selectors")? as usize;
      let td = table_selectors >> 4;
      let ta = table_selectors & 0xf;
      if td > 3 {
        return Err("ljpeg: Invalid Huffman table selection".to_string());
      }
      if ta != 0 {
        return Err(format!("ljpeg: lossless scan selects unsupported AC Huffman table {ta}"));
      }
      self.components[component_index].dc_tbl_num = td;
    }
    let pred = read_u8(&mut segment, "SOS predictor")? as usize;
    let spectral_end = read_u8(&mut segment, "SOS spectral end")?;
    let successive_approximation = read_u8(&mut segment, "SOS successive approximation")? as usize;
    let successive_high = successive_approximation >> 4;
    if spectral_end != 0 || successive_high != 0 {
      return Err(format!(
        "ljpeg: lossless scan requires Se=0 and Ah=0, got Se={spectral_end} and Ah={successive_high}"
      ));
    }
    let pt = successive_approximation & 0xf;
    Ok((pred, pt))
  }
}

#[derive(Debug)]
pub struct LjpegDecompressor<'a> {
  buffer: &'a [u8],
  sof: Arc<SOFInfo>,
  predictor: usize,
  point_transform: usize,
  dhts: Arc<[HuffTable]>,
}

/// Parsed state that can be shared by independent LJPEG streams with an
/// identical header. Sony tiled ARW files repeat the full SOF/DHT/SOS header
/// for every tile, so rebuilding the large Huffman decode cache per tile is
/// pure overhead.
pub(crate) struct LjpegDecompressorTemplate<'header> {
  header: &'header [u8],
  sof: Arc<SOFInfo>,
  predictor: usize,
  point_transform: usize,
  dhts: Arc<[HuffTable]>,
}

impl<'header> LjpegDecompressorTemplate<'header> {
  pub(crate) fn new(src: &'header [u8]) -> Result<Self, String> {
    let decoder = LjpegDecompressor::new(src)?;
    let header_len = src
      .len()
      .checked_sub(decoder.buffer.len())
      .ok_or_else(|| "ljpeg: invalid entropy stream offset".to_string())?;
    Ok(Self {
      header: &src[..header_len],
      sof: Arc::clone(&decoder.sof),
      predictor: decoder.predictor,
      point_transform: decoder.point_transform,
      dhts: Arc::clone(&decoder.dhts),
    })
  }

  pub(crate) fn for_source<'a>(&self, src: &'a [u8]) -> Result<LjpegDecompressor<'a>, String> {
    if !src.starts_with(self.header) {
      return LjpegDecompressor::new(src);
    }

    Ok(LjpegDecompressor {
      buffer: &src[self.header.len()..],
      sof: Arc::clone(&self.sof),
      predictor: self.predictor,
      point_transform: self.point_transform,
      dhts: Arc::clone(&self.dhts),
    })
  }
}

impl<'a> LjpegDecompressor<'a> {
  pub fn new(src: &'a [u8]) -> Result<LjpegDecompressor<'a>, String> {
    LjpegDecompressor::new_full(src, false, false)
  }

  pub fn new_full(src: &'a [u8], dng_bug: bool, csfix: bool) -> Result<LjpegDecompressor<'a>, String> {
    let mut input = ByteStream::new(src, Endian::Big);
    if LjpegDecompressor::get_next_marker(&mut input, false)? != m(Marker::SOI) {
      return Err("ljpeg: Image did not start with SOI. Probably not LJPEG".to_string());
    }

    let mut sof = SOFInfo::empty(csfix);
    let mut dht_init = [false; 4];
    let mut dht_bits = [[0_u32; 17]; 4];
    let mut dht_huffval = [[0_u32; 256]; 4];
    let mut saw_sof = false;
    let pred;
    let pt;
    loop {
      let marker = LjpegDecompressor::get_next_marker(&mut input, true)?;
      if marker == m(Marker::SOF3) {
        // Start of the frame, giving us the basic info
        if saw_sof {
          return Err("ljpeg: duplicate SOF marker".to_string());
        }
        sof.parse_sof(&mut input)?;
        saw_sof = true;
        if sof.precision > 16 || sof.precision < 10 {
          return Err(format!("ljpeg: sof.precision {}", sof.precision));
        }
      } else if marker == m(Marker::DHT) {
        // Huffman table settings
        LjpegDecompressor::parse_dht(&mut input, &mut dht_init, &mut dht_bits, &mut dht_huffval)?;
      } else if marker == m(Marker::SOS) {
        // Start of the actual stream, we can decode after this
        let (a, b) = sof.parse_sos(&mut input)?;
        pred = a;
        pt = b;
        break;
      } else if marker == m(Marker::EOI) {
        // Should never be reached as we stop at SOS
        return Err("ljpeg: reached EOI before SOS".to_string());
      } else if marker == m(Marker::DQT) {
        return Err("ljpeg: not a valid raw file, found DQT".to_string());
      } else if matches!(marker, 0xe0..=0xef | 0xfe) {
        // APPn and COM are length-delimited. Consume them exactly so an 0xff
        // byte in metadata cannot masquerade as a structural JPEG marker.
        let _segment = read_segment(&mut input, if marker == 0xfe { "COM" } else { "APP" })?;
      } else {
        return Err(format!("ljpeg: unsupported marker 0x{marker:02x} before SOS"));
      }
    }

    if pt >= sof.precision {
      return Err(format!("ljpeg: point transform {pt} must be smaller than sample precision {}", sof.precision));
    }
    let primary_sampling = (sof.components[0].super_h, sof.components[0].super_v);
    match primary_sampling {
      (1, 1) => {
        if sof.components.iter().any(|component| component.super_h != 1 || component.super_v != 1) {
          return Err("ljpeg: non-subsampled scans require 1x1 sampling on every component".to_string());
        }
        match pred {
          1..=7 => {}
          8 if sof.cps == 1 && sof.width.is_multiple_of(2) => {}
          8 => return Err("ljpeg: predictor 8 requires one component and an even frame width".to_string()),
          _ => return Err(format!("ljpeg: invalid predictor {pred} for a non-subsampled scan")),
        }
      }
      (2, 1) | (2, 2) => {
        if pred != 1 {
          return Err(format!(
            "ljpeg: {}x{} sampling only supports predictor 1, got {pred}",
            primary_sampling.0, primary_sampling.1
          ));
        }
        if sof.cps != 3 || sof.components[1..].iter().any(|component| component.super_h != 1 || component.super_v != 1) {
          return Err(format!(
            "ljpeg: {}x{} sampling requires exactly three components with 1x1 chroma sampling",
            primary_sampling.0, primary_sampling.1
          ));
        }
        if !sof.width.is_multiple_of(2) || (primary_sampling == (2, 2) && !sof.height.is_multiple_of(2)) {
          return Err(format!(
            "ljpeg: invalid {}x{} subsampled frame dimensions {}x{}",
            primary_sampling.0, primary_sampling.1, sof.width, sof.height
          ));
        }
      }
      (super_h, super_v) => {
        return Err(format!("ljpeg: unsupported primary sampling factors {super_h}x{super_v}"));
      }
    }
    for component in &sof.components {
      if !dht_init[component.dc_tbl_num] {
        return Err(format!(
          "ljpeg: component {} selects missing DC Huffman table {}",
          component.id, component.dc_tbl_num
        ));
      }
    }

    let mut dhts = Vec::new();
    for i in 0..4 {
      dhts.push(if dht_init[i] {
        HuffTable::new(dht_bits[i], dht_huffval[i], dng_bug)?
      } else {
        HuffTable::empty()
      });
    }

    log::debug!(
      "LJPEGDecompressor: super_h: {}, super_v: {}, pred: {}, pt: {}, prec: {}, cps: {}",
      sof.components[0].super_h,
      sof.components[0].super_v,
      pred,
      pt,
      sof.precision,
      sof.cps,
    );

    if sof.components[0].super_h == 2 && sof.components[0].super_v == 2 {
      log::debug!("LJPEG with YUV 4:2:0 encoding");
    } else if sof.components[0].super_h == 2 && sof.components[0].super_v == 1 {
      log::debug!("LJPEG with YUV 4:2:2 encoding");
    }

    let offset = input.get_pos();
    Ok(LjpegDecompressor {
      buffer: &src[offset..],
      sof: Arc::new(sof),
      predictor: pred,
      point_transform: pt,
      dhts: dhts.into(),
    })
  }

  fn get_next_marker(input: &mut ByteStream, allowskip: bool) -> Result<u8, String> {
    if !allowskip {
      let fill = read_u8(input, "marker prefix")?;
      if fill != m(Marker::Fill) {
        return Err(format!("ljpeg get_next_marker() (noskip) expected fill marker 0XFF but got 0x{:X}", fill));
      }
      let mark = read_u8(input, "marker code")?;
      if mark == m(Marker::Stuff) || mark == m(Marker::Fill) {
        return Err(format!(
          "ljpeg get_next_marker() (noskip) expected marker but found STUFF or FILL (0x{:X})",
          mark
        ));
      }
      return Ok(mark);
    }
    input.skip_to_marker()?;

    read_u8(input, "marker code")
  }

  fn parse_dht(input: &mut ByteStream, init: &mut [bool; 4], bits: &mut [[u32; 17]; 4], huffval: &mut [[u32; 256]; 4]) -> Result<(), String> {
    let mut segment = read_segment(input, "DHT")?;

    while segment.remaining_bytes() > 0 {
      if segment.remaining_bytes() < 17 {
        return Err("ljpeg: truncated DHT table header".to_string());
      }
      let b = read_u8(&mut segment, "DHT table selector")? as usize;
      let tc = b >> 4;
      let th = b & 0xf;

      if tc != 0 {
        return Err("ljpeg: unsupported table class in DHT".to_string());
      }
      if th > 3 {
        return Err(format!("ljpeg: unsupported table id {th}"));
      }

      let mut table_bits = [0_u32; 17];
      for i in 0..16 {
        table_bits[i + 1] = read_u8(&mut segment, "DHT code-length counts")? as u32;
      }
      let symbol_count = HuffTable::validate_code_lengths(&table_bits).map_err(|error| format!("ljpeg: invalid DHT table {th}: {error}"))?;
      if segment.remaining_bytes() < symbol_count {
        return Err(format!("ljpeg: truncated DHT table {th} values"));
      }

      let mut table_values = [0_u32; 256];
      for value in table_values.iter_mut().take(symbol_count) {
        *value = read_u8(&mut segment, "DHT values")? as u32;
        if *value > 16 {
          return Err(format!("ljpeg: invalid lossless difference category {} in DHT table {th}", *value));
        }
      }

      bits[th] = table_bits;
      huffval[th] = table_values;
      init[th] = true;
    }

    Ok(())
  }

  /// Handle special SONY YUV 4:2:0 encoding in ILCE-7RM5
  pub fn decode_sony(&self, out: &mut [u16], x: usize, stripwidth: usize, width: usize, height: usize, dummy: bool) -> Result<(), String> {
    if dummy {
      return Ok(());
    }
    log::debug!("LJPEG decode with special Sony mode");
    if self.sof.components[0].super_h == 2 && self.sof.components[0].super_v == 2 {
      decode_sony_ljpeg_420(self, out, width, height)
    } else if self.sof.components[0].super_h == 2 && self.sof.components[0].super_v == 1 {
      decode_ljpeg_422(self, out, width, height)
    } else if self.sof.components[0].super_h == 1 && self.sof.components[0].super_v == 1 {
      match self.predictor {
        1 | 2 | 3 | 4 | 5 | 6 | 7 => decode_ljpeg(self, out, x, stripwidth, width, height),
        8 => decode_hasselblad(self, out, width),
        p => Err(format!("ljpeg: predictor {} not supported", p)),
      }
    } else {
      Err(format!(
        "ljpeg: unsupported interleave configuration, super_h: {}, super_v: {}",
        self.sof.components[0].super_h, self.sof.components[0].super_v
      ))
    }
  }

  pub fn decode(&self, out: &mut [u16], x: usize, stripwidth: usize, width: usize, height: usize, dummy: bool) -> Result<(), String> {
    if dummy {
      return Ok(());
    }

    if self.sof.components[0].super_h == 2 && self.sof.components[0].super_v == 2 {
      decode_ljpeg_420(self, out, width, height)
    } else if self.sof.components[0].super_h == 2 && self.sof.components[0].super_v == 1 {
      return decode_ljpeg_422(self, out, width, height);
    } else if self.sof.components[0].super_h == 1 && self.sof.components[0].super_v == 1 {
      match self.predictor {
        1 | 2 | 3 | 4 | 5 | 6 | 7 => decode_ljpeg(self, out, x, stripwidth, width, height),
        8 => decode_hasselblad(self, out, width),
        p => Err(format!("ljpeg: predictor {} not supported", p)),
      }
    } else {
      Err(format!(
        "ljpeg: unsupported interleave configuration, super_h: {}, super_v: {}",
        self.sof.components[0].super_h, self.sof.components[0].super_v
      ))
    }
  }

  /// Whether this stream can use Sony's direct four-component-to-Bayer tile
  /// scatter while retaining the behavior of the ordinary LJPEG decoder.
  pub(crate) fn supports_sony_arw_scatter(&self, output_width: usize, output_height: usize) -> bool {
    output_width > 0
      && output_height > 0
      && output_width.is_multiple_of(2)
      && output_height.is_multiple_of(2)
      && self.components() == 4
      && self.sof.components.iter().all(|component| component.super_h == 1 && component.super_v == 1)
      && matches!(self.predictor, 1..=7)
      && self
        .sof
        .width
        .checked_mul(self.components())
        .zip(output_width.checked_mul(2))
        .is_some_and(|(source_width, decoded_width)| source_width >= decoded_width)
      && self.sof.height >= output_height / 2
  }

  /// Decode a compatible Sony tiled-ARW stream directly into its 2x2 Bayer
  /// expansion. `lines` must describe one disjoint output tile.
  pub(crate) fn decode_sony_arw<'out>(
    &self,
    lines: impl crate::decompressors::LineIteratorMut<'out, u16>,
    output_width: usize,
    output_height: usize,
    dummy: bool,
  ) -> Result<(), String> {
    if dummy {
      return Ok(());
    }
    decode_sony_arw_scattered(self, lines, output_width, output_height)
  }

  pub fn decode_leaf(&self, width: usize, height: usize) -> Result<PixU16, String> {
    let mut offsets = vec![0_usize; 1];
    let mut input = ByteStream::new(self.buffer, Endian::Big);

    while let Ok(marker) = LjpegDecompressor::get_next_marker(&mut input, true) {
      if marker == m(Marker::EOI) {
        break;
      }
      offsets.push(input.get_pos());
    }
    let nstrips = (height - 1) / 8 + 1;
    if offsets.len() != nstrips {
      return Err(format!("MOS: expecting {} strips found {}", nstrips, offsets.len()));
    }

    let htable1 = &self.dhts[self.sof.components[0].dc_tbl_num];
    let htable2 = &self.dhts[self.sof.components[1].dc_tbl_num];
    let bpred = 1 << (self.sof.precision - self.point_transform - 1);
    decode_threaded_multiline(
      width,
      height,
      8,
      false,
      &(|strip: &mut [u16], block| {
        let block = block / 8;
        let offset = offsets[block];
        let nlines = strip.len() / width;
        decode_leaf_strip(&self.buffer[offset..], strip, width, nlines, htable1, htable2, bpred)?;
        Ok(())
      }),
    )
  }

  pub fn width(&self) -> usize {
    self.sof.width * self.sof.cps
  }
  pub fn height(&self) -> usize {
    self.sof.height
  }
  pub fn super_v(&self) -> usize {
    self.sof.components[0].super_v
  }
  pub fn super_h(&self) -> usize {
    self.sof.components[0].super_h
  }
  pub fn components(&self) -> usize {
    self.sof.components.len()
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::ljpeg92::LjpegCompressor;
  use std::panic::{AssertUnwindSafe, catch_unwind};

  fn encoded_fixture() -> Vec<u8> {
    encoded_fixture_with_components(1)
  }

  fn encoded_fixture_with_components(components: usize) -> Vec<u8> {
    encoded_fixture_with_shape(9, 7, components)
  }

  fn encoded_fixture_with_shape(width: usize, height: usize, components: usize) -> Vec<u8> {
    let samples: Vec<u16> = (0..width * height * components).map(|index| (4000 + index * 13) as u16).collect();
    LjpegCompressor::new(&samples, width, height, components, 16, 4, 0, 0)
      .expect("valid lossless JPEG fixture")
      .encode()
      .expect("fixture encodes")
  }

  fn marker_offset(jpeg: &[u8], marker: Marker) -> usize {
    let marker = m(marker);
    jpeg
      .windows(2)
      .position(|bytes| bytes == [m(Marker::Fill), marker])
      .unwrap_or_else(|| panic!("fixture does not contain marker {marker:x}"))
  }

  fn assert_parse_error_without_panic(jpeg: &[u8]) {
    let outcome = catch_unwind(AssertUnwindSafe(|| LjpegDecompressor::new(jpeg)));
    assert!(outcome.is_ok(), "parser panicked for {} input bytes", jpeg.len());
    assert!(outcome.expect("panic checked").is_err(), "malformed fixture unexpectedly parsed");
  }

  #[test]
  fn every_encoded_stream_prefix_is_panic_free() {
    let jpeg = encoded_fixture();
    let decoder = LjpegDecompressor::new(&jpeg).expect("complete fixture parses");
    let entropy_offset = jpeg.len() - decoder.buffer.len();
    // Native tests cover the complete stream. Under Miri, reparsing every
    // entropy byte would rebuild the 8K-entry decode cache for each prefix;
    // the parser boundary ends at `entropy_offset`, so stop there.
    let final_prefix = if cfg!(miri) { entropy_offset } else { jpeg.len() };

    for end in 0..=final_prefix {
      let outcome = catch_unwind(AssertUnwindSafe(|| LjpegDecompressor::new(&jpeg[..end])));
      assert!(outcome.is_ok(), "parser panicked for prefix ending at byte {end}");
      if end < entropy_offset {
        assert!(outcome.expect("panic checked").is_err(), "truncated header prefix ending at byte {end} parsed");
      }
    }
  }

  #[test]
  fn truncated_entropy_returns_an_error_instead_of_corrupt_pixels() {
    let jpeg = encoded_fixture();
    let complete = LjpegDecompressor::new(&jpeg).expect("complete fixture parses");
    let entropy_offset = jpeg.len() - complete.buffer.len();
    let width = complete.width();
    let height = complete.height();

    for end in entropy_offset..=(entropy_offset + 2).min(jpeg.len()) {
      let decoder = LjpegDecompressor::new(&jpeg[..end]).expect("complete header parses");
      let mut output = vec![0_u16; width * height];
      let error = decoder
        .decode(&mut output, 0, width, width, height, false)
        .expect_err("truncated entropy must not decode successfully");
      assert!(error.contains("truncated entropy data"), "unexpected decode error: {error}");
    }
  }

  #[test]
  fn incomplete_huffman_table_rejects_an_unassigned_entropy_code() {
    let jpeg = encoded_fixture();
    let dht = marker_offset(&jpeg, Marker::DHT);
    let dht_length = u16::from_be_bytes([jpeg[dht + 2], jpeg[dht + 3]]) as usize;
    let dht_end = dht + 2 + dht_length;

    // A one-symbol table is legal but incomplete: only the one-bit code `0`
    // is assigned. Rebuild the DHT and then feed code `1`, followed only by
    // synthetic lookahead padding, to exercise the decoder's slow path.
    let mut incomplete = Vec::with_capacity(jpeg.len());
    incomplete.extend_from_slice(&jpeg[..dht]);
    incomplete.extend_from_slice(&[0xff, m(Marker::DHT), 0, 20, 0, 1]);
    incomplete.extend_from_slice(&[0; 15]);
    incomplete.push(0);
    incomplete.extend_from_slice(&jpeg[dht_end..]);

    let parsed = LjpegDecompressor::new(&incomplete).expect("incomplete Huffman tables are valid JPEG");
    let entropy_offset = incomplete.len() - parsed.buffer.len();
    incomplete.truncate(entropy_offset);
    incomplete.push(0x80);

    let decoder = LjpegDecompressor::new(&incomplete).expect("complete header parses");
    let width = decoder.width();
    let height = decoder.height();
    let mut output = vec![0_u16; width * height];
    let error = decoder
      .decode(&mut output, 0, width, width, height, false)
      .expect_err("unassigned Huffman prefix must not decode as a zero difference");
    assert!(error.contains("unassigned code"), "unexpected decode error: {error}");
  }

  #[test]
  fn decompressor_template_borrows_the_shared_header() {
    let jpeg = encoded_fixture();
    let template = LjpegDecompressorTemplate::new(&jpeg).expect("fixture parses");
    assert_eq!(template.header.as_ptr(), jpeg.as_ptr());
  }

  #[test]
  fn truncated_markers_and_segments_return_errors() {
    assert_parse_error_without_panic(&[0xff]);
    assert_parse_error_without_panic(&[0xff, 0xd8, 0xff, 0xc3, 0x00, 0x0b, 0x10]);
    assert_parse_error_without_panic(&[0xff, 0xd8, 0xff, 0xc4, 0x00, 0x00]);
    assert_parse_error_without_panic(&[0xff, 0xd8, 0xff, 0xc4, 0x00, 0x01]);
    assert_parse_error_without_panic(&[0xff, 0xd8, 0xff, 0xe1, 0x00, 0x08, 0xff]);
  }

  #[test]
  fn invalid_precision_and_point_transform_return_errors() {
    let mut invalid_precision = encoded_fixture();
    let sof = marker_offset(&invalid_precision, Marker::SOF3);
    invalid_precision[sof + 4] = 0;
    assert_parse_error_without_panic(&invalid_precision);

    let mut invalid_transform = encoded_fixture();
    let sof = marker_offset(&invalid_transform, Marker::SOF3);
    invalid_transform[sof + 4] = 10;
    let sos = marker_offset(&invalid_transform, Marker::SOS);
    let components = invalid_transform[sos + 4] as usize;
    invalid_transform[sos + 7 + components * 2] = 10;
    assert_parse_error_without_panic(&invalid_transform);
  }

  #[test]
  fn missing_selected_huffman_table_returns_an_error() {
    let mut jpeg = encoded_fixture();
    let sos = marker_offset(&jpeg, Marker::SOS);
    jpeg[sos + 6] = 0x10;
    assert_parse_error_without_panic(&jpeg);
  }

  #[test]
  fn invalid_lossless_scan_parameters_return_errors() {
    let jpeg = encoded_fixture();
    let sos = marker_offset(&jpeg, Marker::SOS);
    let components = jpeg[sos + 4] as usize;
    let predictor_offset = sos + 5 + components * 2;

    for predictor in [0, 9, 255] {
      let mut invalid = jpeg.clone();
      invalid[predictor_offset] = predictor;
      assert_parse_error_without_panic(&invalid);
    }

    let mut odd_hasselblad = jpeg.clone();
    odd_hasselblad[predictor_offset] = 8;
    assert_parse_error_without_panic(&odd_hasselblad);

    let mut multicomponent_hasselblad = encoded_fixture_with_components(3);
    let multicomponent_sos = marker_offset(&multicomponent_hasselblad, Marker::SOS);
    let components = multicomponent_hasselblad[multicomponent_sos + 4] as usize;
    multicomponent_hasselblad[multicomponent_sos + 5 + components * 2] = 8;
    assert_parse_error_without_panic(&multicomponent_hasselblad);

    let mut ac_table = jpeg.clone();
    ac_table[sos + 6] = 0x01;
    assert_parse_error_without_panic(&ac_table);

    let mut spectral_end = jpeg.clone();
    spectral_end[predictor_offset + 1] = 1;
    assert_parse_error_without_panic(&spectral_end);

    let mut successive_high = jpeg.clone();
    successive_high[predictor_offset + 2] = 0x10;
    assert_parse_error_without_panic(&successive_high);

    let mut subsampled_predictor = encoded_fixture_with_components(3);
    let sof = marker_offset(&subsampled_predictor, Marker::SOF3);
    subsampled_predictor[sof + 11] = 0x21;
    let sos = marker_offset(&subsampled_predictor, Marker::SOS);
    let components = subsampled_predictor[sos + 4] as usize;
    subsampled_predictor[sos + 5 + components * 2] = 2;
    assert_parse_error_without_panic(&subsampled_predictor);
  }

  #[test]
  fn app_and_comment_payload_markers_are_not_parsed_as_structure() {
    let jpeg = encoded_fixture();
    let mut wrapped = Vec::with_capacity(jpeg.len() + 20);
    wrapped.extend_from_slice(&jpeg[..2]);
    wrapped.extend_from_slice(&[0xff, 0xe1, 0x00, 0x08, 0x12, 0xff, 0xc3, 0x00, 0xff, 0xda]);
    wrapped.extend_from_slice(&[0xff, 0xfe, 0x00, 0x08, 0x34, 0xff, 0xc4, 0x00, 0xff, 0xd9]);
    wrapped.extend_from_slice(&jpeg[2..]);

    let expected_decoder = LjpegDecompressor::new(&jpeg).expect("plain fixture parses");
    let actual_decoder = LjpegDecompressor::new(&wrapped).expect("metadata-wrapped fixture parses");
    let mut expected = vec![0_u16; expected_decoder.width() * expected_decoder.height()];
    let mut actual = vec![0_u16; actual_decoder.width() * actual_decoder.height()];
    let expected_width = expected_decoder.width();
    let expected_height = expected_decoder.height();
    expected_decoder
      .decode(&mut expected, 0, expected_width, expected_width, expected_height, false)
      .expect("plain fixture decodes");
    actual_decoder
      .decode(&mut actual, 0, expected_width, expected_width, expected_height, false)
      .expect("metadata-wrapped fixture decodes");
    assert_eq!(actual, expected);
  }

  #[test]
  fn hasselblad_decode_rejects_bad_output_geometry_without_panicking() {
    let mut jpeg = encoded_fixture_with_shape(8, 4, 1);
    let sos = marker_offset(&jpeg, Marker::SOS);
    let components = jpeg[sos + 4] as usize;
    jpeg[sos + 5 + components * 2] = 8;
    let decoder = LjpegDecompressor::new(&jpeg).expect("even single-component predictor-8 header parses");

    for (output_len, width, height) in [(0, 0, 0), (7, 7, 1), (7, 8, 1), (8 * 5, 8, 5)] {
      let outcome = catch_unwind(AssertUnwindSafe(|| {
        let mut output = vec![0_u16; output_len];
        decoder.decode(&mut output, 0, width, width, height, false)
      }));
      assert!(
        outcome.is_ok(),
        "predictor-8 decode panicked for output length {output_len}, width {width}, height {height}"
      );
      assert!(outcome.expect("panic checked").is_err());
    }
  }

  #[test]
  fn hasselblad_decode_rejects_truncated_entropy_without_panicking() {
    let mut jpeg = encoded_fixture_with_shape(8, 4, 1);
    let sos = marker_offset(&jpeg, Marker::SOS);
    let components = jpeg[sos + 4] as usize;
    jpeg[sos + 5 + components * 2] = 8;
    let complete = LjpegDecompressor::new(&jpeg).expect("predictor-8 header parses");
    let entropy_offset = jpeg.len() - complete.buffer.len();
    jpeg.truncate(entropy_offset);
    jpeg.extend_from_slice(&[0; 128]);
    let complete = LjpegDecompressor::new(&jpeg).expect("predictor-8 zero-difference fixture parses");
    let mut complete_output = vec![0_u16; 8 * 4];
    complete
      .decode(&mut complete_output, 0, 8, 8, 4, false)
      .expect("complete predictor-8 fixture decodes");
    jpeg.truncate(entropy_offset);

    let decoder = LjpegDecompressor::new(&jpeg).expect("truncated entropy does not truncate the header");
    let outcome = catch_unwind(AssertUnwindSafe(|| {
      let mut output = vec![0_u16; 8 * 4];
      decoder.decode(&mut output, 0, 8, 8, 4, false)
    }));
    assert!(outcome.is_ok(), "predictor-8 entropy truncation panicked");
    let error = outcome.expect("panic checked").expect_err("truncated predictor-8 entropy must fail");
    assert!(error.contains("truncated entropy data"), "unexpected decode error: {error}");
  }

  #[test]
  fn invalid_sampling_geometry_returns_an_error() {
    let mut zero_sampling = encoded_fixture();
    let sof = marker_offset(&zero_sampling, Marker::SOF3);
    zero_sampling[sof + 11] = 0x10;
    assert_parse_error_without_panic(&zero_sampling);

    let mut underspecified_subsampling = encoded_fixture();
    let sof = marker_offset(&underspecified_subsampling, Marker::SOF3);
    underspecified_subsampling[sof + 11] = 0x21;
    assert_parse_error_without_panic(&underspecified_subsampling);

    let mut inconsistent_secondary = encoded_fixture_with_components(3);
    let sof = marker_offset(&inconsistent_secondary, Marker::SOF3);
    inconsistent_secondary[sof + 14] = 0x21;
    assert_parse_error_without_panic(&inconsistent_secondary);
  }
}
