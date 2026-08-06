use crate::pumps::BitPump;
use std::fmt;

const DECODE_CACHE_BITS: u32 = 13;

pub struct HuffTable {
  // These two fields directly represent the contents of a JPEG DHT marker
  pub bits: [u32; 17],
  pub huffval: [u32; 256],

  // Represent the weird shifts that are needed for some NEF files
  pub shiftval: [u32; 256],

  // Enable the workaround for 16 bit decodes in DNG that need to consume those
  // bits instead of the value being implied
  pub dng_bug: bool,

  // In CRW we only use the len code so the cache is not needed
  pub disable_cache: bool,

  // The remaining fields are computed from the above to allow more
  // efficient coding and decoding and thus private

  // The max number of bits in a huffman code and the table that converts those
  // bits into how many bits to consume and the decoded length and shift
  pub nbits: u32,

  // Fast lookup for self.peek_bits(nbits). This contains the huffval
  // for all combinations of <code>+<extrabits>
  // This is: (bits, len, shift) where:
  //  bits: the actual count of bits to represent the code
  //  len: extra bits for difference encoding
  //  shift: special shift value for some Nikon models
  //
  // The huffman code (e.g. 0b1111111110) is the vector index inself, extended
  // with all possible extra bit values. For example:
  //   nbits = 4
  //   code = 0b110
  //   bits: 3
  //   len: 1
  // Then the array contains the values:
  //   [0b110 0] = (3, 1, 0)
  //   [0b110 1] = (3, 1, 0)
  pub hufftable: Vec<(u8, u8, u8)>,

  // A pregenerated table that goes straight to decoding a diff without first
  // finding a length, fetching bits, and sign extending them. The table is
  // sized by DECODE_CACHE_BITS and can have 99%+ hit rate with 13 bits
  decodecache: [Option<(u8, i16)>; 1 << DECODE_CACHE_BITS],

  initialized: bool,
}

struct MockPump {
  bits: u64,
  nbits: u32,
}

impl MockPump {
  pub fn empty() -> Self {
    MockPump { bits: 0, nbits: 0 }
  }

  pub fn set(&mut self, bits: u32, nbits: u32) {
    self.bits = (bits as u64) << 32;
    self.nbits = nbits + 32;
  }

  pub fn validbits(&self) -> i32 {
    self.nbits as i32 - 32
  }
}

impl BitPump for MockPump {
  fn peek_bits(&mut self, num: u32) -> u32 {
    (self.bits >> (self.nbits - num)) as u32
  }

  fn consume_bits(&mut self, num: u32) {
    self.nbits -= num;
    self.bits &= (1 << self.nbits) - 1;
  }
}

impl HuffTable {
  pub(crate) fn validate_code_lengths(bits: &[u32; 17]) -> Result<usize, String> {
    let mut available_codes = 1_usize;
    let mut symbol_count = 0_usize;
    for code_length in 1..=16 {
      available_codes = available_codes
        .checked_mul(2)
        .ok_or_else(|| "huffman: code-space calculation overflowed".to_string())?;
      let count = usize::try_from(bits[code_length]).map_err(|_| "huffman: symbol count does not fit usize".to_string())?;
      if count > available_codes {
        return Err(format!(
          "huffman: oversubscribed code lengths at {} bits ({} codes, {} available)",
          code_length, count, available_codes
        ));
      }
      available_codes -= count;
      symbol_count = symbol_count.checked_add(count).ok_or_else(|| "huffman: symbol count overflowed".to_string())?;
    }
    if symbol_count == 0 {
      return Err("huffman: table has no symbols".to_string());
    }
    if symbol_count > 256 {
      return Err(format!("huffman: table has {symbol_count} symbols but only 256 values"));
    }
    Ok(symbol_count)
  }

  pub fn empty() -> HuffTable {
    HuffTable {
      bits: [0; 17],
      huffval: [0; 256],
      shiftval: [0; 256],
      dng_bug: false,
      disable_cache: false,

      nbits: 0,
      hufftable: Vec::new(),
      decodecache: [None; 1 << DECODE_CACHE_BITS],
      initialized: false,
    }
  }

  pub fn new(bits: [u32; 17], huffval: [u32; 256], dng_bug: bool) -> Result<HuffTable, String> {
    let mut tbl = HuffTable {
      bits,
      huffval,
      shiftval: [0; 256],
      dng_bug,
      disable_cache: false,

      nbits: 0,
      hufftable: Vec::new(),
      decodecache: [None; 1 << DECODE_CACHE_BITS],
      initialized: false,
    };
    tbl.initialize()?;
    Ok(tbl)
  }

  pub fn initialize(&mut self) -> Result<(), String> {
    let symbol_count = Self::validate_code_lengths(&self.bits)?;
    if symbol_count > self.huffval.len() {
      return Err(format!("huffman: table has {} symbols but only {} values", symbol_count, self.huffval.len()));
    }

    // Find out the max code length and allocate a table with that size
    self.nbits = 16;
    for i in 0..16 {
      if self.bits[16 - i] != 0 {
        break;
      }
      self.nbits -= 1;
    }
    self.hufftable = vec![(0, 0, 0); 1 << self.nbits];
    self.decodecache.fill(None);

    // Fill in the table itself
    let mut h = 0;
    let mut pos = 0;
    for len in 0..self.nbits {
      // Fill for each number of huffman codes of length i (=len+1)
      for _ in 0..self.bits[len as usize + 1] {
        // Fill for all possible extra bits, payload is always the same for fast lookup bases on peek_bits(self.nbits)
        for _ in 0..(1 << (self.nbits - len - 1)) {
          self.hufftable[h] = (len as u8 + 1, self.huffval[pos] as u8, self.shiftval[pos] as u8);
          h += 1;
        }
        pos += 1;
      }
    }

    // Create the decode cache by running the slow code over all the possible
    // values DECODE_CACHE_BITS wide
    if !self.disable_cache {
      let mut pump = MockPump::empty();
      let mut i = 0;
      loop {
        pump.set(i, DECODE_CACHE_BITS);
        let code = pump.peek_bits(self.nbits) as usize;
        if self.hufftable[code].0 != 0 {
          let (bits, decode) = self.huff_decode_slow(&mut pump).expect("assigned Huffman cache prefix");
          if pump.validbits() >= 0 {
            self.decodecache[i as usize] = Some((bits, decode as i16));
          }
        }
        i += 1;
        if i >= 1 << DECODE_CACHE_BITS {
          break;
        }
      }
    }

    self.initialized = true;
    Ok(())
  }

  #[inline(always)]
  pub fn huff_decode<P: BitPump + ?Sized>(&self, pump: &mut P) -> Result<i32, String> {
    let code = pump.peek_bits(DECODE_CACHE_BITS) as usize;
    if let Some((bits, decode)) = self.decodecache[code] {
      match (decode, self.dng_bug) {
        // Special case: for -32768 no SSSS bits are stored
        (-32768, false) => {
          debug_assert!(bits > 16);
          pump.consume_bits(bits as u32 - 16);
        }
        _ => {
          pump.consume_bits(bits as u32);
        }
      }
      Ok(decode as i32)
    } else {
      self.huff_decode_slow(pump).map(|decode| decode.1)
    }
  }

  #[inline(always)]
  pub fn huff_decode_slow<P: BitPump + ?Sized>(&self, pump: &mut P) -> Result<(u8, i32), String> {
    let len = self.huff_len(pump)?;
    Ok((len.0 + len.1, self.huff_diff(pump, len)))
  }

  #[inline(always)]
  pub fn huff_len<P: BitPump + ?Sized>(&self, pump: &mut P) -> Result<(u8, u8, u8), String> {
    let code = pump.peek_bits(self.nbits) as usize;
    let (bits, len, shift) = self.hufftable[code];
    if bits == 0 {
      return Err(unassigned_code_error());
    }
    pump.consume_bits(bits as u32);
    Ok((bits, len, shift))
  }

  #[inline(always)]
  pub fn huff_get_bits<P: BitPump + ?Sized>(&self, pump: &mut P) -> Result<u32, String> {
    self.huff_len(pump).map(|(_, len, _)| u32::from(len))
  }

  #[inline(always)]
  pub fn huff_diff<P: BitPump + ?Sized>(&self, pump: &mut P, input: (u8, u8, u8)) -> i32 {
    let (_, len, shift) = input;

    match len {
      0 => 0,
      16 => {
        if self.dng_bug {
          pump.get_bits(16); // consume can fail because we haven't peeked yet
        }
        -32768
      }
      len => {
        // decode the difference and extend sign bit
        let fulllen: i32 = len as i32 + shift as i32;
        let shift: i32 = shift as i32;
        let bits = pump.get_bits(len as u32) as i32;
        let mut diff: i32 = ((bits << 1) + 1) << shift >> 1;
        if (diff & (1 << (fulllen - 1))) == 0 {
          diff -= (1 << fulllen) - ((shift == 0) as i32);
        }
        diff
      }
    }
  }
}

#[cold]
#[inline(never)]
fn unassigned_code_error() -> String {
  "huffman: unassigned code".to_string()
}

impl fmt::Debug for HuffTable {
  fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
    if self.initialized {
      write!(f, "HuffTable {{ bits: {:?} huffval: {:?} }}", self.bits, &self.huffval[..])
    } else {
      write!(f, "HuffTable {{ uninitialized }}")
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::pumps::BitPumpJPEG;

  #[test]
  fn oversubscribed_code_lengths_return_an_error() {
    let mut bits = [0_u32; 17];
    bits[1] = 3;
    assert!(HuffTable::new(bits, [0_u32; 256], false).is_err());
  }

  #[test]
  fn unassigned_codes_return_an_error_without_consuming_bits() {
    let mut bits = [0_u32; 17];
    bits[1] = 1;
    let table = HuffTable::new(bits, [0_u32; 256], false).expect("incomplete tables are valid JPEG");
    let mut pump = MockPump::empty();
    pump.set((1 << DECODE_CACHE_BITS) - 1, DECODE_CACHE_BITS);
    let before = pump.validbits();
    assert!(table.huff_decode(&mut pump).is_err());
    assert_eq!(pump.validbits(), before);

    for operation in ["decode", "length", "CRW length"] {
      let mut pump = BitPumpJPEG::new(&[0x80, 0xff, 0xd9]);
      let error = match operation {
        "decode" => table.huff_decode(&mut pump).map(|_| ()),
        "length" => table.huff_len(&mut pump).map(|_| ()),
        "CRW length" => table.huff_get_bits(&mut pump).map(|_| ()),
        _ => unreachable!(),
      };
      assert!(error.is_err(), "{operation} accepted an unassigned prefix");
      assert!(!pump.consumed_padding(), "{operation} consumed synthetic padding before rejecting the prefix");
    }
  }
}
