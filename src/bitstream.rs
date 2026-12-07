//! Bit-level writer with normative Appendix A ('10' stuffing) anti-emulation
//! and 0th-order Exp-Golomb ue(v) / se(v) coding (T/AI 109.2-2021 Sections 8.1-8.2).

#[derive(Debug, Clone)]
pub struct Bitstream {
    pub buf: Vec<u8>,
    cur_byte: u8,
    bit_cnt: u8,
    zero_run: u32,
    emul_prevent: bool,
}

impl Default for Bitstream {
    fn default() -> Self {
        Self::new()
    }
}

impl Bitstream {
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            cur_byte: 0,
            bit_cnt: 0,
            zero_run: 0,
            emul_prevent: false,
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            cur_byte: 0,
            bit_cnt: 0,
            zero_run: 0,
            emul_prevent: false,
        }
    }

    pub fn reset(&mut self) {
        self.buf.clear();
        self.cur_byte = 0;
        self.bit_cnt = 0;
        self.zero_run = 0;
        self.emul_prevent = false;
    }

    #[inline]
    pub fn set_emul_prevent(&mut self, enable: bool) {
        self.emul_prevent = enable;
    }

    #[inline]
    pub fn write1(&mut self, bit: u32) {
        let b = (bit & 1) as u8;

        /* Appendix A (Normative): When writing a bit that would occupy the 2nd LSB
         * of a byte (bit_cnt == 6, after 6 MSB bits have been written), if the 22
         * immediately preceding bits in this unit are all '0', insert '10' before
         * this bit (completing the byte as 0x02), and write this bit as MSB of the
         * next byte. */
        if self.emul_prevent && self.bit_cnt == 6 && self.zero_run >= 22 {
            let stuffed = (self.cur_byte << 2) | 0x02;
            self.buf.push(stuffed);
            self.cur_byte = 0;
            self.bit_cnt = 0;
            self.zero_run = 1; // Trailing bit of inserted '10' is '0'
        }

        self.cur_byte = (self.cur_byte << 1) | b;
        self.bit_cnt += 1;

        if b == 0 {
            self.zero_run += 1;
        } else {
            self.zero_run = 0;
        }

        if self.bit_cnt == 8 {
            self.buf.push(self.cur_byte);
            self.cur_byte = 0;
            self.bit_cnt = 0;
        }
    }

    #[inline]
    pub fn write_bits(&mut self, val: u32, nbits: u32) {
        for i in (0..nbits).rev() {
            self.write1((val >> i) & 1);
        }
    }

    /// Section 8.1 / 8.2: 0th-order unsigned Exp-Golomb ue(v).
    pub fn write_ue(&mut self, val: u32) {
        let x: u64 = (val as u64) + 1;
        let mut lz: u32 = 0;
        let mut tmp = x;
        while tmp > 1 {
            tmp >>= 1;
            lz += 1;
        }
        for _ in 0..lz {
            self.write1(0);
        }
        for i in (0..=lz).rev() {
            self.write1(((x >> i) & 1) as u32);
        }
    }

    /// Section 8.2 Table 59: signed Exp-Golomb se(v).
    pub fn write_se(&mut self, val: i32) {
        let code_num: u32 = if val <= 0 {
            (-(val as i64) * 2) as u32
        } else {
            ((val as i64) * 2 - 1) as u32
        };
        self.write_ue(code_num);
    }

    /// Writes raw `00 00 01 <sc_val>` (disables emul_prevent during SC, resets zero_run).
    pub fn write_start_code(&mut self, sc_val: u8) {
        self.emul_prevent = false;
        while self.bit_cnt != 0 {
            self.write1(0);
        }
        self.buf.push(0x00);
        self.buf.push(0x00);
        self.buf.push(0x01);
        self.buf.push(sc_val);
        self.zero_run = 0;
    }

    /// Section 5.9.2.5 Table 8: stuffing_bit '1', then '0' until byte aligned.
    pub fn write_next_start_code(&mut self) {
        self.write1(1);
        while self.bit_cnt != 0 {
            self.write1(0);
        }
    }

    /// Section 7.1.4 Table 33: `while (!byte_aligned()) aec_byte_alignment_bit ('1')`.
    pub fn byte_align_ones(&mut self) {
        while self.bit_cnt != 0 {
            self.write1(1);
        }
    }

    /// Append finalized raw bit buffer (MSB first per byte) through current emul_prevent mode.
    pub fn write_raw_bits(&mut self, raw: &[u8], nbits: usize) {
        for i in 0..nbits {
            let byte = raw[i >> 3];
            let bit = ((byte >> (7 - (i & 7))) & 1) as u32;
            self.write1(bit);
        }
    }

    /// Append raw bytes directly (fast path when byte-aligned and emul_prevent == false).
    pub fn write_raw_bytes(&mut self, data: &[u8]) {
        if self.bit_cnt == 0 && !self.emul_prevent {
            self.buf.extend_from_slice(data);
            self.zero_run = 0;
            return;
        }
        self.write_raw_bits(data, data.len() * 8);
    }

    #[inline]
    pub fn byte_count(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn bit_count(&self) -> usize {
        self.buf.len() * 8 + (self.bit_cnt as usize)
    }

    #[inline]
    pub fn is_byte_aligned(&self) -> bool {
        self.bit_cnt == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    #[inline]
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn appendix_a_decode(input: &[u8]) -> Vec<u8> {
        let mut out_bits = Vec::with_capacity(input.len() * 8);
        let mut zero_bytes = 0usize;
        for &b in input {
            let keep = if zero_bytes >= 2 && b == 0x02 { 6 } else { 8 };
            assert!(
                !(zero_bytes >= 2 && b == 0x01),
                "pseudo start code 00 00 01 detected"
            );
            for k in 0..keep {
                out_bits.push((b >> (7 - k)) & 1);
            }
            if b == 0x00 {
                zero_bytes += 1;
            } else {
                zero_bytes = 0;
            }
        }
        out_bits
    }

    struct BitReader<'a> {
        bits: &'a [u8],
        pos: usize,
    }

    impl<'a> BitReader<'a> {
        fn read(&mut self, n: u32) -> u32 {
            let mut v = 0u32;
            for _ in 0..n {
                v = (v << 1) | (self.bits[self.pos] as u32);
                self.pos += 1;
            }
            v
        }

        fn read_ue(&mut self) -> u32 {
            let mut lz = 0u32;
            while self.read(1) == 0 {
                lz += 1;
            }
            let suffix = if lz > 0 { self.read(lz) } else { 0 };
            ((1u32 << lz) - 1) + suffix
        }

        fn read_se(&mut self) -> i32 {
            let cn = self.read_ue();
            if cn == 0 {
                0
            } else if (cn & 1) != 0 {
                ((cn + 1) >> 1) as i32
            } else {
                -((cn >> 1) as i32)
            }
        }
    }

    #[test]
    fn test_appendix_a_edge_and_random() {
        for z in 0..=80 {
            let mut bs = Bitstream::new();
            bs.set_emul_prevent(true);
            let mut orig = Vec::new();
            for _ in 0..z {
                bs.write1(0);
                orig.push(0u8);
            }
            bs.write1(1);
            orig.push(1u8);
            while !bs.is_byte_aligned() {
                bs.write1(0);
                orig.push(0u8);
            }
            let dec = appendix_a_decode(bs.as_slice());
            assert_eq!(dec, orig, "failed at zero-run length {z}");
        }

        let mut seed = 0x1234_5678u32;
        for trial in 0..200u32 {
            let mut bs = Bitstream::new();
            bs.set_emul_prevent(true);
            let mut orig = Vec::new();
            let len = 1 + ((trial * 7) % 500);
            for _ in 0..len {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let bit = if (seed >> 24) < 16 { 1u32 } else { 0u32 };
                bs.write1(bit);
                orig.push(bit as u8);
            }
            bs.write1(1);
            orig.push(1);
            while !bs.is_byte_aligned() {
                bs.write1(0);
                orig.push(0);
            }
            let dec = appendix_a_decode(bs.as_slice());
            assert_eq!(dec, orig, "failed at random trial {trial}");
        }
    }

    #[test]
    fn test_exp_golomb_roundtrip() {
        let mut bs = Bitstream::new();
        bs.set_emul_prevent(true);
        for v in 0..500u32 {
            bs.write_ue(v);
        }
        for s in -250..=250i32 {
            bs.write_se(s);
        }
        bs.write_next_start_code();

        let dec = appendix_a_decode(bs.as_slice());
        let mut br = BitReader { bits: &dec, pos: 0 };
        for v in 0..500u32 {
            assert_eq!(br.read_ue(), v);
        }
        for s in -250..=250i32 {
            assert_eq!(br.read_se(), s);
        }
        assert_eq!(br.read(1), 1);
        while br.pos < br.bits.len() {
            assert_eq!(br.read(1), 0);
        }
    }
}
