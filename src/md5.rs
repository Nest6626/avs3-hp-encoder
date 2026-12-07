//! Clean-room RFC 1321 MD5 implementation + reconstructed picture MD5 helper.

use crate::types::{clip3, Avs3Pic, Pel};

static MD5_K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
    0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
    0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
    0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
    0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
    0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
    0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
    0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
    0xeb86d391,
];

static MD5_S: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9,
    14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15,
    21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

#[derive(Debug, Clone)]
pub struct Md5Ctx {
    state: [u32; 4],
    count: u64,
    buffer: [u8; 64],
}

impl Default for Md5Ctx {
    fn default() -> Self {
        Self::new()
    }
}

impl Md5Ctx {
    pub fn new() -> Self {
        Self {
            state: [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476],
            count: 0,
            buffer: [0u8; 64],
        }
    }

    fn transform(state: &mut [u32; 4], block: &[u8]) {
        let mut m = [0u32; 16];
        for i in 0..16 {
            let off = i * 4;
            m[i] = u32::from_le_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
        }

        let mut a = state[0];
        let mut b = state[1];
        let mut c = state[2];
        let mut d = state[3];

        for i in 0..64usize {
            let (f, g) = if i < 16 {
                ((b & c) | ((!b) & d), i)
            } else if i < 32 {
                ((d & b) | ((!d) & c), (5 * i + 1) & 15)
            } else if i < 48 {
                (b ^ c ^ d, (3 * i + 5) & 15)
            } else {
                (c ^ (b | (!d)), (7 * i) & 15)
            };
            let tmp = d;
            d = c;
            c = b;
            let sum = a
                .wrapping_add(f)
                .wrapping_add(MD5_K[i])
                .wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(MD5_S[i]));
            a = tmp;
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
    }

    pub fn update(&mut self, data: &[u8]) {
        let mut idx = (self.count & 63) as usize;
        self.count = self.count.wrapping_add(data.len() as u64);

        let mut i = 0usize;
        if idx > 0 && idx + data.len() >= 64 {
            let take = 64 - idx;
            self.buffer[idx..64].copy_from_slice(&data[..take]);
            let block = self.buffer;
            Self::transform(&mut self.state, &block);
            i += take;
            idx = 0;
        }
        while i + 64 <= data.len() {
            Self::transform(&mut self.state, &data[i..i + 64]);
            i += 64;
        }
        if i < data.len() {
            let rem = data.len() - i;
            self.buffer[idx..idx + rem].copy_from_slice(&data[i..]);
        }
    }

    pub fn finalize(mut self) -> [u8; 16] {
        let total_bits = self.count.wrapping_mul(8);
        self.update(&[0x80]);

        let zero = [0u8; 1];
        while (self.count & 63) != 56 {
            self.update(&zero);
        }

        let len_bytes = total_bits.to_le_bytes();
        self.update(&len_bytes);

        let mut digest = [0u8; 16];
        for i in 0..4 {
            digest[i * 4..i * 4 + 4].copy_from_slice(&self.state[i].to_le_bytes());
        }
        digest
    }
}

fn md5_plane(
    ctx: &mut Md5Ctx,
    buf: &[Pel],
    origin: usize,
    stride: usize,
    w: usize,
    h: usize,
    pic_bd: i32,
    sample_bd: i32,
) {
    let mut row_buf = [0u8; 256];
    let shift = if pic_bd > sample_bd {
        pic_bd - sample_bd
    } else {
        0
    };
    let round_off = if shift > 0 { 1 << (shift - 1) } else { 0 };
    let max_val = (1i32 << sample_bd) - 1;

    for y in 0..h {
        let row = &buf[origin + y * stride..];
        let mut x = 0usize;
        while x < w {
            if sample_bd <= 8 {
                let chunk = (w - x).min(row_buf.len());
                for i in 0..chunk {
                    let raw = row[x + i] as i32;
                    let v = if shift > 0 {
                        (raw + round_off) >> shift
                    } else {
                        raw
                    };
                    row_buf[i] = clip3(0, max_val, v) as u8;
                }
                ctx.update(&row_buf[..chunk]);
                x += chunk;
            } else {
                let chunk = (w - x).min(row_buf.len() / 2);
                for i in 0..chunk {
                    let v = clip3(0, max_val, row[x + i] as i32) as u16;
                    row_buf[2 * i] = (v & 0xFF) as u8;
                    row_buf[2 * i + 1] = ((v >> 8) & 0xFF) as u8;
                }
                ctx.update(&row_buf[..chunk * 2]);
                x += chunk;
            }
        }
    }
}

pub fn md5_pic(pic: &Avs3Pic, sample_bit_depth: i32) -> [u8; 16] {
    let mut ctx = Md5Ctx::new();
    md5_plane(
        &mut ctx,
        &pic.y_buf,
        pic.y_origin,
        pic.stride_y,
        pic.width,
        pic.height,
        pic.bit_depth,
        sample_bit_depth,
    );
    md5_plane(
        &mut ctx,
        &pic.u_buf,
        pic.c_origin,
        pic.stride_c,
        pic.width >> 1,
        pic.height >> 1,
        pic.bit_depth,
        sample_bit_depth,
    );
    md5_plane(
        &mut ctx,
        &pic.v_buf,
        pic.c_origin,
        pic.stride_c,
        pic.width >> 1,
        pic.height >> 1,
        pic.bit_depth,
        sample_bit_depth,
    );
    ctx.finalize()
}

/// Compute MD5 over the coded picture planes (`coded_w x coded_h` Y,
/// `(coded_w/2) x (coded_h/2)` U and V) with every sample encoded as `u16` LE,
/// matching the normative `0xB2` type `0x10` picture signature for both 8-bit and 10-bit.
pub fn md5_pic_coded_u16(pic: &Avs3Pic) -> [u8; 16] {
    let mut ctx = Md5Ctx::new();
    let max_val = (1i32 << pic.bit_depth) - 1;
    let mut row_buf = [0u8; 256];

    let planes: [(&[Pel], usize, usize, usize, usize); 3] = [
        (&pic.y_buf, pic.y_origin, pic.stride_y, pic.coded_w, pic.coded_h),
        (
            &pic.u_buf,
            pic.c_origin,
            pic.stride_c,
            pic.coded_w >> 1,
            pic.coded_h >> 1,
        ),
        (
            &pic.v_buf,
            pic.c_origin,
            pic.stride_c,
            pic.coded_w >> 1,
            pic.coded_h >> 1,
        ),
    ];

    for (buf, origin, stride, w, h) in planes {
        for y in 0..h {
            let row = &buf[origin + y * stride..];
            let mut x = 0usize;
            while x < w {
                let chunk = (w - x).min(row_buf.len() / 2);
                for i in 0..chunk {
                    let v = clip3(0, max_val, row[x + i] as i32) as u16;
                    row_buf[2 * i] = (v & 0xFF) as u8;
                    row_buf[2 * i + 1] = ((v >> 8) & 0xFF) as u8;
                }
                ctx.update(&row_buf[..chunk * 2]);
                x += chunk;
            }
        }
    }

    ctx.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(d: [u8; 16]) -> String {
        let mut s = String::with_capacity(32);
        for b in d {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    #[test]
    fn test_rfc1321_vectors() {
        let vecs = [
            ("", "d41d8cd98f00b204e9800998ecf8427e"),
            ("a", "0cc175b9c0f1b6a831c399e269772661"),
            ("abc", "900150983cd24fb0d6963f7d28e17f72"),
            ("message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
            ("abcdefghijklmnopqrstuvwxyz", "c3fcd3d76192e4007dfb496cca67e13b"),
        ];
        for (msg, expected) in vecs {
            let mut ctx = Md5Ctx::new();
            ctx.update(msg.as_bytes());
            assert_eq!(to_hex(ctx.finalize()), expected);
        }
    }
}
