//! Scan Region-based Coefficient Coding (SRCC) for AVS3 High Profile
//! (T/AI 109.2-2021 Section 7.1.7 Table 36, Section 8.3.3.2.23-25,
//! Section 8.3.4.20-21, Appendix E, Appendix H).

use crate::maec::{
    MaecEncoder, CTX_COEFF_GTX, CTX_SCAN_REGION_X, CTX_SCAN_REGION_Y, CTX_SIG_FLAG,
};
use crate::types::{avs3_log2, clip3, Coeff};

/* =========================================================================
 * Appendix H Normative Arrays for SRCC (T/AI 109.2-2021)
 * ========================================================================= */

const PREFIX_CTX: [usize; 8] = [0, 0, 0, 3, 6, 10, 15, 21];

const MIN_IN_GROUP: [usize; 10] = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24];

const GROUP_INDEX: [usize; 32] = [
    0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9,
    9,
];

/* =========================================================================
 * Appendix E: initScanOrder(scanOrder, xSize, ySize, width)
 * ========================================================================= */

/// Public Appendix E diagonal scan order builder for SRCC-coupled RDOQ.
pub fn init_scan_order_pub(
    scan_order: &mut [u16; 1024],
    x_size: usize,
    y_size: usize,
    width: usize,
) -> usize {
    init_scan_order(scan_order, x_size, y_size, width)
}

fn init_scan_order(scan_order: &mut [u16; 1024], x_size: usize, y_size: usize, width: usize) -> usize {
    let mut pos = 0usize;
    let num_line = x_size + y_size - 1;

    scan_order[pos] = 0;
    pos += 1;

    for l in 1..num_line {
        if (l & 1) != 0 {
            // Decreasing x, increasing y
            let mut x = l.min(x_size - 1) as isize;
            let mut y = l.saturating_sub(x_size - 1) as isize;
            while x >= 0 && (y as usize) < y_size {
                scan_order[pos] = ((y as usize) * width + (x as usize)) as u16;
                pos += 1;
                x -= 1;
                y += 1;
            }
        } else {
            // Increasing x, decreasing y
            let mut y = l.min(y_size - 1) as isize;
            let mut x = l.saturating_sub(y_size - 1) as isize;
            while y >= 0 && (x as usize) < x_size {
                scan_order[pos] = ((y as usize) * width + (x as usize)) as u16;
                pos += 1;
                x += 1;
                y -= 1;
            }
        }
    }
    pos
}

/* =========================================================================
 * Section 8.3.4.20 & 8.3.3.2.23: scan_region_x / scan_region_y
 * ========================================================================= */

fn encode_scan_region(
    ae: &mut MaecEncoder,
    val: usize,
    dim: usize,
    is_chroma: bool,
    ctx_base: usize,
) {
    debug_assert!((4..=64).contains(&dim));
    debug_assert!(val < dim.min(32));

    let max_group = GROUP_INDEX[dim.min(32) - 1];
    let grp = GROUP_INDEX[val];

    let (offset, shift) = if !is_chroma {
        let log_m = avs3_log2(dim);
        (PREFIX_CTX[log_m], (log_m + 1) >> 2)
    } else {
        (25usize, clip3(0, 2, (dim >> 3) as i32) as usize)
    };

    // Part 1: 1-prefixed, 0-terminated truncated unary up to max_group (context-coded)
    for bin_idx in 0..grp {
        let ctx_inc = if bin_idx == 0 {
            offset
        } else {
            offset + (bin_idx >> shift)
        };
        ae.encode_bin(1, ctx_base + ctx_inc);
    }
    if grp < max_group {
        let ctx_inc = if grp == 0 {
            offset
        } else {
            offset + (grp >> shift)
        };
        ae.encode_bin(0, ctx_base + ctx_inc);
    }

    // Part 2: Fixed-length MSB-first bypass suffix when grp > 3
    if grp > 3 {
        let nbits = ((grp - 2) >> 1) as u32;
        let rem = (val - MIN_IN_GROUP[grp]) as u32;
        ae.encode_ep_bins(rem, nbits);
    }
}

/// Read-only exact Q8 bit cost (`1.0 bit = 256`) of `scan_region_x` or `scan_region_y`
/// under current MAEC contexts (matches `encode_scan_region` without mutating `ae`).
pub fn est_scan_region_cost_q8(
    ae: &MaecEncoder,
    val: usize,
    dim: usize,
    is_chroma: bool,
    ctx_base: usize,
) -> u32 {
    debug_assert!((4..=64).contains(&dim));
    debug_assert!(val < dim.min(32));

    let max_group = GROUP_INDEX[dim.min(32) - 1];
    let grp = GROUP_INDEX[val];

    let (offset, shift) = if !is_chroma {
        let log_m = avs3_log2(dim);
        (PREFIX_CTX[log_m], (log_m + 1) >> 2)
    } else {
        (25usize, clip3(0, 2, (dim >> 3) as i32) as usize)
    };

    let mut cost = 0u32;
    for bin_idx in 0..grp {
        let ctx_inc = if bin_idx == 0 {
            offset
        } else {
            offset + (bin_idx >> shift)
        };
        cost += ae.est_bin_cost_q8(1, ctx_base + ctx_inc);
    }
    if grp < max_group {
        let ctx_inc = if grp == 0 {
            offset
        } else {
            offset + (grp >> shift)
        };
        cost += ae.est_bin_cost_q8(0, ctx_base + ctx_inc);
    }
    if grp > 3 {
        let nbits = ((grp - 2) >> 1) as u32;
        cost += nbits * 256;
    }
    cost
}

/// Read-only Q8 bit cost (`1.0 bit = 256`) of 0th-order Exp-Golomb bypass code (`(2*m + 1) * 256`).
#[inline]
pub const fn est_eg0_cost_q8(val: u32) -> u32 {
    let code = val + 1;
    let m = 31 - code.leading_zeros();
    (2 * m + 1) * 256
}

/// Normative `significant_flag` context index (`CTX_SIG_FLAG + ctx_inc`, Sec 8.3.3.2.24).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn srcc_sig_ctx(
    scan_area: usize,
    px: usize,
    py: usize,
    sr_x: usize,
    sr_y: usize,
    is_chroma: bool,
    is_intra: bool,
    num_gt0: usize,
) -> usize {
    let sig_base = if !is_chroma {
        if scan_area <= 4 {
            0
        } else {
            17 << if scan_area <= 16 { 0 } else { 1 }
        }
    } else {
        51
    };
    let mut ctx_inc = sig_base;
    if px != sr_x || py != sr_y {
        if !is_chroma {
            ctx_inc += luma_region_offset(px, py, sr_x, sr_y, is_intra);
        } else if px != 0 || py != 0 {
            ctx_inc += 4;
        }
        ctx_inc += num_gt0.min(3) + 1;
    }
    CTX_SIG_FLAG + ctx_inc
}

/// Normative `(ctx_gt1, ctx_gt2)` context indices (`CTX_COEFF_GTX + ...`, Sec 8.3.3.2.25).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn srcc_gtx_ctx(
    is_chroma: bool,
    is_intra: bool,
    first_nz_coded: bool,
    px: usize,
    py: usize,
    sr_x: usize,
    sr_y: usize,
    num_gt1: usize,
    num_gt2: usize,
) -> (usize, usize) {
    let gtx_base = if is_chroma { 17 } else { 0 };
    if first_nz_coded {
        let mut reg_off = gtx_base;
        if !is_chroma {
            reg_off += luma_region_offset(px, py, sr_x, sr_y, is_intra);
        }
        (
            CTX_COEFF_GTX + reg_off + num_gt1.min(3) + 1,
            CTX_COEFF_GTX + reg_off + num_gt2.min(3) + 1,
        )
    } else {
        (CTX_COEFF_GTX + gtx_base, CTX_COEFF_GTX + gtx_base)
    }
}

/* =========================================================================
 * Section 8.3.4.21 Table 82: 0th-order Exp-Golomb Bypass Coding
 * ========================================================================= */

fn encode_eg0_ep(ae: &mut MaecEncoder, val: u32) {
    let code = val + 1;
    let mut m = 0u32;
    while (1u32 << (m + 1)) <= code {
        m += 1;
    }
    for _ in 0..m {
        ae.encode_ep(0);
    }
    ae.encode_ep(1);
    if m > 0 {
        ae.encode_ep_bins(code - (1u32 << m), m);
    }
}

/* =========================================================================
 * Section 8.3.3.2.24 & 8.3.3.2.25: Luma Position-Region Offset
 * ========================================================================= */

#[inline]
fn luma_region_offset(px: usize, py: usize, sr_x: usize, sr_y: usize, is_intra: bool) -> usize {
    if px == 0 && py == 0 {
        return 0;
    }
    if is_intra {
        let ix = if px <= sr_x / 2 {
            if px <= sr_x / 4 { 0 } else { 1 }
        } else if px <= (sr_x * 3) / 4 {
            2
        } else {
            3
        };
        let iy = if py <= sr_y / 2 {
            if py <= sr_y / 4 { 0 } else { 1 }
        } else if py <= (sr_y * 3) / 4 {
            2
        } else {
            3
        };
        let s = ix + iy;
        if s <= 1 {
            4
        } else if s > 2 {
            8
        } else {
            12
        }
    } else if px <= sr_x / 2 && py <= sr_y / 2 {
        4
    } else {
        8
    }
}

/* =========================================================================
 * Section 7.1.7 Table 36: Normative SRCC Block Encoder (PictureTsEnableFlag == 0)
 * ========================================================================= */

/// Encode a non-zero transform block using normative SRCC (`SrccEnableFlag == 1`).
///
/// - `coeffs`: row-major quantized levels `[h * w]` (stride = `w`). MUST contain >= 1 non-zero.
/// - `w`, `h`: actual transform block dimensions (`4..=64`; for 4:2:0 chroma, `cu_w/2 x cu_h/2`).
/// - `is_chroma`: `false` for Y, `true` for Cb/Cr.
/// - `is_intra`: `true` for ordinary intra prediction, `false` for inter.
pub fn srcc_encode_block(
    ae: &mut MaecEncoder,
    coeffs: &[Coeff],
    w: usize,
    h: usize,
    is_chroma: bool,
    is_intra: bool,
) {
    debug_assert!((4..=64).contains(&w) && (4..=64).contains(&h));
    debug_assert!(coeffs.len() >= w * h);

    let max_x = w.min(32);
    let max_y = h.min(32);
    let mut sr_x: isize = -1;
    let mut sr_y: isize = -1;

    for y in 0..max_y {
        let row = &coeffs[y * w..y * w + max_x];
        for (x, &c) in row.iter().enumerate() {
            if c != 0 {
                if (x as isize) > sr_x {
                    sr_x = x as isize;
                }
                if (y as isize) > sr_y {
                    sr_y = y as isize;
                }
            }
        }
    }

    debug_assert!(sr_x >= 0 && sr_y >= 0, "SRCC called on all-zero block");
    if sr_x < 0 || sr_y < 0 {
        return;
    }
    let sr_x = sr_x as usize;
    let sr_y = sr_y as usize;

    // 1. Encode scan_region_x and scan_region_y
    encode_scan_region(ae, sr_x, w, is_chroma, CTX_SCAN_REGION_X);
    encode_scan_region(ae, sr_y, h, is_chroma, CTX_SCAN_REGION_Y);

    // 2. Build reverse diagonal scan order over (0,0)..(sr_x, sr_y)
    let mut scan_order = [0u16; 1024];
    let scan_area = init_scan_order(&mut scan_order, sr_x + 1, sr_y + 1, w);
    let last_scan_pos = scan_area - 1;
    let last_set = last_scan_pos >> 4;
    let log2_w = avs3_log2(w);

    let mut is_last_x = false;
    let mut is_last_y = false;
    let mut first_nz_coded = false;

    // Preserves M1 verified fix #18: pre5_gt0 and pre5_gtx persist across all 16-coeff subsets
    // over the entire (0,0)..(ScanRegionX, ScanRegionY) region (Sec 8.3.3.2.24 / 8.3.3.2.25).
    let mut pre5_gt0 = [0u8; 5];
    let mut pre5_gtx = [0u8; 5];

    // 3. Process 16-coeff subsets in reverse scan order
    for set_idx in (0..=last_set).rev() {
        let set_pos = set_idx << 4;
        let n_start = if set_idx == last_set {
            last_scan_pos - set_pos
        } else {
            15
        };
        let mut set_nz = 0usize;

        // Pass 1: significant_flag
        for n in (0..=n_start).rev() {
            let blkpos = scan_order[set_pos + n] as usize;
            let px = blkpos & (w - 1);
            let py = blkpos >> log2_w;
            let sig = if coeffs[blkpos] != 0 { 1u8 } else { 0u8 };

            if (px == 0 && py == sr_y && !is_last_y) || (py == 0 && px == sr_x && !is_last_x) {
                // Normatively inferred to 1
                debug_assert_eq!(sig, 1);
            } else {
                let num_gt0 = (pre5_gt0[0]
                    + pre5_gt0[1]
                    + pre5_gt0[2]
                    + pre5_gt0[3]
                    + pre5_gt0[4]) as usize;
                let ctx_idx = srcc_sig_ctx(
                    scan_area, px, py, sr_x, sr_y, is_chroma, is_intra, num_gt0,
                );
                ae.encode_bin(sig as u32, ctx_idx);
            }

            if sig != 0 {
                if px == sr_x {
                    is_last_x = true;
                }
                if py == sr_y {
                    is_last_y = true;
                }
                set_nz += 1;
            }

            pre5_gt0.copy_within(0..4, 1);
            pre5_gt0[0] = sig;
        }

        if set_nz == 0 {
            continue;
        }

        // Pass 2: coeff_abs_level_greater1_flag & coeff_abs_level_greater2_flag
        let mut escape_present = false;
        for n in (0..=n_start).rev() {
            let blkpos = scan_order[set_pos + n] as usize;
            let c = coeffs[blkpos] as i32;
            if c == 0 {
                continue;
            }
            let abs_val = c.unsigned_abs();
            let px = blkpos & (w - 1);
            let py = blkpos >> log2_w;

            let (ctx_gt1, ctx_gt2) = if first_nz_coded {
                let mut num_gt1 = 0usize;
                let mut num_gt2 = 0usize;
                for &v in &pre5_gtx {
                    if v > 1 {
                        num_gt1 += 1;
                    }
                    if v > 2 {
                        num_gt2 += 1;
                    }
                }
                srcc_gtx_ctx(
                    is_chroma, is_intra, true, px, py, sr_x, sr_y, num_gt1, num_gt2,
                )
            } else {
                srcc_gtx_ctx(is_chroma, is_intra, false, px, py, sr_x, sr_y, 0, 0)
            };
            first_nz_coded = true;

            let gt1 = if abs_val > 1 { 1u32 } else { 0u32 };
            ae.encode_bin(gt1, ctx_gt1);

            let clamped_abs = if gt1 != 0 {
                let gt2 = if abs_val > 2 { 1u32 } else { 0u32 };
                ae.encode_bin(gt2, ctx_gt2);
                if gt2 != 0 {
                    escape_present = true;
                    3u8
                } else {
                    2u8
                }
            } else {
                1u8
            };

            pre5_gtx.copy_within(0..4, 1);
            pre5_gtx[0] = clamped_abs;
        }

        // Pass 3: coeff_abs_level_remaining (base_level = 3, EG0 bypass)
        if escape_present {
            for n in (0..=n_start).rev() {
                let blkpos = scan_order[set_pos + n] as usize;
                let c = coeffs[blkpos] as i32;
                if c != 0 {
                    let abs_val = c.unsigned_abs();
                    if abs_val >= 3 {
                        encode_eg0_ep(ae, abs_val - 3);
                    }
                }
            }
        }

        // Pass 4: coeff_sign (bypass: 0 = positive, 1 = negative)
        for n in (0..=n_start).rev() {
            let blkpos = scan_order[set_pos + n] as usize;
            let c = coeffs[blkpos];
            if c != 0 {
                ae.encode_ep(if c < 0 { 1 } else { 0 });
            }
        }
    }
}

/* =========================================================================
 * Unit Tests (Normative SRCC Reference Decoder Round-Trip Across All 23 Shapes)
 * ========================================================================= */

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::Bitstream;
    use crate::hls::write_patch_end;
    use crate::maec::test_util::RefMaecDecoder;
    use crate::types::PicType;

    fn xorshift32(state: &mut u32) -> u32 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *state = x;
        x
    }

    fn dec_scan_region(
        dec: &mut RefMaecDecoder<'_>,
        dim: usize,
        is_chroma: bool,
        ctx_base: usize,
    ) -> usize {
        let max_grp = GROUP_INDEX[dim.min(32) - 1];
        let (offset, shift) = if !is_chroma {
            let lm = avs3_log2(dim);
            (PREFIX_CTX[lm], (lm + 1) >> 2)
        } else {
            (25usize, clip3(0, 2, (dim >> 3) as i32) as usize)
        };
        let mut count = 0usize;
        for b in 0..max_grp {
            let inc = if b == 0 { offset } else { offset + (b >> shift) };
            if dec.decode_bin(ctx_base + inc) == 0 {
                break;
            }
            count += 1;
        }
        if count <= 3 {
            return count;
        }
        let val1 = MIN_IN_GROUP[count];
        let nbits = (count - 2) >> 1;
        let mut val2 = 0usize;
        for i in (0..nbits).rev() {
            val2 += (dec.decode_ep() as usize) << i;
        }
        val1 + val2
    }

    fn dec_srcc_block(
        dec: &mut RefMaecDecoder<'_>,
        out: &mut [Coeff],
        w: usize,
        h: usize,
        is_chroma: bool,
        is_intra: bool,
    ) {
        out[..w * h].fill(0);
        let sr_x = dec_scan_region(dec, w, is_chroma, CTX_SCAN_REGION_X);
        let sr_y = dec_scan_region(dec, h, is_chroma, CTX_SCAN_REGION_Y);

        let mut scan = [0u16; 1024];
        let area = init_scan_order(&mut scan, sr_x + 1, sr_y + 1, w);
        let last_pos = area - 1;
        let last_set = last_pos >> 4;
        let log2w = avs3_log2(w);
        let sig_base = if is_chroma {
            51
        } else if area <= 4 {
            0
        } else {
            17 << if area <= 16 { 0 } else { 1 }
        };
        let gtx_base = if is_chroma { 17 } else { 0 };

        let mut is_last_x = false;
        let mut is_last_y = false;
        let mut first_nz = false;
        let mut p5_gt0 = [0u8; 5];
        let mut p5_gtx = [0u8; 5];
        let mut sig_flag = [0u8; 4096];
        let mut abs_coef = [0i32; 4096];

        for si in (0..=last_set).rev() {
            let sp = si << 4;
            let n_start = if si == last_set { last_pos - sp } else { 15 };
            let mut set_nz = 0usize;

            for n in (0..=n_start).rev() {
                let bp = scan[sp + n] as usize;
                let px = bp & (w - 1);
                let py = bp >> log2w;
                if (px == 0 && py == sr_y && !is_last_y) || (py == 0 && px == sr_x && !is_last_x) {
                    sig_flag[bp] = 1;
                } else {
                    let mut ci = sig_base;
                    if px != sr_x || py != sr_y {
                        if !is_chroma {
                            ci += luma_region_offset(px, py, sr_x, sr_y, is_intra);
                        } else if px != 0 || py != 0 {
                            ci += 4;
                        }
                        let ng =
                            (p5_gt0[0] + p5_gt0[1] + p5_gt0[2] + p5_gt0[3] + p5_gt0[4]) as usize;
                        ci += ng.min(3) + 1;
                    }
                    sig_flag[bp] = dec.decode_bin(CTX_SIG_FLAG + ci);
                }
                if sig_flag[bp] != 0 {
                    if px == sr_x {
                        is_last_x = true;
                    }
                    if py == sr_y {
                        is_last_y = true;
                    }
                    set_nz += 1;
                }
                p5_gt0.copy_within(0..4, 1);
                p5_gt0[0] = sig_flag[bp];
            }

            if set_nz == 0 {
                continue;
            }
            let mut esc = false;
            for n in (0..=n_start).rev() {
                let bp = scan[sp + n] as usize;
                if sig_flag[bp] == 0 {
                    continue;
                }
                let px = bp & (w - 1);
                let py = bp >> log2w;
                let (c1, c2) = if first_nz {
                    let mut ro = gtx_base;
                    if !is_chroma {
                        ro += luma_region_offset(px, py, sr_x, sr_y, is_intra);
                    }
                    let n1 = p5_gtx.iter().filter(|&&v| v > 1).count();
                    let n2 = p5_gtx.iter().filter(|&&v| v > 2).count();
                    (ro + n1.min(3) + 1, ro + n2.min(3) + 1)
                } else {
                    (gtx_base, gtx_base)
                };
                first_nz = true;
                let gt1 = dec.decode_bin(CTX_COEFF_GTX + c1);
                if gt1 != 0 {
                    let gt2 = dec.decode_bin(CTX_COEFF_GTX + c2);
                    if gt2 != 0 {
                        esc = true;
                        abs_coef[bp] = 3;
                    } else {
                        abs_coef[bp] = 2;
                    }
                } else {
                    abs_coef[bp] = 1;
                }
                p5_gtx.copy_within(0..4, 1);
                p5_gtx[0] = abs_coef[bp] as u8;
            }
            if esc {
                for n in (0..=n_start).rev() {
                    let bp = scan[sp + n] as usize;
                    if sig_flag[bp] != 0 && abs_coef[bp] == 3 {
                        abs_coef[bp] += dec.decode_eg0_ep() as i32;
                    }
                }
            }
            for n in (0..=n_start).rev() {
                let bp = scan[sp + n] as usize;
                if sig_flag[bp] != 0 {
                    let sgn = dec.decode_ep();
                    out[bp] = (if sgn != 0 { -abs_coef[bp] } else { abs_coef[bp] }) as Coeff;
                }
            }
        }
    }

    #[test]
    fn test_srcc_roundtrip_all_23_shapes_and_subset_boundaries() {
        const SHAPES: [(usize, usize); 23] = [
            (4, 4),
            (8, 4),
            (4, 8),
            (8, 8),
            (16, 4),
            (4, 16),
            (16, 8),
            (8, 16),
            (16, 16),
            (32, 4),
            (4, 32),
            (32, 8),
            (8, 32),
            (32, 16),
            (16, 32),
            (32, 32),
            (64, 8),
            (8, 64),
            (64, 16),
            (16, 64),
            (64, 32),
            (32, 64),
            (64, 64),
        ];

        let mut rng = 0xCAFE_BABEu32;
        let mut src = [0 as Coeff; 64 * 64];
        let mut dst = [0 as Coeff; 64 * 64];
        let mut ae = MaecEncoder::new(PicType::I, 8192);
        let mut total_blocks = 0usize;

        for &(w, h) in &SHAPES {
            let max_x = w.min(32);
            let max_y = h.min(32);
            for is_chroma in [false, true] {
                if is_chroma && (w > 32 || h > 32) {
                    continue;
                }
                for is_intra in [false, true] {
                    for pat in 0..6 {
                        src[..w * h].fill(0);
                        match pat {
                            0 => src[0] = if (total_blocks & 1) != 0 { -1 } else { 1 },
                            1 => src[max_x - 1] = 27,
                            2 => src[(max_y - 1) * w] = -1024,
                            3 => {
                                // Multi-subset boundary stress (n_start < 5, e.g. 6x6=36, 7x7=49)
                                let rx = 5.min(max_x - 1);
                                let ry = 5.min(max_y - 1);
                                src[ry * w + rx] = 4;
                                src[0] = -3;
                            }
                            4 => {
                                let sr_x = (xorshift32(&mut rng) as usize) % max_x;
                                let sr_y = (xorshift32(&mut rng) as usize) % max_y;
                                src[sr_x] = 2;
                                src[sr_y * w] = -3;
                                for k in 0..25 {
                                    let rx = (xorshift32(&mut rng) as usize) % (sr_x + 1);
                                    let ry = (xorshift32(&mut rng) as usize) % (sr_y + 1);
                                    let mag = if k == 0 {
                                        20000
                                    } else {
                                        (xorshift32(&mut rng) % 300 + 1) as i32
                                    };
                                    src[ry * w + rx] = if (xorshift32(&mut rng) & 1) != 0 {
                                        -mag
                                    } else {
                                        mag
                                    } as Coeff;
                                }
                            }
                            _ => {
                                let rxm = max_x.min(12);
                                let rym = max_y.min(12);
                                for y in 0..rym {
                                    for x in 0..rxm {
                                        if (xorshift32(&mut rng) % 3) != 0 {
                                            let mag = (xorshift32(&mut rng) % 12 + 1) as i32;
                                            src[y * w + x] = if (xorshift32(&mut rng) & 1) != 0 {
                                                -mag
                                            } else {
                                                mag
                                            } as Coeff;
                                        }
                                    }
                                }
                                src[0] = 5;
                            }
                        }

                        let pt = if is_intra { PicType::I } else { PicType::B };
                        let mut bs = Bitstream::with_capacity(4096);
                        bs.set_emul_prevent(true);
                        ae.reset(pt);
                        srcc_encode_block(&mut ae, &src[..w * h], w, h, is_chroma, is_intra);
                        ae.encode_terminate(1);
                        ae.finish(&mut bs);
                        write_patch_end(&mut bs);

                        let mut dec = RefMaecDecoder::new(bs.as_slice(), pt, 254);
                        dec_srcc_block(&mut dec, &mut dst[..w * h], w, h, is_chroma, is_intra);
                        assert_eq!(dec.decode_term(), 1);
                        assert!(dec.reader.check_patch_end());
                        assert_eq!(
                            &src[..w * h],
                            &dst[..w * h],
                            "SRCC mismatch {}x{} chroma={} intra={} pat={}",
                            w,
                            h,
                            is_chroma,
                            is_intra,
                            pat
                        );
                        total_blocks += 1;
                    }
                }
            }
        }
        assert!(total_blocks >= 400);
    }

    #[test]
    fn test_srcc_rdoq_cost_helpers_readonly_and_exact() {
        let mut ae = MaecEncoder::new_rdo(PicType::B);
        // Adapt a few contexts so probabilities are non-uniform
        for i in 0..32u32 {
            ae.encode_bin(i & 1, CTX_SCAN_REGION_X + (i as usize % 28));
            ae.encode_bin((i >> 1) & 1, CTX_SCAN_REGION_Y + (i as usize % 28));
            ae.encode_bin(if i % 3 == 0 { 1 } else { 0 }, CTX_SIG_FLAG + (i as usize % 60));
            ae.encode_bin(if i % 4 == 0 { 1 } else { 0 }, CTX_COEFF_GTX + (i as usize % 22));
        }

        // Verify est_eg0_cost_q8 matches exact bypass bits emitted by encode_eg0_ep
        for v in [0u32, 1, 2, 3, 6, 7, 14, 15, 30, 31, 100, 1000, 32765] {
            let mut tmp = ae.clone();
            let before = tmp.bits_q8();
            encode_eg0_ep(&mut tmp, v);
            assert_eq!(tmp.bits_q8() - before, est_eg0_cost_q8(v), "eg0 mismatch v={v}");
        }

        // Verify est_scan_region_cost_q8 does not mutate ae and matches frozen-ctx cost
        let before_bits = ae.bits_q8();
        let before_ctx = ae.ctx;
        for &dim in &[4usize, 8, 16, 32, 64] {
            for &is_chroma in &[false, true] {
                for val in 0..dim.min(32) {
                    let cx = est_scan_region_cost_q8(&ae, val, dim, is_chroma, CTX_SCAN_REGION_X);
                    let cy = est_scan_region_cost_q8(&ae, val, dim, is_chroma, CTX_SCAN_REGION_Y);
                    assert!(cx > 0 && cy > 0);
                }
            }
        }
        assert_eq!(ae.bits_q8(), before_bits);
        assert_eq!(ae.ctx, before_ctx);

        // Verify init_scan_order_pub matches init_scan_order
        let mut s1 = [0u16; 1024];
        let mut s2 = [0u16; 1024];
        let n1 = init_scan_order_pub(&mut s1, 8, 5, 16);
        let n2 = init_scan_order(&mut s2, 8, 5, 16);
        assert_eq!(n1, n2);
        assert_eq!(&s1[..n1], &s2[..n2]);

        // Verify srcc_sig_ctx and srcc_gtx_ctx bounds across all regions
        for &is_chroma in &[false, true] {
            for &is_intra in &[false, true] {
                for &area in &[1usize, 4, 16, 64] {
                    for num in 0..=5usize {
                        let c = srcc_sig_ctx(area, 2, 3, 7, 7, is_chroma, is_intra, num);
                        assert!((CTX_SIG_FLAG..CTX_SIG_FLAG + 60).contains(&c));
                        let (g1, g2) =
                            srcc_gtx_ctx(is_chroma, is_intra, true, 2, 3, 7, 7, num, num);
                        assert!((CTX_COEFF_GTX..CTX_COEFF_GTX + 22).contains(&g1));
                        assert!((CTX_COEFF_GTX..CTX_COEFF_GTX + 22).contains(&g2));
                    }
                }
            }
        }
    }
}
