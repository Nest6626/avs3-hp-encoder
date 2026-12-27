//! Planar YUV420p (8-bit uint8 & 10-bit uint16 LE) I/O, picture padding,
//! and PSNR calculation (100% safe Rust).

use std::io::{Read, Write};

use crate::types::{clip3, Avs3Pic, Pel};

fn pad_plane_coded(
    buf: &mut [Pel],
    origin: usize,
    stride: usize,
    valid_w: usize,
    valid_h: usize,
    target_w: usize,
    target_h: usize,
) {
    for y in 0..valid_h {
        let row_start = origin + y * stride;
        let edge = buf[row_start + valid_w - 1];
        for x in valid_w..target_w {
            buf[row_start + x] = edge;
        }
    }
    let last_start = origin + (valid_h - 1) * stride;
    for y in valid_h..target_h {
        let dst_start = origin + y * stride;
        for x in 0..target_w {
            buf[dst_start + x] = buf[last_start + x];
        }
    }
}

pub fn pic_pad_coded_area(pic: &mut Avs3Pic) {
    let pad_w_y = pic.stride_y - 2 * pic.margin_y;
    let pad_w_c = pic.stride_c - 2 * pic.margin_c;
    pad_plane_coded(
        &mut pic.y_buf,
        pic.y_origin,
        pic.stride_y,
        pic.width,
        pic.height,
        pad_w_y,
        pic.pad_h_y,
    );
    pad_plane_coded(
        &mut pic.u_buf,
        pic.c_origin,
        pic.stride_c,
        pic.width >> 1,
        pic.height >> 1,
        pad_w_c,
        pic.pad_h_c,
    );
    pad_plane_coded(
        &mut pic.v_buf,
        pic.c_origin,
        pic.stride_c,
        pic.width >> 1,
        pic.height >> 1,
        pad_w_c,
        pic.pad_h_c,
    );
}

fn pad_plane_border(
    buf: &mut [Pel],
    origin: usize,
    stride: usize,
    w: usize,
    h: usize,
    margin: usize,
) {
    /* Left & right margins for rows [0..h) */
    for y in 0..h {
        let row_orig = origin + y * stride;
        let left_val = buf[row_orig];
        let right_val = buf[row_orig + w - 1];
        let row_full = row_orig - margin;
        for x in 0..margin {
            buf[row_full + x] = left_val;
        }
        for x in 0..margin {
            buf[row_orig + w + x] = right_val;
        }
    }

    let full_w = w + 2 * margin;
    /* Top margin [-margin..0) */
    let top_src = origin - margin;
    for dy in 1..=margin {
        let dst = origin - dy * stride - margin;
        for x in 0..full_w {
            buf[dst + x] = buf[top_src + x];
        }
    }
    /* Bottom margin [h..h+margin) */
    let bot_src = origin + (h - 1) * stride - margin;
    for y in h..(h + margin) {
        let dst = origin + y * stride - margin;
        for x in 0..full_w {
            buf[dst + x] = buf[bot_src + x];
        }
    }
}

pub fn pic_pad_border(pic: &mut Avs3Pic) {
    pad_plane_border(
        &mut pic.y_buf,
        pic.y_origin,
        pic.stride_y,
        pic.coded_w,
        pic.coded_h,
        pic.margin_y,
    );
    pad_plane_border(
        &mut pic.u_buf,
        pic.c_origin,
        pic.stride_c,
        pic.coded_w >> 1,
        pic.coded_h >> 1,
        pic.margin_c,
    );
    pad_plane_border(
        &mut pic.v_buf,
        pic.c_origin,
        pic.stride_c,
        pic.coded_w >> 1,
        pic.coded_h >> 1,
        pic.margin_c,
    );
    if pic.bit_depth == 8 {
        pic.sync_y_u8();
    }
    pic.hpel_valid = false;
}

fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<usize, String> {
    let mut got = 0usize;
    while got < buf.len() {
        match reader.read(&mut buf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("I/O read error: {e}")),
        }
    }
    Ok(got)
}

fn read_plane<R: Read>(
    reader: &mut R,
    dst: &mut [Pel],
    origin: usize,
    stride: usize,
    w: usize,
    h: usize,
    sample_bd: i32,
    enc_bd: i32,
    is_first_plane: bool,
) -> Result<bool, String> {
    let shift = if enc_bd > sample_bd {
        enc_bd - sample_bd
    } else {
        0
    };
    let max_val = (1i32 << enc_bd) - 1;
    let row_bytes = if sample_bd <= 8 { w } else { w * 2 };
    let mut tmp = vec![0u8; row_bytes];

    for y in 0..h {
        let got = read_exact_or_eof(reader, &mut tmp)?;
        if got == 0 && y == 0 && is_first_plane {
            return Ok(false); // Clean EOF
        }
        if got != row_bytes {
            return Err("truncated YUV frame".to_string());
        }
        let row = &mut dst[origin + y * stride..];
        if sample_bd <= 8 {
            for x in 0..w {
                let v = (tmp[x] as i32) << shift;
                row[x] = clip3(0, max_val, v) as Pel;
            }
        } else {
            for x in 0..w {
                let v = (tmp[2 * x] as i32) | ((tmp[2 * x + 1] as i32) << 8);
                row[x] = clip3(0, max_val, v) as Pel;
            }
        }
    }
    Ok(true)
}

/// Read one display-size (width x height) YUV420p frame.
/// Returns `Ok(true)` on success, `Ok(false)` on clean EOF, `Err` on truncated/IO error.
pub fn yuv_read_frame<R: Read>(
    reader: &mut R,
    pic: &mut Avs3Pic,
    sample_bit_depth: i32,
) -> Result<bool, String> {
    let ok = read_plane(
        reader,
        &mut pic.y_buf,
        pic.y_origin,
        pic.stride_y,
        pic.width,
        pic.height,
        sample_bit_depth,
        pic.bit_depth,
        true,
    )?;
    if !ok {
        return Ok(false);
    }
    read_plane(
        reader,
        &mut pic.u_buf,
        pic.c_origin,
        pic.stride_c,
        pic.width >> 1,
        pic.height >> 1,
        sample_bit_depth,
        pic.bit_depth,
        false,
    )?;
    read_plane(
        reader,
        &mut pic.v_buf,
        pic.c_origin,
        pic.stride_c,
        pic.width >> 1,
        pic.height >> 1,
        sample_bit_depth,
        pic.bit_depth,
        false,
    )?;
    pic_pad_coded_area(pic);
    if pic.bit_depth == 8 {
        pic.sync_y_u8();
    }
    Ok(true)
}

fn write_plane<W: Write>(
    writer: &mut W,
    src: &[Pel],
    origin: usize,
    stride: usize,
    w: usize,
    h: usize,
    pic_bd: i32,
    sample_bd: i32,
) -> Result<(), String> {
    let shift = if pic_bd > sample_bd {
        pic_bd - sample_bd
    } else {
        0
    };
    let round_off = if shift > 0 { 1 << (shift - 1) } else { 0 };
    let max_val = (1i32 << sample_bd) - 1;
    let row_bytes = if sample_bd <= 8 { w } else { w * 2 };
    let mut tmp = vec![0u8; row_bytes];

    for y in 0..h {
        let row = &src[origin + y * stride..];
        if sample_bd <= 8 {
            for x in 0..w {
                let raw = row[x] as i32;
                let v = if shift > 0 {
                    (raw + round_off) >> shift
                } else {
                    raw
                };
                tmp[x] = clip3(0, max_val, v) as u8;
            }
        } else {
            for x in 0..w {
                let v = clip3(0, max_val, row[x] as i32) as u16;
                tmp[2 * x] = (v & 0xFF) as u8;
                tmp[2 * x + 1] = ((v >> 8) & 0xFF) as u8;
            }
        }
        writer
            .write_all(&tmp)
            .map_err(|e| format!("I/O write error: {e}"))?;
    }
    Ok(())
}

pub fn yuv_write_frame<W: Write>(
    writer: &mut W,
    pic: &Avs3Pic,
    sample_bit_depth: i32,
) -> Result<(), String> {
    write_plane(
        writer,
        &pic.y_buf,
        pic.y_origin,
        pic.stride_y,
        pic.width,
        pic.height,
        pic.bit_depth,
        sample_bit_depth,
    )?;
    write_plane(
        writer,
        &pic.u_buf,
        pic.c_origin,
        pic.stride_c,
        pic.width >> 1,
        pic.height >> 1,
        pic.bit_depth,
        sample_bit_depth,
    )?;
    write_plane(
        writer,
        &pic.v_buf,
        pic.c_origin,
        pic.stride_c,
        pic.width >> 1,
        pic.height >> 1,
        pic.bit_depth,
        sample_bit_depth,
    )?;
    Ok(())
}

fn plane_psnr(
    a: &[Pel],
    oa: usize,
    sa: usize,
    b: &[Pel],
    ob: usize,
    sb: usize,
    w: usize,
    h: usize,
    bit_depth: i32,
) -> f64 {
    let mut ssd = 0.0f64;
    for y in 0..h {
        let ra = &a[oa + y * sa..];
        let rb = &b[ob + y * sb..];
        for x in 0..w {
            let d = (ra[x] as f64) - (rb[x] as f64);
            ssd += d * d;
        }
    }
    if ssd <= 0.0 {
        return 999.99;
    }
    let peak = ((1i32 << bit_depth) - 1) as f64;
    let mse = ssd / ((w * h) as f64);
    10.0 * ((peak * peak) / mse).log10()
}

pub fn calc_psnr(orig: &Avs3Pic, recon: &Avs3Pic, bit_depth: i32) -> [f64; 3] {
    [
        plane_psnr(
            &orig.y_buf,
            orig.y_origin,
            orig.stride_y,
            &recon.y_buf,
            recon.y_origin,
            recon.stride_y,
            orig.width,
            orig.height,
            bit_depth,
        ),
        plane_psnr(
            &orig.u_buf,
            orig.c_origin,
            orig.stride_c,
            &recon.u_buf,
            recon.c_origin,
            recon.stride_c,
            orig.width >> 1,
            orig.height >> 1,
            bit_depth,
        ),
        plane_psnr(
            &orig.v_buf,
            orig.c_origin,
            orig.stride_c,
            &recon.v_buf,
            recon.c_origin,
            recon.stride_c,
            orig.width >> 1,
            orig.height >> 1,
            bit_depth,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_yuv_10bit_roundtrip_and_padding() {
        let mut a = Avs3Pic::new(136, 136, 128, 10, true);
        let mut b = Avs3Pic::new(136, 136, 128, 10, false);

        for y in 0..136 {
            let row = a.y_row_mut(y as isize);
            for x in 0..136 {
                row[x] = ((x * 7 + y * 13) & 1023) as Pel;
            }
        }
        for y in 0..68 {
            let ru = a.u_row_mut(y as isize);
            for x in 0..68 {
                ru[x] = ((x * 5 + 100) & 1023) as Pel;
            }
            let rv = a.v_row_mut(y as isize);
            for x in 0..68 {
                rv[x] = ((y * 9 + 200) & 1023) as Pel;
            }
        }
        pic_pad_border(&mut a);
        assert_eq!(a.y_pixel(-1, -1), a.y_pixel(0, 0));
        assert_eq!(a.y_pixel(136, 136), a.y_pixel(135, 135));

        let mut bytes = Vec::new();
        yuv_write_frame(&mut bytes, &a, 10).expect("write 10-bit");
        let mut cur = Cursor::new(bytes);
        assert!(yuv_read_frame(&mut cur, &mut b, 10).expect("read 10-bit"));
        assert!(!yuv_read_frame(&mut cur, &mut b, 10).expect("eof"));

        let psnr = calc_psnr(&a, &b, 10);
        assert!(psnr[0] > 999.0 && psnr[1] > 999.0 && psnr[2] > 999.0);
    }
}
