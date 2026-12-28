//! Planar YUV420p (8-bit uint8 & 10-bit uint16 LE) I/O, picture padding,
//! and PSNR calculation (100% safe Rust).

use std::io::{Cursor, Read, Write};

use crate::types::{clip3, Avs3Pic, Pel};

pub const Y4M_MAGIC: &[u8; 10] = b"YUV4MPEG2 ";
const Y4M_MAX_HEADER_LINE: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Y4mHeader {
    pub width: usize,
    pub height: usize,
    pub fps_num: u32,       // 0 if unspecified
    pub fps_den: u32,       // 0 if unspecified
    pub bit_depth: i32,     // 8 (420/420jpeg/420mpeg2/420paldv) or 10 (420p10)
    pub colorspace: String, // default "420"
    pub aspect_num: u32,
    pub aspect_den: u32,
}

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

fn read_y4m_line<R: Read>(reader: &mut R, allow_eof: bool) -> Result<Option<String>, String> {
    let mut buf = Vec::with_capacity(64);
    let mut byte = [0u8; 1];
    loop {
        match reader.read(&mut byte) {
            Ok(0) => {
                if buf.is_empty() && allow_eof {
                    return Ok(None);
                }
                return Err("unexpected EOF while reading Y4M header line".to_string());
            }
            Ok(_) => {
                let b = byte[0];
                if b == b'\n' {
                    if buf.last() == Some(&b'\r') {
                        buf.pop();
                    }
                    let line = String::from_utf8(buf)
                        .map_err(|_| "invalid UTF-8 in Y4M header line".to_string())?;
                    return Ok(Some(line));
                }
                if buf.len() >= Y4M_MAX_HEADER_LINE {
                    return Err(format!(
                        "Y4M header line exceeds {Y4M_MAX_HEADER_LINE} bytes"
                    ));
                }
                buf.push(b);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("I/O read error while reading Y4M header: {e}")),
        }
    }
}

fn parse_y4m_ratio(tag: &str, name: &str) -> Result<(u32, u32), String> {
    let (num_s, den_s) = tag
        .split_once(':')
        .ok_or_else(|| format!("invalid Y4M {name} tag '{tag}' (expected num:den)"))?;
    let num = num_s
        .parse::<u32>()
        .map_err(|_| format!("invalid Y4M {name} numerator in '{tag}'"))?;
    let den = den_s
        .parse::<u32>()
        .map_err(|_| format!("invalid Y4M {name} denominator in '{tag}'"))?;
    Ok((num, den))
}

/// Parse a `YUV4MPEG2` stream header line.
pub fn y4m_read_header<R: Read>(reader: &mut R) -> Result<Y4mHeader, String> {
    let line = read_y4m_line(reader, false)?
        .ok_or_else(|| "unexpected EOF before Y4M header".to_string())?;
    let rest = if line == "YUV4MPEG2" {
        ""
    } else if let Some(tail) = line.strip_prefix("YUV4MPEG2 ") {
        tail
    } else {
        return Err(format!(
            "invalid Y4M stream header (expected 'YUV4MPEG2 ...', got '{line}')"
        ));
    };

    let mut width: Option<usize> = None;
    let mut height: Option<usize> = None;
    let mut fps_num = 0u32;
    let mut fps_den = 0u32;
    let mut aspect_num = 0u32;
    let mut aspect_den = 0u32;
    let mut colorspace = "420".to_string();
    let mut bit_depth = 8i32;

    for tok in rest.split_ascii_whitespace() {
        let mut chars = tok.chars();
        let Some(key) = chars.next() else {
            continue;
        };
        let val = chars.as_str();
        match key {
            'W' => {
                let w = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid Y4M width tag '{tok}'"))?;
                if w == 0 || (w & 1) != 0 {
                    return Err(format!("Y4M width must be positive and even (got {w})"));
                }
                width = Some(w);
            }
            'H' => {
                let h = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid Y4M height tag '{tok}'"))?;
                if h == 0 || (h & 1) != 0 {
                    return Err(format!("Y4M height must be positive and even (got {h})"));
                }
                height = Some(h);
            }
            'F' => {
                let (n, d) = parse_y4m_ratio(val, "frame rate")?;
                fps_num = n;
                fps_den = d;
            }
            'A' => {
                let (n, d) = parse_y4m_ratio(val, "aspect ratio")?;
                aspect_num = n;
                aspect_den = d;
            }
            'I' => {
                if val != "p" {
                    return Err(format!(
                        "unsupported Y4M interlacing '{tok}' (only progressive 'Ip' is supported)"
                    ));
                }
            }
            'C' => match val {
                "420" | "420jpeg" | "420mpeg2" | "420paldv" => {
                    colorspace = val.to_string();
                    bit_depth = 8;
                }
                "420p10" => {
                    colorspace = val.to_string();
                    bit_depth = 10;
                }
                _ => {
                    return Err(format!(
                        "unsupported Y4M colorspace 'C{val}' (supported: 420, 420jpeg, 420mpeg2, 420paldv, 420p10)"
                    ));
                }
            },
            'X' => {
                // Vendor extension tag (e.g. XCOLORRANGE=LIMITED); ignore quietly.
            }
            _ => {
                // Ignore unknown optional tags for forward compatibility.
            }
        }
    }

    let width = width.ok_or_else(|| "missing required Y4M width tag 'W'".to_string())?;
    let height = height.ok_or_else(|| "missing required Y4M height tag 'H'".to_string())?;

    Ok(Y4mHeader {
        width,
        height,
        fps_num,
        fps_den,
        bit_depth,
        colorspace,
        aspect_num,
        aspect_den,
    })
}

/// Pipe-safe input detection: auto-detects `YUV4MPEG2 ` magic even across fragmented pipe reads
/// without assuming a single `fill_buf()` returns 10 bytes.
pub fn detect_and_open_input<'a, R: Read + Send + 'a>(
    mut reader: R,
    force_y4m: Option<bool>,
    path_hint: Option<&str>,
) -> Result<(Box<dyn Read + Send + 'a>, Option<Y4mHeader>), String> {
    let ext_is_y4m = path_hint
        .map(|p| p.to_ascii_lowercase().ends_with(".y4m"))
        .unwrap_or(false);
    if force_y4m == Some(false) {
        return Ok((Box::new(reader), None));
    }
    if force_y4m == Some(true) || (force_y4m.is_none() && ext_is_y4m) {
        let hdr = y4m_read_header(&mut reader)?;
        return Ok((Box::new(reader), Some(hdr)));
    }
    let mut prefix = [0u8; 10];
    let got = read_exact_or_eof(&mut reader, &mut prefix)?;
    let chained = Cursor::new(prefix[..got].to_vec()).chain(reader);
    if got == Y4M_MAGIC.len() && &prefix == Y4M_MAGIC {
        let mut boxed: Box<dyn Read + Send + 'a> = Box::new(chained);
        let hdr = y4m_read_header(&mut boxed)?;
        Ok((boxed, Some(hdr)))
    } else {
        Ok((Box::new(chained), None))
    }
}

/// Read one Y4M frame header + display-size YUV420p plane payload.
/// Returns `Ok(true)` on success, `Ok(false)` on clean EOF, `Err` on malformed header/payload.
pub fn y4m_read_frame<R: Read>(
    reader: &mut R,
    pic: &mut Avs3Pic,
    sample_bit_depth: i32,
) -> Result<bool, String> {
    let Some(line) = read_y4m_line(reader, true)? else {
        return Ok(false);
    };
    if line != "FRAME" && !line.starts_with("FRAME ") {
        return Err(format!("invalid Y4M frame header: '{line}'"));
    }
    yuv_read_frame(reader, pic, sample_bit_depth)
}

/// Write a `YUV4MPEG2` stream header (progressive YUV420p).
pub fn y4m_write_header<W: Write>(writer: &mut W, hdr: &Y4mHeader) -> Result<(), String> {
    let header = format!(
        "YUV4MPEG2 W{} H{} F{}:{} Ip A{}:{} C{}\n",
        hdr.width, hdr.height, hdr.fps_num, hdr.fps_den, hdr.aspect_num, hdr.aspect_den, hdr.colorspace
    );
    writer
        .write_all(header.as_bytes())
        .map_err(|e| format!("I/O write error writing Y4M header: {e}"))
}

/// Write one Y4M frame (`FRAME\n` followed by planar YUV420p samples).
pub fn y4m_write_frame<W: Write>(
    writer: &mut W,
    pic: &Avs3Pic,
    sample_bit_depth: i32,
) -> Result<(), String> {
    writer
        .write_all(b"FRAME\n")
        .map_err(|e| format!("I/O write error writing Y4M frame header: {e}"))?;
    yuv_write_frame(writer, pic, sample_bit_depth)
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

    struct FragmentedReader {
        data: Vec<u8>,
        pos: usize,
        chunk: usize,
    }

    impl Read for FragmentedReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let n = (self.data.len() - self.pos).min(self.chunk).min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    fn make_test_pic(w: usize, h: usize, bd: i32, seed: usize) -> Avs3Pic {
        let mut p = Avs3Pic::new(w, h, 64, bd, false);
        let mask = (1usize << bd) - 1;
        for y in 0..h {
            let row = p.y_row_mut(y as isize);
            for x in 0..w {
                row[x] = ((x * 17 + y * 31 + seed * 13) & mask) as Pel;
            }
        }
        for cy in 0..(h / 2) {
            let ru = p.u_row_mut(cy as isize);
            for cx in 0..(w / 2) {
                ru[cx] = ((cx * 11 + cy * 7 + seed * 5) & mask) as Pel;
            }
            let rv = p.v_row_mut(cy as isize);
            for cx in 0..(w / 2) {
                rv[cx] = ((cx * 3 + cy * 19 + seed * 23) & mask) as Pel;
            }
        }
        p
    }

    #[test]
    fn test_y4m_headers_roundtrip_and_errors() {
        for cs in ["420", "420jpeg", "420mpeg2", "420paldv"] {
            let hdr_line = format!("YUV4MPEG2 W32 H16 F30000:1001 Ip A1:1 C{cs} XCOLORRANGE=LIMITED\r\n");
            let mut stream = hdr_line.into_bytes();
            let f0 = make_test_pic(32, 16, 8, 1);
            let f1 = make_test_pic(32, 16, 8, 2);
            stream.extend_from_slice(b"FRAME XMETA=foo\r\n");
            yuv_write_frame(&mut stream, &f0, 8).expect("write f0");
            y4m_write_frame(&mut stream, &f1, 8).expect("write f1");

            let (mut rdr, hdr) = detect_and_open_input(
                FragmentedReader { data: stream, pos: 0, chunk: 2 },
                None,
                None,
            )
            .expect("auto-detect 8b y4m");
            let hdr = hdr.expect("y4m header present");
            assert_eq!(hdr.width, 32);
            assert_eq!(hdr.height, 16);
            assert_eq!(hdr.fps_num, 30000);
            assert_eq!(hdr.fps_den, 1001);
            assert_eq!(hdr.bit_depth, 8);
            assert_eq!(hdr.colorspace, cs);
            assert_eq!((hdr.aspect_num, hdr.aspect_den), (1, 1));

            let mut out = Avs3Pic::new(32, 16, 64, 8, false);
            assert!(y4m_read_frame(&mut rdr, &mut out, 8).expect("read f0"));
            let psnr0 = calc_psnr(&f0, &out, 8);
            assert!(psnr0[0] > 999.0 && psnr0[1] > 999.0 && psnr0[2] > 999.0);
            assert!(y4m_read_frame(&mut rdr, &mut out, 8).expect("read f1"));
            let psnr1 = calc_psnr(&f1, &out, 8);
            assert!(psnr1[0] > 999.0 && psnr1[1] > 999.0 && psnr1[2] > 999.0);
            assert!(!y4m_read_frame(&mut rdr, &mut out, 8).expect("clean eof"));
        }

        // 10-bit C420p10 roundtrip via y4m_write_header / y4m_write_frame
        let hdr10 = Y4mHeader {
            width: 32,
            height: 16,
            fps_num: 60000,
            fps_den: 1001,
            bit_depth: 10,
            colorspace: "420p10".to_string(),
            aspect_num: 0,
            aspect_den: 0,
        };
        let mut s10 = Vec::new();
        y4m_write_header(&mut s10, &hdr10).expect("write hdr10");
        let p10 = make_test_pic(32, 16, 10, 7);
        y4m_write_frame(&mut s10, &p10, 10).expect("write p10");
        let (mut r10, parsed10) =
            detect_and_open_input(Cursor::new(s10), None, Some("clip.Y4M")).expect("open 10b");
        let parsed10 = parsed10.expect("hdr10");
        assert_eq!(parsed10.bit_depth, 10);
        assert_eq!(parsed10.colorspace, "420p10");
        assert_eq!((parsed10.fps_num, parsed10.fps_den), (60000, 1001));
        let mut got10 = Avs3Pic::new(32, 16, 64, 10, false);
        assert!(y4m_read_frame(&mut r10, &mut got10, 10).expect("read p10"));
        let psnr10 = calc_psnr(&p10, &got10, 10);
        assert!(psnr10[0] > 999.0 && psnr10[1] > 999.0 && psnr10[2] > 999.0);
        assert!(!y4m_read_frame(&mut r10, &mut got10, 10).expect("eof10"));

        // Fragmented raw YUV fallback preserves all prefix bytes losslessly
        let raw_orig = make_test_pic(16, 16, 8, 9);
        let mut raw_bytes = Vec::new();
        yuv_write_frame(&mut raw_bytes, &raw_orig, 8).expect("write raw");
        let (mut raw_rdr, raw_hdr) = detect_and_open_input(
            FragmentedReader { data: raw_bytes, pos: 0, chunk: 1 },
            None,
            None,
        )
        .expect("auto raw fallback");
        assert!(raw_hdr.is_none());
        let mut raw_got = Avs3Pic::new(16, 16, 64, 8, false);
        assert!(yuv_read_frame(&mut raw_rdr, &mut raw_got, 8).expect("read raw"));
        let psnr_r = calc_psnr(&raw_orig, &raw_got, 8);
        assert!(psnr_r[0] > 999.0 && psnr_r[1] > 999.0 && psnr_r[2] > 999.0);

        // Error paths
        assert!(y4m_read_header(&mut Cursor::new(b"YUV4MPEG2 W31 H16 C420\n")).is_err());
        assert!(y4m_read_header(&mut Cursor::new(b"YUV4MPEG2 W32 H15 C420\n")).is_err());
        assert!(y4m_read_header(&mut Cursor::new(b"YUV4MPEG2 W32 H16 It C420\n")).is_err());
        assert!(y4m_read_header(&mut Cursor::new(b"YUV4MPEG2 W32 H16 C444\n")).is_err());
        assert!(y4m_read_header(&mut Cursor::new(b"NOT_Y4M W32 H16\n")).is_err());
        assert!(y4m_read_header(&mut Cursor::new(b"YUV4MPEG2 W32\n")).is_err());
        let mut dummy = Avs3Pic::new(16, 16, 64, 8, false);
        assert!(y4m_read_frame(&mut Cursor::new(b"BADFRAME\n"), &mut dummy, 8).is_err());
    }

    #[test]
    fn test_fps_ratio_to_frame_rate_code() {
        use crate::tables::fps_ratio_to_frame_rate_code;
        assert_eq!(fps_ratio_to_frame_rate_code(24000, 1001), (24, 1));
        assert_eq!(fps_ratio_to_frame_rate_code(48000, 2002), (24, 1));
        assert_eq!(fps_ratio_to_frame_rate_code(24, 1), (24, 2));
        assert_eq!(fps_ratio_to_frame_rate_code(25, 1), (25, 3));
        assert_eq!(fps_ratio_to_frame_rate_code(30000, 1001), (30, 4));
        assert_eq!(fps_ratio_to_frame_rate_code(30, 1), (30, 5));
        assert_eq!(fps_ratio_to_frame_rate_code(50, 1), (50, 6));
        assert_eq!(fps_ratio_to_frame_rate_code(60000, 1001), (60, 7));
        assert_eq!(fps_ratio_to_frame_rate_code(60, 1), (60, 8));
        assert_eq!(fps_ratio_to_frame_rate_code(100, 1), (100, 9));
        assert_eq!(fps_ratio_to_frame_rate_code(120, 1), (120, 10));
        assert_eq!(fps_ratio_to_frame_rate_code(0, 0), (30, 5));
        assert_eq!(fps_ratio_to_frame_rate_code(2997, 100), (30, 5));
    }
}
