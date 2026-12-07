//! Decoded Picture Buffer (DPB) and Reference Picture List (RPL) management
//! strictly following T/AI 109.2-2021 Sections 7.2.2.3 and 9.2.2 - 9.2.6.

use crate::types::{
    Avs3Pic, Avs3PicHdr, Avs3Sqh, Dpb, PicType, Rpl, AVS3_MAX_DPB_SIZE, AVS3_MAX_REFS,
};

/// Initialize a DPB with capacity clamped to [2, AVS3_MAX_DPB_SIZE].
pub fn dpb_init(max_dpb_size: usize) -> Dpb {
    Dpb::new(max_dpb_size)
}

/// Take an unused (or newly allocated) picture slot out of the DPB for encoding.
/// Returning the owned `Avs3Pic` along with its slot index allows safe simultaneous
/// mutable access to the current picture and immutable access to DPB reference slots.
pub fn dpb_take_free_slot(dpb: &mut Dpb, sqh: &Avs3Sqh) -> Option<(usize, Avs3Pic)> {
    /* 1. Reuse an already-allocated inactive slot */
    for i in 0..dpb.max_dpb_size {
        if let Some(ref p) = dpb.slots[i] {
            if !p.in_use {
                let mut pic = dpb.slots[i].take().unwrap();
                pic.clear_maps();
                return Some((i, pic));
            }
        }
    }

    /* 2. Allocate in a never-used None slot */
    for i in 0..dpb.max_dpb_size {
        if dpb.slots[i].is_none() {
            let pic = Avs3Pic::new(
                sqh.horizontal_size as usize,
                sqh.vertical_size as usize,
                sqh.lcu_size,
                sqh.bit_depth,
                true,
            );
            return Some((i, pic));
        }
    }

    /* 3. Fallback: evict an already-output, unreferenced slot */
    for i in 0..dpb.max_dpb_size {
        if let Some(ref p) = dpb.slots[i] {
            if p.in_use && !p.is_referenced && p.is_output {
                let mut pic = dpb.slots[i].take().unwrap();
                pic.in_use = false;
                if dpb.num_pics > 0 {
                    dpb.num_pics -= 1;
                }
                pic.clear_maps();
                return Some((i, pic));
            }
        }
    }

    None
}

fn finalize_rpl_deltas(rpl: &mut Rpl, cur_doi: i32) {
    let mut doi_base = cur_doi;
    rpl.ref_to_lib_enable = false;
    for i in 0..rpl.num_ref_pic {
        rpl.lib_idx_flag[i] = 0;
        rpl.delta_doi[i] = doi_base - rpl.ref_doi[i];
        doi_base = rpl.ref_doi[i];
    }
}

fn rpl_contains_doi(rpl: &Rpl, doi: i32) -> bool {
    for i in 0..rpl.num_ref_pic {
        if rpl.ref_doi[i] == doi {
            return true;
        }
    }
    false
}

/// Construct RPL0 for LD-P (most recent referenced pictures, up to `max_refs`).
pub fn dpb_build_rpl_ldp(dpb: &Dpb, cur_doi: i32, _cur_poi: i32, max_refs: usize) -> Rpl {
    let mut rpl0 = Rpl::default();
    if max_refs == 0 {
        return rpl0;
    }
    let limit = max_refs.min(AVS3_MAX_REFS).min(dpb.max_dpb_size.saturating_sub(1));

    let mut cands: Vec<(i32, i32)> = Vec::with_capacity(AVS3_MAX_DPB_SIZE); // (poi, doi)
    for i in 0..dpb.max_dpb_size {
        if let Some(ref p) = dpb.slots[i] {
            if p.in_use && p.is_referenced {
                cands.push((p.poi, p.doi));
            }
        }
    }
    /* Sort descending by POI (most recent first) */
    cands.sort_by(|a, b| b.0.cmp(&a.0));

    let count = cands.len().min(limit);
    rpl0.num_ref_pic = count;
    for i in 0..count {
        rpl0.ref_poi[i] = cands[i].0;
        rpl0.ref_doi[i] = cands[i].1;
    }
    finalize_rpl_deltas(&mut rpl0, cur_doi);
    rpl0
}

/// Construct RPL0 (past-first) and RPL1 (future-first) for RA-B,
/// ensuring all references needed by later frames in the GOP stay listed (Section 9.2.4).
pub fn dpb_build_rpl_rab(
    dpb: &Dpb,
    cur_doi: i32,
    cur_poi: i32,
    max_refs: usize,
) -> (Rpl, Rpl) {
    let mut rpl0 = Rpl::default();
    let mut rpl1 = Rpl::default();

    let cap = dpb.max_dpb_size.saturating_sub(1).min(AVS3_MAX_REFS);
    let max_r = max_refs.clamp(1, cap.max(1));

    // (poi, doi, temporal_id)
    let mut past: Vec<(i32, i32, u8)> = Vec::with_capacity(AVS3_MAX_DPB_SIZE);
    let mut future: Vec<(i32, i32, u8)> = Vec::with_capacity(AVS3_MAX_DPB_SIZE);

    for i in 0..dpb.max_dpb_size {
        if let Some(ref p) = dpb.slots[i] {
            if p.in_use && p.is_referenced {
                /* Normative 9.2.2: |POI_ref - POI_cur| < 128 */
                if (p.poi - cur_poi).abs() >= 128 {
                    continue;
                }
                if p.poi < cur_poi {
                    past.push((p.poi, p.doi, p.temporal_id));
                } else if p.poi > cur_poi {
                    future.push((p.poi, p.doi, p.temporal_id));
                }
            }
        }
    }

    /* Past: descending POI (closest past first) */
    past.sort_by(|a, b| b.0.cmp(&a.0));
    /* Future: ascending POI (closest future first) */
    future.sort_by(|a, b| a.0.cmp(&b.0));

    /* RPL0: closest past first, then future refs so DPB retains them per 9.2.4 */
    for &(poi, doi, _) in &past {
        if rpl0.num_ref_pic >= max_r {
            break;
        }
        let idx = rpl0.num_ref_pic;
        rpl0.ref_doi[idx] = doi;
        rpl0.ref_poi[idx] = poi;
        rpl0.num_ref_pic += 1;
    }
    for &(poi, doi, _) in &future {
        if rpl0.num_ref_pic >= cap {
            break;
        }
        if !rpl_contains_doi(&rpl0, doi) {
            let idx = rpl0.num_ref_pic;
            rpl0.ref_doi[idx] = doi;
            rpl0.ref_poi[idx] = poi;
            rpl0.num_ref_pic += 1;
        }
    }

    /* RPL1: closest future first, then closest past */
    for &(poi, doi, _) in &future {
        if rpl1.num_ref_pic >= max_r {
            break;
        }
        let idx = rpl1.num_ref_pic;
        rpl1.ref_doi[idx] = doi;
        rpl1.ref_poi[idx] = poi;
        rpl1.num_ref_pic += 1;
    }
    for &(poi, doi, _) in &past {
        if rpl1.num_ref_pic >= max_r {
            break;
        }
        if !rpl_contains_doi(&rpl1, doi) {
            let idx = rpl1.num_ref_pic;
            rpl1.ref_doi[idx] = doi;
            rpl1.ref_poi[idx] = poi;
            rpl1.num_ref_pic += 1;
        }
    }

    /* Keep low-temporal-id past anchors alive in DPB */
    for &(poi, doi, tid) in &past {
        if rpl0.num_ref_pic >= cap {
            break;
        }
        if tid <= 1 && !rpl_contains_doi(&rpl0, doi) {
            let idx = rpl0.num_ref_pic;
            rpl0.ref_doi[idx] = doi;
            rpl0.ref_poi[idx] = poi;
            rpl0.num_ref_pic += 1;
        }
    }

    finalize_rpl_deltas(&mut rpl0, cur_doi);
    finalize_rpl_deltas(&mut rpl1, cur_doi);
    (rpl0, rpl1)
}

fn dpb_find_slot_by_doi(dpb: &Dpb, target_doi: i32) -> Option<usize> {
    for i in 0..dpb.max_dpb_size {
        if let Some(ref p) = dpb.slots[i] {
            if p.in_use && p.doi == target_doi {
                return Some(i);
            }
        }
    }
    None
}

/// Normative Sections 9.2.2 (DOI wrap), 9.2.4 (DPB mark/remove), and 9.2.5 (build RPL0/1).
pub fn dpb_update_before_pic(dpb: &mut Dpb, ph: &Avs3PicHdr) {
    /* Section 9.2.2: Track DOI wrap cycle */
    let doi_mod = ph.decode_order_index as i32;
    if doi_mod < dpb.doi_prev {
        dpb.doi_cycle_cnt += 1;
    }
    dpb.doi_prev = doi_mod;

    dpb.num_ref_list = [0; 2];
    dpb.num_ref_active = [0; 2];
    dpb.ref_list = [[None; AVS3_MAX_REFS]; 2];

    /* Section 9.2.3: Resolve RefPicDoiList[0/1] from ph.rpl */
    let num_lists = match ph.pic_type {
        PicType::I => 0,
        PicType::P => 1,
        PicType::B => 2,
    };

    let mut ref_dois = [[0i32; AVS3_MAX_REFS]; 2];
    let mut ref_cnt = [0usize; 2];

    for l in 0..num_lists {
        let mut doi_base = ph.doi;
        let n = ph.rpl[l].num_ref_pic.min(AVS3_MAX_REFS);
        ref_cnt[l] = n;
        for j in 0..n {
            let r_doi = doi_base - ph.rpl[l].delta_doi[j];
            ref_dois[l][j] = r_doi;
            doi_base = r_doi;
        }
    }

    /* Section 9.2.4: Mark pictures not in RPL0 or RPL1 as unreferenced;
     * remove pictures that are both unreferenced and already output. */
    for i in 0..dpb.max_dpb_size {
        if let Some(ref mut p) = dpb.slots[i] {
            if !p.in_use {
                continue;
            }
            let mut in_rpl = false;
            'outer: for l in 0..num_lists {
                for j in 0..ref_cnt[l] {
                    if ref_dois[l][j] == p.doi {
                        in_rpl = true;
                        break 'outer;
                    }
                }
            }
            if !in_rpl {
                p.is_referenced = false;
            }
            if !p.is_referenced && p.is_output {
                p.in_use = false;
                if dpb.num_pics > 0 {
                    dpb.num_pics -= 1;
                }
            }
        }
    }

    /* Section 9.2.5: Populate dpb.ref_list[0/1] with safe slot indices */
    for l in 0..num_lists {
        dpb.num_ref_list[l] = ref_cnt[l];
        for j in 0..ref_cnt[l] {
            dpb.ref_list[l][j] = dpb_find_slot_by_doi(dpb, ref_dois[l][j]);
        }
        dpb.num_ref_active[l] = ph.num_ref_active[l];
    }
}

/// Insert newly reconstructed picture back into its DPB slot (Section 9.2.1).
pub fn dpb_insert_pic(dpb: &mut Dpb, slot_idx: usize, mut pic: Avs3Pic, ph: &Avs3PicHdr) {
    pic.doi = ph.doi;
    pic.doi_mod = ph.decode_order_index as i32;
    pic.poi = ph.poi;
    pic.temporal_id = ph.temporal_id;
    pic.pic_type = ph.pic_type;
    pic.qp = ph.picture_qp as i32;
    pic.is_referenced = true;
    pic.is_output = false;
    pic.in_use = true;

    for l in 0..2 {
        pic.num_ref_active[l] = dpb.num_ref_active[l];
        for j in 0..AVS3_MAX_REFS {
            if j < dpb.num_ref_list[l] {
                pic.ref_poi[l][j] = dpb.ref_pic(l, j).map_or(0, |r| r.poi);
            } else {
                pic.ref_poi[l][j] = 0;
            }
        }
    }

    dpb.slots[slot_idx] = Some(pic);
    dpb.num_pics += 1;
}

/// Pop next output-order picture per Section 9.2.6.
/// Eligible when `poi <= max_output_poi` (where `max_output_poi = cur_doi - output_reorder_delay`),
/// or any un-output picture when `force_all == true`.
pub fn dpb_pop_output(dpb: &mut Dpb, max_output_poi: i32, force_all: bool) -> Option<&Avs3Pic> {
    let mut best_idx: Option<usize> = None;
    let mut best_poi: i32 = i32::MAX;

    for i in 0..dpb.max_dpb_size {
        if let Some(ref p) = dpb.slots[i] {
            if !p.in_use || p.is_output {
                continue;
            }
            if force_all || p.poi <= max_output_poi {
                if best_idx.is_none() || p.poi < best_poi {
                    best_idx = Some(i);
                    best_poi = p.poi;
                }
            }
        }
    }

    if let Some(idx) = best_idx {
        if let Some(ref mut p) = dpb.slots[idx] {
            p.is_output = true;
        }
        return dpb.slots[idx].as_ref();
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hls::{pic_hdr_init, sqh_init};
    use crate::types::Avs3Cfg;

    #[test]
    fn test_dpb_ldp_lifecycle_and_output() {
        let mut cfg = Avs3Cfg::default();
        cfg.width = 128;
        cfg.height = 128;
        cfg.intra_period = 8;
        cfg.low_delay = true;
        let sqh = sqh_init(&cfg).unwrap();
        let mut dpb = dpb_init(4);

        for doi in 0..5 {
            let pt = if doi == 0 { PicType::I } else { PicType::P };
            let mut ph = pic_hdr_init(&sqh, &cfg, pt, doi, doi, 32);
            if pt == PicType::P {
                ph.rpl[0] = dpb_build_rpl_ldp(&dpb, doi, doi, 2);
                ph.num_ref_active[0] = ph.rpl[0].num_ref_pic.min(2);
            }
            dpb_update_before_pic(&mut dpb, &ph);
            if doi >= 2 {
                assert_eq!(dpb.num_ref_list[0], 2);
                assert_eq!(dpb.ref_pic(0, 0).unwrap().poi, doi - 1);
                assert_eq!(dpb.ref_pic(0, 1).unwrap().poi, doi - 2);
            }
            let (slot, pic) = dpb_take_free_slot(&mut dpb, &sqh).unwrap();
            dpb_insert_pic(&mut dpb, slot, pic, &ph);
            let out = dpb_pop_output(&mut dpb, doi, false).unwrap();
            assert_eq!(out.poi, doi);
            assert!(dpb_pop_output(&mut dpb, doi, false).is_none());
        }
    }
}
