use itertools::Itertools;

use crate::bit_positions::BitposIteratorExt;

mod bit_positions;

#[repr(C)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemoryRange {
    pub gpa: u64,
    pub length: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemoryRangeTable {
    data: Vec<MemoryRange>,
}

impl MemoryRangeTable {
    pub fn from_bitmap(bitmap: Vec<u64>, start_addr: u64, page_size: u64) -> Self {
        let mut table = MemoryRangeTable::default();
        let mut entry: Option<MemoryRange> = None;
        for (i, block) in bitmap.iter().enumerate() {
            for j in 0..64 {
                let is_page_dirty = ((block >> j) & 1u64) != 0u64;
                let page_offset = ((i * 64) + j) as u64 * page_size;
                if is_page_dirty {
                    if let Some(entry) = &mut entry {
                        entry.length += page_size;
                    } else {
                        entry = Some(MemoryRange {
                            gpa: start_addr + page_offset,
                            length: page_size,
                        });
                    }
                } else if let Some(entry) = entry.take() {
                    table.push(entry);
                }
            }
        }
        if let Some(entry) = entry.take() {
            table.push(entry);
        }

        table
    }

    /// Turn an iterator over the dirty bitmap into an iterator of dirty ranges.
    pub fn dirty_range_iter(
        bitmap: impl IntoIterator<Item = u64>,
        start_addr: u64,
        page_size: u64,
    ) -> impl Iterator<Item = MemoryRange> {
        Self::_dirty_range_iter(
            bitmap.into_iter(),
            |iter| iter.bit_positions(),
            start_addr,
            page_size,
        )
    }

    pub fn dirty_range_iter_alt(
        bitmap: impl IntoIterator<Item = u64>,
        start_addr: u64,
        page_size: u64,
    ) -> impl Iterator<Item = MemoryRange> {
        Self::_dirty_range_iter(
            bitmap.into_iter(),
            |iter| bit_ops::BitposIteratorExt::bit_positions(iter).map(|pos| pos as u64),
            start_addr,
            page_size,
        )
    }

    fn _dirty_range_iter<BI, F, PI>(
        bitmap_iter: BI,
        ext: F,
        start_addr: u64,
        page_size: u64,
    ) -> impl Iterator<Item = MemoryRange>
    where
        F: Fn(BI) -> PI,
        PI: Iterator<Item = u64>,
    {
        ext(bitmap_iter)
            // Turn them into single-element ranges for coalesce.
            .map(|b| b..(b + 1))
            // Merge adjacent ranges.
            .coalesce(|prev, curr| {
                if prev.end == curr.start {
                    Ok(prev.start..curr.end)
                } else {
                    Err((prev, curr))
                }
            })
            .map(move |r| MemoryRange {
                gpa: start_addr + r.start * page_size,
                length: (r.end - r.start) * page_size,
            })
    }

    /// Create the table from an iterator over the dirty bitmap.
    pub fn from_bitmap_iter(
        bitmap_iter: impl IntoIterator<Item = u64>,
        start_addr: u64,
        page_size: u64,
    ) -> Self {
        MemoryRangeTable {
            data: Self::dirty_range_iter(bitmap_iter, start_addr, page_size).collect(),
        }
    }

    pub fn push(&mut self, range: MemoryRange) {
        self.data.push(range)
    }
}

pub fn bitmap_to_memory_table(bitmap1: &[u64], bitmap2: &[u64]) -> MemoryRangeTable {
    assert_eq!(bitmap1.len(), bitmap2.len());

    let dirty_bitmap: Vec<u64> = bitmap1
        .iter()
        .zip(bitmap2.iter())
        .map(|(x, y)| x | y)
        .collect();

    MemoryRangeTable::from_bitmap(dirty_bitmap, 0, 4096)
}

pub fn bitmap_to_memory_table_opt2(bitmap1: &[u64], bitmap2: &[u64]) -> MemoryRangeTable {
    assert_eq!(bitmap1.len(), bitmap2.len());

    let dirty_bitmap_iter = bitmap1.iter().zip(bitmap2.iter()).map(|(x, y)| x | y);

    MemoryRangeTable::from_bitmap_iter(dirty_bitmap_iter, 0, 4096)
}

pub fn bitmap_to_memory_table_opt3(bitmap1: &[u64], bitmap2: &[u64]) -> MemoryRangeTable {
    assert_eq!(bitmap1.len(), bitmap2.len());

    let dirty_bitmap_iter = bitmap1.iter().zip(bitmap2.iter()).map(|(x, y)| x | y);

    MemoryRangeTable {
        data: MemoryRangeTable::dirty_range_iter_alt(dirty_bitmap_iter, 0, 4096).collect(),
    }
}

#[target_feature(enable = "avx512f")]
#[target_feature(enable = "avx512bw")]
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw"
))]
pub fn bitmap_to_memory_table_opt4(bitmap1: &[u64], bitmap2: &[u64]) -> MemoryRangeTable {
    let mut v = Vec::new();
    bitmap_to_memory_table_avx512(bitmap1, bitmap2, 0, 4096, |item| v.push(item));
    MemoryRangeTable { data: v }
}

#[target_feature(enable = "avx512f")]
#[target_feature(enable = "avx512bw")]
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw"
))]
pub fn bitmap_to_memory_table_avx512(
    bitmap1: &[u64],
    bitmap2: &[u64],
    start_addr: u64,
    page_size: u64,
    mut callback: impl FnMut(MemoryRange),
) {
    use cmov::Cmov;
    use core::arch::x86_64::{
        __m512i, __mmask8, _mm512_add_epi64, _mm512_and_epi64, _mm512_andnot_epi64,
        _mm512_cmpneq_epi64_mask, _mm512_loadu_epi64, _mm512_mask_compressstoreu_epi64,
        _mm512_or_epi64, _mm512_permutex2var_epi64, _mm512_set_epi64, _mm512_set1_epi64,
        _mm512_setzero_epi32, _mm512_slli_epi64, _mm512_srli_epi64,
    };
    // bitmaps should have the same length
    assert_eq!(bitmap1.len(), bitmap2.len());
    let len = bitmap1.len();
    // page size should be a power of two
    let page_size_log = page_size.ilog2();
    assert_eq!(1 << page_size_log, page_size);

    assert!(start_addr + (len as u64) * 64 * page_size < u64::try_from(i64::MAX).unwrap());
    let len = bitmap1.len();

    let lo_edges_mask: __m512i = { _mm512_set1_epi64(1) };
    let all_bits = _mm512_set1_epi64(!(0i64));

    let hi_edges_idx: __m512i = _mm512_set_epi64(6, 5, 4, 3, 2, 1, 0, 8 + 7);
    let zeros = _mm512_setzero_epi32();

    let mut b1_ptr: *const i64 = bitmap1.as_ptr().cast();
    let mut b2_ptr: *const i64 = bitmap2.as_ptr().cast();

    let mut zp = zeros;
    let mut z: __m512i;

    let load_from_ptrs = |ptr0: &mut *const i64, ptr1: &mut *const i64| {
        let u = unsafe { _mm512_loadu_epi64(*ptr0) };
        let v = unsafe { _mm512_loadu_epi64(*ptr1) };
        *ptr0 = unsafe { ptr0.add(8) };
        *ptr1 = unsafe { ptr1.add(8) };
        _mm512_or_epi64(u, v)
    };

    let mut load_next = || {
        let u = unsafe { _mm512_loadu_epi64(b1_ptr) };
        let v = unsafe { _mm512_loadu_epi64(b2_ptr) };
        b1_ptr = unsafe { b1_ptr.add(8) };
        b2_ptr = unsafe { b2_ptr.add(8) };
        _mm512_or_epi64(u, v)
    };

    let masks = |q: __m512i, qp: __m512i| -> (__m512i, __mmask8) {
        let oe: __m512i = { _mm512_srli_epi64(_mm512_permutex2var_epi64(q, hi_edges_idx, qp), 63) };
        let not_q: __m512i = _mm512_andnot_epi64(q, all_bits);

        let not_q_sl_1 = _mm512_slli_epi64(not_q, 1);

        let not_q_sr_1 = _mm512_srli_epi64(not_q, 1);
        let b = _mm512_or_epi64(
            _mm512_and_epi64(not_q_sl_1, q),
            _mm512_and_epi64(_mm512_andnot_epi64(oe, q), lo_edges_mask),
        );
        let e1 = _mm512_and_epi64(q, not_q_sr_1);
        let e3 = _mm512_slli_epi64(e1, 1);

        let e = _mm512_or_epi64(e3, _mm512_and_epi64(not_q, oe));

        let indices_masks = _mm512_or_epi64(b, e);

        let k = _mm512_cmpneq_epi64_mask(indices_masks, zeros);
        (indices_masks, k)
    };

    let num_iters = len / 8;
    let rem = len % 8;

    let mut offsets = _mm512_set_epi64(
        64 * 7,
        64 * 6,
        64 * 5,
        64 * 4,
        64 * 3,
        64 * 2,
        64 * 1,
        64 * 0,
    );

    let offsets_inc = _mm512_set1_epi64(512);

    let mut offset_queue = [0i64; 64];
    let mut offset_queue_ptr = offset_queue.as_mut_ptr();
    let mut queue = [0i64; 64];
    let mut queue_ptr = queue.as_mut_ptr();
    let mut queue_len = 0;
    // let mut memory_ranges = Vec::new();
    for _ in 0..num_iters {
        use std::arch::x86_64::_mm512_maskz_compress_epi64;

        z = load_next();
        let (positions, k) = masks(z, zp);
        let positions = _mm512_maskz_compress_epi64(k, positions);
        let active_offsets = _mm512_maskz_compress_epi64(k, offsets);
        zp = z;
        let num_hits = k.count_ones() as usize;
        unsafe {
            use std::arch::x86_64::_mm512_storeu_epi64;

            _mm512_storeu_epi64(queue_ptr, positions);
            _mm512_storeu_epi64(offset_queue_ptr, active_offsets);
            queue_ptr = queue_ptr.add(num_hits as usize);
            offset_queue_ptr = offset_queue_ptr.add(num_hits as usize);
        }
        offsets = _mm512_add_epi64(offsets, offsets_inc);
        queue_len += num_hits;
        if queue_len >= 32 {
            let mut next = 1usize;
            let mut elt = queue[0] as u64;
            let mut offset = offset_queue[0] as u64;
            unsafe {
                // SAFETY: queue_len can be at most 40, but the queue itself has 64 elements
                *queue.get_unchecked_mut(queue_len) = 0;
            }
            while next < queue_len {
                let b = elt.next_bit_pos_unchecked() + offset;
                let v = unsafe { *queue.get_unchecked(next) } as u64;
                let off = unsafe { *offset_queue.get_unchecked(next) } as u64;
                let cond = (elt == 0) as u8;
                elt.cmovnz(&v, cond);
                offset.cmovnz(&off, cond);
                next += cond as usize;

                let e = elt.next_bit_pos_unchecked() + offset;
                let v = unsafe { *queue.get_unchecked(next) } as u64;
                let off = unsafe { *offset_queue.get_unchecked(next) } as u64;
                let cond = (elt == 0) as u8;
                elt.cmovnz(&v, cond);
                offset.cmovnz(&off, cond);
                next += cond as usize;

                let length = (e - b) << page_size_log;
                let gpa = (b << page_size_log) + start_addr;
                callback(MemoryRange { gpa, length });
            }
            queue[0] = elt as i64;
            offset_queue[0] = offset as i64;
            let elt_not_zero = elt != 0;
            queue_len = elt_not_zero as usize;
            queue_ptr = unsafe { queue.as_mut_ptr().add(queue_len) };
            offset_queue_ptr = unsafe { offset_queue.as_mut_ptr().add(queue_len) };
        }
    }
    let mut remaining_1_padded = [0u64; 16];
    let mut remaining_2_padded = [0u64; 16];
    let remaining_offset = len - rem;

    for (u, r) in bitmap1[remaining_offset..]
        .iter()
        .zip(remaining_1_padded.iter_mut())
    {
        *r = *u;
    }
    for (u, r) in bitmap2[remaining_offset..]
        .iter()
        .zip(remaining_2_padded.iter_mut())
    {
        *r = *u;
    }

    let mut r1_ptr = remaining_1_padded.as_ptr().cast();
    let mut r2_ptr = remaining_2_padded.as_ptr().cast();

    z = load_from_ptrs(&mut r1_ptr, &mut r2_ptr);

    let (positions, k) = masks(z, zp);

    let num_hits = k.count_ones() as usize;

    zp = z;
    unsafe {
        _mm512_mask_compressstoreu_epi64(queue_ptr, k, positions);
        _mm512_mask_compressstoreu_epi64(offset_queue_ptr, k, offsets);
        queue_ptr = queue_ptr.add(num_hits as usize);
        offset_queue_ptr = offset_queue_ptr.add(num_hits as usize);
    }

    offsets = _mm512_add_epi64(offsets, offsets_inc);
    queue_len += num_hits;

    z = load_from_ptrs(&mut r1_ptr, &mut r2_ptr);
    let (positions, k) = masks(z, zp);
    let num_hits = k.count_ones() as usize;
    unsafe {
        _mm512_mask_compressstoreu_epi64(queue_ptr, k, positions);
        _mm512_mask_compressstoreu_epi64(offset_queue_ptr, k, offsets);
    }
    queue_len += num_hits;
    {
        let mut next = 1usize;
        let mut elt = queue[0] as u64;

        let mut offset = offset_queue[0] as u64;

        unsafe {
            // SAFETY: queue_len can be at most 40, but the queue itself has 64 elements
            *queue.get_unchecked_mut(queue_len) = 0;
        }
        while next < queue_len {
            let b = elt.next_bit_pos_unchecked() + offset;
            let v = unsafe { *queue.get_unchecked(next) } as u64;
            let off = unsafe { *offset_queue.get_unchecked(next) } as u64;
            let cond = (elt == 0) as u8;
            elt.cmovnz(&v, cond);
            offset.cmovnz(&off, cond);
            next += cond as usize;

            let e = elt.next_bit_pos_unchecked() + offset;
            let v = unsafe { *queue.get_unchecked(next) } as u64;
            let off = unsafe { *offset_queue.get_unchecked(next) } as u64;
            let cond = (elt == 0) as u8;
            elt.cmovnz(&v, cond);
            offset.cmovnz(&off, cond);
            next += cond as usize;

            let length = (e - b) << page_size_log;
            let gpa = (b << page_size_log) + start_addr;
            callback(MemoryRange { gpa, length });
        }

        if elt != 0 {
            let bits_left = elt.count_ones();
            let pairs_left = bits_left / 2;
            for _ in 0..pairs_left {
                let b = elt.next_bit_pos_unchecked() + offset;

                let e = elt.next_bit_pos_unchecked() + offset;

                let length = (e - b) << page_size_log;
                let gpa = (b << page_size_log) + start_addr;
                callback(MemoryRange { gpa, length });
            }
        }
    }
}

trait NextBitPosExt {
    type Output;
    fn next_bit_pos_unchecked(&mut self) -> Self::Output;
}
impl NextBitPosExt for u64 {
    type Output = Self;
    fn next_bit_pos_unchecked(&mut self) -> Self::Output {
        let idx = self.trailing_zeros() as u64;
        let lsb = *self & self.wrapping_neg();
        *self ^= lsb;
        idx
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::{collection::vec, prop_assert_eq, proptest};

    proptest! {
        #[test]
        fn bitmap_functions_are_identical(
            bitmap1 in vec(0u64..u64::MAX, 0..100),
            bitmap2 in vec(0u64..u64::MAX, 0..100)
        ) {
            // Ensure both bitmaps have the same length
            let len = bitmap1.len().min(bitmap2.len());
            let bitmap1 = &bitmap1[..len];
            let bitmap2 = &bitmap2[..len];

            let result1 = bitmap_to_memory_table(bitmap1, bitmap2);
            let result2 = bitmap_to_memory_table_opt2(bitmap1, bitmap2);
            let result3 = bitmap_to_memory_table_opt3(bitmap1, bitmap2);
            // TODO: Conditional compilation or runtime feature detection
            let result4 = unsafe {bitmap_to_memory_table_opt4(bitmap1, bitmap2)};
            prop_assert_eq!(result1, result2.clone());
            prop_assert_eq!(result2, result3.clone());
            prop_assert_eq!(result3, result4);
        }
    }
}
