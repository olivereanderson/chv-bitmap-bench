use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use rand::{Rng, SeedableRng};

use chv_bitmap_bench::{
    MemoryRangeTable, bitmap_to_memory_table_avx512, bitmap_to_memory_table_opt2,
    bitmap_to_memory_table_opt3, bitmap_to_memory_table_opt4,
};

fn random_bits_vector(size: usize, bits: usize) -> Vec<u64> {
    let mut vec = vec![0; size];
    let mut rng = rand::rngs::SmallRng::seed_from_u64(12345);

    for _ in 0..bits {
        let pos = rng.random_range(0..vec.len());
        vec[pos] |= 1 << (rng.random_range(0..64));
    }

    vec
}

fn criterion_benchmark(c: &mut Criterion) {
    const PAGE_SIZE: usize = 4096;
    const VM_SIZE: usize = 12 /* TiB */ << 40;
    const DIRTY_VECTOR_LENGTH: usize = VM_SIZE / (PAGE_SIZE * 64);

    eprintln!(
        "{} MiB dirty vector for {} TiB VM",
        (DIRTY_VECTOR_LENGTH * 8) >> 20,
        VM_SIZE >> 40
    );

    for dirty_permille in [
        0,  // The empty bitmap.
        1,  // An almost empty bitmap
        10, // Probably more realistic values
        50,
    ] {
        let dirty_bits = (DIRTY_VECTOR_LENGTH * (u64::BITS as usize) * dirty_permille) / 1000;

        let vec1 = black_box(random_bits_vector(DIRTY_VECTOR_LENGTH, dirty_bits));
        let vec2 = black_box(random_bits_vector(DIRTY_VECTOR_LENGTH, dirty_bits));

        c.bench_function(
            &format!("dirty_log dirty permille: {dirty_permille} (optimized 1)"),
            |b| b.iter(|| black_box(bitmap_to_memory_table_opt2(&vec1, &vec2))),
        );
        c.bench_function(
            &format!("dirty_log dirty permille: {dirty_permille} (optimized 2)"),
            |b| b.iter(|| black_box(bitmap_to_memory_table_opt3(&vec1, &vec2))),
        );
        // TODO: Conditional compilation or runtime feature detection
        c.bench_function(
            &format!("dirty_log dirty permille: {dirty_permille} (optimized 3)"),
            |b| b.iter(|| black_box(unsafe { bitmap_to_memory_table_opt4(&vec1, &vec2) })),
        );
        c.bench_function(
            &format!("dirty_log dirty permille: {dirty_permille} (async 1)"),
            |b| {
                b.iter(|| {
                    MemoryRangeTable::dirty_range_iter(
                        black_box(&vec1)
                            .iter()
                            .zip(black_box(&vec2))
                            .map(|(a, b)| a | b),
                        black_box(0),
                        black_box(4096),
                    )
                    .for_each(|r| {
                        black_box(r);
                    });
                })
            },
        );

        c.bench_function(
            &format!("dirty_log dirty permille: {dirty_permille} (async 2)"),
            |b| {
                b.iter(|| {
                    MemoryRangeTable::dirty_range_iter_alt(
                        black_box(&vec1)
                            .iter()
                            .zip(black_box(&vec2))
                            .map(|(a, b)| a | b),
                        black_box(0),
                        black_box(4096),
                    )
                    .for_each(|r| {
                        black_box(r);
                    });
                })
            },
        );

        // TODO: Hide the start_addr and page_size in an inner function like we do for the others
        c.bench_function(&format!("dirty_log {dirty_permille} (async 3)"), |b| {
            b.iter(|| {
                black_box(unsafe {
                    bitmap_to_memory_table_avx512(&vec1, &vec2, 0, 4096, |r| {
                        black_box(r);
                    })
                })
            })
        });
    }
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
