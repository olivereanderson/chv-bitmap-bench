use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use rand::{Rng, SeedableRng};

use chv_bitmap_bench::{
    MemoryRangeTable, bitmap_to_memory_table_avx512, bitmap_to_memory_table_opt2,
    bitmap_to_memory_table_opt3, bitmap_to_memory_table_opt4,
};

/// Outputs a vector where `bits` are set according to the uniform random distribution.
///
/// WARNING: Only use this when `bits` is a lot less than `size * 64`, otherwise it may run
/// for a very long time.
fn random_bits_vector(size: usize, bits: usize) -> Vec<u64> {
    let mut vec = vec![0; size];
    let mut rng = rand::rngs::SmallRng::seed_from_u64(12345);

    let mut bits_set = 0;

    while bits_set < bits {
        let pos = rng.random_range(0..vec.len());
        let prev = vec[pos];
        let mask = 1 << rng.random_range(0..64);
        let not_already_set = (prev & mask) == 0;
        vec[pos] |= mask;
        bits_set += usize::from(not_already_set);
    }

    vec
}

#[derive(Copy, Clone, Debug)]
struct ClusterParameters {
    /// The number of `u64` entries in a given cluster.
    cluster_len: usize,
    /// The ratio of bits within a cluster to flip (set to 0).
    flip_rate: Option<f64>,
}

/// Constructs a vector where the set bits are clustered together.
///
/// The number of bits set in the final vector is approximately `bits - bits*flip_rate`
///
/// The positions of bits that are flipped (set to zero) within each cluster are randomly generated with a
/// uniform distribution.
///
///
/// WARNING: We recommend setting `bits` a lot less than `size * 64` as this may take very long to complete otherwise.
fn random_bit_clusters_vector(
    size: usize,
    bits: usize,
    ClusterParameters {
        cluster_len,
        flip_rate,
    }: ClusterParameters,
) -> Vec<u64> {
    let mut vec = vec![0; size];
    let mut rng = rand::rngs::SmallRng::seed_from_u64(12345);

    let partition_size: usize = match cluster_len {
        0..=256 => 1024,
        257..=1024 => 8092,
        _ => cluster_len,
    };

    let num_partitions = size / partition_size;

    let max_clusters_per_partition = partition_size / cluster_len;

    let mut cluster_per_partition = vec![0; num_partitions];

    let num_clusters = bits / (cluster_len * u64::BITS as usize);

    let mut cluster_cnt = 0;

    let flips_per_cluster = flip_rate.map(|rate| {
        let num_flips = (cluster_len * (u64::BITS as usize)) as f64 * rate;
        if num_flips.is_normal() {
            num_flips.floor() as usize
        } else {
            0
        }
    });

    while cluster_cnt < num_clusters {
        let partition = rng.random_range(0..num_partitions);

        let clusters_in_partition = cluster_per_partition[partition];

        if clusters_in_partition == max_clusters_per_partition {
            continue;
        }

        let offset = (partition * partition_size) + (clusters_in_partition * cluster_len);

        let entries = &mut vec[offset..(offset + cluster_len)];

        for entry in &mut *entries {
            *entry = u64::MAX;
        }

        if let Some(flips) = flips_per_cluster {
            let mut flip_cnt = 0;
            while flip_cnt < flips {
                let entry_pos = rng.random_range(0..entries.len());
                let entry = entries[entry_pos];
                let bit_pos = rng.random_range(0..64);
                let mask = 1 << bit_pos;
                let not_already_flipped = (entry & mask) != 0;
                entries[entry_pos] ^= mask;
                flip_cnt += usize::from(not_already_flipped);
            }
        }
        cluster_cnt += 1;
        cluster_per_partition[partition] += 1;
    }

    vec
}

fn all_bits_vector(size: usize) -> Vec<u64> {
    std::iter::repeat_n(u64::MAX, size).collect()
}

fn criterion_benchmark(c: &mut Criterion) {
    const PAGE_SIZE: usize = 4096;
    const VM_SIZE: usize = 12 /* TiB */ << 40;
    const DIRTY_VECTOR_LENGTH: usize = VM_SIZE / (PAGE_SIZE * 64);
    // const DIRTY_VECTOR_LENGTH: usize = 10_000;
    eprintln!(
        "{} MiB dirty vector for {} TiB VM",
        (DIRTY_VECTOR_LENGTH * 8) >> 20,
        VM_SIZE >> 40
    );
    for (vec1, vec2, data_set) in [
        0,  // The empty bitmap.
        1,  // An almost empty bitmap
        10, // Probably more realistic
        50, // Also more realistic
        100,
    ]
    .into_iter()
    .map(|dirty_permille| {
        let dirty_bits = (DIRTY_VECTOR_LENGTH * (u64::BITS as usize) * dirty_permille) / 1000;
        let vec1 = black_box(random_bits_vector(DIRTY_VECTOR_LENGTH, dirty_bits));
        let vec2 = black_box(random_bits_vector(DIRTY_VECTOR_LENGTH, dirty_bits));
        let data_set = format!("uniformly random with dirty permille: {dirty_permille}");
        (vec1, vec2, data_set)
    })
    .chain(
        [5, 10, 50, 100]
            .into_iter()
            .flat_map(|permille| {
                std::iter::repeat(permille).zip([
                    ClusterParameters {
                        cluster_len: 8,
                        flip_rate: Some(0.1),
                    },
                    ClusterParameters {
                        cluster_len: 128,
                        flip_rate: Some(0.1),
                    },
                    ClusterParameters {
                        cluster_len: 1024,
                        flip_rate: Some(0.1),
                    },
                    ClusterParameters {
                        cluster_len: 1 << 14,
                        flip_rate: Some(0.1),
                    },
                    // 0.5 Skip and Flip rates
                    ClusterParameters {
                        cluster_len: 8,
                        flip_rate: Some(0.5),
                    },
                    ClusterParameters {
                        cluster_len: 128,
                        flip_rate: Some(0.5),
                    },
                    ClusterParameters {
                        cluster_len: 1024,
                        flip_rate: Some(0.5),
                    },
                    ClusterParameters {
                        cluster_len: 1 << 14,
                        flip_rate: Some(0.5),
                    },
                    ClusterParameters {
                        cluster_len: 128,
                        flip_rate: None
                    },
                    ClusterParameters {
                        cluster_len: 1 << 14,
                        flip_rate: None
                    },
                    
                ])
            })
            .map(|(dirty_permille, cluster_params)| {
                let dirty_bits =
                    (DIRTY_VECTOR_LENGTH * (u64::BITS as usize) * dirty_permille) / 1000;
                let vec1 = black_box(random_bit_clusters_vector(
                    DIRTY_VECTOR_LENGTH,
                    dirty_bits,
                    cluster_params,
                ));
                let vec2 = black_box(random_bit_clusters_vector(
                    DIRTY_VECTOR_LENGTH,
                    dirty_bits,
                    cluster_params,
                ));
                let data_set = format!(
                    "clusters dirty permille: {dirty_permille}, cluster_len: {}, flip % per cluster: {}",
                    cluster_params.cluster_len,
                    cluster_params.flip_rate.map(|rate| rate * 100.0).unwrap_or(0.0)
                );
                (vec1, vec2, data_set)
            }),
    ).chain(std::iter::once_with(|| {
        let all_bits = all_bits_vector(DIRTY_VECTOR_LENGTH);
        (all_bits.clone(), all_bits, "all bits dirty".to_owned())
    }))

{
        c.bench_function(&format!("dirty_log {data_set} (optimized)"), |b| {
            b.iter(|| black_box(bitmap_to_memory_table_opt2(&vec1, &vec2)))
        });
        c.bench_function(&format!("dirty_log {data_set} (optimized more)"), |b| {
            b.iter(|| black_box(bitmap_to_memory_table_opt3(&vec1, &vec2)))
        });
        c.bench_function(&format!("dirty_log {data_set} (avx512 hybrid)"), |b| {
            b.iter(|| black_box(unsafe { bitmap_to_memory_table_opt4(&vec1, &vec2) }))
        });
        c.bench_function(&format!("dirty_log {data_set} (async optimized)"), |b| {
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
        });
        c.bench_function(
            &format!("dirty_log dirty permille: {data_set} (async optimized more)"),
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
        c.bench_function(
            &format!("dirty_log {data_set} (async avx512 hybrid)"),
            |b| {
                b.iter(|| {
                    black_box(unsafe {
                        bitmap_to_memory_table_avx512(&vec1, &vec2, 0, 4096, |r| {
                            black_box(r);
                        })
                    })
                })
            },
        );
    }
}

criterion_group!(
    name = benches;
    config = Criterion::default().sample_size(10);
    targets = criterion_benchmark
);

criterion_main!(benches);
