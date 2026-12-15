//! OnlineStatistics over 1M values and PerColumnOnlineStatistics over
//! 10k x 100 batches.

mod common;

use common::{Profile, Rng, numeric_frame};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use featrs::prelude::*;
use std::hint::black_box;

fn online_stats(c: &mut Criterion) {
    let profile = Profile::from_env();
    let n = profile.rows(1_000_000);
    let mut rng = Rng::new(0x0511_E5A7);
    let values: Vec<f64> = (0..n).map(|_| rng.normal()).collect();

    let rows = profile.rows(10_000);
    let frame = numeric_frame(rows, 100);

    let mut group = c.benchmark_group("online_stats");
    group.bench_function(BenchmarkId::new("extend", n), |b| {
        b.iter(|| {
            let mut stats = OnlineStatistics::new();
            stats.extend(black_box(&values));
            black_box(stats.population_variance())
        })
    });
    group.bench_function(
        BenchmarkId::new("add_dataframe", format!("{rows}x100")),
        |b| {
            b.iter(|| {
                let mut stats = PerColumnOnlineStatistics::new();
                stats
                    .add_dataframe(black_box(&frame))
                    .expect("numeric frame has Float64 columns");
                black_box(stats)
            })
        },
    );
    group.finish();
}

criterion_group!(benches, online_stats);
criterion_main!(benches);
