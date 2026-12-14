//! Measure ANOVA scoring across different class counts.

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use featrs::feature_selection::select_kbest::{FClassif, ScoreFunction};
use polars::prelude::*;
use std::hint::black_box;

fn f_classif(c: &mut Criterion) {
    let rows = 10_000;
    let features = DataFrame::new(
        rows,
        vec![Column::from(Series::new(
            "feature".into(),
            (0..rows).map(|i| (i % 97) as f64).collect::<Vec<_>>(),
        ))],
    )
    .unwrap();
    let mut group = c.benchmark_group("f_classif");
    for classes in [2, 100] {
        let target = Column::from(Series::new(
            "target".into(),
            (0..rows).map(|i| (i % classes) as f64).collect::<Vec<_>>(),
        ));
        group.bench_with_input(
            BenchmarkId::from_parameter(classes),
            &target,
            |b, target| {
                b.iter(|| {
                    FClassif
                        .score(black_box(&features), black_box(target))
                        .unwrap()
                })
            },
        );
    }
    group.finish();
}

criterion_group!(benches, f_classif);
criterion_main!(benches);
