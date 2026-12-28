//! The counting loops shared by the word and character vectorizers.
//!
//! With the `parallel` feature, a text column that is large enough is read in
//! blocks of consecutive documents on the rayon thread pool. The results and
//! the error reported are those of reading the documents one by one.

use crate::traits::Result;
use polars::prelude::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::hash::Hash;
#[cfg(feature = "parallel")]
use std::{
    hash::BuildHasher,
    sync::atomic::{AtomicUsize, Ordering},
};

/// The least work, in text bytes to read or cells to fill, worth sending to
/// the rayon pool.
#[cfg(feature = "parallel")]
const MIN_PARALLEL_WORK: usize = 64 * 1024;

/// How often a term occurs in the documents read so far.
#[derive(Clone, Copy)]
pub(super) struct TermStats {
    /// The number of documents the term occurs in.
    pub(super) documents: u64,
    pub(super) occurrences: u64,
    /// The last document it occurred in, so that a repeat within a document
    /// is not counted as another document.
    last_row: usize,
}

impl TermStats {
    /// A term seen for the first time, in document `row`.
    pub(super) fn new(row: usize) -> Self {
        Self {
            documents: 1,
            occurrences: 1,
            last_row: row,
        }
    }

    /// Count one more occurrence, in document `row`.
    pub(super) fn add(&mut self, row: usize) {
        self.occurrences += 1;
        if self.last_row != row {
            self.last_row = row;
            self.documents += 1;
        }
    }

    /// Add the counts of other documents.
    pub(super) fn merge(&mut self, other: Self) {
        self.documents += other.documents;
        self.occurrences += other.occurrences;
    }
}

/// How many blocks to read `documents` in, at `per_thread` blocks a thread: one
/// for a short column, one thread or a build without the `parallel` feature.
pub(super) fn block_count(documents: &StringChunked, per_thread: usize) -> usize {
    #[cfg(feature = "parallel")]
    {
        let mut bytes = 0;
        let mut long = documents.iter().flatten().map(|document| {
            bytes += document.len();
            bytes >= MIN_PARALLEL_WORK
        });
        // Asking for the number of threads starts the pool, so ask last.
        if documents.len() > 1 && long.any(|long| long) {
            let threads = rayon::current_num_threads();
            if threads > 1 {
                return (threads * per_thread).min(documents.len());
            }
        }
    }
    let _ = (documents, per_thread);
    1
}

/// Fold every non-null document into a state with `step`, which also gets the
/// document's row. Returns one state for each of the `blocks`, in row order, or
/// the error of the first document that fails.
pub(super) fn fold_documents<S: Send>(
    documents: &StringChunked,
    blocks: usize,
    init: impl Fn() -> S + Sync,
    step: impl Fn(&mut S, usize, &str) -> Result<()> + Sync,
) -> Result<Vec<S>> {
    #[cfg(feature = "parallel")]
    if blocks > 1 {
        let rows = documents.len().div_ceil(blocks);
        // The first block known to fail. Later blocks cannot change the result
        // any more, so they stop early.
        let failed = AtomicUsize::new(usize::MAX);
        let fold_block = |block: usize| {
            let mut state = init();
            let start = block * rows;
            let documents = documents.slice(start as i64, rows);
            for (row, document) in documents.iter().enumerate() {
                if failed.load(Ordering::Relaxed) < block {
                    break;
                }
                if let Some(document) = document {
                    step(&mut state, start + row, document).inspect_err(|_| {
                        failed.fetch_min(block, Ordering::Relaxed);
                    })?;
                }
            }
            Ok(state)
        };
        // Finish every block first: collecting into a `Result` directly could
        // report a later document's error than the first.
        let states: Vec<Result<S>> = (0..blocks).into_par_iter().map(fold_block).collect();
        return states.into_iter().collect();
    }
    let _ = blocks;
    let mut state = init();
    for (row, document) in documents.iter().enumerate() {
        if let Some(document) = document {
            step(&mut state, row, document)?;
        }
    }
    Ok(vec![state])
}

/// `f` of every block, on the rayon pool when there are several.
pub(super) fn map_blocks<T: Send, U: Send>(
    blocks: Vec<T>,
    f: impl Fn(T) -> U + Send + Sync,
) -> Vec<U> {
    #[cfg(feature = "parallel")]
    if blocks.len() > 1 {
        return blocks.into_par_iter().map(f).collect();
    }
    blocks.into_iter().map(f).collect()
}

/// Add up the counts of all blocks. Every term ends up in exactly one of the
/// returned maps.
pub(super) fn merge_blocks<K: Hash + Eq + Send>(
    blocks: Vec<PlHashMap<K, TermStats>>,
) -> Vec<PlHashMap<K, TermStats>> {
    #[cfg(feature = "parallel")]
    if blocks.len() > 1 {
        let shares = blocks.len();
        let hasher = PlRandomState::default();
        // Split every block by term, then add up each share on its own.
        let split = map_blocks(blocks, |block| {
            // Shares are close to equal. The margin keeps most from growing.
            let share_len = block.len().div_ceil(shares) * 9 / 8;
            let mut split: Vec<Vec<(K, TermStats)>> =
                (0..shares).map(|_| Vec::with_capacity(share_len)).collect();
            for (term, stats) in block {
                // The maps use the low bits of their own hash.
                let share = (hasher.hash_one(&term) >> 32) as usize % shares;
                split[share].push((term, stats));
            }
            split
        });
        let mut parts: Vec<Vec<Vec<(K, TermStats)>>> = (0..shares).map(|_| Vec::new()).collect();
        for block in split {
            for (part, share) in parts.iter_mut().zip(block) {
                part.push(share);
            }
        }
        return map_blocks(parts, |part| {
            let largest = part.iter().map(Vec::len).max().unwrap_or(0);
            let mut merged = PlHashMap::with_capacity(largest);
            for (term, stats) in part.into_iter().flatten() {
                merged
                    .entry(term)
                    .and_modify(|total: &mut TermStats| total.merge(stats))
                    .or_insert(stats);
            }
            merged
        });
    }
    blocks
}

/// Rank `terms`: most frequent first, in the order of their spelling on ties.
/// Only the first `max_features` are returned.
pub(super) fn rank_terms<K, T: Ord + Send>(
    mut terms: Vec<(K, TermStats)>,
    max_features: Option<usize>,
    spell: impl Fn(K) -> T,
) -> Vec<(T, TermStats)> {
    if let Some(max) = max_features.filter(|&max| max < terms.len()) {
        // Drop the terms too rare to be returned however ties are broken, which
        // leaves few to spell out and to sort.
        let by_frequency =
            |a: &(K, TermStats), b: &(K, TermStats)| b.1.occurrences.cmp(&a.1.occurrences);
        let (_, last, _) = terms.select_nth_unstable_by(max - 1, by_frequency);
        let least = last.1.occurrences;
        terms.retain(|(_, stats)| stats.occurrences >= least);
    }
    let mut ranked: Vec<(T, TermStats)> = terms
        .into_iter()
        .map(|(term, stats)| (spell(term), stats))
        .collect();
    let by_rank = |(a, a_stats): &(T, TermStats), (b, b_stats): &(T, TermStats)| {
        let by_frequency = b_stats.occurrences.cmp(&a_stats.occurrences);
        by_frequency.then_with(|| a.cmp(b))
    };
    // Rayon sorts a short slice on the current thread.
    #[cfg(feature = "parallel")]
    ranked.par_sort_unstable_by(by_rank);
    #[cfg(not(feature = "parallel"))]
    ranked.sort_unstable_by(by_rank);
    ranked.truncate(max_features.unwrap_or(usize::MAX));
    ranked
}

/// The learned terms that occur in a run of consecutive documents.
#[cfg(feature = "parallel")]
struct TermCounts {
    /// Each document's row and where its cells end in `terms` and `counts`.
    rows: Vec<(usize, usize)>,
    /// The vocabulary index of each cell, ascending within a document.
    terms: Vec<u32>,
    counts: Vec<u32>,
    /// The current document's count per vocabulary term; all zero between
    /// documents.
    current: Vec<u32>,
}

/// Each column asks for zeroed memory itself. `vec![column; n]` would copy the
/// first one instead, and so write to every page.
fn zero_columns(n_columns: usize, n_rows: usize) -> Vec<Vec<f64>> {
    (0..n_columns).map(|_| vec![0.0; n_rows]).collect()
}

/// One dense column per learned term, with the number of times each document
/// holds it.
///
/// `visit` calls its last argument with the vocabulary index of every learned
/// term in a document, once per occurrence.
pub(super) fn count_columns(
    documents: &StringChunked,
    n_terms: usize,
    visit: impl Fn(usize, &str, &mut dyn FnMut(u32)) -> Result<()> + Sync,
) -> Result<Vec<Vec<f64>>> {
    let n_rows = documents.len();
    #[cfg(feature = "parallel")]
    if let blocks = block_count(documents, 4)
        && blocks > 1
    {
        let init = || TermCounts {
            rows: Vec::new(),
            terms: Vec::new(),
            counts: Vec::new(),
            current: vec![0; n_terms],
        };
        let blocks = fold_documents(documents, blocks, init, |block, row, document| {
            let start = block.terms.len();
            visit(row, document, &mut |term| {
                let count = &mut block.current[term as usize];
                if *count == 0 {
                    block.terms.push(term);
                }
                *count += 1;
            })?;
            let terms = &mut block.terms[start..];
            terms.sort_unstable();
            let current = &mut block.current;
            let counts = terms
                .iter()
                .map(|&t| std::mem::take(&mut current[t as usize]));
            block.counts.extend(counts);
            block.rows.push((row, block.terms.len()));
            Ok(())
        })?;
        return Ok(fill_columns(&blocks, n_terms, n_rows));
    }
    let mut columns = zero_columns(n_terms, n_rows);
    for (row, document) in documents.iter().enumerate() {
        if let Some(document) = document {
            visit(row, document, &mut |term| {
                columns[term as usize][row] += 1.0
            })?;
        }
    }
    Ok(columns)
}

/// Write the cells of `blocks` into dense columns, a few columns per task.
#[cfg(feature = "parallel")]
fn fill_columns(blocks: &[TermCounts], n_terms: usize, n_rows: usize) -> Vec<Vec<f64>> {
    // Reserve every column on this thread and leave only the writing to the
    // pool. On Windows, freeing tens of thousands of columns that several
    // threads allocated takes time quadratic in their number.
    let mut columns: Vec<Vec<f64>> = (0..n_terms).map(|_| Vec::with_capacity(n_rows)).collect();
    let width = n_terms.div_ceil(rayon::current_num_threads() * 2);
    columns
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(task, columns)| {
            for column in columns.iter_mut() {
                column.resize(n_rows, 0.0);
            }
            let first = task * width;
            for block in blocks {
                let mut start = 0;
                for &(row, end) in &block.rows {
                    let terms = &block.terms[start..end];
                    let skipped = terms.partition_point(|&term| (term as usize) < first);
                    let counts = &block.counts[start + skipped..end];
                    for (&term, &count) in terms[skipped..].iter().zip(counts) {
                        let Some(column) = columns.get_mut(term as usize - first) else {
                            break;
                        };
                        column[row] = f64::from(count);
                    }
                    start = end;
                }
            }
        });
    columns
}
