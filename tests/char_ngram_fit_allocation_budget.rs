//! Regression test for featrs#474: `CharacterNGramVectorizer::fit` must refuse
//! a row that outgrows `max_terms` or `max_term_bytes` **before** it allocates
//! that row's distinct keys, so one document cannot materialize a vocabulary
//! orders of magnitude larger than the budget.
//!
//! A tracking global allocator records how many allocations `fit` performs and
//! how much heap it holds at its peak, which is what the review measured. On
//! the code before the fix, a row of 2,500,000 distinct bigrams performed
//! 2,500,045 allocations and peaked at 274 MiB before rejecting on term
//! 1,000,001, and a row at the 33,554,433-character work-budget boundary
//! inserted all 33,554,432 of its keys and peaked over 3 GiB. With the
//! vocabulary updated in place and both budgets checked before a key is
//! allocated, the same rows stop at the 1,000,001st distinct term.
//!
//! Allocation counters are thread-local, so work on polars/rayon worker
//! threads and the harness's output-capture thread cannot leak into a
//! measurement: only `fit` on the measuring thread is counted. [`MEASURING`]
//! still serialises the measured tests against one another.

use featrs::preprocessing::text::char_ngram_vectorizer::{Analyzer, CharacterNGramVectorizer};
use featrs::traits::{Fit, Transform};
use featrs::util::{DEFAULT_MAX_NGRAM_WORK, DEFAULT_MAX_TERM_BYTES, DEFAULT_MAX_TERMS};
use polars::prelude::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashSet;
use std::sync::{Mutex, MutexGuard};

/// Global allocator that counts allocation requests and tracks live bytes.
struct Tracking;

thread_local! {
    /// Per-thread counters. Const initialisation keeps the first access
    /// allocation-free, which matters inside a global allocator.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static LIVE: Cell<usize> = const { Cell::new(0) };
    static PEAK: Cell<usize> = const { Cell::new(0) };
}

fn record(bytes: usize) {
    ALLOCATIONS.with(|n| n.set(n.get() + 1));
    LIVE.with(|live| {
        let now = live.get() + bytes;
        live.set(now);
        PEAK.with(|peak| {
            if now > peak.get() {
                peak.set(now);
            }
        });
    });
}

unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // Saturating: a value freed here may have been allocated on another
        // thread (and thus charged to that thread's LIVE counter).
        LIVE.with(|live| live.set(live.get().saturating_sub(layout.size())));
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        if !out.is_null() {
            record(new_size);
            LIVE.with(|live| live.set(live.get().saturating_sub(layout.size())));
        }
        out
    }
}

#[global_allocator]
static ALLOCATOR: Tracking = Tracking;

/// Held for a test's whole body so a measurement window never observes another
/// test's allocations.
static MEASURING: Mutex<()> = Mutex::new(());

/// The boundary row below is the longest one the old per-row work check
/// admitted; it must still pass the work budget, which is now its own knob.
const _: () = assert!(DEFAULT_MAX_NGRAM_WORK >= DEFAULT_MAX_TERM_BYTES / 4);

fn measuring() -> MutexGuard<'static, ()> {
    MEASURING
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
}

/// What one `fit` call allocated.
struct Window {
    allocations: usize,
    peak_bytes: usize,
}

/// Run `fit` and report everything it allocated.
fn measure(fit: impl FnOnce()) -> Window {
    let start = LIVE.with(|live| live.get());
    ALLOCATIONS.with(|n| n.set(0));
    PEAK.with(|peak| peak.set(start));
    fit();
    Window {
        allocations: ALLOCATIONS.with(|n| n.get()),
        peak_bytes: PEAK.with(|peak| peak.get()).saturating_sub(start),
    }
}

/// A row of `chars` characters whose consecutive pairs are all distinct, built
/// as an Euler circuit over the complete digraph on `alphabet` symbols: the
/// walk uses every ordered pair at most once, so the row offers exactly
/// `chars - 1` distinct bigrams while holding only `alphabet` distinct
/// characters.
///
/// The circuit is collected from the walk's stack pops, which are the circuit
/// reversed — still a circuit, because the digraph is symmetric.
fn distinct_bigram_row(chars: usize, alphabet: usize) -> String {
    assert!(
        alphabet * alphabet > chars,
        "the alphabet cannot supply {chars} distinct pairs"
    );
    let mut cursor = vec![0usize; alphabet];
    let mut stack = Vec::with_capacity(alphabet + 1);
    let mut row = String::with_capacity(chars * 3);
    stack.push(0);
    let mut produced = 0;
    while produced < chars {
        let node = *stack.last().expect("the stack drains only after the walk");
        if cursor[node] < alphabet {
            let next = cursor[node];
            cursor[node] += 1;
            stack.push(next);
        } else {
            stack.pop();
            row.push(char::from_u32(0x4E00 + node as u32).expect("CJK block is valid"));
            produced += 1;
        }
    }
    row
}

fn one_row(text: &str) -> DataFrame {
    DataFrame::new(1, vec![Column::from(Series::new("text".into(), &[text]))]).expect("frame")
}

/// The generator really does emit distinct pairs, so the rows below have the
/// distinct-key counts their names claim.
#[test]
fn test_distinct_bigram_row_is_distinct() {
    let _guard = measuring();
    let row = distinct_bigram_row(5_000, 101);
    let chars: Vec<char> = row.chars().collect();
    assert_eq!(chars.len(), 5_000);
    let pairs: HashSet<(char, char)> = chars.windows(2).map(|w| (w[0], w[1])).collect();
    assert_eq!(pairs.len(), 4_999);
}

/// The review's first measurement: a row with 2,500,000 distinct bigrams under
/// the default budgets. It must stop at the 1,000,001st distinct term instead
/// of allocating the row's whole key set — 2,500,045 allocations and 274 MiB
/// before the fix.
#[test]
fn test_fit_refuses_row_past_max_terms_before_allocating_its_keys() {
    let _guard = measuring();
    let text = distinct_bigram_row(2_500_001, 8192);
    let df = one_row(&text);
    let mut v = CharacterNGramVectorizer::new()
        .column("text")
        .ngram_range(2, 2);
    let window = measure(|| {
        let err = v
            .fit(df)
            .expect_err("2,500,000 distinct terms is over the budget");
        assert!(
            err.to_string()
                .contains(&format!("generate {} terms", DEFAULT_MAX_TERMS + 1)),
            "{err}"
        );
    });
    assert!(
        window.allocations < DEFAULT_MAX_TERMS + 100,
        "fit allocated {} times for a row that may hold {} keys",
        window.allocations,
        DEFAULT_MAX_TERMS
    );
    assert!(
        window.peak_bytes < DEFAULT_MAX_TERM_BYTES,
        "fit peaked at {} bytes, over the {} byte budget",
        window.peak_bytes,
        DEFAULT_MAX_TERM_BYTES
    );
}

/// The review's second measurement: the longest row the old per-row work check
/// admitted under `(2, 2)` — 33,554,432 bigrams, `2 * 33,554,432` characters of
/// hashing. It must stop at the term budget instead of inserting all 33.5
/// million keys (over 3 GiB before the fix). The row itself is gigabytes of
/// input, so only the allocation count is asserted, not the peak.
#[test]
fn test_fit_refuses_boundary_row_before_allocating_its_keys() {
    let _guard = measuring();
    // The old work budget was `DEFAULT_MAX_TERM_BYTES / size_of::<char>()`
    // characters; this row walks exactly that many.
    let text = distinct_bigram_row(DEFAULT_MAX_TERM_BYTES / 4 / 2 + 1, 8192);
    let df = one_row(&text);
    let mut v = CharacterNGramVectorizer::new()
        .column("text")
        .ngram_range(2, 2);
    let window = measure(|| {
        let err = v
            .fit(df)
            .expect_err("33.5 million distinct terms is over the budget");
        assert!(
            err.to_string()
                .contains(&format!("generate {} terms", DEFAULT_MAX_TERMS + 1)),
            "{err}"
        );
    });
    assert!(
        window.allocations < DEFAULT_MAX_TERMS + 100,
        "fit allocated {} times for a row that may hold {} keys",
        window.allocations,
        DEFAULT_MAX_TERMS
    );
}

/// The review's third measurement: `.max_terms(100)` over a row of 50,000
/// distinct bigrams allocated 50,025 times and 3.69 MiB before rejecting on
/// term 101.
#[test]
fn test_fit_refuses_row_past_a_small_max_terms_before_allocating_its_keys() {
    let _guard = measuring();
    let text = distinct_bigram_row(50_001, 256);
    let df = one_row(&text);
    let mut v = CharacterNGramVectorizer::new()
        .column("text")
        .ngram_range(2, 2)
        .max_terms(100);
    let window = measure(|| {
        let err = v.fit(df).expect_err("50,000 distinct terms is over 100");
        assert!(err.to_string().contains("generate 101 terms"), "{err}");
    });
    assert!(
        window.allocations < 200,
        "fit allocated {} times for a 100-key budget",
        window.allocations
    );
    assert!(
        window.peak_bytes < 2 * 1024 * 1024,
        "fit peaked at {} bytes for a 100-key budget",
        window.peak_bytes
    );
}

/// The review's fourth measurement: 256 private-use unigrams with a 1 KiB byte
/// budget passed the old work check exactly (`256 <= 256`) and peaked at 28,592
/// bytes — 28x the budget — before rejecting key 23. The byte budget is now
/// charged per key, before the key exists.
#[test]
fn test_fit_refuses_row_past_max_term_bytes_without_the_row_map() {
    let _guard = measuring();
    let text: String = (0u32..256)
        .map(|i| char::from_u32(0xE000 + i).expect("private use area"))
        .collect();
    let df = one_row(&text);
    let mut v = CharacterNGramVectorizer::new()
        .column("text")
        .ngram_range(1, 1)
        .max_term_bytes(1024);
    let window = measure(|| {
        let err = v.fit(df).expect_err("256 keys cannot fit in 1 KiB");
        let msg = err.to_string();
        assert!(msg.contains("key payload and hash-map storage"), "{msg}");
        assert!(msg.contains("max_term_bytes budget of 1024"), "{msg}");
    });
    assert!(
        window.allocations < 64,
        "fit allocated {} times for a 1 KiB key budget",
        window.allocations
    );
    assert!(
        window.peak_bytes <= 8 * 1024,
        "fit peaked at {} bytes for a 1 KiB key budget",
        window.peak_bytes
    );
}

/// Padding every word before the work check took ten times the memory of a
/// text of short words, even for a text that the check then rejected.
#[test]
fn test_word_analyzer_does_not_hold_all_padded_words() {
    let _guard = measuring();
    let text = "a ".repeat(1_000_000);
    let df = one_row(&text);
    // Normalizing the case holds up to two copies of the text.
    let limit = 3 * text.len();

    for max_work in [100, DEFAULT_MAX_NGRAM_WORK] {
        let mut v = CharacterNGramVectorizer::new()
            .column("text")
            .analyzer(Analyzer::CharWb)
            .max_ngram_work(max_work);
        let window = measure(|| assert_eq!(v.fit(df.clone()).is_ok(), max_work > 100));
        assert!(window.peak_bytes < limit, "fit: {}", window.peak_bytes);

        // Fit on a short text, so that only `transform` meets the long one.
        v.fit(one_row("a a")).unwrap();
        let window = measure(|| assert_eq!(v.transform(df.clone()).is_ok(), max_work > 100));
        assert!(
            window.peak_bytes < limit,
            "transform: {}",
            window.peak_bytes
        );
    }
}

/// Regression for #619: a large allocation made by a foreign thread while the
/// window is open must not be charged to `fit`. With process-wide counters the
/// 256 KiB buffer below landed in the peak and tripped the 8 KiB budget on
/// Windows, whenever the harness or a polars/rayon worker allocated mid-fit.
#[test]
fn test_foreign_thread_allocations_are_excluded() {
    let _guard = measuring();
    let text: String = (0u32..256)
        .map(|i| char::from_u32(0xE000 + i).expect("private use area"))
        .collect();
    let df = one_row(&text);
    let mut v = CharacterNGramVectorizer::new()
        .column("text")
        .ngram_range(1, 1)
        .max_term_bytes(1024);

    let (allocated_tx, allocated_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();

    let window = measure(|| {
        let foreign = std::thread::spawn(move || {
            // Deliberately far above the 8 KiB peak budget.
            let hog = vec![0u8; 256 * 1024];
            allocated_tx.send(()).expect("allocation signalled");
            release_rx.recv().expect("release signal");
            drop(hog);
        });
        // Hold the foreign buffer for the whole measured window.
        allocated_rx.recv().expect("foreign thread allocated");
        let err = v.fit(df).expect_err("256 keys cannot fit in 1 KiB");
        assert!(err.to_string().contains("budget of 1024"), "{err}");
        release_tx.send(()).expect("release foreign thread");
        foreign.join().expect("foreign thread joined");
    });

    assert!(
        window.allocations < 64,
        "fit allocated {} times for a 1 KiB key budget",
        window.allocations
    );
    assert!(
        window.peak_bytes <= 8 * 1024,
        "a foreign thread's 256 KiB allocation leaked into the measured peak: {} bytes",
        window.peak_bytes
    );
}
