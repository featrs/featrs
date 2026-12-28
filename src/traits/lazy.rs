//! Lazy counterparts of [`Fit`](crate::traits::Fit) and [`Transform`](crate::traits::Transform) that operate on Polars
//! [`LazyFrame`]s.
//!
//! Available with the `lazy` Cargo feature. That feature needs Rust 1.95 or
//! newer, because the Polars lazy engine compiles `polars-stream`.
//!
//! [`TransformLazy`] lets a transformer add its work to a query plan without
//! materialising data, so the plan can be composed with other lazy operations
//! (filters, joins, projections) and collected once at the end. [`FitLazy`]
//! accepts a `LazyFrame` for fitting and collects it before the eager fit runs.

use polars::prelude::{
    Column, DataFrame, DataType, DslPlan, Expr, Float64Chunked, LazyFrame, PolarsError, Series,
};
use std::collections::HashMap;
use std::sync::Arc;

use crate::traits::{Error, Result};

/// Reject plan columns that are not `Float64`, mirroring the eager
/// `{who}.transform` checks in [`crate::util`].
///
/// Resolves the plan's schema only. No rows are read.
pub(crate) fn require_lazy_f64_columns<'a>(
    x: &mut LazyFrame,
    columns: impl IntoIterator<Item = &'a str>,
    who: &str,
) -> Result<()> {
    let schema = x.collect_schema().map_err(|e| {
        Error::Computation(format!(
            "{who}.transform_lazy: could not resolve the LazyFrame schema. {e}"
        ))
    })?;
    for name in columns {
        let Some(dtype) = schema.get(name).cloned() else {
            return Err(Error::InvalidInput(format!(
                "{who}.transform: column '{name}' not found in the LazyFrame schema."
            )));
        };
        if dtype != DataType::Float64 {
            return Err(Error::InvalidInput(format!(
                "{who}.transform: column '{name}' has dtype {dtype}; expected Float64."
            )));
        }
    }
    Ok(())
}

/// Build a reference to the column named `name`, taken literally.
///
/// [`col`](polars::prelude::col) treats a leading `*` as the wildcard selector
/// and an anchored `^...$` string as a regex selector. Fitted column names are
/// exact schema keys, so they must bypass that pattern namespace: a frame with
/// a column literally named `*` scales that column and nothing else.
pub(crate) fn literal_column(name: &str) -> Expr {
    Expr::Column(name.into())
}

/// A step whose columns cannot fail is split into at least this many plan nodes
/// (fewer only if it has fewer columns), and less than twice as many.
const STEP_NODES: usize = 16;

/// Rows per column up to which a step on an in-memory frame shares plan nodes.
/// The time saved on planning grows with the square of the number of columns.
/// Reading the values, and computing some more columns before a filter, costs
/// time that grows with rows times columns, and for longer frames could cost
/// more than is saved.
const MAX_ROWS_PER_COLUMN: usize = 256;

/// One column written by a lazy step.
pub(crate) struct LazyColumn {
    /// Replaces the column it reads.
    pub(crate) expr: Expr,
    /// Whether evaluating `expr` can return an error for some row.
    pub(crate) can_fail: bool,
}

/// Append one transformer step to the plan. Each expression replaces the
/// column it reads, so none depends on another.
///
/// A node per column makes planning quadratic in the number of columns, and
/// Polars walks the plan recursively, so wide frames overflowed the stack.
/// Neighbouring columns therefore share a node, as long as nobody can tell.
///
/// They could tell from an error. Polars moves a caller's later filter below
/// every node that does not write the filtered column, so with a node per
/// column, those after the filtered one are computed on the surviving rows
/// only. If such a column shared the filtered column's node, it would be
/// computed on every row, and a row that the filter drops could fail the
/// query. A column that can fail therefore always starts a node: whatever the
/// filter reads, the same columns are checked above and below it.
///
/// Columns that cannot fail are still split into several nodes, not one, so
/// that most of them stay above a filter.
///
/// The nodes evaluate their expressions in order, even for a step that cannot
/// fail, because Polars may merge a later step into them. When several columns
/// fail, the first one is then the one reported.
pub(crate) fn replace_lazy_columns(
    x: LazyFrame,
    columns: Vec<LazyColumn>,
    bounds: &Magnitudes,
) -> LazyFrame {
    let per_node = if bounds.long_frame {
        1
    } else {
        (columns.len() / STEP_NODES).max(1)
    };
    let mut out = x;
    let mut node: Vec<Expr> = Vec::with_capacity(per_node);
    for column in columns {
        if !node.is_empty() && (column.can_fail || node.len() == per_node) {
            out = out.with_columns_seq(std::mem::take(&mut node));
        }
        node.push(column.expr);
    }
    if node.is_empty() {
        return out;
    }
    out.with_columns_seq(node)
}

/// An upper bound on the absolute value of every finite entry of each column
/// of a plan, used to prove that scaling a column cannot overflow.
///
/// Without better knowledge the bound is `f64::MAX`, which holds for any
/// column. Bounds are never needed for correct output: a loose one only costs
/// plan nodes.
#[doc(hidden)]
pub struct Magnitudes {
    /// Holds the values of every column that no step has written.
    source: Option<Arc<DataFrame>>,
    /// Bounds of the columns written by a step.
    written: HashMap<String, f64>,
    /// Whether the plan reads an in-memory frame so long for its width that
    /// steps should not share plan nodes.
    long_frame: bool,
}

impl Magnitudes {
    /// Bounds for the columns of `x`.
    ///
    /// They are read from the data when `x` is an in-memory frame, possibly
    /// filtered or sliced, that is wide enough for steps to share plan nodes
    /// and not too long. Nothing is collected or copied.
    pub(crate) fn of(x: &LazyFrame) -> Self {
        let mut plan = &x.logical_plan;
        let mut computed = false;
        loop {
            plan = match plan {
                // These only remove rows, so the bounds still hold.
                DslPlan::Filter { input, .. } | DslPlan::Slice { input, .. } => input,
                DslPlan::HStack { input, .. } => {
                    computed = true;
                    input
                }
                _ => break,
            };
        }
        let (mut source, mut long_frame) = (None, false);
        if let DslPlan::DataFrameScan { df, .. } = plan {
            long_frame = df.height() > df.width().saturating_mul(MAX_ROWS_PER_COLUMN);
            if !computed && !long_frame && df.width() >= 2 * STEP_NODES {
                source = Some(df.clone());
            }
        }
        Self {
            source,
            written: HashMap::new(),
            long_frame,
        }
    }

    /// The bound for the column `name`.
    pub(crate) fn largest(&self, name: &str) -> f64 {
        if let Some(largest) = self.written.get(name) {
            return *largest;
        }
        let largest = |s: &Series| s.f64().map_or(f64::MAX, largest_finite);
        match self.source.as_ref().and_then(|df| df.column(name).ok()) {
            Some(Column::Series(s)) => largest(s),
            // One repeated value. Reading the column would expand it.
            Some(Column::Scalar(s)) => largest(&s.as_single_value_series()),
            None => f64::MAX,
        }
    }

    /// Record the bound of a column that a step has written.
    pub(crate) fn set(&mut self, name: &str, largest: f64) {
        self.written.insert(name.to_owned(), largest);
    }

    /// Record the output of the monotonic function `f` on the column `name`,
    /// and return whether `f` can overflow on it.
    ///
    /// Rounding is monotonic too, so no value between the two ends of the
    /// range can overflow if neither end does.
    pub(crate) fn apply_monotonic(&mut self, name: &str, f: impl Fn(f64) -> f64) -> bool {
        let largest = self.largest(name);
        let (low, high) = (f(-largest), f(largest));
        let can_overflow = !(low.is_finite() && high.is_finite());
        let bound = if can_overflow {
            f64::MAX
        } else {
            low.abs().max(high.abs())
        };
        self.set(name, bound);
        can_overflow
    }

    /// Forget everything, after a step that may have changed any column.
    fn forget(&mut self) {
        self.source = None;
        self.written.clear();
    }
}

/// The largest absolute value among the finite values of `ca`, or `0.0`.
/// Values under nulls count too, which can only loosen the bound.
fn largest_finite(ca: &Float64Chunked) -> f64 {
    const LANES: usize = 8;
    let mut largest = [0.0f64; LANES];
    // `NaN` and infinities fail one of the comparisons.
    let step = |acc: &mut f64, v: &f64| {
        let v = v.abs();
        *acc = if (v <= f64::MAX) & (v > *acc) {
            v
        } else {
            *acc
        };
    };
    for chunk in ca.downcast_iter() {
        let (blocks, rest) = chunk.values().as_slice().as_chunks::<LANES>();
        for block in blocks {
            largest.iter_mut().zip(block).for_each(|(a, v)| step(a, v));
        }
        largest.iter_mut().zip(rest).for_each(|(a, v)| step(a, v));
    }
    largest.into_iter().fold(0.0, f64::max)
}

/// Collect a plan for fitting, naming the transformer that asked.
pub(crate) fn collect_fit_frame(x: LazyFrame, who: &str) -> Result<DataFrame> {
    x.collect().map_err(|e: PolarsError| {
        Error::Computation(format!(
            "{who}.fit_lazy: could not collect the LazyFrame. {e}"
        ))
    })
}

/// Learn parameters from a [`LazyFrame`].
///
/// Implemented for [`StandardScaler`], [`MinMaxScaler`], [`Binarizer`],
/// [`LogTransformer`], and [`LazyPipeline`]. Each collects the frame and passes
/// it to [`Fit::fit`](crate::traits::Fit::fit), so the parameters match a fit
/// on the collected `DataFrame`. A failed collect leaves the transformer
/// unfitted, because the fitted state is reset before the plan runs.
///
/// [`StandardScaler`]: crate::preprocessing::scaler::StandardScaler
/// [`MinMaxScaler`]: crate::preprocessing::scaler::MinMaxScaler
/// [`Binarizer`]: crate::preprocessing::binarizer::Binarizer
/// [`LogTransformer`]: crate::preprocessing::log_transformer::LogTransformer
/// [`LazyPipeline`]: crate::pipeline::LazyPipeline
pub trait FitLazy {
    /// The type returned by `fit_lazy`. Usually `()`.
    type Output;

    /// Fit the transformer to the data held by `x`.
    ///
    /// Returns [`Error::Computation`] if the frame cannot be collected, and
    /// any error the eager `fit` returns otherwise. A failed collect leaves the
    /// transformer unfitted, so a later `transform` returns
    /// [`Error::NotFitted`] instead of applying stale
    /// parameters.
    fn fit_lazy(&mut self, x: LazyFrame) -> Result<Self::Output>;
}

/// Apply a learned transformation to a [`LazyFrame`] without collecting it.
///
/// Implementations append their expressions to the plan. Calling
/// `transform_lazy` before fitting returns [`Error::NotFitted`]. Collecting
/// the returned frame yields the same values as the eager
/// [`Transform::transform`](crate::traits::Transform::transform) on the
/// collected input.
pub trait TransformLazy {
    /// The type of the transformed output, usually [`LazyFrame`].
    type Output;

    /// Add the transformation to the plan held by `x` and return the new plan.
    ///
    /// Returns [`Error::NotFitted`] if the transformer has not been fitted yet.
    fn transform_lazy(&self, x: LazyFrame) -> Result<Self::Output>;

    /// [`transform_lazy`](Self::transform_lazy) for a step of a chain, given
    /// and updating what is known about the size of the values in the plan.
    /// It adds the same work to the plan, in fewer nodes. Not public API.
    #[doc(hidden)]
    fn transform_lazy_bounded(
        &self,
        x: LazyFrame,
        bounds: &mut Magnitudes,
    ) -> Result<Self::Output> {
        bounds.forget();
        self.transform_lazy(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::prelude::{IntoLazy, NamedFrom, Scalar};

    /// 40 columns `c0`, `c1`, ... that all hold `values`.
    fn wide(values: &[f64]) -> DataFrame {
        let columns = (0..40)
            .map(|c| Column::from(Series::new(format!("c{c}").into(), values)))
            .collect();
        DataFrame::new(values.len(), columns).unwrap()
    }

    #[test]
    fn largest_finite_skips_non_finite_values_in_every_position() {
        for len in [0, 1, 7, 8, 9, 30] {
            for at in 0..len {
                let mut values = vec![1.0; len];
                values[at] = -3.5;
                values[(at + 1) % len] = if len > 1 { f64::NAN } else { -3.5 };
                if len > 2 {
                    values[(at + 2) % len] = f64::NEG_INFINITY;
                }
                let ca = Float64Chunked::from_vec("x".into(), values);
                assert_eq!(largest_finite(&ca), 3.5, "len {len}, at {at}");
            }
        }
        assert_eq!(
            largest_finite(&Float64Chunked::from_vec("x".into(), vec![])),
            0.0
        );
    }

    #[test]
    fn magnitudes_follow_a_column_through_a_chain() {
        let mut bounds = Magnitudes::of(&wide(&[-2.0, 1.0]).lazy());
        assert_eq!(bounds.largest("c0"), 2.0);
        assert!(!bounds.apply_monotonic("c0", |v| (v - 1.0) / 0.5));
        assert_eq!(bounds.largest("c0"), 6.0);
        // Only the low end of the range overflows, then only the high end.
        assert!(bounds.apply_monotonic("c1", |v| if v < 0.0 { f64::NEG_INFINITY } else { v }));
        assert!(bounds.apply_monotonic("c2", |v| if v > 0.0 { f64::INFINITY } else { v }));
        // The values that did not overflow can be as large as any.
        assert_eq!(bounds.largest("c1"), f64::MAX);
        assert_eq!(bounds.largest("c2"), f64::MAX);
        // Another crate's step may write any column.
        bounds.forget();
        assert_eq!(bounds.largest("c0"), f64::MAX);
        assert_eq!(bounds.largest("c3"), f64::MAX);
    }

    #[test]
    fn a_scalar_column_is_bounded_without_expanding_it() {
        let values = [-2.5, 0.0, f64::MAX, f64::NAN, f64::NEG_INFINITY];
        for rows in [0, 1, 5000] {
            let columns = (0..40)
                .map(|c| {
                    let value = Scalar::from(values[c % values.len()]);
                    Column::new_scalar(format!("c{c}").into(), value, rows)
                })
                .collect();
            let df = DataFrame::new(rows, columns).unwrap();
            let bounds = Magnitudes::of(&df.lazy());
            for (c, value) in values.iter().enumerate() {
                let name = format!("c{c}");
                let expected = if rows > 0 && value.is_finite() {
                    value.abs()
                } else {
                    0.0
                };
                assert_eq!(bounds.largest(&name), expected, "{value}, {rows} rows");
                let column = bounds.source.as_ref().unwrap().column(&name).unwrap();
                let scalar = column.as_scalar_column().unwrap();
                assert!(
                    scalar.lazy_as_materialized_series().is_none(),
                    "{value}, {rows} rows"
                );
            }
        }
    }

    #[test]
    fn a_foreign_step_makes_the_bounds_unknown() {
        struct Foreign;
        impl TransformLazy for Foreign {
            type Output = LazyFrame;
            fn transform_lazy(&self, x: LazyFrame) -> Result<LazyFrame> {
                Ok(x)
            }
        }
        let plan = wide(&[1.0]).lazy();
        let mut bounds = Magnitudes::of(&plan);
        assert_eq!(bounds.largest("c0"), 1.0);
        let _plan = Foreign.transform_lazy_bounded(plan, &mut bounds).unwrap();
        assert_eq!(bounds.largest("c0"), f64::MAX);
    }
}
