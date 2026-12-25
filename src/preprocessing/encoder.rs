//! Categorical encoding.
//!
//! Analogous to `sklearn.preprocessing`. Provides:
//! - [`BinaryEncoder`] — encode categories as binary digit columns
//! - [`OneHotEncoder`] — create dummy/binary columns for each category
//! - [`LabelEncoder`] — encode labels as `0..n_classes-1` integers
//! - [`OrdinalEncoder`] — encode categorical features as integer columns
//! - [`CountEncoder`] — replace categories with their raw occurrence counts
//! - [`FrequencyEncoder`] — replace categories with their observed relative frequencies

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{
    ensure_fitted, ensure_required_present, ensure_unique_names, subset_names,
};
use crate::traits::schema::{RequiresSchema, SchemaSpec};
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::{DEFAULT_MAX_OUTPUT_CELLS, DEFAULT_MAX_OUTPUT_NAME_BYTES, check_output_cells};
use polars::prelude::*;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

/// The distinct non-null values of a `String` column, ascending by byte order.
///
/// The sorted order is load-bearing: [`OneHotEncoder`] tests membership with a
/// binary search over these values, so callers must keep receiving sorted
/// output.
fn column_unique_strings(col: &Column) -> Result<Vec<String>> {
    let s = col.as_materialized_series();
    let ca = s.str().map_err(|e| {
        Error::InvalidInput(format!(
            "Encoder: column '{}' has dtype {}; expected String. \
             Only string columns can be encoded. {}",
            col.name(),
            col.dtype(),
            e
        ))
    })?;
    let mut unique: Vec<String> = ca
        .iter()
        .flatten()
        .map(|s| s.to_string())
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();
    unique.sort();
    debug_assert!(unique.is_sorted(), "categories must stay sorted");
    Ok(unique)
}

/// How [`OneHotEncoder`], [`LabelEncoder`] and [`OrdinalEncoder`] treat a
/// category that is present at `transform` time but was never observed during
/// `fit`.
///
/// The policy only applies to non-null values: a null is not a category, so
/// nulls keep the encoder's usual encoding (an all-zeros row for
/// `OneHotEncoder`, a null for the integer encoders) and never trigger an
/// unseen-category error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum HandleUnknown {
    /// Reject unseen categories with [`Error::InvalidInput`], naming the
    /// column and the first offending value (default).
    ///
    /// This preserves data integrity: without a signal, an unseen category
    /// encodes to an all-zeros row that is indistinguishable from the dropped
    /// baseline category when `drop_first` is enabled.
    #[default]
    Error,
    /// Encode unseen categories instead of failing: as an all-zeros row in
    /// [`OneHotEncoder`], and as a null in [`LabelEncoder`] and
    /// [`OrdinalEncoder`].
    ///
    /// This makes the historical behaviour explicit for callers who want it.
    ///
    /// # Warning
    ///
    /// With [`drop_first`](OneHotEncoder::drop_first) enabled, the dropped
    /// baseline category also encodes to an all-zeros row, so under this
    /// policy an unseen category and the baseline are indistinguishable.
    Ignore,
}

/// Encode categorical features as a one-hot numeric array.
///
/// Creates a binary column for each category value. Non-string columns
/// are ignored. Output columns are named `{col}_{category}`; a generated
/// name that collides with an input column or another generated column is
/// rejected at fit with [`Error::InvalidInput`].
///
/// A category that is unseen at `transform` time is rejected with
/// [`Error::InvalidInput`] by default. Use
/// [`handle_unknown`](Self::handle_unknown) with [`HandleUnknown::Ignore`] to
/// opt back into the historical all-zeros encoding. Note that under that
/// policy the ambiguity with `drop_first` is real: the dropped baseline
/// category is *also* all zeros, so an unseen category becomes
/// indistinguishable from it.
///
/// The output is a dense `Float64` frame with one column per category, so it
/// grows as rows times categories. `transform` rejects an output larger than
/// [`max_output_cells`](Self::max_output_cells) with [`Error::InvalidInput`]
/// before allocating it.
/// Fitting, transforming, and projecting feature names also reject generated
/// names that exceed [`max_output_name_bytes`](Self::max_output_name_bytes).
///
/// A `String` column with no non-null value at `fit` has no categories, so it
/// produces no output column.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::encoder::{HandleUnknown, OneHotEncoder};
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("color".into(), &["red", "blue", "red"]));
/// let df = DataFrame::new(3, vec![col])?;
/// let unseen = DataFrame::new(
///     1,
///     vec![Column::from(Series::new("color".into(), &["mauve"]))],
/// )?;
///
/// // Default: unseen categories are an error, so category drift between fit
/// // and transform cannot pass silently. The error names column and value.
/// let mut strict = OneHotEncoder::new().drop_first(false);
/// strict.fit(df.clone())?;
/// let encoded = strict.transform(df.clone())?;
/// assert_eq!(encoded.width(), 2);
/// let err = strict.transform(unseen.clone()).unwrap_err();
/// assert!(format!("{err}").contains("mauve"));
///
/// // Opt in to the all-zeros encoding for unseen categories instead.
/// let mut lenient = OneHotEncoder::new()
///     .drop_first(false)
///     .handle_unknown(HandleUnknown::Ignore);
/// lenient.fit(df.clone())?;
/// let encoded = lenient.transform(unseen)?;
/// assert_eq!(encoded.column("color_red")?.f64()?.get(0), Some(0.0));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OneHotEncoder {
    fitted: bool,
    categories: Option<Vec<OneHotCategory>>,
    drop_first: bool,
    handle_unknown: HandleUnknown,
    max_output_cells: usize,
    // State serialized before this budget existed restores the default.
    #[cfg_attr(feature = "serde", serde(default = "default_max_output_name_bytes"))]
    max_output_name_bytes: usize,
}

#[cfg(feature = "serde")]
fn default_max_output_name_bytes() -> usize {
    DEFAULT_MAX_OUTPUT_NAME_BYTES
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct OneHotCategory {
    column: String,
    categories: Vec<String>,
}

/// The planned `(column, category)` one-hot pairs, in output order, honoring
/// `drop_first`.
///
/// This is the single source of truth for what `transform` emits: the
/// fit-time name-collision guard and the name budget derive their names from
/// it, and `transform` sizes its output from it and asserts in debug builds
/// that it emitted exactly these columns, so the two can never drift apart.
/// It borrows the fitted strings, so checking the plan does not allocate its
/// names.
fn planned_pairs(cats: &[OneHotCategory], drop_first: bool) -> impl Iterator<Item = (&str, &str)> {
    let start = usize::from(drop_first);
    cats.iter().flat_map(move |cat| {
        cat.categories
            .iter()
            .skip(start)
            .map(|category| (cat.column.as_str(), category.as_str()))
    })
}

/// Resolve a fitted column from the `transform` input as a string series,
/// with the encoder's standard "missing column" / "wrong dtype" errors.
fn fitted_series<'a>(x: &'a DataFrame, col: &str, fitted: &[&str]) -> Result<&'a StringChunked> {
    let s = x.column(col).map_err(|e| {
        Error::InvalidInput(format!(
            "OneHotEncoder.transform: column '{}' not found in input. \
             The encoder was fitted on columns: {:?}. {}",
            col, fitted, e
        ))
    })?;
    s.as_materialized_series().str().map_err(|e| {
        Error::InvalidInput(format!(
            "OneHotEncoder.transform: column '{}' has dtype {}; expected String. {}",
            col,
            s.dtype(),
            e
        ))
    })
}

impl OneHotEncoder {
    /// Create a new `OneHotEncoder`.
    ///
    /// By default, a column is created for every category. Use
    /// [`drop_first`](Self::drop_first) to drop the first category
    /// and avoid multicollinearity. Unseen categories are rejected at
    /// `transform` time; see [`handle_unknown`](Self::handle_unknown).
    pub fn new() -> Self {
        Self {
            fitted: false,
            categories: None,
            drop_first: false,
            handle_unknown: HandleUnknown::default(),
            max_output_cells: DEFAULT_MAX_OUTPUT_CELLS,
            max_output_name_bytes: DEFAULT_MAX_OUTPUT_NAME_BYTES,
        }
    }

    /// Whether to drop the first category of each feature (default: `false`).
    ///
    /// When `true`, the first category (alphabetically) is omitted from the
    /// output, producing `k-1` columns for a feature with `k` categories.
    /// A column fitted with a single category then emits nothing, so
    /// `transform` accepts a frame without it, while
    /// [`required_schema`](RequiresSchema::required_schema) still lists it.
    ///
    /// Changing this value changes the output plan, so it clears any fitted
    /// state: `transform` returns [`Error::NotFitted`] until `fit` runs again
    /// and re-checks the new plan for name collisions.
    pub fn drop_first(mut self, value: bool) -> Self {
        if self.drop_first != value {
            self.drop_first = value;
            self.fitted = false;
            self.categories = None;
        }
        self
    }

    /// How to treat a category seen at `transform` time but not at `fit` time
    /// (default: [`HandleUnknown::Error`]).
    ///
    /// This is a `transform`-time policy that leaves the fitted plan unchanged,
    /// so it can be changed on a fitted encoder without refitting.
    pub fn handle_unknown(mut self, value: HandleUnknown) -> Self {
        self.handle_unknown = value;
        self
    }

    /// The largest output, in rows times one-hot columns, that `transform`
    /// will build (default [`DEFAULT_MAX_OUTPUT_CELLS`]).
    ///
    /// A larger output is rejected with [`Error::InvalidInput`] before any
    /// column is allocated. Raise the budget when the memory is available.
    pub fn max_output_cells(mut self, n: usize) -> Self {
        self.max_output_cells = n;
        self
    }

    /// The maximum total UTF-8 bytes of the emitted names (default
    /// [`DEFAULT_MAX_OUTPUT_NAME_BYTES`]).
    ///
    /// Each emitted name counts its column prefix, underscore, and category.
    /// This limit applies to fit, transform, and feature name projection,
    /// independently of the dense output cell budget.
    pub fn max_output_name_bytes(mut self, n: usize) -> Self {
        self.max_output_name_bytes = n;
        self
    }

    /// The fitted categories of each encoded column, in output order, or
    /// `None` before `fit`. The first category is listed even when
    /// [`drop_first`](Self::drop_first) leaves it out of the output.
    pub fn categories(&self) -> Option<Vec<(&str, Vec<&str>)>> {
        let cats = self.categories.as_ref()?;
        Some(
            cats.iter()
                .map(|cat| {
                    let categories = cat.categories.iter().map(String::as_str).collect();
                    (cat.column.as_str(), categories)
                })
                .collect(),
        )
    }

    /// Check the name budget before allocating any generated names and return
    /// the output width. Every emitted name consumes at least one byte.
    fn check_output_names(&self, cats: &[OneHotCategory]) -> Result<usize> {
        let limit = self.max_output_name_bytes;
        let mut remaining = limit;
        let mut width = 0;
        for (column, category) in planned_pairs(cats, self.drop_first) {
            remaining = remaining
                .checked_sub(column.len())
                .and_then(|left| left.checked_sub(1))
                .and_then(|left| left.checked_sub(category.len()))
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "OneHotEncoder: generated names exceed the max_output_name_bytes \
                         budget of {limit}. Shorten names or categories, reduce the number of \
                         output columns, or raise the budget with .max_output_name_bytes(n)."
                    ))
                })?;
            width += 1;
        }
        Ok(width)
    }
}

impl Default for OneHotEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Fit<DataFrame> for OneHotEncoder {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset state first so a failed fit (including the collision guard
        // below) cannot leave a stale output plan usable by a later transform.
        self.fitted = false;
        self.categories = None;
        if x.height() == 0 {
            return Err(Error::InvalidInput(
                "OneHotEncoder.fit received a DataFrame with 0 rows. \
                 Provide at least 1 row."
                    .into(),
            ));
        }
        let mut cats = Vec::new();

        for col in x.columns() {
            // Non-string columns are ignored; only String columns are encoded.
            if col.dtype() != &DataType::String {
                continue;
            }
            let name = col.name().to_string();
            let unique = column_unique_strings(col)?;

            if !unique.is_empty() {
                cats.push(OneHotCategory {
                    column: name,
                    categories: unique,
                });
            }
        }

        if cats.is_empty() {
            return Err(Error::InvalidInput(
                "OneHotEncoder.fit: no string columns found. \
                 OneHotEncoder operates on String columns only. \
                 Cast categorical columns to String first."
                    .into(),
            ));
        }

        // Reject name collisions up front: `transform` emits `{col}_{category}`
        // for every fitted category, and a generated name equal to a fitted
        // input column (or another generated name) would silently overwrite
        // data. Columns skipped above never reach the output, so their names
        // cannot collide. Mirror the plan `transform` will produce so the two
        // can never drift.
        self.check_output_names(&cats)?;
        let mut seen: HashSet<Cow<'_, str>> = cats
            .iter()
            .map(|c| Cow::Borrowed(c.column.as_str()))
            .collect();
        for (col, category) in planned_pairs(&cats, self.drop_first) {
            let out_name = [col, "_", category].concat();
            if let Some(out_name) = seen.replace(Cow::Owned(out_name)) {
                return Err(Error::InvalidInput(format!(
                    "OneHotEncoder: generated column '{out_name}' collides with an \
                     existing input column or another generated column. Rename the \
                     conflicting input column."
                )));
            }
        }

        self.categories = Some(cats);
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for OneHotEncoder {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "OneHotEncoder has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            ));
        }
        let cats = self.categories.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "OneHotEncoder has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            )
        })?;
        let fitted_columns: Vec<&str> = cats.iter().map(|c| c.column.as_str()).collect();
        let start = if self.drop_first { 1 } else { 0 };

        // An unseen category would encode to an all-zeros row: under the
        // default policy that is rejected up front, naming the first offending
        // (column, value) in fit order. Nulls are not categories, so they are
        // skipped here and keep their usual all-zeros encoding.
        if self.handle_unknown == HandleUnknown::Error {
            for cat in cats {
                // Every category of this column is dropped by `drop_first`, so
                // it emits nothing and is not required in the transform input.
                // When it is present, its values are still checked.
                if cat.categories.len() <= start && x.column(&cat.column).is_err() {
                    continue;
                }
                let ca = fitted_series(&x, &cat.column, &fitted_columns)?;
                for v in ca.iter().flatten() {
                    if cat
                        .categories
                        .binary_search_by(|c| c.as_str().cmp(v))
                        .is_err()
                    {
                        // A high-cardinality column can hold thousands of
                        // categories, so keep the diagnostic bounded.
                        let shown = &cat.categories[..cat.categories.len().min(12)];
                        return Err(Error::InvalidInput(format!(
                            "OneHotEncoder.transform: column '{}' contains category '{}' \
                             that was not seen during fit (first {} of {} fitted \
                             categories: {:?}). Use \
                             .handle_unknown(HandleUnknown::Ignore) to encode unseen \
                             categories as an all-zeros row.",
                            cat.column,
                            v,
                            shown.len(),
                            cat.categories.len(),
                            shown
                        )));
                    }
                }
            }
        }

        let n_rows = x.height();
        let width = self.check_output_names(cats)?;
        check_output_cells("OneHotEncoder", n_rows, width, self.max_output_cells)?;

        // One pass per input column: each row finds its category by binary
        // search in the sorted fitted categories and sets a single cell,
        // instead of one full string-comparing pass per output column.
        let mut new_cols: Vec<Column> = Vec::with_capacity(width);
        for cat in cats {
            let kept = &cat.categories[start.min(cat.categories.len())..];
            if kept.is_empty() {
                continue;
            }
            let ca = fitted_series(&x, &cat.column, &fitted_columns)?;
            let mut indicators = vec![vec![0.0f64; n_rows]; kept.len()];
            // `fit` stores the categories sorted and unique. State that breaks
            // this (a hand-edited deserialized model) keeps the old rule of
            // setting every output whose category equals the value.
            let sorted = cat.categories.windows(2).all(|pair| pair[0] < pair[1]);
            for (i, value) in ca.iter().enumerate() {
                let Some(v) = value else { continue };
                if sorted {
                    if let Ok(index) = cat.categories.binary_search_by(|c| c.as_str().cmp(v))
                        && index >= start
                    {
                        indicators[index - start][i] = 1.0;
                    }
                } else {
                    for (category, column) in kept.iter().zip(indicators.iter_mut()) {
                        if category == v {
                            column[i] = 1.0;
                        }
                    }
                }
            }
            for (category, values) in kept.iter().zip(indicators) {
                let col_name = [cat.column.as_str(), "_", category].concat();
                new_cols.push(Float64Chunked::from_vec(col_name.into(), values).into_column());
            }
        }
        debug_assert!(
            new_cols
                .iter()
                .map(|c| c.name().as_str())
                .eq(planned_pairs(cats, self.drop_first).map(|(c, k)| [c, "_", k].concat())),
            "OneHotEncoder.transform must emit exactly the planned columns"
        );

        DataFrame::new(n_rows, new_cols).map_err(|e| Error::Computation(e.to_string()))
    }
}

/// Encode labels as integers `0` to `n_classes - 1`.
///
/// Operates on a single string column. The mapping is sorted alphabetically.
/// `transform` expects a frame holding exactly the column `fit` saw, by name,
/// and rejects any other frame with [`Error::InvalidInput`]. A class that was
/// not seen during `fit` is rejected too, unless
/// [`handle_unknown`](Self::handle_unknown) is [`HandleUnknown::Ignore`], which
/// encodes it as null. A null input stays null under either policy.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::encoder::LabelEncoder;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("color".into(), &["red", "blue", "red"]));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut enc = LabelEncoder::new();
/// enc.fit(df.clone())?;
/// let encoded = enc.transform(df)?;
/// assert_eq!(encoded.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LabelEncoder {
    fitted: bool,
    column: Option<String>,
    classes: Option<Vec<String>>,
    mapping: Option<HashMap<String, usize>>,
    handle_unknown: HandleUnknown,
}

impl LabelEncoder {
    /// Create a new `LabelEncoder`. Unseen classes are rejected at
    /// `transform` time; see [`handle_unknown`](Self::handle_unknown).
    pub fn new() -> Self {
        Self {
            fitted: false,
            column: None,
            classes: None,
            mapping: None,
            handle_unknown: HandleUnknown::default(),
        }
    }

    /// How to treat a class seen at `transform` time but not at `fit` time
    /// (default: [`HandleUnknown::Error`]). [`HandleUnknown::Ignore`] encodes
    /// it as null.
    ///
    /// This is a `transform`-time policy, so it can be changed on a fitted
    /// encoder without refitting.
    pub fn handle_unknown(mut self, value: HandleUnknown) -> Self {
        self.handle_unknown = value;
        self
    }

    /// The fitted classes, each at the index of its code, or `None` before
    /// `fit`.
    pub fn classes(&self) -> Option<&[String]> {
        self.classes.as_deref()
    }

    /// The single fitted column, or an error naming what `transform` and
    /// `feature_names_out` received instead.
    fn check_columns<'a>(&'a self, names: &[&str], op: &str) -> Result<&'a str> {
        let column = self.column.as_deref().ok_or_else(|| {
            Error::NotFitted(
                "LabelEncoder has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            )
        })?;
        if names != [column] {
            return Err(Error::InvalidInput(format!(
                "LabelEncoder.{op}: expected the single fitted column '{column}', \
                 got columns {names:?}."
            )));
        }
        Ok(column)
    }
}

impl Default for LabelEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Fit<DataFrame> for LabelEncoder {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset any previously learned state so a failed re-fit cannot leave
        // stale mappings behind.
        self.fitted = false;
        self.column = None;
        self.classes = None;
        self.mapping = None;

        if x.width() != 1 {
            return Err(Error::InvalidInput(format!(
                "LabelEncoder.fit expects a single column but got {} columns. \
                 Select one column before calling fit, e.g. df.select(['target']).",
                x.width()
            )));
        }
        let col = &x.columns()[0];
        let classes = column_unique_strings(col)?;

        if classes.is_empty() {
            return Err(Error::InvalidInput(format!(
                "LabelEncoder.fit: column '{}' contains no unique values. \
                 Provide data with at least one non-null string.",
                col.name()
            )));
        }

        let mapping: HashMap<String, usize> = classes
            .iter()
            .enumerate()
            .map(|(i, c)| (c.clone(), i))
            .collect();

        self.column = Some(col.name().to_string());
        self.classes = Some(classes);
        self.mapping = Some(mapping);
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for LabelEncoder {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "LabelEncoder has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            ));
        }
        let mapping = self.mapping.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "LabelEncoder has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            )
        })?;
        let names: Vec<&str> = x.get_column_names().iter().map(|n| n.as_str()).collect();
        let column = self.check_columns(&names, "transform")?;
        let s = x.columns()[0].as_materialized_series();
        let ca = s.str().map_err(|e| {
            Error::InvalidInput(format!(
                "LabelEncoder.transform: column '{}' has dtype {}; expected String. {}",
                s.name(),
                s.dtype(),
                e
            ))
        })?;

        if self.handle_unknown == HandleUnknown::Error
            && let Some(unseen) = ca.iter().flatten().find(|v| !mapping.contains_key(*v))
        {
            return Err(Error::InvalidInput(format!(
                "LabelEncoder.transform: column '{column}' has class '{unseen}', which \
                 was not seen during fit. Refit on data that includes it, or use \
                 .handle_unknown(HandleUnknown::Ignore) to encode unseen classes as null."
            )));
        }
        let encoded: ChunkedArray<UInt32Type> = ca
            .iter()
            .map(|opt| opt.and_then(|v| mapping.get(v).copied().map(|x| x as u32)))
            .collect();

        let mut series = encoded.into_series();
        series.rename(s.name().clone());
        DataFrame::new(x.height(), vec![Column::from(series)])
            .map_err(|e| Error::Computation(e.to_string()))
    }
}

/// Encode categorical features as integer columns.
///
/// Similar to [`LabelEncoder`] but operates on multiple columns at once.
/// Each column receives its own `0..n_categories` mapping. A category that was
/// not seen during `fit` is rejected with [`Error::InvalidInput`], unless
/// [`handle_unknown`](Self::handle_unknown) is [`HandleUnknown::Ignore`], which
/// encodes it as null. A null input stays null under either policy, so a
/// column with no non-null value at `fit` is kept and encodes to all null.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::encoder::OrdinalEncoder;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("color".into(), &["red", "blue", "red"]));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut enc = OrdinalEncoder::new();
/// enc.fit(df.clone())?;
/// let encoded = enc.transform(df)?;
/// assert_eq!(encoded.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OrdinalEncoder {
    fitted: bool,
    categories: Option<Vec<(String, HashMap<String, u32>)>>,
    handle_unknown: HandleUnknown,
}

impl OrdinalEncoder {
    /// How to treat a category seen at `transform` time but not at `fit` time
    /// (default: [`HandleUnknown::Error`]). [`HandleUnknown::Ignore`] encodes
    /// it as null.
    ///
    /// This is a `transform`-time policy, so it can be changed on a fitted
    /// encoder without refitting.
    pub fn handle_unknown(mut self, value: HandleUnknown) -> Self {
        self.handle_unknown = value;
        self
    }

    /// The fitted categories of each column, in fit order and each at the
    /// index of its code, or `None` before `fit`. An all-null column has none.
    pub fn categories(&self) -> Option<Vec<(&str, Vec<&str>)>> {
        let cats = self.categories.as_ref()?;
        Some(
            cats.iter()
                .map(|(column, mapping)| {
                    let mut coded: Vec<(u32, &str)> = mapping
                        .iter()
                        .map(|(category, code)| (*code, category.as_str()))
                        .collect();
                    coded.sort_unstable();
                    let categories = coded.into_iter().map(|(_, category)| category).collect();
                    (column.as_str(), categories)
                })
                .collect(),
        )
    }

    /// Create a new `OrdinalEncoder`. Unseen categories are rejected at
    /// `transform` time; see [`handle_unknown`](Self::handle_unknown).
    pub fn new() -> Self {
        Self {
            handle_unknown: HandleUnknown::default(),
            fitted: false,
            categories: None,
        }
    }
}

impl Default for OrdinalEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Fit<DataFrame> for OrdinalEncoder {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset any previously learned state so a failed re-fit cannot leave
        // stale mappings behind.
        self.fitted = false;
        self.categories = None;

        if x.width() == 0 {
            return Err(Error::InvalidInput(
                "OrdinalEncoder.fit received a DataFrame with 0 columns. \
                 Provide at least one string column to encode."
                    .into(),
            ));
        }
        let mut cats = Vec::new();

        for col in x.columns() {
            let name = col.name().to_string();
            let classes = column_unique_strings(col)?;
            // An all-null column keeps an empty mapping, so it stays in the
            // output (all null) instead of disappearing (issue #203).

            let mapping: HashMap<String, u32> = classes
                .iter()
                .enumerate()
                .map(|(i, c)| (c.clone(), i as u32))
                .collect();

            cats.push((name, mapping));
        }

        if cats.is_empty() {
            return Err(Error::InvalidInput(
                "OrdinalEncoder.fit: no string columns found. \
                 OrdinalEncoder operates on String columns only."
                    .into(),
            ));
        }

        self.categories = Some(cats);
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for OrdinalEncoder {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "OrdinalEncoder has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            ));
        }
        let mut out_cols = Vec::new();

        let cats = self.categories.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "OrdinalEncoder has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            )
        })?;

        for (name, mapping) in cats {
            let s = x.column(name.as_str()).map_err(|e| {
                Error::InvalidInput(format!(
                    "OrdinalEncoder.transform: column '{}' not found. \
                     The encoder was fitted on columns: {:?}. {}",
                    name,
                    cats.iter().map(|(n, _)| n).collect::<Vec<_>>(),
                    e
                ))
            })?;
            let ca = s.as_materialized_series().str().map_err(|e| {
                Error::InvalidInput(format!(
                    "OrdinalEncoder.transform: column '{}' has dtype {}; expected String. {}",
                    name,
                    s.dtype(),
                    e
                ))
            })?;

            if self.handle_unknown == HandleUnknown::Error
                && let Some(unseen) = ca.iter().flatten().find(|v| !mapping.contains_key(*v))
            {
                return Err(Error::InvalidInput(format!(
                    "OrdinalEncoder.transform: column '{name}' has category '{unseen}', \
                     which was not seen during fit. Refit on data that includes it, or \
                     use .handle_unknown(HandleUnknown::Ignore) to encode unseen \
                     categories as null."
                )));
            }
            let encoded: ChunkedArray<UInt32Type> = ca
                .iter()
                .map(|opt| opt.and_then(|v| mapping.get(v).copied()))
                .collect();

            let mut series = encoded.into_series();
            series.rename(name.as_str().into());
            out_cols.push(Column::from(series));
        }

        DataFrame::new(x.height(), out_cols).map_err(|e| Error::Computation(e.to_string()))
    }
}

/// Replace categorical string values with their raw occurrence counts.
///
/// Each category is replaced by the number of times it was observed in the
/// training data (`fit`). This is useful when the popularity of a category is
/// itself informative (e.g. "this city appears 457 times in our customer
/// base"). Non-string columns are ignored.
///
/// Categories seen during `transform` but not during `fit` are encoded as
/// `0`; null values are preserved as null, so a column with no non-null value
/// at `fit` is kept and encodes to all null. Output columns are `UInt32`.
///
/// Note: the output is an integer dtype. Many downstream transformers in this
/// crate operate on `Float64` columns only (see `require_f64_columns`), so you
/// may need to cast the result (e.g. `with_column(col("*").cast(Float64))`)
/// before feeding it to a scaler or normalizer.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::encoder::CountEncoder;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("color".into(), &["red", "blue", "red"]));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut enc = CountEncoder::new();
/// enc.fit(df.clone())?;
/// let encoded = enc.transform(df)?;
/// assert_eq!(encoded.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CountEncoder {
    fitted: bool,
    counts: Option<Vec<(String, HashMap<String, u32>)>>,
}

impl CountEncoder {
    /// Create a new `CountEncoder`.
    pub fn new() -> Self {
        Self {
            fitted: false,
            counts: None,
        }
    }
}

impl Default for CountEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Fit<DataFrame> for CountEncoder {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset any previously learned state so a failed re-fit cannot leave
        // stale mappings behind.
        self.fitted = false;
        self.counts = None;

        if x.height() == 0 {
            return Err(Error::InvalidInput(
                "CountEncoder.fit received a DataFrame with 0 rows. \
                 Provide at least 1 row."
                    .into(),
            ));
        }
        let mut counts = Vec::new();

        for col in x.columns() {
            // Non-string columns are ignored; only String columns are counted.
            if col.dtype() != &DataType::String {
                continue;
            }
            let name = col.name().to_string();
            let ca = col.as_materialized_series().str().map_err(|e| {
                Error::InvalidInput(format!(
                    "CountEncoder.fit: column '{}' has dtype {}; expected String. {}",
                    name,
                    col.dtype(),
                    e
                ))
            })?;

            let mut mapping: HashMap<String, u32> = HashMap::new();
            for opt in ca.iter().flatten() {
                *mapping.entry(opt.to_string()).or_insert(0) += 1;
            }

            // An all-null column keeps an empty mapping, so it stays in the
            // output (all null) instead of disappearing (issue #203).
            counts.push((name, mapping));
        }

        if counts.is_empty() {
            return Err(Error::InvalidInput(
                "CountEncoder.fit: no string columns found. \
                 CountEncoder operates on String columns only."
                    .into(),
            ));
        }

        self.counts = Some(counts);
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for CountEncoder {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "CountEncoder has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            ));
        }
        let mut out_cols = Vec::new();

        let counts = self.counts.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "CountEncoder has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            )
        })?;

        for (name, mapping) in counts {
            let s = x.column(name.as_str()).map_err(|e| {
                Error::InvalidInput(format!(
                    "CountEncoder.transform: column '{}' not found. \
                     The encoder was fitted on columns: {:?}. {}",
                    name,
                    counts.iter().map(|(n, _)| n).collect::<Vec<_>>(),
                    e
                ))
            })?;
            let ca = s.as_materialized_series().str().map_err(|e| {
                Error::InvalidInput(format!(
                    "CountEncoder.transform: column '{}' has dtype {}; expected String. {}",
                    name,
                    s.dtype(),
                    e
                ))
            })?;

            let encoded: ChunkedArray<UInt32Type> = ca
                .iter()
                .map(|opt| opt.map(|v| mapping.get(v).copied().unwrap_or(0)))
                .collect();

            let mut series = encoded.into_series();
            series.rename(name.as_str().into());
            out_cols.push(Column::from(series));
        }

        DataFrame::new(x.height(), out_cols).map_err(|e| Error::Computation(e.to_string()))
    }
}

/// Replace categorical string values with their observed relative frequencies.
///
/// Each category is replaced by its relative frequency — the number of times it
/// was observed in the training data divided by the total number of non-null
/// observations in that column — so the encoded values of a column sum to
/// approximately `1.0` (up to floating-point rounding). This is the
/// proportion-based counterpart to [`CountEncoder`]: raw counts are normalized
/// by the column total. Non-string columns are ignored.
///
/// Categories seen during `transform` but not during `fit` are encoded as
/// `0.0`; null values are preserved as null, so a column with no non-null
/// value at `fit` is kept and encodes to all null. Output columns are `Float64`.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::encoder::FrequencyEncoder;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("color".into(), &["red", "blue", "red"]));
/// let df = DataFrame::new(3, vec![col])?;
///
/// let mut enc = FrequencyEncoder::new();
/// enc.fit(df.clone())?;
/// let encoded = enc.transform(df)?;
/// assert_eq!(encoded.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrequencyEncoder {
    fitted: bool,
    column_names: Option<Vec<String>>,
    mappings: Option<Vec<HashMap<String, f64>>>,
}

impl FrequencyEncoder {
    /// Create a new `FrequencyEncoder`.
    pub fn new() -> Self {
        Self {
            fitted: false,
            column_names: None,
            mappings: None,
        }
    }
}

impl Default for FrequencyEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Fit<DataFrame> for FrequencyEncoder {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset any previously learned state so a failed re-fit cannot leave
        // stale mappings behind.
        self.fitted = false;
        self.column_names = None;
        self.mappings = None;

        if x.height() == 0 {
            return Err(Error::InvalidInput(
                "FrequencyEncoder.fit received a DataFrame with 0 rows. \
                 Provide at least 1 row."
                    .into(),
            ));
        }

        let mut names = Vec::new();
        let mut mappings = Vec::new();

        for col in x.columns() {
            // Non-string columns are ignored; only String columns are encoded.
            if col.dtype() != &DataType::String {
                continue;
            }
            let name = col.name().to_string();
            let ca = col.as_materialized_series().str().map_err(|e| {
                Error::InvalidInput(format!(
                    "FrequencyEncoder.fit: column '{}' has dtype {}; expected String. {}",
                    name,
                    col.dtype(),
                    e
                ))
            })?;

            let mut mapping: HashMap<String, f64> = HashMap::new();
            let mut total: u64 = 0;
            for opt in ca.iter().flatten() {
                *mapping.entry(opt.to_string()).or_insert(0.0) += 1.0;
                total += 1;
            }

            // An all-null column keeps an empty mapping, so it stays in the
            // output (all null) instead of disappearing (issue #203).
            // Normalize counts to relative frequencies (proportions in [0, 1]).
            // The denominator is the number of non-null observations, so the
            // frequencies of a column sum to 1.0 even when nulls are present.
            let total_f = total as f64;
            for v in mapping.values_mut() {
                *v /= total_f;
            }

            names.push(name);
            mappings.push(mapping);
        }

        if names.is_empty() {
            return Err(Error::InvalidInput(
                "FrequencyEncoder.fit: no string columns found. \
                 FrequencyEncoder operates on String columns only."
                    .into(),
            ));
        }

        self.column_names = Some(names);
        self.mappings = Some(mappings);
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for FrequencyEncoder {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "FrequencyEncoder has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            ));
        }
        let mut out_cols = Vec::new();

        let names = self.column_names.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "FrequencyEncoder has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            )
        })?;
        let mappings = self.mappings.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "FrequencyEncoder has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            )
        })?;

        for (name, mapping) in names.iter().zip(mappings.iter()) {
            let s = x.column(name.as_str()).map_err(|e| {
                Error::InvalidInput(format!(
                    "FrequencyEncoder.transform: column '{}' not found. \
                     The encoder was fitted on columns: {:?}. {}",
                    name, names, e
                ))
            })?;
            let ca = s.as_materialized_series().str().map_err(|e| {
                Error::InvalidInput(format!(
                    "FrequencyEncoder.transform: column '{}' has dtype {}; expected String. {}",
                    name,
                    s.dtype(),
                    e
                ))
            })?;

            let encoded: ChunkedArray<Float64Type> = ca
                .iter()
                .map(|opt| opt.map(|v| mapping.get(v).copied().unwrap_or(0.0)))
                .collect();

            let mut series = encoded.into_series();
            series.rename(name.as_str().into());
            out_cols.push(Column::from(series));
        }

        DataFrame::new(x.height(), out_cols).map_err(|e| Error::Computation(e.to_string()))
    }
}

/// Encode categorical string values as binary digit columns.
///
/// Each category is assigned an ordinal ID `0..n_categories` (in sorted
/// alphabetical order) during [`fit`](Fit::fit), and each ID is decomposed
/// into its binary representation, producing `max(1, ⌈log₂(n_categories)⌉)`
/// output columns per input column, named `{column}_bit_{i}` for `i` in
/// `0..n_bits` (bit `i` is the `2^i`-place bit — least-significant bit
/// first). The number of output columns grows logarithmically with the
/// number of categories instead of linearly as one-hot encoding would, which
/// is useful for high-cardinality categoricals.
///
/// Details:
/// - A column with a single category is encoded as one all-zero bit column.
/// - String columns that are entirely null at fit time are skipped (they
///   have no categories to map) and pass through the output unchanged.
/// - Unseen categories and null values produce nulls across every bit column.
/// - Non-string columns pass through the output unchanged; each fitted
///   string column is replaced, in place, by its bit columns.
/// - Output columns are `UInt32` (`0`/`1`). Many downstream transformers in
///   this crate operate on `Float64` columns only (see `require_f64_columns`),
///   so you may need to cast the result (e.g.
///   `with_column(col("*").cast(Float64))`) before feeding it to a scaler or
///   normalizer.
/// - If a generated name (e.g. `color_bit_0`) would collide with another
///   output column, [`fit`](Fit::fit) returns [`Error::InvalidInput`]
///   instead of silently overwriting data, and
///   [`transform`](Transform::transform) does the same for a collision that
///   only appears then. Rename the conflicting input column before encoding.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::encoder::BinaryEncoder;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let col = Column::from(Series::new("color".into(), &["red", "blue", "red", "green"]));
/// let df = DataFrame::new(4, vec![col])?;
///
/// let mut enc = BinaryEncoder::new();
/// enc.fit(df.clone())?;
/// let encoded = enc.transform(df)?;
/// // 3 categories -> 2 bit columns (ceil(log2(3)))
/// assert_eq!(encoded.width(), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BinaryEncoder {
    fitted: bool,
    column_names: Option<Vec<String>>,
    category_ids: Option<Vec<HashMap<String, u32>>>,
    n_bits: Option<Vec<usize>>,
}

impl BinaryEncoder {
    /// Create a new `BinaryEncoder`.
    pub fn new() -> Self {
        Self {
            fitted: false,
            column_names: None,
            category_ids: None,
            n_bits: None,
        }
    }
}

impl Default for BinaryEncoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Reject a frame whose binary-encoded output would repeat a column name.
///
/// Walks the columns in the order `transform` emits them, so `fit` and
/// `transform` report the same collision. `names` and `bits` are the fitted
/// columns and their bit widths; `op` names the calling method.
fn ensure_binary_output_unique(
    x: &DataFrame,
    names: &[String],
    bits: &[usize],
    op: &str,
) -> Result<()> {
    let fitted_bits: HashMap<&str, usize> = names
        .iter()
        .map(String::as_str)
        .zip(bits.iter().copied())
        .collect();
    let mut seen: HashSet<String> = HashSet::new();
    for col in x.columns() {
        let name = col.name().as_str();
        match fitted_bits.get(name) {
            Some(&n_bits) => {
                for j in 0..n_bits {
                    let bit_name = format!("{name}_bit_{j}");
                    if !seen.insert(bit_name.clone()) {
                        return Err(Error::InvalidInput(format!(
                            "BinaryEncoder.{op}: generated column '{bit_name}' \
                             collides with another output column. Rename the \
                             conflicting input column before encoding."
                        )));
                    }
                }
            }
            None => {
                if !seen.insert(name.to_string()) {
                    return Err(Error::InvalidInput(format!(
                        "BinaryEncoder.{op}: column '{name}' collides with another \
                         output column. Rename the conflicting input column before encoding."
                    )));
                }
            }
        }
    }
    Ok(())
}

impl Fit<DataFrame> for BinaryEncoder {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        // Reset any previously learned state so a failed re-fit cannot leave
        // stale mappings behind.
        self.fitted = false;
        self.column_names = None;
        self.category_ids = None;
        self.n_bits = None;

        if x.height() == 0 {
            return Err(Error::InvalidInput(
                "BinaryEncoder.fit received a DataFrame with 0 rows. \
                 Provide at least 1 row."
                    .into(),
            ));
        }

        let mut names = Vec::new();
        let mut ids = Vec::new();
        let mut bits = Vec::new();

        for col in x.columns() {
            // Non-string columns are ignored; only String columns are encoded.
            if col.dtype() != &DataType::String {
                continue;
            }
            let name = col.name().to_string();
            let unique = column_unique_strings(col)?;

            // Skip columns with no observed (non-null) category.
            if unique.is_empty() {
                continue;
            }

            // Smallest number of bits that can represent `unique.len()`
            // distinct IDs; a single category still gets one (all-zero) bit
            // column. Integer arithmetic keeps this exact.
            let n_categories = unique.len();
            debug_assert!(
                n_categories <= u32::MAX as usize,
                "BinaryEncoder: too many categories to assign u32 IDs"
            );
            let mut n_bits = 1usize;
            let mut capacity = 2usize;
            while capacity < n_categories {
                capacity <<= 1;
                n_bits += 1;
            }

            let mapping: HashMap<String, u32> = unique
                .iter()
                .enumerate()
                .map(|(i, c)| (c.clone(), i as u32))
                .collect();

            names.push(name);
            ids.push(mapping);
            bits.push(n_bits);
        }

        if names.is_empty() {
            return Err(Error::InvalidInput(
                "BinaryEncoder.fit: no string columns with non-null values \
                 found. BinaryEncoder operates on String columns only."
                    .into(),
            ));
        }

        // Reject name collisions up front so a successful fit can always
        // transform the frame it was fitted on.
        ensure_binary_output_unique(&x, &names, &bits, "fit")?;

        self.column_names = Some(names);
        self.category_ids = Some(ids);
        self.n_bits = Some(bits);
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for BinaryEncoder {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "BinaryEncoder has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            ));
        }
        let names = self.column_names.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "BinaryEncoder has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            )
        })?;
        let ids = self.category_ids.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "BinaryEncoder has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            )
        })?;
        let bits = self.n_bits.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "BinaryEncoder has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            )
        })?;

        // Every fitted column must exist in the transform input and still be
        // String. Without this up-front check, a missing column would silently
        // pass through the output, hiding bugs.
        for name in names.iter() {
            let s = x.column(name.as_str()).map_err(|e| {
                Error::InvalidInput(format!(
                    "BinaryEncoder.transform: column '{}' not found. \
                     The encoder was fitted on columns: {:?}. {}",
                    name, names, e
                ))
            })?;
            if s.dtype() != &DataType::String {
                return Err(Error::InvalidInput(format!(
                    "BinaryEncoder.transform: column '{}' has dtype {}; expected String. \
                     The encoder was fitted on String columns.",
                    name,
                    s.dtype()
                )));
            }
        }

        ensure_binary_output_unique(&x, names, bits, "transform")?;

        let fitted_idx: std::collections::HashMap<&str, usize> = names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i))
            .collect();
        let mut out_cols: Vec<Column> = Vec::new();

        for col in x.columns() {
            let name = col.name();
            match fitted_idx.get(name.as_str()) {
                Some(&i) => {
                    let ca = col.as_materialized_series().str().map_err(|e| {
                        Error::InvalidInput(format!(
                            "BinaryEncoder.transform: column '{}' has dtype {}; expected String. {}",
                            name,
                            col.dtype(),
                            e
                        ))
                    })?;
                    let mapping = &ids[i];
                    let n_bits = bits[i];

                    for j in 0..n_bits {
                        let bit_name = format!("{name}_bit_{j}");
                        // Bit `j` is the `2^j`-place bit of the fitted category ID.
                        let encoded: ChunkedArray<UInt32Type> = ca
                            .iter()
                            .map(|value| {
                                value
                                    .and_then(|category| mapping.get(category).copied())
                                    .map(|id| (id >> j as u32) & 1)
                            })
                            .collect();
                        let mut series = encoded.into_series();
                        series.rename(bit_name.as_str().into());
                        out_cols.push(Column::from(series));
                    }
                }
                None => out_cols.push(col.clone()),
            }
        }

        DataFrame::new(x.height(), out_cols).map_err(|e| Error::Computation(e.to_string()))
    }
}

/// `OneHotEncoder::fit` ignores non-`String` columns and requires at least one
/// `String` column; after fitting, the columns it learned must still be there.
///
/// The fitted spec lists every fitted column, including one that
/// [`drop_first`](OneHotEncoder::drop_first) leaves with no output column, so
/// [`validate_schema`](crate::traits::schema::validate_schema) is stricter than
/// `transform`, which tolerates that column being missing.
impl RequiresSchema for OneHotEncoder {
    fn required_schema(&self) -> SchemaSpec {
        match &self.categories {
            Some(categories) => SchemaSpec::from_names(
                categories
                    .iter()
                    .map(|c| (c.column.clone(), DataType::String)),
            ),
            // Extra columns of other dtypes are allowed: `fit` skips them.
            // A frame with no `String` column cannot be encoded.
            None => SchemaSpec::string_columns(1),
        }
    }
}

impl FeatureNamesOut for OneHotEncoder {
    /// The learned dummy columns, in fit column order and sorted category order.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "OneHotEncoder")?;
        let cats = self.categories.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "OneHotEncoder has not been fitted. \
                 Call .fit(dataframe) before .feature_names_out()."
                    .into(),
            )
        })?;
        let start = usize::from(self.drop_first);
        // Columns whose categories are all dropped emit nothing and are not
        // required in the transform input; every other fitted column is.
        let required: Vec<String> = cats
            .iter()
            .filter(|cat| cat.categories.len() > start)
            .map(|cat| cat.column.clone())
            .collect();
        ensure_required_present(input_columns, &required, "OneHotEncoder")?;
        self.check_output_names(cats)?;
        Ok(planned_pairs(cats, self.drop_first)
            .map(|(column, category)| [column, "_", category].concat())
            .collect())
    }
}

impl FeatureNamesOut for LabelEncoder {
    /// The single fitted column, under its own name.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "LabelEncoder")?;
        let names: Vec<&str> = input_columns.iter().map(String::as_str).collect();
        let column = self.check_columns(&names, "feature_names_out")?;
        Ok(vec![column.to_string()])
    }
}

impl FeatureNamesOut for OrdinalEncoder {
    /// The learned string columns, in fit order, under their original names.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "OrdinalEncoder")?;
        let categories = self.categories.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "OrdinalEncoder has not been fitted. \
                 Call .fit(dataframe) before .feature_names_out()."
                    .into(),
            )
        })?;
        let required: Vec<String> = categories.iter().map(|(name, _)| name.clone()).collect();
        ensure_required_present(input_columns, &required, "OrdinalEncoder")?;
        Ok(required)
    }
}

impl FeatureNamesOut for CountEncoder {
    /// The learned string columns, in fit order, under their original names.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "CountEncoder")?;
        let counts = self.counts.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "CountEncoder has not been fitted. \
                 Call .fit(dataframe) before .feature_names_out()."
                    .into(),
            )
        })?;
        let required: Vec<String> = counts.iter().map(|(name, _)| name.clone()).collect();
        ensure_required_present(input_columns, &required, "CountEncoder")?;
        Ok(required)
    }
}

impl FeatureNamesOut for FrequencyEncoder {
    /// The learned string columns, in fit order, under their original names.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        subset_names(
            self.fitted,
            "FrequencyEncoder",
            self.column_names.as_deref(),
            input_columns,
        )
    }
}

impl FeatureNamesOut for BinaryEncoder {
    /// Each fitted string column is replaced in place by its `_bit_{j}` columns.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "BinaryEncoder")?;
        let names = self.column_names.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "BinaryEncoder has not been fitted. \
                 Call .fit(dataframe) before .feature_names_out()."
                    .into(),
            )
        })?;
        let bits = self.n_bits.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "BinaryEncoder has not been fitted. \
                 Call .fit(dataframe) before .feature_names_out()."
                    .into(),
            )
        })?;
        let mut out = Vec::with_capacity(input_columns.len());
        ensure_required_present(input_columns, names, "BinaryEncoder")?;
        for name in input_columns {
            match names.iter().position(|fitted| fitted == name) {
                Some(i) => {
                    for j in 0..bits[i] {
                        out.push(format!("{name}_bit_{j}"));
                    }
                }
                None => out.push(name.clone()),
            }
        }
        ensure_unique_names(&out, "BinaryEncoder")?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    proptest::proptest! {
        #[test]
        fn prop_one_hot_row_sum(values in proptest::collection::vec(("[a-z]{1,4}", "[a-z]{1,4}"), 1..30)) {
            let first: Vec<&str> = values.iter().map(|v| v.0.as_str()).collect();
            let second: Vec<&str> = values.iter().map(|v| v.1.as_str()).collect();
            let df = DataFrame::new(values.len(), vec![
                Column::from(Series::new("first".into(), first)),
                Column::from(Series::new("second".into(), second)),
            ]).unwrap();
            let mut enc = OneHotEncoder::new();
            enc.fit(df.clone()).unwrap();
            let out = enc.transform(df).unwrap();
            for row in 0..out.height() {
                for prefix in ["first_", "second_"] {
                    let group: Vec<f64> = out.columns().iter().filter(|c| c.name().starts_with(prefix))
                        .map(|c| c.f64().unwrap().get(row).unwrap()).collect();
                    proptest::prop_assert!(group.iter().all(|v| *v == 0.0 || *v == 1.0));
                    proptest::prop_assert_eq!(group.iter().filter(|v| **v == 1.0).count(), 1);
                }
            }
        }
    }

    use super::*;

    #[test]
    fn encoders_report_their_fitted_categories() {
        let cities = Series::new("city".into(), &[Some("b"), None, Some("a"), Some("b")]);
        let empty = Series::new("none".into(), &[None::<&str>; 4]);
        let df = DataFrame::new(4, vec![Column::from(cities), Column::from(empty)]).unwrap();

        let mut one_hot = OneHotEncoder::new().drop_first(true);
        assert!(one_hot.categories().is_none());
        one_hot.fit(df.clone()).unwrap();
        assert_eq!(one_hot.categories().unwrap(), [("city", vec!["a", "b"])]);

        let mut ordinal = OrdinalEncoder::new();
        assert!(ordinal.categories().is_none());
        ordinal.fit(df.clone()).unwrap();
        assert_eq!(
            ordinal.categories().unwrap(),
            [("city", vec!["a", "b"]), ("none", vec![])]
        );

        let mut label = LabelEncoder::new();
        assert!(label.classes().is_none());
        label.fit(df.select(["city"]).unwrap()).unwrap();
        assert_eq!(label.classes().unwrap(), ["a", "b"]);
    }

    /// Fitted categories that are not sorted (only a hand-edited model can
    /// hold them) still set the indicator of every matching output column.
    #[test]
    fn test_onehot_transform_with_unsorted_fitted_categories() {
        let df = DataFrame::new(
            4,
            vec![Column::from(Series::new(
                "x".into(),
                &[Some("a"), Some("c"), None, Some("b")],
            ))],
        )
        .unwrap();
        let mut enc = OneHotEncoder::new().handle_unknown(HandleUnknown::Ignore);
        enc.fit(df.clone()).unwrap();
        enc.categories.as_mut().unwrap()[0].categories.reverse();

        let out = enc.transform(df).unwrap();
        let names: Vec<&str> = out.get_column_names().iter().map(|n| n.as_str()).collect();
        assert_eq!(names, ["x_c", "x_b", "x_a"]);
        let column = |name: &str| -> Vec<Option<f64>> {
            out.column(name).unwrap().f64().unwrap().iter().collect()
        };
        assert_eq!(column("x_c"), [Some(0.0), Some(1.0), Some(0.0), Some(0.0)]);
        assert_eq!(column("x_b"), [Some(0.0), Some(0.0), Some(0.0), Some(1.0)]);
        assert_eq!(column("x_a"), [Some(1.0), Some(0.0), Some(0.0), Some(0.0)]);
    }
    use approx::assert_relative_eq;

    fn make_categorical_df() -> DataFrame {
        let a = Column::from(Series::new(
            "color".into(),
            &["red", "blue", "red", "green"],
        ));
        let b = Column::from(Series::new("size".into(), &["S", "M", "L", "M"]));
        DataFrame::new(4, vec![a, b]).unwrap()
    }

    #[test]
    fn test_one_hot_encoder() {
        let mut enc = OneHotEncoder::new();
        let df = make_categorical_df();

        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        assert_eq!(result.width(), 6);
        assert_eq!(result.height(), 4);
    }

    #[test]
    fn test_one_hot_encoder_drop_first() {
        let mut enc = OneHotEncoder::new().drop_first(true);
        let df = make_categorical_df();

        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        assert_eq!(result.width(), 4);
    }

    #[test]
    fn test_one_hot_name_collision_errors() {
        // Column "a" (category "b_c") and column "a_b" (category "c") both
        // generate the output name "a_b_c"; fit must reject the ambiguity.
        let a = Column::from(Series::new("a".into(), &["b_c", "x"]));
        let a_b = Column::from(Series::new("a_b".into(), &["c", "y"]));
        let df = DataFrame::new(2, vec![a, a_b]).unwrap();

        let mut enc = OneHotEncoder::new();
        let err = enc.fit(df).unwrap_err();
        match err {
            Error::InvalidInput(msg) => assert!(msg.contains("a_b_c"), "got: {msg}"),
            other => panic!("expected Error::InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_one_hot_generated_vs_input_collision_errors() {
        // Column "a" (category "b") generates "a_b", which shadows the real
        // input column "a_b"; fit must reject it.
        let a = Column::from(Series::new("a".into(), &["b", "c"]));
        let a_b = Column::from(Series::new("a_b".into(), &["z", "z"]));
        let df = DataFrame::new(2, vec![a, a_b]).unwrap();

        let mut enc = OneHotEncoder::new();
        let err = enc.fit(df).unwrap_err();
        match err {
            Error::InvalidInput(msg) => assert!(msg.contains("a_b"), "got: {msg}"),
            other => panic!("expected Error::InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_one_hot_skipped_column_name_does_not_collide() {
        // "color_red" is an Int32 column that fit skips, so it cannot collide
        // with the name generated for color's "red" category.
        let color = Column::from(Series::new("color".into(), &["red", "blue"]));
        let color_red = Column::from(Series::new("color_red".into(), &[1_i32, 2]));
        let df = DataFrame::new(2, vec![color, color_red]).unwrap();

        let mut enc = OneHotEncoder::new();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();
        let mut names = result.get_column_names();
        names.sort();
        assert_eq!(names, vec!["color_blue", "color_red"]);
    }

    #[test]
    fn test_one_hot_drop_first_skips_colliding_category() {
        // With drop_first, "a"'s first category "b" (which would generate
        // "a_b", shadowing the input column "a_b") is dropped, so fit succeeds.
        let a = Column::from(Series::new("a".into(), &["b", "c"]));
        let a_b = Column::from(Series::new("a_b".into(), &["z", "w"]));
        let df = DataFrame::new(2, vec![a, a_b]).unwrap();

        let mut enc = OneHotEncoder::new().drop_first(true);
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();
        // "a" emits "a_c"; "a_b" emits "a_b_w".
        assert_eq!(result.width(), 2);
    }

    #[test]
    fn test_one_hot_failed_refit_clears_state() {
        // Fit successfully, then re-fit on colliding data. The failed re-fit
        // must clear the plan so a later transform returns NotFitted rather
        // than reusing the stale output plan.
        let ok =
            DataFrame::new(2, vec![Column::from(Series::new("a".into(), &["b", "x"]))]).unwrap();
        let mut enc = OneHotEncoder::new();
        enc.fit(ok.clone()).unwrap();

        let bad = DataFrame::new(
            2,
            vec![
                Column::from(Series::new("a".into(), &["b_c", "x"])),
                Column::from(Series::new("a_b".into(), &["c", "y"])),
            ],
        )
        .unwrap();
        let err = enc.fit(bad).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));

        let err2 = enc.transform(ok).unwrap_err();
        assert!(
            matches!(err2, Error::NotFitted(_)),
            "failed re-fit must clear the output plan"
        );
    }

    fn string_frame(names: &[&str]) -> DataFrame {
        DataFrame::new(
            2,
            names
                .iter()
                .map(|n| Column::from(Series::new((*n).into(), &["x", "y"])))
                .collect(),
        )
        .unwrap()
    }

    fn int_frame() -> DataFrame {
        DataFrame::new(2, vec![Column::from(Series::new("n".into(), &[1i64, 2]))]).unwrap()
    }

    /// #230: a failed re-fit must leave the encoder unfitted, not reusing the
    /// previous fit's mapping.
    #[test]
    fn test_label_encoder_failed_refit_clears_state() {
        let ok = string_frame(&["a"]);
        let mut enc = LabelEncoder::new();
        enc.fit(ok.clone()).unwrap();
        assert!(enc.fit(string_frame(&["a", "b"])).is_err());
        assert!(matches!(enc.transform(ok), Err(Error::NotFitted(_))));
    }

    #[test]
    fn test_ordinal_encoder_failed_refit_clears_state() {
        let ok = string_frame(&["a"]);
        let mut enc = OrdinalEncoder::new();
        enc.fit(ok.clone()).unwrap();
        assert!(enc.fit(int_frame()).is_err());
        assert!(matches!(enc.transform(ok), Err(Error::NotFitted(_))));
    }

    #[test]
    fn test_count_encoder_failed_refit_clears_state() {
        let ok = string_frame(&["a"]);
        let mut enc = CountEncoder::new();
        enc.fit(ok.clone()).unwrap();
        assert!(enc.fit(int_frame()).is_err());
        assert!(matches!(enc.transform(ok), Err(Error::NotFitted(_))));
    }

    /// #229: flipping `drop_first` after fit changes the output plan, so the
    /// fit is cleared and the collision guard runs again on the next fit.
    #[test]
    fn test_one_hot_drop_first_after_fit_requires_refit() {
        let df = DataFrame::new(
            2,
            vec![
                Column::from(Series::new("a".into(), &["b_c", "x"])),
                Column::from(Series::new("a_b".into(), &["d", "c"])),
            ],
        )
        .unwrap();
        // With drop_first, "a_b_c" (from a = "b_c") is dropped, so no collision.
        let mut enc = OneHotEncoder::new().drop_first(true);
        enc.fit(df.clone()).unwrap();
        enc = enc.drop_first(false);
        assert!(matches!(
            enc.transform(df.clone()).unwrap_err(),
            Error::NotFitted(_)
        ));
        // The refit sees the new plan and reports the collision itself.
        let err = enc.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");

        // Setting the same value keeps the fit.
        let ok = one_hot_train();
        let mut enc = OneHotEncoder::new();
        enc.fit(ok.clone()).unwrap();
        enc = enc.drop_first(false).handle_unknown(HandleUnknown::Ignore);
        assert!(enc.transform(ok).is_ok());
    }

    fn opt_str_frame(name: &str, values: &[Option<&str>]) -> DataFrame {
        DataFrame::new(
            values.len(),
            vec![Column::from(Series::new(name.into(), values))],
        )
        .unwrap()
    }

    fn u32_values(df: &DataFrame, name: &str) -> Vec<Option<u32>> {
        df.column(name).unwrap().u32().unwrap().iter().collect()
    }

    /// #193: transform binds to the fitted column by name and rejects any
    /// other frame instead of encoding its first column (or panicking).
    #[test]
    fn test_label_encoder_transform_requires_the_fitted_column() {
        let mut enc = LabelEncoder::new();
        enc.fit(opt_str_frame("color", &[Some("red"), Some("blue")]))
            .unwrap();

        let renamed = opt_str_frame("size", &[Some("red")]);
        let two = DataFrame::new(
            1,
            vec![
                Column::from(Series::new("color".into(), &["red"])),
                Column::from(Series::new("other".into(), &["blue"])),
            ],
        )
        .unwrap();
        for frame in [renamed, two, DataFrame::empty()] {
            match enc.transform(frame).unwrap_err() {
                Error::InvalidInput(msg) => assert!(msg.contains("'color'"), "{msg}"),
                other => panic!("expected InvalidInput, got {other:?}"),
            }
        }
        assert!(matches!(
            enc.feature_names_out(&["size".to_string()]),
            Err(Error::InvalidInput(_))
        ));
        assert_eq!(
            enc.feature_names_out(&["color".to_string()]).unwrap(),
            ["color"]
        );
    }

    /// #231: an unseen class is rejected by default, encoded as null under
    /// `Ignore`, and a null input stays null under either policy.
    #[test]
    fn test_label_encoder_unseen_class_policy() {
        let mut enc = LabelEncoder::new();
        enc.fit(opt_str_frame("color", &[Some("a"), Some("b"), Some("a")]))
            .unwrap();
        let test = opt_str_frame("color", &[Some("a"), Some("zzz"), None]);
        match enc.transform(test.clone()).unwrap_err() {
            Error::InvalidInput(msg) => assert!(msg.contains("'zzz'"), "{msg}"),
            other => panic!("expected InvalidInput, got {other:?}"),
        }
        let nulls = opt_str_frame("color", &[Some("b"), None]);
        let out = enc.transform(nulls).unwrap();
        assert_eq!(u32_values(&out, "color"), [Some(1), None]);

        let enc = enc.handle_unknown(HandleUnknown::Ignore);
        let out = enc.transform(test).unwrap();
        assert_eq!(u32_values(&out, "color"), [Some(0), None, None]);
    }

    /// #197: the same policy for `OrdinalEncoder`, per column.
    #[test]
    fn test_ordinal_encoder_unseen_category_policy() {
        let mut enc = OrdinalEncoder::new();
        enc.fit(opt_str_frame("c", &[Some("a"), Some("b"), Some("a")]))
            .unwrap();
        let test = opt_str_frame("c", &[Some("a"), Some("zzz"), Some("b"), None]);
        match enc.transform(test.clone()).unwrap_err() {
            Error::InvalidInput(msg) => {
                assert!(msg.contains("'c'") && msg.contains("'zzz'"), "{msg}")
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
        let nulls = opt_str_frame("c", &[Some("b"), None]);
        assert_eq!(
            u32_values(&enc.transform(nulls).unwrap(), "c"),
            [Some(1), None]
        );

        let enc = enc.handle_unknown(HandleUnknown::Ignore);
        assert_eq!(
            u32_values(&enc.transform(test).unwrap(), "c"),
            [Some(0), None, Some(1), None]
        );
    }

    fn one_hot_train() -> DataFrame {
        DataFrame::new(
            3,
            vec![Column::from(Series::new(
                "color".into(),
                &["red", "blue", "red"],
            ))],
        )
        .unwrap()
    }

    #[test]
    fn test_one_hot_unseen_category_errors_by_default() {
        let mut enc = OneHotEncoder::new();
        enc.fit(one_hot_train()).unwrap();

        // "mauve" was never seen during fit -> error naming column and value.
        let test = DataFrame::new(
            2,
            vec![Column::from(Series::new("color".into(), &["red", "mauve"]))],
        )
        .unwrap();
        match enc.transform(test).unwrap_err() {
            Error::InvalidInput(msg) => {
                assert!(msg.contains("color"), "expected column name, got: {msg}");
                assert!(msg.contains("mauve"), "expected unseen value, got: {msg}");
            }
            other => panic!("expected Error::InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_one_hot_unseen_category_ignored_is_all_zeros() {
        let mut enc = OneHotEncoder::new().handle_unknown(HandleUnknown::Ignore);
        enc.fit(one_hot_train()).unwrap();

        let test = DataFrame::new(
            2,
            vec![Column::from(Series::new("color".into(), &["red", "mauve"]))],
        )
        .unwrap();
        let result = enc.transform(test).unwrap();

        let red: Vec<f64> = result
            .column("color_red")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        let blue: Vec<f64> = result
            .column("color_blue")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        // Seen value keeps its dummy column; the unseen row is all zeros.
        assert_eq!(red, vec![1.0, 0.0]);
        assert_eq!(blue, vec![0.0, 0.0]);
    }

    #[test]
    fn test_one_hot_unseen_category_ignore_drop_first_matches_baseline() {
        // With drop_first, the baseline category "blue" also encodes to an
        // all-zeros row, so "mauve" and "blue" are indistinguishable.
        let mut enc = OneHotEncoder::new()
            .drop_first(true)
            .handle_unknown(HandleUnknown::Ignore);
        enc.fit(one_hot_train()).unwrap();

        let test = DataFrame::new(
            2,
            vec![Column::from(Series::new(
                "color".into(),
                &["blue", "mauve"],
            ))],
        )
        .unwrap();
        let result = enc.transform(test).unwrap();

        // Only "color_red" survives drop_first; both rows are all zeros.
        assert_eq!(result.width(), 1);
        let red: Vec<f64> = result
            .column("color_red")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(red, vec![0.0, 0.0]);
    }

    #[test]
    fn test_one_hot_nulls_at_transform_are_not_unseen_categories() {
        let df = DataFrame::new(
            4,
            vec![Column::from(Series::new(
                "c".into(),
                &[Some("a"), None, Some("b"), Some("a")],
            ))],
        )
        .unwrap();

        // Default policy: a null is not an unseen category, so transform must
        // not error and the null row encodes to all zeros.
        let mut enc = OneHotEncoder::new();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        let a: Vec<f64> = result
            .column("c_a")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(a, vec![1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn test_one_hot_multiple_unseen_columns_names_first_offender() {
        let train = DataFrame::new(
            2,
            vec![
                Column::from(Series::new("color".into(), &["red", "blue"])),
                Column::from(Series::new("size".into(), &["S", "M"])),
            ],
        )
        .unwrap();
        let mut enc = OneHotEncoder::new();
        enc.fit(train).unwrap();

        // Both columns carry an unseen value on the same row; the first
        // fitted column is reported.
        let test = DataFrame::new(
            2,
            vec![
                Column::from(Series::new("color".into(), &["red", "mauve"])),
                Column::from(Series::new("size".into(), &["S", "XXL"])),
            ],
        )
        .unwrap();
        match enc.transform(test).unwrap_err() {
            Error::InvalidInput(msg) => {
                assert!(msg.contains("color"), "expected first column, got: {msg}");
                assert!(msg.contains("mauve"), "expected first value, got: {msg}");
                assert!(!msg.contains("XXL"), "expected no second value, got: {msg}");
            }
            other => panic!("expected Error::InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_one_hot_handle_unknown_builder_sets_policy() {
        let unseen = DataFrame::new(
            2,
            vec![Column::from(Series::new("color".into(), &["red", "mauve"]))],
        )
        .unwrap();

        let mut default_enc = OneHotEncoder::new();
        default_enc.fit(one_hot_train()).unwrap();
        assert!(
            default_enc.transform(unseen.clone()).is_err(),
            "default policy must reject unseen categories"
        );

        let mut explicit_error = OneHotEncoder::new().handle_unknown(HandleUnknown::Error);
        explicit_error.fit(one_hot_train()).unwrap();
        assert!(
            explicit_error.transform(unseen.clone()).is_err(),
            "HandleUnknown::Error must reject unseen categories"
        );

        let mut ignore = OneHotEncoder::new().handle_unknown(HandleUnknown::Ignore);
        ignore.fit(one_hot_train()).unwrap();
        assert!(
            ignore.transform(unseen).is_ok(),
            "HandleUnknown::Ignore must accept unseen categories"
        );
    }

    #[test]
    fn test_one_hot_handle_unknown_default_is_error_and_reexported() {
        assert_eq!(HandleUnknown::default(), HandleUnknown::Error);
        // The policy type is part of the crate's public prelude.
        let _: crate::prelude::HandleUnknown = crate::prelude::HandleUnknown::default();
    }

    #[test]
    fn test_one_hot_drop_first_baseline_still_accepted_under_error() {
        // The dropped baseline ("blue") is a category that WAS seen at fit, so
        // the strict policy must accept it: it encodes to an all-zeros row.
        let mut enc = OneHotEncoder::new().drop_first(true);
        enc.fit(one_hot_train()).unwrap();

        let test = DataFrame::new(
            2,
            vec![Column::from(Series::new("color".into(), &["blue", "red"]))],
        )
        .unwrap();
        let result = enc.transform(test).unwrap();

        assert_eq!(result.width(), 1);
        let red: Vec<f64> = result
            .column("color_red")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(red, vec![0.0, 1.0]);
    }

    #[test]
    fn test_one_hot_unseen_rejected_with_drop_first() {
        let mut enc = OneHotEncoder::new().drop_first(true);
        enc.fit(one_hot_train()).unwrap();

        let test = DataFrame::new(
            2,
            vec![Column::from(Series::new(
                "color".into(),
                &["blue", "mauve"],
            ))],
        )
        .unwrap();
        match enc.transform(test).unwrap_err() {
            Error::InvalidInput(msg) => assert!(msg.contains("mauve"), "got: {msg}"),
            other => panic!("expected Error::InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_one_hot_column_fully_dropped_by_drop_first_not_required() {
        // A single-category column emits no output column under drop_first, so
        // the strict policy must not require it in the transform frame.
        let train = DataFrame::new(
            2,
            vec![
                Column::from(Series::new("constant".into(), &["only", "only"])),
                Column::from(Series::new("color".into(), &["red", "blue"])),
            ],
        )
        .unwrap();
        let mut enc = OneHotEncoder::new().drop_first(true);
        enc.fit(train).unwrap();

        let test = DataFrame::new(
            2,
            vec![Column::from(Series::new("color".into(), &["red", "blue"]))],
        )
        .unwrap();
        // Schema validation stays stricter than transform: the fitted spec
        // still lists the dropped column.
        let msg = crate::traits::schema::validate_schema(&enc.required_schema(), &test)
            .unwrap_err()
            .to_string();
        assert!(msg.contains("Missing column 'constant'"), "message: {msg}");

        let result = enc.transform(test).unwrap();

        // Sorted categories are ["blue", "red"] -> only "color_red" survives.
        assert_eq!(result.width(), 1);
    }

    #[test]
    fn test_one_hot_column_fully_dropped_by_drop_first_still_rejects_unseen() {
        // The dropped column is not required, but when it is present an unseen
        // value must still be rejected under the strict policy (#204).
        let train = DataFrame::new(
            2,
            vec![
                Column::from(Series::new("constant".into(), &["only", "only"])),
                Column::from(Series::new("color".into(), &["red", "blue"])),
            ],
        )
        .unwrap();
        let mut enc = OneHotEncoder::new().drop_first(true);
        enc.fit(train).unwrap();

        let test = DataFrame::new(
            2,
            vec![
                Column::from(Series::new("constant".into(), &["mauve", "mauve"])),
                Column::from(Series::new("color".into(), &["red", "blue"])),
            ],
        )
        .unwrap();
        match enc.transform(test).unwrap_err() {
            Error::InvalidInput(msg) => assert!(msg.contains("mauve"), "got: {msg}"),
            other => panic!("expected Error::InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_one_hot_missing_and_wrong_dtype_columns_error() {
        let mut enc = OneHotEncoder::new();
        enc.fit(one_hot_train()).unwrap();

        // The fitted column is absent from the transform frame.
        let missing = DataFrame::new(
            2,
            vec![Column::from(Series::new("other".into(), &["a", "b"]))],
        )
        .unwrap();
        match enc.transform(missing).unwrap_err() {
            Error::InvalidInput(msg) => assert!(msg.contains("color"), "got: {msg}"),
            other => panic!("expected Error::InvalidInput, got {other:?}"),
        }

        // The fitted column is present under the same name but is not String.
        let wrong_dtype = DataFrame::new(
            2,
            vec![Column::from(Series::new("color".into(), &[1.0f64, 2.0]))],
        )
        .unwrap();
        let err = enc.transform(wrong_dtype).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_label_encoder() {
        let mut enc = LabelEncoder::new();
        let colors = Column::from(Series::new(
            "color".into(),
            &["red", "blue", "red", "green"],
        ));
        let df = DataFrame::new(4, vec![colors]).unwrap();

        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        let vals: Vec<u32> = result
            .column("color")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(vals, vec![2, 0, 2, 1]);
    }

    #[test]
    fn test_ordinal_encoder() {
        let mut enc = OrdinalEncoder::new();
        let df = make_categorical_df();

        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        let color_vals: Vec<u32> = result
            .column("color")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(color_vals, vec![2, 0, 2, 1]);

        let size_vals: Vec<u32> = result
            .column("size")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(size_vals, vec![2, 1, 0, 1]);
    }

    #[test]
    fn test_count_encoder_counts() {
        let mut enc = CountEncoder::new();
        let df = make_categorical_df();
        let n_rows = df.height();

        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        // color: red x2, blue x1, green x1
        let color_vals: Vec<u32> = result
            .column("color")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(color_vals, vec![2, 1, 2, 1]);

        // size: S x1, M x2, L x1
        let size_vals: Vec<u32> = result
            .column("size")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(size_vals, vec![1, 2, 1, 2]);

        // Counts observed at each row sum to the number of fitted
        // occurrences; every category's count appears exactly `count` times,
        // so the per-column sum of (count * 1) over distinct categories
        // equals n_rows. Here both columns cover all rows.
        assert_eq!(result.height(), n_rows);
    }

    #[test]
    fn test_count_encoder_counts_sum_to_n_rows() {
        // Two-category column: counts for the distinct categories must sum to
        // the number of rows.
        let col = Column::from(Series::new("c".into(), &["a", "b", "a", "a", "b", "a"]));
        let df = DataFrame::new(6, vec![col]).unwrap();
        let n_rows = df.height();

        let mut enc = CountEncoder::new();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        let vals: Vec<u32> = result
            .column("c")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        // a x4, b x2
        assert_eq!(vals, vec![4, 2, 4, 4, 2, 4]);

        // Sum over distinct categories: 4 + 2 == n_rows.
        let distinct_sum: u32 = {
            let mut seen = std::collections::HashSet::new();
            vals.iter().filter(|v| seen.insert(*v)).sum()
        };
        assert_eq!(distinct_sum as usize, n_rows);
    }

    #[test]
    fn test_count_encoder_unseen_category_maps_to_zero() {
        let mut enc = CountEncoder::new();
        let train = DataFrame::new(
            3,
            vec![Column::from(Series::new("c".into(), &["a", "a", "b"]))],
        )
        .unwrap();
        enc.fit(train).unwrap();

        // "zzz" was never seen during fit -> 0.
        let test = DataFrame::new(
            3,
            vec![Column::from(Series::new("c".into(), &["a", "zzz", "b"]))],
        )
        .unwrap();
        let result = enc.transform(test).unwrap();

        let vals: Vec<u32> = result
            .column("c")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(vals, vec![2, 0, 1]);
    }

    #[test]
    fn test_count_encoder_not_fitted() {
        let enc = CountEncoder::new();
        let df = make_categorical_df();
        let err = enc.transform(df).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)));
    }

    #[test]
    fn test_count_encoder_nulls_preserved() {
        let mut enc = CountEncoder::new();
        let col = Column::from(Series::new(
            "c".into(),
            &[Some("a"), None, Some("a"), Some("b")],
        ));
        let df = DataFrame::new(4, vec![col]).unwrap();

        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        let ca = result.column("c").unwrap().u32().unwrap();
        let vals: Vec<Option<u32>> = ca.iter().collect();
        // null stays null; nulls do not contribute to counts (a x2, b x1).
        assert_eq!(vals, vec![Some(2), None, Some(2), Some(1)]);
    }

    #[test]
    fn test_count_encoder_output_dtype_is_uint32() {
        let mut enc = CountEncoder::new();
        let df = make_categorical_df();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        assert_eq!(result.column("color").unwrap().dtype(), &DataType::UInt32);
    }

    #[test]
    fn test_count_encoder_single_category_maps_to_n_rows() {
        let col = Column::from(Series::new("c".into(), &["only", "only", "only"]));
        let df = DataFrame::new(3, vec![col]).unwrap();

        let mut enc = CountEncoder::new();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        let vals: Vec<u32> = result
            .column("c")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(vals, vec![3, 3, 3]);
    }

    #[test]
    fn test_count_encoder_default_and_missing_column_error() {
        let mut enc = CountEncoder::default();
        let df = make_categorical_df();
        enc.fit(df).unwrap();

        // Transform a frame missing the fitted columns.
        let other =
            DataFrame::new(2, vec![Column::from(Series::new("x".into(), &["a", "b"]))]).unwrap();
        let err = enc.transform(other).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_count_encoder_skips_non_string_columns() {
        let city = Column::from(Series::new("city".into(), &["a", "b", "a"]));
        let x = Column::from(Series::new("x".into(), &[1.0f64, 2.0, 3.0]));
        let df = DataFrame::new(3, vec![city, x]).unwrap();

        let mut enc = CountEncoder::new();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        // Only the string column is encoded; the numeric column is ignored.
        assert_eq!(result.width(), 1);
        let vals: Vec<u32> = result
            .column("city")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(vals, vec![2, 1, 2]);
    }

    #[test]
    fn test_count_encoder_no_string_columns_errors() {
        let x = Column::from(Series::new("x".into(), &[1.0f64, 2.0, 3.0]));
        let df = DataFrame::new(3, vec![x]).unwrap();

        let mut enc = CountEncoder::new();
        let err = enc.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_frequency_encoder_unequal_counts() {
        let mut enc = FrequencyEncoder::new();
        let col = Column::from(Series::new("c".into(), &["a", "b", "a", "a"]));
        let df = DataFrame::new(4, vec![col]).unwrap();

        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        let vals: Vec<f64> = result
            .column("c")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        // a x3/4, b x1/4
        assert_eq!(vals, vec![0.75, 0.25, 0.75, 0.75]);
    }

    #[test]
    fn test_frequency_encoder_equal_counts() {
        let mut enc = FrequencyEncoder::new();
        let col = Column::from(Series::new("c".into(), &["a", "b", "c"]));
        let df = DataFrame::new(3, vec![col]).unwrap();

        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        let vals: Vec<f64> = result
            .column("c")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        for v in vals {
            assert_relative_eq!(v, 1.0 / 3.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn test_frequency_encoder_single_category_maps_to_one() {
        let mut enc = FrequencyEncoder::new();
        let col = Column::from(Series::new("c".into(), &["only", "only", "only"]));
        let df = DataFrame::new(3, vec![col]).unwrap();

        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        let vals: Vec<f64> = result
            .column("c")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(vals, vec![1.0, 1.0, 1.0]);
    }

    #[test]
    fn test_frequency_encoder_unseen_category_maps_to_zero() {
        let mut enc = FrequencyEncoder::new();
        let train = DataFrame::new(
            3,
            vec![Column::from(Series::new("c".into(), &["a", "a", "b"]))],
        )
        .unwrap();
        enc.fit(train).unwrap();

        // "zzz" was never seen during fit -> 0.0.
        let test = DataFrame::new(
            3,
            vec![Column::from(Series::new("c".into(), &["a", "zzz", "b"]))],
        )
        .unwrap();
        let result = enc.transform(test).unwrap();

        let vals: Vec<f64> = result
            .column("c")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        // a x2/3, b x1/3, unseen -> 0.0
        assert_relative_eq!(vals[0], 2.0 / 3.0, epsilon = 1e-12);
        assert_eq!(vals[1], 0.0);
        assert_relative_eq!(vals[2], 1.0 / 3.0, epsilon = 1e-12);
    }

    #[test]
    fn test_frequency_encoder_nulls_preserved() {
        let mut enc = FrequencyEncoder::new();
        let col = Column::from(Series::new(
            "c".into(),
            &[Some("a"), None, Some("a"), Some("b")],
        ));
        let df = DataFrame::new(4, vec![col]).unwrap();

        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        let ca = result.column("c").unwrap().f64().unwrap();
        let vals: Vec<Option<f64>> = ca.iter().collect();
        // null stays null; the denominator counts non-null values only (3),
        // so frequencies still sum to ~1.0: a x2/3, b x1/3.
        assert_relative_eq!(vals[0].unwrap(), 2.0 / 3.0, epsilon = 1e-12);
        assert_eq!(vals[1], None);
        assert_relative_eq!(vals[2].unwrap(), 2.0 / 3.0, epsilon = 1e-12);
        assert_relative_eq!(vals[3].unwrap(), 1.0 / 3.0, epsilon = 1e-12);
    }

    #[test]
    fn test_frequency_encoder_not_fitted() {
        let enc = FrequencyEncoder::new();
        let df = make_categorical_df();
        let err = enc.transform(df).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)));
    }

    #[test]
    fn test_frequency_encoder_empty_input_errors() {
        let mut enc = FrequencyEncoder::new();
        let df = DataFrame::new(0, Vec::<Column>::new()).unwrap();
        let err = enc.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_frequency_encoder_output_dtype_is_float64() {
        let mut enc = FrequencyEncoder::new();
        let df = make_categorical_df();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        assert_eq!(result.column("color").unwrap().dtype(), &DataType::Float64);
        assert_eq!(result.column("size").unwrap().dtype(), &DataType::Float64);
    }

    #[test]
    fn test_frequency_encoder_skips_non_string_columns() {
        let city = Column::from(Series::new("city".into(), &["a", "b", "a"]));
        let x = Column::from(Series::new("x".into(), &[1.0f64, 2.0, 3.0]));
        let df = DataFrame::new(3, vec![city, x]).unwrap();

        let mut enc = FrequencyEncoder::new();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        // Only the string column is encoded; the numeric column is ignored.
        assert_eq!(result.width(), 1);
        let vals: Vec<f64> = result
            .column("city")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_relative_eq!(vals[0], 2.0 / 3.0, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 1.0 / 3.0, epsilon = 1e-12);
        assert_relative_eq!(vals[2], 2.0 / 3.0, epsilon = 1e-12);
    }

    #[test]
    fn test_frequency_encoder_no_string_columns_errors() {
        let x = Column::from(Series::new("x".into(), &[1.0f64, 2.0, 3.0]));
        let df = DataFrame::new(3, vec![x]).unwrap();

        let mut enc = FrequencyEncoder::new();
        let err = enc.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_frequency_encoder_default_and_missing_column_error() {
        let mut enc = FrequencyEncoder::default();
        let df = make_categorical_df();
        enc.fit(df).unwrap();

        // Transform a frame missing the fitted columns.
        let other =
            DataFrame::new(2, vec![Column::from(Series::new("x".into(), &["a", "b"]))]).unwrap();
        let err = enc.transform(other).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_frequency_encoder_wrong_dtype_at_transform_errors() {
        let mut enc = FrequencyEncoder::new();
        let df = make_categorical_df();
        enc.fit(df.clone()).unwrap();

        // The fitted column exists but is no longer String at transform time.
        let other = DataFrame::new(
            df.height(),
            vec![Column::from(Series::new(
                "color".into(),
                &[1.0f64, 2.0, 3.0, 4.0],
            ))],
        )
        .unwrap();
        let err = enc.transform(other).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_all_null_string_column_stays_in_ordinal_count_and_frequency_output() {
        let a = Column::from(Series::new("a".into(), &[None::<&str>, None, None]));
        let b = Column::from(Series::new("b".into(), &["x", "x", "y"]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut ordinal = OrdinalEncoder::new();
        ordinal.fit(df.clone()).unwrap();
        let mut count = CountEncoder::new();
        count.fit(df.clone()).unwrap();
        let mut frequency = FrequencyEncoder::new();
        frequency.fit(df.clone()).unwrap();
        for out in [
            ordinal.transform(df.clone()).unwrap(),
            count.transform(df.clone()).unwrap(),
            frequency.transform(df).unwrap(),
        ] {
            assert_eq!(out.get_column_names(), ["a", "b"]);
            assert_eq!(out.column("a").unwrap().null_count(), 3);
        }
    }

    #[test]
    fn test_frequency_encoder_refit_resets_state() {
        let mut enc = FrequencyEncoder::new();
        let df = make_categorical_df();
        enc.fit(df.clone()).unwrap();
        let r1 = enc.transform(df.clone()).unwrap();
        assert_eq!(r1.width(), 2);

        // Re-fit on a frame with no string columns must fail and must NOT
        // leave the previous fitted state usable.
        let bad = DataFrame::new(
            2,
            vec![Column::from(Series::new("x".into(), &[1.0f64, 2.0]))],
        )
        .unwrap();
        let err = enc.fit(bad).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));

        let err = enc.transform(df).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)));
    }

    fn make_binary_df() -> DataFrame {
        let color = Column::from(Series::new(
            "color".into(),
            &["red", "blue", "red", "green"],
        ));
        DataFrame::new(4, vec![color]).unwrap()
    }

    #[test]
    fn test_binary_encoder_four_categories_two_bits() {
        let mut enc = BinaryEncoder::new();
        let df = make_binary_df();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        // 3 categories -> 2 bit columns; sorted IDs: blue=0, green=1, red=2.
        assert_eq!(result.width(), 2);
        assert_eq!(result.get_column_names()[0].as_str(), "color_bit_0");
        assert_eq!(result.get_column_names()[1].as_str(), "color_bit_1");

        // LSB first: red=2 -> [0,1], blue=0 -> [0,0], green=1 -> [1,0].
        let bit0: Vec<u32> = result
            .column("color_bit_0")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        let bit1: Vec<u32> = result
            .column("color_bit_1")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(bit0, vec![0, 0, 0, 1]);
        assert_eq!(bit1, vec![1, 0, 1, 0]);
    }

    #[test]
    fn test_binary_encoder_eight_categories_three_bits() {
        let vals = ["a", "b", "c", "d", "e", "f", "g", "h"];
        let col = Column::from(Series::new("c".into(), &vals));
        let df = DataFrame::new(8, vec![col]).unwrap();

        let mut enc = BinaryEncoder::new();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        assert_eq!(result.width(), 3);
        // IDs a=0..h=7; bit i holds the 2^i-place digit of each ID.
        let bit0: Vec<u32> = result
            .column("c_bit_0")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        let bit1: Vec<u32> = result
            .column("c_bit_1")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        let bit2: Vec<u32> = result
            .column("c_bit_2")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(bit0, vec![0, 1, 0, 1, 0, 1, 0, 1]);
        assert_eq!(bit1, vec![0, 0, 1, 1, 0, 0, 1, 1]);
        assert_eq!(bit2, vec![0, 0, 0, 0, 1, 1, 1, 1]);
    }

    #[test]
    fn test_binary_encoder_id_five_decomposes_to_101() {
        // Six sorted categories assign "f" the ID 5 -> binary 101 (LSB first:
        // bit_0=1, bit_1=0, bit_2=1).
        let col = Column::from(Series::new("c".into(), &["f", "a", "b", "c", "d", "e"]));
        let df = DataFrame::new(6, vec![col]).unwrap();

        let mut enc = BinaryEncoder::new();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        assert_eq!(result.width(), 3);
        // Rows: f=5 -> 101, a=0 -> 000, b=1 -> 001 (LSB first), c=2 -> 010,
        // d=3 -> 011, e=4 -> 100.
        let bit0: Vec<u32> = result
            .column("c_bit_0")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        let bit1: Vec<u32> = result
            .column("c_bit_1")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        let bit2: Vec<u32> = result
            .column("c_bit_2")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(bit0, vec![1, 0, 1, 0, 1, 0]);
        assert_eq!(bit1, vec![0, 0, 0, 1, 1, 0]);
        assert_eq!(bit2, vec![1, 0, 0, 0, 0, 1]);
    }

    #[test]
    fn test_binary_encoder_two_categories_one_bit() {
        let col = Column::from(Series::new("c".into(), &["x", "y", "x"]));
        let df = DataFrame::new(3, vec![col]).unwrap();

        let mut enc = BinaryEncoder::new();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        assert_eq!(result.width(), 1);
        // x=0 -> 0, y=1 -> 1.
        let bit0: Vec<u32> = result
            .column("c_bit_0")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(bit0, vec![0, 1, 0]);
    }

    #[test]
    fn test_binary_encoder_single_category_all_zeros() {
        let col = Column::from(Series::new("c".into(), &["only", "only"]));
        let df = DataFrame::new(2, vec![col]).unwrap();

        let mut enc = BinaryEncoder::new();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        assert_eq!(result.width(), 1);
        let bit0: Vec<u32> = result
            .column("c_bit_0")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(bit0, vec![0, 0]);
    }

    #[test]
    fn test_binary_encoder_unseen_category_is_null_in_every_bit() {
        let mut enc = BinaryEncoder::new();
        let train = DataFrame::new(
            4,
            vec![Column::from(Series::new("c".into(), &["a", "b", "c", "d"]))],
        )
        .unwrap();
        enc.fit(train).unwrap();

        let test = DataFrame::new(
            6,
            vec![Column::from(Series::new(
                "c".into(),
                &[
                    Some("a"),
                    Some("zzz"),
                    Some("b"),
                    None,
                    Some("c"),
                    Some("d"),
                ],
            ))],
        )
        .unwrap();
        let result = enc.transform(test).unwrap();

        assert_eq!(result.width(), 2);
        let bit0: Vec<Option<u32>> = result
            .column("c_bit_0")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .collect();
        let bit1: Vec<Option<u32>> = result
            .column("c_bit_1")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .collect();
        assert_eq!(bit0, vec![Some(0), None, Some(1), None, Some(0), Some(1)]);
        assert_eq!(bit1, vec![Some(0), None, Some(0), None, Some(1), Some(1)]);
    }

    #[test]
    fn test_binary_encoder_nulls_preserved() {
        let col = Column::from(Series::new(
            "c".into(),
            &[Some("a"), None, Some("b"), Some("a")],
        ));
        let df = DataFrame::new(4, vec![col]).unwrap();

        let mut enc = BinaryEncoder::new();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        let ca = result.column("c_bit_0").unwrap().u32().unwrap();
        let vals: Vec<Option<u32>> = ca.iter().collect();
        // a=0 -> 0, null stays null across the bit columns, b=1 -> 1.
        assert_eq!(vals, vec![Some(0), None, Some(1), Some(0)]);
    }

    #[test]
    fn test_binary_encoder_not_fitted() {
        let enc = BinaryEncoder::new();
        let df = make_binary_df();
        let err = enc.transform(df).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)));
    }

    #[test]
    fn test_binary_encoder_empty_input_errors() {
        let mut enc = BinaryEncoder::new();
        let df = DataFrame::new(0, Vec::<Column>::new()).unwrap();
        let err = enc.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_binary_encoder_no_string_columns_errors() {
        let x = Column::from(Series::new("x".into(), &[1.0f64, 2.0, 3.0]));
        let df = DataFrame::new(3, vec![x]).unwrap();

        let mut enc = BinaryEncoder::new();
        let err = enc.fit(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_binary_encoder_non_string_columns_pass_through() {
        let city = Column::from(Series::new("city".into(), &["a", "b", "a", "c"]));
        let price = Column::from(Series::new("price".into(), &[1.5f64, 2.5, 3.5, 4.5]));
        let df = DataFrame::new(4, vec![city, price]).unwrap();

        let mut enc = BinaryEncoder::new();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        // city (3 categories) -> 2 bit columns; price passes through unchanged.
        assert_eq!(result.width(), 3);
        assert_eq!(result.get_column_names()[0].as_str(), "city_bit_0");
        assert_eq!(result.get_column_names()[1].as_str(), "city_bit_1");
        assert_eq!(result.get_column_names()[2].as_str(), "price");
        assert_eq!(result.column("price").unwrap().dtype(), &DataType::Float64);
        let prices: Vec<f64> = result
            .column("price")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(prices, vec![1.5, 2.5, 3.5, 4.5]);
    }

    #[test]
    fn test_binary_encoder_output_dtype_is_uint32() {
        let mut enc = BinaryEncoder::new();
        let df = make_binary_df();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        assert_eq!(
            result.column("color_bit_0").unwrap().dtype(),
            &DataType::UInt32
        );
    }

    #[test]
    fn test_binary_encoder_default_and_missing_column_error() {
        let mut enc = BinaryEncoder::default();
        let df = make_binary_df();
        enc.fit(df).unwrap();

        // Transform a frame missing the fitted columns.
        let other =
            DataFrame::new(2, vec![Column::from(Series::new("x".into(), &["a", "b"]))]).unwrap();
        let err = enc.transform(other).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_binary_encoder_wrong_dtype_at_transform_errors() {
        let mut enc = BinaryEncoder::new();
        let df = make_binary_df();
        enc.fit(df.clone()).unwrap();

        // The fitted column exists but is no longer String at transform time.
        let other = DataFrame::new(
            df.height(),
            vec![Column::from(Series::new(
                "color".into(),
                &[1.0f64, 2.0, 3.0, 4.0],
            ))],
        )
        .unwrap();
        let err = enc.transform(other).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_binary_encoder_all_null_column_skipped() {
        let a = Column::from(Series::new("a".into(), &[None::<&str>, None, None]));
        let b = Column::from(Series::new("b".into(), &["x", "x", "y"]));
        let df = DataFrame::new(3, vec![a, b]).unwrap();

        let mut enc = BinaryEncoder::new();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        // The all-null column contributes no mapping, so it is not encoded and
        // passes through unchanged; only "b" is encoded.
        assert_eq!(result.width(), 2);
        assert!(result.column("a").is_ok());
        assert_eq!(result.column("a").unwrap().dtype(), &DataType::String);
        assert!(result.column("b_bit_0").is_ok());
    }

    #[test]
    fn test_binary_encoder_refit_resets_state() {
        let mut enc = BinaryEncoder::new();
        let df = make_binary_df();
        enc.fit(df.clone()).unwrap();
        let r1 = enc.transform(df.clone()).unwrap();
        assert_eq!(r1.width(), 2);

        // Re-fit on a frame with no string columns must fail and must NOT
        // leave the previous fitted state usable.
        let bad = DataFrame::new(
            2,
            vec![Column::from(Series::new("x".into(), &[1.0f64, 2.0]))],
        )
        .unwrap();
        let err = enc.fit(bad).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));

        let err = enc.transform(df).unwrap_err();
        assert!(matches!(err, Error::NotFitted(_)));
    }

    #[test]
    fn test_binary_encoder_generated_name_collision_errors() {
        // Fitting "a" (2 categories) generates "a_bit_0"; an input column
        // literally named "a_bit_0" would collide -> error, not overwrite.
        let mut enc = BinaryEncoder::new();
        let train =
            DataFrame::new(2, vec![Column::from(Series::new("a".into(), &["x", "y"]))]).unwrap();
        enc.fit(train).unwrap();

        // Pass-through column after the fitted one: the generated name is
        // inserted first and the pass-through insert fails.
        let a = Column::from(Series::new("a".into(), &["x", "y"]));
        let clash = Column::from(Series::new("a_bit_0".into(), &[1.0f64, 2.0]));
        let df = DataFrame::new(2, vec![a, clash]).unwrap();
        let err = enc.transform(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));

        // Reverse ordering: the pass-through name is inserted first and the
        // generated insert fails.
        let a = Column::from(Series::new("a".into(), &["x", "y"]));
        let clash = Column::from(Series::new("a_bit_0".into(), &[1.0f64, 2.0]));
        let df = DataFrame::new(2, vec![clash, a]).unwrap();
        let err = enc.transform(df).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)));
    }

    #[test]
    fn test_binary_encoder_fit_rejects_generated_name_collision() {
        let a = Column::from(Series::new("a".into(), &["x", "y"]));
        let clash = Column::from(Series::new("a_bit_0".into(), &[1.0f64, 2.0]));

        // Both orderings: the colliding column after and before the fitted one.
        for columns in [vec![a.clone(), clash.clone()], vec![clash, a]] {
            let df = DataFrame::new(2, columns).unwrap();
            let mut enc = BinaryEncoder::new();
            let err = enc.fit(df.clone()).unwrap_err();
            assert!(matches!(&err, Error::InvalidInput(m) if m.contains("a_bit_0")));

            let err = enc.transform(df).unwrap_err();
            assert!(matches!(err, Error::NotFitted(_)));
        }
    }

    #[test]
    fn test_binary_encoder_multiple_fitted_columns() {
        // Two fitted String columns are each replaced in place by their bit
        // columns, interleaved with a pass-through column in input order.
        let a = Column::from(Series::new("a".into(), &["x", "y", "x"]));
        let num = Column::from(Series::new("num".into(), &[1.0f64, 2.0, 3.0]));
        let b = Column::from(Series::new("b".into(), &["p", "p", "q"]));
        let df = DataFrame::new(3, vec![a, num, b]).unwrap();

        let mut enc = BinaryEncoder::new();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        // a (2 cats) -> a_bit_0, num passes through, b (2 cats) -> b_bit_0.
        assert_eq!(result.width(), 3);
        assert_eq!(result.get_column_names()[0].as_str(), "a_bit_0");
        assert_eq!(result.get_column_names()[1].as_str(), "num");
        assert_eq!(result.get_column_names()[2].as_str(), "b_bit_0");

        let a_bits: Vec<u32> = result
            .column("a_bit_0")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        let b_bits: Vec<u32> = result
            .column("b_bit_0")
            .unwrap()
            .u32()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        // x=0 -> 0, y=1 -> 1; p=0 -> 0, q=1 -> 1.
        assert_eq!(a_bits, vec![0, 1, 0]);
        assert_eq!(b_bits, vec![0, 0, 1]);
    }

    #[test]
    fn test_one_hot_encoder_skips_non_string_columns() {
        let color = Column::from(Series::new("color".into(), &["red", "blue"]));
        let num = Column::from(Series::new("num".into(), &[1_i32, 2]));
        let df = DataFrame::new(2, vec![color, num]).unwrap();

        let mut enc = OneHotEncoder::new();
        enc.fit(df.clone()).unwrap();
        let result = enc.transform(df).unwrap();

        // Only the string column is encoded; the numeric column is ignored.
        assert_eq!(
            result
                .get_column_names()
                .iter()
                .map(|name| name.as_str())
                .collect::<Vec<_>>(),
            vec!["color_blue", "color_red"]
        );
        let blue: Vec<f64> = result
            .column("color_blue")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        let red: Vec<f64> = result
            .column("color_red")
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(blue, vec![0.0, 1.0]);
        assert_eq!(red, vec![1.0, 0.0]);
    }

    #[test]
    fn test_one_hot_encoder_no_string_columns_errors() {
        let num = Column::from(Series::new("num".into(), &[1_i32, 2]));
        let df = DataFrame::new(2, vec![num]).unwrap();

        let mut enc = OneHotEncoder::new();
        let err = enc.fit(df).unwrap_err();
        match err {
            Error::InvalidInput(msg) => {
                assert!(msg.contains("no string columns"), "got: {msg}");
            }
            other => panic!("expected Error::InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn test_one_hot_encoder_requires_a_string_column() {
        use crate::traits::schema::validate_schema;

        let spec = OneHotEncoder::new().required_schema();
        assert_eq!(spec, SchemaSpec::string_columns(1));
        assert!(validate_schema(&spec, &make_categorical_df()).is_ok());

        // Non-string columns are ignored, matching `fit`, so a mixed frame
        // with at least one String column satisfies the spec.
        let x = Column::from(Series::new("x".into(), &[1.0f64, 2.0, 3.0, 4.0]));
        let mut mixed = make_categorical_df();
        mixed.with_column(x).unwrap();
        assert!(validate_schema(&spec, &mixed).is_ok());

        let numeric = DataFrame::new(
            2,
            vec![Column::from(Series::new("x".into(), &[1.0f64, 2.0]))],
        )
        .unwrap();
        let msg = validate_schema(&spec, &numeric).unwrap_err().to_string();
        assert!(
            msg.contains("Require >= 1 String columns, found 0"),
            "message: {msg}"
        );

        let empty = DataFrame::empty();
        assert!(validate_schema(&spec, &empty).is_err());

        // After fit the spec names the fitted columns, so dropping one is
        // caught up front instead of failing inside transform.
        let mut enc = OneHotEncoder::new();
        enc.fit(make_categorical_df()).unwrap();
        let fitted = enc.required_schema();
        assert_eq!(
            fitted,
            SchemaSpec::exact(&[("color", DataType::String), ("size", DataType::String)])
        );
        let only_color = DataFrame::new(
            2,
            vec![Column::from(Series::new("color".into(), &["red", "blue"]))],
        )
        .unwrap();
        let msg = validate_schema(&fitted, &only_color)
            .unwrap_err()
            .to_string();
        assert!(msg.contains("Missing column 'size'"), "message: {msg}");
    }

    /// #392: the dense output is rows times one-hot columns, so `transform`
    /// rejects one over `max_output_cells` before allocating it, and an
    /// output exactly at the budget is unchanged.
    #[test]
    fn test_one_hot_rejects_output_over_max_output_cells() {
        let df = make_categorical_df();
        // 4 rows x (3 colors + 3 sizes) = 24 cells.
        let mut over = OneHotEncoder::new().max_output_cells(23);
        over.fit(df.clone()).unwrap();
        let err = over.transform(df.clone()).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("OneHotEncoder: the dense output"), "{msg}");
        assert!(msg.contains("24 cells"), "{msg}");

        let mut exact = OneHotEncoder::new().max_output_cells(24);
        exact.fit(df.clone()).unwrap();
        let mut default = OneHotEncoder::new();
        default.fit(df.clone()).unwrap();
        assert_eq!(
            exact.transform(df.clone()).unwrap(),
            default.transform(df).unwrap()
        );
    }

    /// #392: the budget counts the columns `transform` emits, so categories
    /// removed by `drop_first` do not count against it.
    #[test]
    fn test_one_hot_budget_counts_dropped_categories_out() {
        let df = make_categorical_df();
        // drop_first leaves 2 colors + 2 sizes: 4 rows x 4 columns = 16 cells.
        let mut enc = OneHotEncoder::new().drop_first(true).max_output_cells(16);
        enc.fit(df.clone()).unwrap();
        assert_eq!(enc.transform(df).unwrap().width(), 4);
    }

    #[test]
    fn test_one_hot_name_budget_applies_to_fit_transform_and_projection() {
        let df = DataFrame::new(
            2,
            vec![Column::from(Series::new("été".into(), &["猫", "a"]))],
        )
        .unwrap();
        let input = ["été".to_owned()];
        // "été_a" is 7 bytes and "été_猫" is 9 bytes; either fits alone.
        let mut enc = OneHotEncoder::new().max_output_name_bytes(16);
        enc.fit(df.clone()).unwrap();
        assert_eq!(enc.feature_names_out(&input).unwrap(), ["été_a", "été_猫"]);
        let out = enc.transform(df.clone()).unwrap();
        assert_eq!(out.get_column_names(), &["été_a", "été_猫"]);

        let mut limited = enc.max_output_name_bytes(15);
        for err in [
            limited.transform(df.clone()).unwrap_err(),
            limited.feature_names_out(&input).unwrap_err(),
            limited.fit(df.clone()).unwrap_err(),
        ] {
            assert!(matches!(err, Error::InvalidInput(_)), "{err}");
            assert!(
                err.to_string()
                    .contains("max_output_name_bytes budget of 15"),
                "{err}"
            );
        }
        assert!(matches!(
            limited.feature_names_out(&input),
            Err(Error::NotFitted(_))
        ));

        let mut dropped = limited.drop_first(true).max_output_name_bytes(9);
        dropped.fit(df.clone()).unwrap();
        assert_eq!(dropped.feature_names_out(&input).unwrap(), ["été_猫"]);
        assert_eq!(
            dropped.transform(df).unwrap().get_column_names(),
            &["été_猫"]
        );
    }
}
