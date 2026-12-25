//! Automatic feature type detection.
//!
//! [`AutoTypeDetector`] infers the semantic type of each column and
//! applies appropriate transformations (e.g., one-hot for low-cardinality
//! strings, pass-through for floats).

use crate::pipeline::DataFrameTransformer;
use crate::preprocessing::encoder::OneHotEncoder;
use crate::preprocessing::feature_hasher::FeatureHasher;
use crate::traits::FeatureNamesOut;
use crate::traits::output_names::ensure_fitted;
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::DEFAULT_MAX_OUTPUT_CELLS;
use polars::prelude::*;

/// How to treat each detected column type.
#[derive(Clone, Debug, PartialEq)]
pub enum ColumnType {
    /// Pass through unchanged.
    ///
    /// This covers every numeric dtype (`Float64`, `Float32`, `Int8`..=`Int64`,
    /// `UInt8`..=`UInt64`), which are forwarded with their original dtype and
    /// values — no scaling, imputation, or widening is applied. `String`
    /// columns whose values are at least `numeric_string_threshold` parseable
    /// as numbers or ISO 8601 dates land here too, and are likewise forwarded
    /// untouched as strings. Scaling stays explicit and up to the caller.
    Numeric,
    /// One-hot encode (low-cardinality strings).
    Categorical,
    /// Feature hashing (high-cardinality strings).
    HighCardinality,
}

/// How many non-null string values per column are inspected when deciding
/// whether a `String` column really holds numbers or dates. The first
/// [`NUMERIC_STRING_SAMPLE`] non-null values in frame order are used, so
/// detection is deterministic.
const NUMERIC_STRING_SAMPLE: usize = 1000;

/// `true` for the numeric dtypes the detector matches explicitly. Every other
/// dtype falls through to the same `ColumnType::Numeric` catch-all arm.
fn is_numeric_dtype(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float32
            | DataType::Float64
    )
}

/// `true` when a value parses as a number or matches an ISO 8601 date /
/// datetime. The value is whitespace-trimmed first, so `" 42 "` counts; note
/// that a bare `" 42 ".parse::<f64>()` by a caller does not.
///
/// Counting as a number means `f64::from_str` accepts the trimmed value —
/// including signs, exponents, and the non-finite spellings `inf`, `infinity`,
/// `NaN` (case-insensitive), and overflow such as `1e400`. Empty and
/// whitespace-only strings do not count.
fn parses_as_number_or_date(value: &str) -> bool {
    let trimmed = value.trim();
    trimmed.parse::<f64>().is_ok() || is_iso_datetime(trimmed)
}

/// `true` for `YYYY-MM-DD` or `YYYY-MM-DDTHH:MM:SS` with a real calendar day
/// and a valid time of day.
///
/// Only these two layouts are supported — fractional seconds, timezone
/// suffixes, a space as the date/time separator, and every non-ISO layout are
/// deliberately out of scope, as are currency symbols and thousands
/// separators (`"$1.5"`, `"1,234.5"`).
fn is_iso_datetime(value: &str) -> bool {
    if !value.is_ascii() || (value.len() != 10 && value.len() != 19) {
        return false;
    }
    let (date, rest) = value.split_at(10);
    if !date.bytes().enumerate().all(|(i, b)| {
        if i == 4 || i == 7 {
            b == b'-'
        } else {
            b.is_ascii_digit()
        }
    }) {
        return false;
    }
    let (Ok(year), Ok(month), Ok(day)) = (
        date[0..4].parse::<i32>(),
        date[5..7].parse::<u32>(),
        date[8..10].parse::<u32>(),
    ) else {
        return false;
    };
    if !(1..=12).contains(&month) || day < 1 || day > days_in_month(year, month) {
        return false;
    }
    let Some(time) = rest.strip_prefix('T') else {
        return rest.is_empty();
    };
    if time.len() != 8 {
        return false;
    }
    let parts: Vec<&str> = time.split(':').collect();
    if parts.len() != 3
        || !parts
            .iter()
            .all(|p| p.len() == 2 && p.bytes().all(|b| b.is_ascii_digit()))
    {
        return false;
    }
    let (Ok(hour), Ok(minute), Ok(second)) = (
        parts[0].parse::<u32>(),
        parts[1].parse::<u32>(),
        parts[2].parse::<u32>(),
    ) else {
        return false;
    };
    hour < 24 && minute < 60 && second < 60
}

fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 => 29,
        2 => 28,
        _ => 0,
    }
}

/// Decide from a deterministic sample whether a `String` column is really
/// numeric. An empty sample (all-null column) is never numeric, which also
/// avoids dividing by zero.
fn looks_numeric(ca: &StringChunked, threshold: f64) -> bool {
    let mut sampled = 0usize;
    let mut parsed = 0usize;
    for value in ca.iter().flatten().take(NUMERIC_STRING_SAMPLE) {
        sampled += 1;
        if parses_as_number_or_date(value) {
            parsed += 1;
        }
    }
    sampled > 0 && (parsed as f64 / sampled as f64) >= threshold
}

/// Auto-detect column types apply default transformations.
///
/// Detection rules:
/// - Any numeric dtype (`Float64`, `Float32`, `Int8`..=`Int64`, `UInt8`..=`UInt64`)
///   → `Numeric`, passed through **untouched** (no scaling, imputation, or
///   widening is applied)
/// - `String` whose first 1000 non-null values are at least
///   `numeric_string_threshold` (default `0.95`) parseable as `f64` or as an
///   ISO 8601 date/datetime → `Numeric`, passed through untouched (still a
///   `String` column; parsing it is up to the caller). Values are trimmed
///   before parsing, empty strings never count, and a column with no non-null
///   value at all is never numeric (it falls back to the categorical path below,
///   where `OneHotEncoder` rejects a column with no observed value)
/// - other `String` with < `cat_threshold` unique values → `Categorical` (one-hot)
/// - other `String` with ≥ `cat_threshold` unique values → `HighCardinality`
///   (hashed into `<column>_hashed_0` .. `<column>_hashed_{n-1}`)
/// - any other dtype → `Numeric` passthrough, as before
///
/// Output columns follow the fitted `DataFrame` column order: numeric columns
/// remain in their relative positions while categorical and high-cardinality
/// columns are replaced in-place by their encoded expansions.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::auto_type::AutoTypeDetector;
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let num = Column::from(Series::new("num".into(), &[1.0_f64, 2.0, 3.0]));
/// let cat = Column::from(Series::new("cat".into(), &["a", "b", "a"]));
/// let df = DataFrame::new(3, vec![num, cat])?;
///
/// let mut atd = AutoTypeDetector::new();
/// atd.fit(df.clone())?;
/// let typed = atd.transform(df)?;
/// assert_eq!(typed.height(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct AutoTypeDetector {
    fitted: bool,
    cat_threshold: usize,
    hash_buckets: usize,
    max_output_cells: usize,
    numeric_string_threshold: f64,
    column_types: Option<Vec<(String, ColumnType)>>,
    /// Fitted sub-transformers for the non-numeric columns, in frame order.
    /// Learned once during `fit` and reused on every `transform` call so the
    /// learned categories / hash mapping do not drift with the transform data.
    encoders: Option<Vec<(String, Box<dyn DataFrameTransformer>)>>,
}

impl AutoTypeDetector {
    /// Create a new detector with defaults: `cat_threshold = 20`,
    /// `hash_buckets = 100`, `max_output_cells = DEFAULT_MAX_OUTPUT_CELLS`,
    /// and `numeric_string_threshold = 0.95`.
    pub fn new() -> Self {
        Self {
            fitted: false,
            cat_threshold: 20,
            hash_buckets: 100,
            max_output_cells: DEFAULT_MAX_OUTPUT_CELLS,
            numeric_string_threshold: 0.95,
            column_types: None,
            encoders: None,
        }
    }

    /// Set the maximum unique values for a string column to be treated
    /// as categorical (one-hot). Default: 20.
    ///
    /// The threshold decides the fitted plan, so changing it after a
    /// successful fit clears that plan and requires a fresh fit.
    pub fn cat_threshold(mut self, value: usize) -> Self {
        if self.cat_threshold != value {
            self.cat_threshold = value;
            self.reset_fit();
        }
        self
    }

    /// Set the number of hash buckets for high-cardinality columns. Default: 100.
    ///
    /// The bucket count is baked into the fitted hasher, so changing it after
    /// a successful fit clears the plan and requires a fresh fit.
    pub fn hash_buckets(mut self, value: usize) -> Self {
        if self.hash_buckets != value {
            self.hash_buckets = value;
            self.reset_fit();
        }
        self
    }

    /// Discard the plan and encoders learned by the previous fit.
    fn reset_fit(&mut self) {
        self.fitted = false;
        self.column_types = None;
        self.encoders = None;
    }

    /// Set the output-cell budget for each categorical or hashed column.
    ///
    /// The internal [`OneHotEncoder`] rejects an output of more than `value`
    /// cells (rows times one-hot columns) with [`Error::InvalidInput`] before
    /// allocating it; [`AutoTypeDetector::transform`] keeps that variant and
    /// adds the column name to the encoder's message. The internal
    /// [`FeatureHasher`] gets the same budget for rows times hash buckets and
    /// checks it at fit too; [`Fit::fit`] reports that as
    /// [`Error::Computation`] with the column name. Default:
    /// [`DEFAULT_MAX_OUTPUT_CELLS`].
    ///
    /// The budget is read when [`Fit::fit`] builds the internal encoders.
    /// Changing it after a successful fit clears the fitted plan and requires
    /// a fresh fit before transforming.
    pub fn max_output_cells(mut self, value: usize) -> Self {
        if self.max_output_cells != value {
            self.max_output_cells = value;
            self.reset_fit();
        }
        self
    }

    /// Set the fraction of sampled non-null string values that must parse as
    /// `f64` or an ISO 8601 date/datetime for a `String` column to be
    /// classified [`ColumnType::Numeric`]. Default: `0.95`.
    ///
    /// Up to `NUMERIC_STRING_SAMPLE` non-null values per column are sampled, in
    /// frame order. A threshold of `0.0` classifies every string column with at
    /// least one non-empty value as `Numeric`; the value is only checked in
    /// [`Fit::fit`], which rejects `NaN` and anything outside `0.0..=1.0` with
    /// [`Error::InvalidInput`]. Changing it after a successful fit clears the
    /// fitted plan and requires a fresh fit.
    pub fn numeric_string_threshold(mut self, value: f64) -> Self {
        if self.numeric_string_threshold.to_bits() != value.to_bits() {
            self.numeric_string_threshold = value;
            self.reset_fit();
        }
        self
    }

    /// Return the inferred column types.
    pub fn column_types(&self) -> Option<&[(String, ColumnType)]> {
        self.column_types.as_deref()
    }
}

impl Default for AutoTypeDetector {
    fn default() -> Self {
        Self::new()
    }
}

/// The output name of a hashed column: its source column, then the hasher's
/// `hashed_<i>`, so two hashed columns never share a name (#260).
fn hashed_name(column: &str, hashed: &str) -> String {
    format!("{column}_{hashed}")
}

impl AutoTypeDetector {
    /// Classify every column and fit its encoder, without checking that the
    /// encoders' output names are distinct. `AutoPipeline` needs only the
    /// classification and builds its own encoders.
    pub(crate) fn detect(&mut self, x: &DataFrame) -> Result<()> {
        // Reset first so a failed fit cannot leave a stale plan usable by a
        // later transform.
        self.reset_fit();

        if self.numeric_string_threshold.is_nan()
            || !(0.0..=1.0).contains(&self.numeric_string_threshold)
        {
            return Err(Error::InvalidInput(format!(
                "AutoTypeDetector.fit: numeric_string_threshold must be in 0.0..=1.0, got {}",
                self.numeric_string_threshold
            )));
        }

        if x.width() == 0 {
            return Err(Error::InvalidInput(
                "AutoTypeDetector.fit received a DataFrame with 0 columns. \
                 Provide at least one column to detect."
                    .into(),
            ));
        }
        if x.height() == 0 {
            return Err(Error::InvalidInput(
                "AutoTypeDetector.fit received a DataFrame with 0 rows. \
                 Provide at least one row to detect."
                    .into(),
            ));
        }

        let mut types = Vec::new();
        let mut encoders: Vec<(String, Box<dyn DataFrameTransformer>)> = Vec::new();

        for col in x.columns() {
            let name = col.name().to_string();
            let dtype = col.dtype();

            let detected = match dtype {
                dt if is_numeric_dtype(dt) => ColumnType::Numeric,
                dt if dt == &DataType::String => {
                    let ca = col.as_materialized_series().str().map_err(|_| {
                        Error::Computation(format!("could not read string column '{}'", name))
                    })?;
                    if looks_numeric(ca, self.numeric_string_threshold) {
                        ColumnType::Numeric
                    } else {
                        let n_unique = ca
                            .iter()
                            .flatten()
                            .collect::<std::collections::HashSet<_>>()
                            .len();
                        if n_unique < self.cat_threshold {
                            ColumnType::Categorical
                        } else {
                            ColumnType::HighCardinality
                        }
                    }
                }
                // Booleans, dates, datetimes, lists, ... — anything left passes
                // through untouched, same as the numeric dtypes above.
                _ => ColumnType::Numeric,
            };

            // For non-numeric columns, fit the corresponding sub-transformer on
            // the fit data now, so transform() never has to re-fit.
            match detected {
                ColumnType::Categorical => {
                    let subset = x
                        .select([name.as_str()])
                        .map_err(|e| Error::Computation(e.to_string()))?;
                    let mut enc = OneHotEncoder::new().max_output_cells(self.max_output_cells);
                    enc.fit(subset).map_err(|e| {
                        Error::Computation(format!(
                            "AutoType.fit: one-hot failed on '{}': {}",
                            name, e
                        ))
                    })?;
                    encoders.push((name.clone(), Box::new(enc)));
                }
                ColumnType::HighCardinality => {
                    let subset = x
                        .select([name.as_str()])
                        .map_err(|e| Error::Computation(e.to_string()))?;
                    let mut fh = FeatureHasher::new(&[name.as_str()], self.hash_buckets)
                        .max_output_cells(self.max_output_cells);
                    fh.fit(subset).map_err(|e| {
                        Error::Computation(format!(
                            "AutoType.fit: hashing failed on '{}': {}",
                            name, e
                        ))
                    })?;
                    encoders.push((name.clone(), Box::new(fh)));
                }
                ColumnType::Numeric => {}
            }

            types.push((name, detected));
        }

        self.column_types = Some(types);
        self.encoders = Some(encoders);
        self.fitted = true;
        Ok(())
    }
}

impl Fit<DataFrame> for AutoTypeDetector {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.detect(&x)?;

        // A generated name can still equal another output (a one-hot `cat_a`
        // next to an input column `cat_a`), and every transform would then fail
        // building its frame. Reject that plan now.
        let input: Vec<String> = x.get_column_names().iter().map(|n| n.to_string()).collect();
        let planned = self.feature_names_out(&input)?;
        let mut seen = std::collections::HashSet::with_capacity(planned.len());
        if let Some(name) = planned.iter().find(|name| !seen.insert(name.as_str())) {
            self.reset_fit();
            return Err(Error::InvalidInput(format!(
                "AutoTypeDetector.fit: output column '{name}' would be produced more than once. \
                 Categorical columns are one-hot encoded as <column>_<value> and \
                 high-cardinality columns hashed as <column>_hashed_<i>, so rename the input \
                 column that collides with a generated name."
            )));
        }
        Ok(())
    }
}

impl Transform<DataFrame> for AutoTypeDetector {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted("AutoTypeDetector".into()));
        }
        let types = self
            .column_types
            .as_ref()
            .ok_or_else(|| Error::NotFitted("AutoTypeDetector has not been fitted.".into()))?;
        let encoders = self
            .encoders
            .as_ref()
            .ok_or_else(|| Error::NotFitted("AutoTypeDetector has not been fitted.".into()))?;
        let mut out_cols: Vec<Column> = Vec::new();

        for (name, ctype) in types {
            match ctype {
                ColumnType::Numeric => {
                    let col = x.column(name.as_str()).map_err(|_| {
                        Error::InvalidInput(format!(
                            "AutoTypeDetector.transform: input column '{name}' not found."
                        ))
                    })?;
                    out_cols.push(col.clone());
                }
                ColumnType::Categorical | ColumnType::HighCardinality => {
                    // Sub-transformers were fitted during `fit`; reuse them so
                    // learned categories / hash mapping are stable across calls.
                    let enc = encoders
                        .iter()
                        .find(|(n, _)| n == name)
                        .map(|(_, e)| e)
                        .ok_or_else(|| {
                            Error::Computation(format!(
                                "AutoTypeDetector: no fitted encoder for column '{}'",
                                name
                            ))
                        })?;
                    let subset = x.select([name.as_str()]).map_err(|_| {
                        Error::InvalidInput(format!(
                            "AutoTypeDetector.transform: input column '{name}' not found."
                        ))
                    })?;
                    let out = enc.transform(subset).map_err(|e| {
                        let context = |msg: String| {
                            format!("AutoTypeDetector.transform: '{name}' failed: {msg}")
                        };
                        match e {
                            Error::InvalidInput(msg) => Error::InvalidInput(context(msg)),
                            Error::NotFitted(msg) => Error::NotFitted(context(msg)),
                            Error::Computation(msg) => Error::Computation(context(msg)),
                        }
                    })?;
                    for col in out.columns() {
                        let mut col = col.clone();
                        if matches!(ctype, ColumnType::HighCardinality) {
                            col.rename(hashed_name(name, col.name()).into());
                        }
                        out_cols.push(col);
                    }
                }
            }
        }

        if out_cols.is_empty() {
            return Err(Error::Computation(
                "AutoTypeDetector produced no output columns.".into(),
            ));
        }

        DataFrame::new(x.height(), out_cols).map_err(|e| Error::Computation(e.to_string()))
    }
}

impl FeatureNamesOut for AutoTypeDetector {
    /// The fit-time plan, with each categorical column replaced by its
    /// encoder's generated names in place.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        ensure_fitted(self.fitted, "AutoTypeDetector")?;
        let types = self.column_types.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "AutoTypeDetector has not been fitted. \
                 Call .fit(dataframe) before .feature_names_out()."
                    .into(),
            )
        })?;
        let encoders = self.encoders.as_ref().ok_or_else(|| {
            Error::NotFitted(
                "AutoTypeDetector has not been fitted. \
                 Call .fit(dataframe) before .feature_names_out()."
                    .into(),
            )
        })?;
        let input: std::collections::HashSet<&str> =
            input_columns.iter().map(String::as_str).collect();
        let mut out = Vec::new();
        for (name, ctype) in types {
            match ctype {
                ColumnType::Numeric => {
                    if !input.contains(name.as_str()) {
                        return Err(Error::InvalidInput(format!(
                            "AutoTypeDetector.feature_names_out: input column '{name}' not found."
                        )));
                    }
                    out.push(name.clone());
                }
                ColumnType::Categorical | ColumnType::HighCardinality => {
                    if !input.contains(name.as_str()) {
                        return Err(Error::InvalidInput(format!(
                            "AutoTypeDetector.feature_names_out: input column '{name}' not found."
                        )));
                    }
                    let encoder = encoders
                        .iter()
                        .find(|(n, _)| n == name)
                        .map(|(_, e)| e)
                        .ok_or_else(|| {
                            Error::Computation(format!(
                                "AutoTypeDetector: no fitted encoder for column '{}'",
                                name
                            ))
                        })?;
                    let names = encoder.feature_names_out(std::slice::from_ref(name))?;
                    if matches!(ctype, ColumnType::HighCardinality) {
                        out.extend(names.iter().map(|n| hashed_name(name, n)));
                    } else {
                        out.extend(names);
                    }
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_df() -> DataFrame {
        let num = Column::from(Series::new("num".into(), &[1.0f64, 2.0, 3.0]));
        let cat = Column::from(Series::new("cat".into(), &["a", "b", "a"]));
        let high = Column::from(Series::new("high".into(), &["x1", "x2", "x3"]));
        DataFrame::new(3, vec![num, cat, high]).unwrap()
    }

    /// #198: a fitted numeric column missing at transform is an error, not
    /// silently dropped, in `transform` and `feature_names_out` alike.
    #[test]
    fn test_missing_numeric_column_is_rejected() {
        let mut atd = AutoTypeDetector::new().cat_threshold(5);
        let df = make_test_df();
        atd.fit(df.clone()).unwrap();
        let without_num = df.drop("num").unwrap();
        match atd.transform(without_num).unwrap_err() {
            Error::InvalidInput(msg) => assert!(msg.contains("'num' not found"), "{msg}"),
            other => panic!("expected InvalidInput, got {other:?}"),
        }
        let without_cat = df.drop("cat").unwrap();
        match atd.transform(without_cat).unwrap_err() {
            Error::InvalidInput(msg) => assert!(msg.contains("'cat' not found"), "{msg}"),
            other => panic!("expected InvalidInput, got {other:?}"),
        }
        let names = ["cat".to_string(), "high".to_string()];
        assert!(matches!(
            atd.feature_names_out(&names),
            Err(Error::InvalidInput(_))
        ));
    }

    /// #267: every setter that shapes the fitted plan clears it when the
    /// value changes; setting the current value keeps the fit.
    #[test]
    fn test_plan_setters_after_fit_require_refit() {
        let df = make_test_df();
        let setters: [fn(AutoTypeDetector) -> AutoTypeDetector; 3] = [
            |d| d.cat_threshold(2),
            |d| d.hash_buckets(4),
            |d| d.numeric_string_threshold(0.5),
        ];
        for set in setters {
            let mut atd = AutoTypeDetector::new();
            atd.fit(df.clone()).unwrap();
            let atd = set(atd);
            assert!(matches!(
                atd.transform(df.clone()),
                Err(Error::NotFitted(_))
            ));
        }

        let mut atd = AutoTypeDetector::new();
        atd.fit(df.clone()).unwrap();
        let atd = atd
            .cat_threshold(20)
            .hash_buckets(100)
            .numeric_string_threshold(0.95);
        assert!(atd.transform(df).is_ok());
    }

    #[test]
    fn test_auto_type_detect_and_transform() {
        let mut atd = AutoTypeDetector::new().cat_threshold(5).hash_buckets(8);
        let df = make_test_df();
        atd.fit(df.clone()).unwrap();

        // `cat` has 2 uniques (< threshold 5) -> Categorical; `high` has 3
        // uniques but threshold is 5 so also Categorical here. Bump threshold
        // down to push `high` into HighCardinality.
        let types: std::collections::HashMap<&str, ColumnType> = atd
            .column_types()
            .unwrap()
            .iter()
            .map(|(n, t)| (n.as_str(), t.clone()))
            .collect();
        assert_eq!(types.get("num"), Some(&ColumnType::Numeric));
        assert_eq!(types.get("cat"), Some(&ColumnType::Categorical));

        let out = atd.transform(df).unwrap();
        assert!(out.width() >= 1);
        assert_eq!(out.height(), 3);
    }

    /// #613: the detector forwards its budget to the feature hasher it builds.
    #[test]
    fn test_max_output_cells_budget_is_forwarded_to_the_feature_hasher() {
        // 4 distinct values over cat_threshold(2) are hashed into 3
        // buckets: 4 rows x 3 buckets = 12 cells, checked at fit.
        let df = string_df("s", &["a", "b", "c", "d"]);
        let detector = || AutoTypeDetector::new().cat_threshold(2).hash_buckets(3);
        let err = detector().max_output_cells(11).fit(df.clone()).unwrap_err();
        assert!(matches!(err, Error::Computation(_)), "{err:?}");
        assert!(
            err.to_string().contains("max_output_cells budget of 11"),
            "{err}"
        );

        let mut exact = detector().max_output_cells(12);
        exact.fit(df.clone()).unwrap();
        assert_eq!(exact.transform(df).unwrap().width(), 3);
    }

    /// #404: the detector forwards its one-hot budget to the encoder it
    /// builds, and the default budget leaves a small output unchanged.
    #[test]
    fn test_max_output_cells_budget_is_forwarded_to_the_one_hot_encoder() {
        let df = string_df("s", &["a", "b", "c", "a"]);
        // 4 rows x 3 categories = 12 cells.
        let mut over = AutoTypeDetector::new().max_output_cells(11);
        over.fit(df.clone()).unwrap();
        let err = over.transform(df.clone()).unwrap_err();
        // The encoder returns InvalidInput; the detector keeps the variant and
        // adds the column context to the message.
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let msg = err.to_string();
        assert!(msg.contains("max_output_cells budget of 11"), "{msg}");
        assert!(msg.contains("12 cells"), "{msg}");

        let mut exact = AutoTypeDetector::new().max_output_cells(12);
        exact.fit(df.clone()).unwrap();
        assert_eq!(exact.transform(df.clone()).unwrap().width(), 3);

        let mut default = AutoTypeDetector::new();
        assert_eq!(
            default.max_output_cells, DEFAULT_MAX_OUTPUT_CELLS,
            "the default budget must not change"
        );
        default.fit(df.clone()).unwrap();
        assert!(
            default
                .transform(df.clone())
                .unwrap()
                .equals_missing(&exact.transform(df.clone()).unwrap())
        );

        let mut changed = exact.max_output_cells(11);
        assert!(matches!(
            changed.transform(df.clone()),
            Err(Error::NotFitted(_))
        ));
        changed.fit(df.clone()).unwrap();
        assert!(
            changed
                .transform(df)
                .unwrap_err()
                .to_string()
                .contains("max_output_cells budget of 11")
        );
    }

    /// Regression: `transform` used to re-fit its sub-transformers on every
    /// call, so learned categories could drift. Verify two consecutive
    /// transforms on the same data produce identical output schemas.
    #[test]
    fn test_auto_type_transform_is_idempotent() {
        let mut atd = AutoTypeDetector::new().cat_threshold(5).hash_buckets(8);
        let df = make_test_df();
        atd.fit(df.clone()).unwrap();

        let out1 = atd.transform(df.clone()).unwrap();
        let out2 = atd.transform(df).unwrap();

        let names1: Vec<String> = out1
            .get_column_names()
            .iter()
            .map(|s| s.to_string())
            .collect();
        let names2: Vec<String> = out2
            .get_column_names()
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(
            names1, names2,
            "transform schema must be stable across calls"
        );
        assert_eq!(out1.height(), out2.height());
    }

    #[test]
    fn test_unseen_category_preserves_invalid_input() {
        let mut atd = AutoTypeDetector::new().cat_threshold(5);
        atd.fit(string_df("city", &["Lima", "Oslo", "Lima"]))
            .unwrap();

        let err = atd
            .transform(string_df("city", &["Oslo", "Tokyo"]))
            .unwrap_err();
        assert!(
            matches!(&err, Error::InvalidInput(msg)
                if msg.contains("AutoTypeDetector.transform")
                    && msg.contains("city")
                    && msg.contains("Tokyo")),
            "{err:?}"
        );
    }

    #[test]
    fn test_auto_type_not_fitted() {
        let atd = AutoTypeDetector::new();
        let df = make_test_df();
        assert!(atd.transform(df).is_err());
    }

    fn string_df(name: &str, values: &[&str]) -> DataFrame {
        DataFrame::new(
            values.len(),
            vec![Column::from(Series::new(name.into(), values))],
        )
        .unwrap()
    }

    fn detected(atd: &AutoTypeDetector, name: &str) -> ColumnType {
        atd.column_types()
            .unwrap()
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, t)| t.clone())
            .unwrap()
    }

    #[test]
    fn test_numeric_strings_are_numeric() {
        let mut atd = AutoTypeDetector::new();
        atd.fit(string_df("s", &["1.5", "42", "3.25"])).unwrap();
        assert_eq!(detected(&atd, "s"), ColumnType::Numeric);
    }

    #[test]
    fn test_mixed_strings_below_threshold_stay_categorical() {
        let mut atd = AutoTypeDetector::new();
        atd.fit(string_df("s", &["1.5", "abc"])).unwrap();
        assert_eq!(detected(&atd, "s"), ColumnType::Categorical);
    }

    #[test]
    fn test_threshold_boundary_is_inclusive() {
        // 19 of 20 values parse: ratio 0.95 == default threshold -> Numeric.
        let mut values: Vec<String> = (0..19).map(|i| i.to_string()).collect();
        values.push("abc".to_string());
        let refs: Vec<&str> = values.iter().map(String::as_str).collect();
        let mut atd = AutoTypeDetector::new();
        atd.fit(string_df("s", &refs)).unwrap();
        assert_eq!(detected(&atd, "s"), ColumnType::Numeric);
    }

    #[test]
    fn test_empty_string_is_a_parse_failure() {
        let mut atd = AutoTypeDetector::new();
        atd.fit(string_df("s", &["1.5", "", "42"])).unwrap();
        assert_eq!(detected(&atd, "s"), ColumnType::Categorical);

        let mut lenient = AutoTypeDetector::new().numeric_string_threshold(0.6);
        lenient.fit(string_df("s", &["1.5", "", "42"])).unwrap();
        assert_eq!(detected(&lenient, "s"), ColumnType::Numeric);
    }

    #[test]
    fn test_iso_date_strings_pass_through() {
        let mut atd = AutoTypeDetector::new();
        atd.fit(string_df(
            "s",
            &["2024-01-01", "2024-02-02", "2024-03-03T10:00:00"],
        ))
        .unwrap();
        assert_eq!(detected(&atd, "s"), ColumnType::Numeric);
    }

    #[test]
    fn test_currency_and_thousands_separators_are_out_of_scope() {
        let mut atd = AutoTypeDetector::new();
        atd.fit(string_df("s", &["$1.5", "1,234.5"])).unwrap();
        assert_eq!(detected(&atd, "s"), ColumnType::Categorical);
    }

    #[test]
    fn test_numeric_string_threshold_builder_changes_outcome() {
        let df = string_df("s", &["1", "2", "3", "4", "abc", "def"]);
        let mut strict = AutoTypeDetector::new();
        strict.fit(df.clone()).unwrap();
        assert_eq!(detected(&strict, "s"), ColumnType::Categorical);

        let mut lenient = AutoTypeDetector::new().numeric_string_threshold(0.5);
        lenient.fit(df).unwrap();
        assert_eq!(detected(&lenient, "s"), ColumnType::Numeric);
    }

    #[test]
    fn test_integer_subtypes_pass_through_as_numeric() {
        // `polars`' non-default `dtype-*` features gate the narrow integer
        // chunked types, so probe the ones this crate's dependency set can
        // build and assert the routing for every dtype name the detector lists.
        let mut cols = vec![
            Column::from(Series::new("f32".into(), &[1.0f32, 2.0, 3.0])),
            Column::from(Series::new("f64".into(), &[1.0f64, 2.0, 3.0])),
            Column::from(Series::new("i32".into(), &[1i32, 2, 3])),
            Column::from(Series::new("i64".into(), &[1i64, 2, 3])),
            Column::from(Series::new("u32".into(), &[1u32, 2, 3])),
            Column::from(Series::new("u64".into(), &[1u64, 2, 3])),
        ];
        let df = DataFrame::new(3, std::mem::take(&mut cols)).unwrap();

        let mut atd = AutoTypeDetector::new();
        atd.fit(df.clone()).unwrap();
        for name in ["f32", "f64", "i32", "i64", "u32", "u64"] {
            assert_eq!(detected(&atd, name), ColumnType::Numeric, "{name}");
        }

        // Untouched means the dtypes survive the transform unscaled.
        let out = atd.transform(df).unwrap();
        assert_eq!(out.column("f32").unwrap().dtype(), &DataType::Float32);
        assert_eq!(out.column("u32").unwrap().dtype(), &DataType::UInt32);
        assert_eq!(out.column("i64").unwrap().dtype(), &DataType::Int64);
    }

    #[test]
    fn test_all_null_string_column_is_not_numeric() {
        let series = Series::new("s".into(), &[None::<&str>, None]);
        let ca = series.str().unwrap();
        // An empty sample never clears the threshold — no divide by zero.
        assert!(!looks_numeric(ca, 0.95));
        assert!(!looks_numeric(ca, 0.0));

        // Fitting such a frame must not panic; the detector falls back to the
        // categorical path, which the one-hot encoder rejects for a column with
        // no observed value.
        let col = Column::from(series);
        let df = DataFrame::new(2, vec![col]).unwrap();
        let mut atd = AutoTypeDetector::new();
        assert!(atd.fit(df).is_err());
    }

    #[test]
    fn test_detection_is_deterministic() {
        let df = string_df("s", &["1.5", "42", "3.25"]);
        let mut a = AutoTypeDetector::new();
        let mut b = AutoTypeDetector::new();
        a.fit(df.clone()).unwrap();
        b.fit(df).unwrap();
        assert_eq!(a.column_types().unwrap(), b.column_types().unwrap());
    }

    #[test]
    fn test_padded_numbers_count_as_numeric() {
        let mut atd = AutoTypeDetector::new();
        atd.fit(string_df("s", &[" 42 ", "1.5", "\t3.25\n"]))
            .unwrap();
        assert_eq!(detected(&atd, "s"), ColumnType::Numeric);
    }

    #[test]
    fn test_leap_day_is_a_date_but_a_bogus_day_is_not() {
        let mut lenient = AutoTypeDetector::new();
        lenient
            .fit(string_df("s", &["2024-02-29", "2024-01-31", "2023-11-30"]))
            .unwrap();
        assert_eq!(detected(&lenient, "s"), ColumnType::Numeric);

        let mut bogus = AutoTypeDetector::new();
        bogus
            .fit(string_df("s", &["2023-02-29", "2023-02-30", "2023-13-01"]))
            .unwrap();
        assert_eq!(detected(&bogus, "s"), ColumnType::Categorical);

        let mut impossible_time = AutoTypeDetector::new();
        impossible_time
            .fit(string_df(
                "s",
                &["2024-01-01T24:00:00", "2024-01-01T00:60:00"],
            ))
            .unwrap();
        assert_eq!(detected(&impossible_time, "s"), ColumnType::Categorical);
    }

    #[test]
    fn test_out_of_range_numeric_string_threshold_is_rejected() {
        for bad in [f64::NAN, -0.1, 1.5] {
            let mut atd = AutoTypeDetector::new().numeric_string_threshold(bad);
            let err = atd.fit(string_df("s", &["1.5", "42"])).unwrap_err();
            assert!(
                matches!(err, Error::InvalidInput(_)),
                "threshold {bad} must be rejected, got {err:?}"
            );
            assert!(atd.transform(string_df("s", &["1.5"])).is_err());
        }
    }

    #[test]
    fn test_zero_column_frame_is_rejected_at_fit() {
        let mut atd = AutoTypeDetector::new();
        let err = atd.fit(DataFrame::empty()).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref msg) if msg.contains("0 columns")),
            "got {err:?}"
        );
        assert!(atd.column_types().is_none());
    }

    #[test]
    fn test_zero_row_frame_is_rejected_at_fit() {
        // Passthrough (numeric) columns need no sub-encoder, so without an
        // explicit row check a zero-row frame would be accepted.
        let x = Column::from(Series::new("x".into(), Vec::<f64>::new()));
        let df = DataFrame::new(0, vec![x]).unwrap();
        let mut atd = AutoTypeDetector::new();
        let err = atd.fit(df).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref msg) if msg.contains("0 rows")),
            "got {err:?}"
        );
        assert!(atd.column_types().is_none());
    }

    #[test]
    fn test_failed_refit_leaves_no_stale_state() {
        let mut atd = AutoTypeDetector::new();
        let df = string_df("s", &["1.5", "42"]);
        atd.fit(df.clone()).unwrap();
        assert!(atd.column_types().is_some());

        // An all-null String column cannot be one-hot encoded, so this fit
        // fails; the previous successful fit must not remain usable.
        let bad = DataFrame::new(
            2,
            vec![Column::from(Series::new("s".into(), &[None::<&str>, None]))],
        )
        .unwrap();
        assert!(atd.fit(bad).is_err());
        assert!(atd.column_types().is_none());
        assert!(atd.transform(df).is_err());
    }

    #[test]
    fn test_auto_type_preserves_column_order() {
        let num = Column::from(Series::new("num".into(), &[1.0f64, 2.0, 3.0]));
        let cat = Column::from(Series::new("cat".into(), &["a", "b", "a"]));
        let extra = Column::from(Series::new("extra".into(), &[10.0f64, 20.0, 30.0]));
        let df = DataFrame::new(3, vec![num, cat, extra]).unwrap();

        let mut atd = AutoTypeDetector::new().cat_threshold(5);
        atd.fit(df.clone()).unwrap();
        let out = atd.transform(df).unwrap();

        let names: Vec<String> = out
            .get_column_names()
            .iter()
            .map(|s| s.to_string())
            .collect();

        assert_eq!(
            names,
            vec!["num", "cat_a", "cat_b", "extra"],
            "columns must follow fit-frame order with encoded columns in-place"
        );
    }

    #[test]
    fn test_auto_type_preserves_column_order_high_cardinality() {
        let num1 = Column::from(Series::new("n1".into(), &[1.0f64, 2.0, 3.0]));
        let high = Column::from(Series::new("h".into(), &["x1", "x2", "x3"]));
        let num2 = Column::from(Series::new("n2".into(), &[10.0f64, 20.0, 30.0]));
        let df = DataFrame::new(3, vec![num1, high, num2]).unwrap();

        let mut atd = AutoTypeDetector::new().cat_threshold(2).hash_buckets(4);
        atd.fit(df.clone()).unwrap();
        let out = atd.transform(df).unwrap();

        let names: Vec<String> = out
            .get_column_names()
            .iter()
            .map(|s| s.to_string())
            .collect();

        assert_eq!(
            names,
            vec![
                "n1",
                "h_hashed_0",
                "h_hashed_1",
                "h_hashed_2",
                "h_hashed_3",
                "n2"
            ],
            "high cardinality hashed columns must replace original column position"
        );
    }

    #[test]
    fn test_two_hashed_columns_are_named_after_their_source() {
        // Both columns used to emit hashed_0..hashed_3, so transform failed (#260).
        let df = DataFrame::new(
            3,
            vec![
                Column::from(Series::new("first".into(), &["a1", "a2", "a3"])),
                Column::from(Series::new("second".into(), &["b1", "b2", "b3"])),
            ],
        )
        .unwrap();
        let mut atd = AutoTypeDetector::new().cat_threshold(2).hash_buckets(2);
        atd.fit(df.clone()).unwrap();

        let out = atd.transform(df).unwrap();

        let expected = [
            "first_hashed_0",
            "first_hashed_1",
            "second_hashed_0",
            "second_hashed_1",
        ];
        assert_eq!(out.get_column_names(), &expected);
        let input: Vec<String> = vec!["first".into(), "second".into()];
        assert_eq!(atd.feature_names_out(&input).unwrap(), expected);
    }

    #[test]
    fn test_fit_rejects_a_one_hot_name_that_equals_an_input_column() {
        let df = DataFrame::new(
            3,
            vec![
                Column::from(Series::new("cat".into(), &["a", "b", "a"])),
                Column::from(Series::new("cat_a".into(), &[1.0f64, 2.0, 3.0])),
            ],
        )
        .unwrap();
        let mut atd = AutoTypeDetector::new().cat_threshold(5);

        let err = atd.fit(df.clone()).unwrap_err();

        assert!(
            matches!(&err, Error::InvalidInput(m) if m.contains("'cat_a'")),
            "{err:?}"
        );
        assert!(atd.column_types().is_none());
        assert!(matches!(
            atd.transform(df).unwrap_err(),
            Error::NotFitted(_)
        ));
    }
}
