//! Configurable cleaning for string columns.
//!
//! [`StringCleaner`] applies a deterministic sequence of operations to selected
//! `String` columns: trim leading and trailing whitespace, collapse internal
//! whitespace, normalize case, then apply regular-expression replacements in
//! declaration order. Non-selected columns and null values are preserved.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use polars::prelude::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use regex::{Captures, Match, Regex};

use crate::traits::FeatureNamesOut;
use crate::traits::output_names::{ensure_required_present, identity_names};
use crate::traits::{Error, Fit, Result, Transform};
use crate::util::DEFAULT_MAX_REPLACEMENT_WORK;

/// Case normalization applied to each non-null string.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CaseStyle {
    /// Preserve the original casing.
    #[default]
    Original,
    /// Convert all characters to lowercase using Unicode case conversion.
    Lower,
    /// Convert all characters to uppercase using Unicode case conversion.
    Upper,
    /// Capitalize each whitespace-separated word and join words with one space.
    Title,
    /// Capitalize each whitespace-separated word and join the words directly.
    ///
    /// This produces PascalCase (upper camel case): for example,
    /// `"hello world"` becomes `"HelloWorld"`.
    Camel,
}

/// A regular-expression replacement applied by [`StringCleaner`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StringReplacement {
    /// Rust `regex` pattern to match.
    pub pattern: String,
    /// Replacement text; capture references such as `$1` are supported and
    /// must resolve against [`pattern`](Self::pattern), as checked at
    /// [`fit`](Fit::fit).
    pub replacement: String,
}

#[derive(Clone, Debug)]
struct CompiledReplacement {
    regex: Regex,
    template: String,
    parts: Vec<ReplacementPart>,
    needs_captures: bool,
}

#[derive(Clone, Debug)]
enum ReplacementPart {
    Literal(Range<usize>),
    Capture { index: usize, copies: usize },
}

/// The bytes that replacements may still add in one `transform`, shared by
/// every column and row block.
struct ReplacementBudget {
    limit: usize,
    remaining: AtomicUsize,
    /// Set by the first failure, so that the other row blocks stop early.
    exceeded: AtomicBool,
}

impl ReplacementBudget {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            remaining: AtomicUsize::new(limit),
            exceeded: AtomicBool::new(false),
        }
    }

    fn exceed(&self) -> Error {
        self.exceeded.store(true, Ordering::Relaxed);
        Error::InvalidInput(format!(
            "StringCleaner.transform exceeded the max_replacement_work budget of {}. \
             Use fewer replacement rules, transform smaller batches, or raise the budget \
             with .max_replacement_work(n).",
            self.limit
        ))
    }
}

/// The growth a row block may record before it settles with the shared budget.
/// Settling on every match would make the blocks fight over one counter.
const MAX_UNSETTLED_GROWTH: usize = 64 * 1024;

/// One row block's view of the shared [`ReplacementBudget`].
///
/// Growth only ever adds up and there is one possible error, so a transform
/// fails exactly when its total growth exceeds the limit, in whatever order
/// the blocks settle.
struct BlockBudget<'a> {
    shared: &'a ReplacementBudget,
    /// What the shared budget held when this block last settled. Other blocks
    /// can only have lowered it since.
    remaining: usize,
    unsettled: usize,
}

impl<'a> BlockBudget<'a> {
    fn new(shared: &'a ReplacementBudget) -> Self {
        Self {
            shared,
            remaining: shared.remaining.load(Ordering::Relaxed),
            unsettled: 0,
        }
    }

    fn charge_growth(&mut self, matched: usize, expanded: Option<usize>) -> Result<()> {
        self.unsettled = expanded
            .and_then(|len| self.unsettled.checked_add(len.saturating_sub(matched)))
            .filter(|unsettled| *unsettled <= self.remaining)
            .ok_or_else(|| self.shared.exceed())?;
        if self.unsettled >= MAX_UNSETTLED_GROWTH {
            self.settle()?;
        }
        Ok(())
    }

    /// Take the recorded growth out of the shared budget.
    fn settle(&mut self) -> Result<()> {
        let shared = &self.shared.remaining;
        let mut before = shared.load(Ordering::Relaxed);
        loop {
            let after = before
                .checked_sub(self.unsettled)
                .ok_or_else(|| self.shared.exceed())?;
            match shared.compare_exchange_weak(before, after, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => {
                    self.remaining = after;
                    self.unsettled = 0;
                    return Ok(());
                }
                // Another block settled in between.
                Err(current) => before = current,
            }
        }
    }
}

impl CompiledReplacement {
    /// Write `value` with every match replaced to `output`.
    ///
    /// Returns false, leaving `output` unspecified, when nothing matches.
    fn apply(&self, value: &str, output: &mut String, budget: &mut BlockBudget) -> Result<bool> {
        if self.needs_captures {
            self.replace_matches(
                value,
                self.regex.captures_iter(value).filter_map(|captures| {
                    // A capture set always includes the overall match at index zero.
                    captures.get(0).map(|matched| (matched, Some(captures)))
                }),
                output,
                budget,
            )
        } else {
            self.replace_matches(
                value,
                self.regex.find_iter(value).map(|m| (m, None)),
                output,
                budget,
            )
        }
    }

    fn replace_matches<'h>(
        &self,
        value: &'h str,
        matches: impl Iterator<Item = (Match<'h>, Option<Captures<'h>>)>,
        output: &mut String,
        budget: &mut BlockBudget,
    ) -> Result<bool> {
        output.clear();
        let mut found = false;
        let mut end = 0;
        for (matched, captures) in matches {
            // Resolve borrowed slices twice so we can check the entire expansion
            // before writing it, without allocating a temporary string per match.
            let parts = self.parts.iter().filter_map(|part| match part {
                ReplacementPart::Literal(range) => Some((&self.template[range.clone()], 1)),
                ReplacementPart::Capture { index, copies } => {
                    let group = captures.as_ref()?.get(*index)?;
                    (!group.is_empty()).then_some((group.as_str(), *copies))
                }
            });
            let expanded = parts.clone().try_fold(0usize, |len, (text, copies)| {
                len.checked_add(text.len().checked_mul(copies)?)
            });
            budget.charge_growth(matched.len(), expanded)?;

            found = true;
            output.push_str(&value[end..matched.start()]);
            for (text, copies) in parts {
                for _ in 0..copies {
                    output.push_str(text);
                }
            }
            end = matched.end();
        }
        if found {
            output.push_str(&value[end..]);
        }
        Ok(found)
    }
}

/// Normalize values in selected `String` columns.
///
/// Operations run in this order: trim, collapse internal whitespace, case
/// normalization, then configured regex replacements in declaration order.
/// Regexes are validated and compiled once during [`fit`](Fit::fit).
/// [`transform`](Transform::transform) returns [`Error::InvalidInput`] if
/// replacements exceed the shared [work budget](Self::max_replacement_work).
///
/// With the `parallel` feature, `transform` cleans blocks of rows on the rayon
/// thread pool. The output is identical.
///
/// # Example
///
/// ```rust
/// use featrs::preprocessing::string_cleaner::{CaseStyle, StringCleaner};
/// use featrs::traits::{Fit, Transform};
/// use polars::prelude::{Column, DataFrame, NamedFrom, Series};
///
/// let text = Column::from(Series::new("text".into(), &["  Hello   WORLD  "]));
/// let df = DataFrame::new(1, vec![text])?;
/// let mut cleaner = StringCleaner::new()
///     .columns(&["text"])
///     .trim()
///     .collapse_internal_ws()
///     .case_style(CaseStyle::Lower);
/// cleaner.fit(df.clone())?;
/// let cleaned = cleaner.transform(df)?;
/// assert_eq!(cleaned.column("text")?.str()?.get(0), Some("hello world"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// With the `serde` feature the cleaner serializes its settings and patterns
/// but not the compiled regexes; deserializing a fitted cleaner recompiles
/// them, so it cleans exactly as the original did.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "StringCleanerState"))]
pub struct StringCleaner {
    fitted: bool,
    columns: Vec<String>,
    trim: bool,
    collapse_internal_ws: bool,
    case_style: CaseStyle,
    replacements: Vec<StringReplacement>,
    #[cfg_attr(feature = "serde", serde(skip))]
    compiled_replacements: Vec<CompiledReplacement>,
    max_replacement_work: usize,
}

/// The serialized fields of a [`StringCleaner`]: everything but the compiled
/// regexes, which [`TryFrom`] rebuilds for a fitted cleaner.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(rename = "StringCleaner")]
struct StringCleanerState {
    fitted: bool,
    columns: Vec<String>,
    trim: bool,
    collapse_internal_ws: bool,
    case_style: CaseStyle,
    replacements: Vec<StringReplacement>,
    #[serde(default = "default_max_replacement_work")]
    max_replacement_work: usize,
}

#[cfg(feature = "serde")]
fn default_max_replacement_work() -> usize {
    DEFAULT_MAX_REPLACEMENT_WORK
}

#[cfg(feature = "serde")]
impl TryFrom<StringCleanerState> for StringCleaner {
    type Error = Error;

    fn try_from(state: StringCleanerState) -> Result<Self> {
        let mut cleaner = Self {
            fitted: state.fitted,
            columns: state.columns,
            trim: state.trim,
            collapse_internal_ws: state.collapse_internal_ws,
            case_style: state.case_style,
            replacements: state.replacements,
            max_replacement_work: state.max_replacement_work,
            compiled_replacements: Vec::new(),
        };
        if cleaner.fitted {
            cleaner.compile()?;
        }
        Ok(cleaner)
    }
}

impl StringCleaner {
    /// Create a no-op cleaner with no columns selected.
    ///
    /// Select at least one column with [`columns`](Self::columns) before
    /// fitting. Cleaning operations are opt-in.
    pub fn new() -> Self {
        Self {
            fitted: false,
            columns: Vec::new(),
            trim: false,
            collapse_internal_ws: false,
            case_style: CaseStyle::Original,
            replacements: Vec::new(),
            compiled_replacements: Vec::new(),
            max_replacement_work: DEFAULT_MAX_REPLACEMENT_WORK,
        }
    }

    /// Select the `String` columns to clean.
    ///
    /// Duplicate names are ignored after their first occurrence so each
    /// selected column is cleaned exactly once.
    pub fn columns(mut self, cols: &[&str]) -> Self {
        self.invalidate_fit();
        self.columns.clear();
        for column in cols {
            if !self.columns.iter().any(|selected| selected == column) {
                self.columns.push((*column).to_owned());
            }
        }
        self
    }

    /// Trim leading and trailing Unicode whitespace.
    pub fn trim(mut self) -> Self {
        self.invalidate_fit();
        self.trim = true;
        self
    }

    /// Collapse each run of internal Unicode whitespace to one ASCII space.
    ///
    /// This operation preserves leading and trailing runs. Enable
    /// [`trim`](Self::trim) to remove them before collapsing internal runs.
    pub fn collapse_internal_ws(mut self) -> Self {
        self.invalidate_fit();
        self.collapse_internal_ws = true;
        self
    }

    /// Set the case normalization style.
    pub fn case_style(mut self, case_style: CaseStyle) -> Self {
        self.invalidate_fit();
        self.case_style = case_style;
        self
    }

    /// Append a regex replacement.
    ///
    /// Replacements run in declaration order after whitespace and case
    /// operations. The pattern and its capture references are validated when
    /// the cleaner is fitted.
    pub fn replace(mut self, pattern: &str, replacement: &str) -> Self {
        self.invalidate_fit();
        self.replacements.push(StringReplacement {
            pattern: pattern.to_owned(),
            replacement: replacement.to_owned(),
        });
        self
    }

    /// Limit the UTF-8 bytes added by regex replacements per transform.
    ///
    /// The default is [`DEFAULT_MAX_REPLACEMENT_WORK`] (256 MiB). Each match
    /// spends only the bytes by which its expansion exceeds the matched text.
    /// Unmatched text is free and shorter replacements do not refund earlier
    /// growth. All rules, rows and selected columns share the limit. Set it
    /// to zero to forbid growth. Changing this setting requires refitting.
    pub fn max_replacement_work(mut self, limit: usize) -> Self {
        self.invalidate_fit();
        self.max_replacement_work = limit;
        self
    }

    fn invalidate_fit(&mut self) {
        self.fitted = false;
        self.compiled_replacements.clear();
    }

    /// Compile every replacement pattern, validating each replacement's
    /// capture references. `fit` calls this, and so does deserializing a
    /// fitted cleaner, which stores only the patterns.
    fn compile(&mut self) -> Result<()> {
        let mut compiled = Vec::with_capacity(self.replacements.len());
        for replacement in &self.replacements {
            let regex = Regex::new(&replacement.pattern).map_err(|error| {
                Error::InvalidInput(format!(
                    "StringCleaner.fit: invalid regex pattern '{}': {}. \
                     Remove this pattern or replace it with a valid Rust regex.",
                    replacement.pattern, error
                ))
            })?;
            let parts = compile_template(&regex, &replacement.pattern, &replacement.replacement)?;
            let needs_captures = parts
                .iter()
                .any(|part| matches!(part, ReplacementPart::Capture { .. }));
            compiled.push(CompiledReplacement {
                regex,
                template: replacement.replacement.clone(),
                parts,
                needs_captures,
            });
        }

        self.compiled_replacements = compiled;
        Ok(())
    }

    /// Clean one value. The result borrows from `value` or from `text`; passing
    /// the same two buffers for every row saves allocating new ones.
    fn clean_value<'a>(
        &self,
        value: &'a str,
        text: &'a mut String,
        spare: &mut String,
        budget: &mut BlockBudget,
    ) -> Result<&'a str> {
        let value = if self.trim { value.trim() } else { value };
        if !self.collapse_internal_ws
            && self.case_style == CaseStyle::Original
            && self.compiled_replacements.is_empty()
        {
            return Ok(value);
        }
        text.clear();
        match self.case_style {
            // Splitting into words already drops every whitespace run.
            CaseStyle::Title => title_case(value, " ", text),
            CaseStyle::Camel => title_case(value, "", text),
            _ if self.collapse_internal_ws => collapse_internal_whitespace(value, text),
            _ => text.push_str(value),
        }
        match self.case_style {
            CaseStyle::Lower if text.is_ascii() => text.make_ascii_lowercase(),
            CaseStyle::Lower => *text = text.to_lowercase(),
            CaseStyle::Upper if text.is_ascii() => text.make_ascii_uppercase(),
            CaseStyle::Upper => *text = text.to_uppercase(),
            CaseStyle::Original | CaseStyle::Title | CaseStyle::Camel => {}
        }

        for replacement in &self.compiled_replacements {
            if replacement.apply(text, spare, budget)? {
                std::mem::swap(text, spare);
            }
        }
        Ok(text)
    }

    /// Clean every value of a column into a single-chunk column.
    fn clean_column(
        &self,
        strings: &StringChunked,
        budget: &ReplacementBudget,
    ) -> Result<StringChunked> {
        #[cfg(feature = "parallel")]
        {
            let bytes: usize = strings.downcast_iter().map(|c| c.total_bytes_len()).sum();
            if bytes >= MIN_PARALLEL_BYTES {
                let rows = strings.len();
                let block = rows.div_ceil(rayon::current_num_threads() * 4).max(1);
                let blocks = (0..rows.div_ceil(block))
                    .into_par_iter()
                    // A start below the column length fits in `i64`.
                    .map(|b| self.clean_block(&strings.slice((b * block) as i64, block), budget))
                    .collect::<Result<Vec<_>>>()?;
                let chunks = blocks.iter().flat_map(|b| b.downcast_iter().cloned());
                let cleaned = StringChunked::from_chunk_iter(strings.name().clone(), chunks);
                return Ok(cleaned.rechunk().into_owned());
            }
        }
        self.clean_block(strings, budget)
    }

    /// Clean the values of `strings` in row order.
    fn clean_block(
        &self,
        strings: &StringChunked,
        budget: &ReplacementBudget,
    ) -> Result<StringChunked> {
        let mut cleaned = StringChunkedBuilder::new(strings.name().clone(), strings.len());
        let mut block_budget = BlockBudget::new(budget);
        let (mut text, mut spare) = (String::new(), String::new());
        for value in strings.iter() {
            if budget.exceeded.load(Ordering::Relaxed) {
                return Err(budget.exceed());
            }
            match value {
                Some(value) => {
                    let budget = &mut block_budget;
                    cleaned.append_value(self.clean_value(value, &mut text, &mut spare, budget)?);
                }
                None => cleaned.append_null(),
            }
        }
        block_budget.settle()?;
        Ok(cleaned.finish())
    }
}

/// The least text, in bytes, worth sending to the rayon pool. Below it, starting
/// the tasks costs more than the cheapest operation, a plain trim, can save.
#[cfg(feature = "parallel")]
const MIN_PARALLEL_BYTES: usize = 256 * 1024;

impl Default for StringCleaner {
    fn default() -> Self {
        Self::new()
    }
}

/// Append `value` to `output` with each whitespace run between its first and
/// last non-whitespace characters collapsed to one space.
fn collapse_internal_whitespace(value: &str, output: &mut String) {
    let leading = value.len() - value.trim_start().len();
    let core_end = leading + value[leading..].trim_end().len();
    let core = &value[..core_end];

    // Text up to `copied` is in the output. Single spaces are already
    // collapsed, so they are copied along with the words around them.
    let mut copied = 0;
    let mut next = leading;
    while let Some(offset) = core[next..].find(char::is_whitespace) {
        let start = next + offset;
        // The core ends in a non-whitespace character, so every run does end.
        next = core.len() - core[start..].trim_start().len();
        if &core[start..next] != " " {
            output.push_str(&core[copied..start]);
            output.push(' ');
            copied = next;
        }
    }
    output.push_str(&value[copied..]);
}

/// Append the capitalized words of `value` to `output`, joined by `separator`.
///
/// Characters are converted one by one, so unlike [`str::to_lowercase`] this
/// never writes a final sigma.
fn title_case(value: &str, separator: &str, output: &mut String) {
    for (index, word) in value.split_whitespace().enumerate() {
        if index > 0 {
            output.push_str(separator);
        }
        let start = output.len();
        if word.is_ascii() {
            output.push_str(word);
            output[start..].make_ascii_lowercase();
            output[start..=start].make_ascii_uppercase();
        } else {
            let mut chars = word.chars();
            output.extend(chars.next().into_iter().flat_map(char::to_uppercase));
            output.extend(chars.flat_map(char::to_lowercase));
        }
    }
}

/// Compile replacement templates, rejecting references that cannot be expanded.
///
/// The `regex` crate expands an unknown reference to the empty string, which
/// silently blanks every matched value. Fit is the documented validation
/// point, so each `$index`, `$name` and `${...}` reference is checked against
/// the compiled pattern before it can be used by `transform`.
fn compile_template(
    regex: &Regex,
    pattern: &str,
    replacement: &str,
) -> Result<Vec<ReplacementPart>> {
    let bytes = replacement.as_bytes();
    let mut index = 0;
    let mut literal_start = 0;
    let mut parts = Vec::new();
    // Once a `${` has no closing brace, no later `${` can have one either.
    // Remember the failed search so a replacement full of unclosed braces
    // stays linear instead of rescanning the remaining template each time.
    let mut unclosed_brace = false;
    while index < bytes.len() {
        if bytes[index] != b'$' {
            index += 1;
            continue;
        }
        if bytes.get(index + 1) == Some(&b'$') {
            parts.push(ReplacementPart::Literal(literal_start..index + 1));
            index += 2;
            literal_start = index;
            continue;
        }

        let reference_start = index + 1;
        let (reference, next) = if bytes.get(reference_start) == Some(&b'{') {
            if unclosed_brace {
                index += 1;
                continue;
            }
            match replacement[reference_start + 1..].find('}') {
                Some(offset) => (
                    &replacement[reference_start + 1..reference_start + 1 + offset],
                    reference_start + 2 + offset,
                ),
                // An unclosed brace is not a capture reference; the regex
                // crate copies the dollar sign literally.
                None => {
                    unclosed_brace = true;
                    index += 1;
                    continue;
                }
            }
        } else {
            let end = replacement[reference_start..]
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .map(|offset| reference_start + offset)
                .unwrap_or(replacement.len());
            if end == reference_start {
                index = reference_start;
                continue;
            }
            (&replacement[reference_start..end], end)
        };
        // The `regex` crate parses a reference as a group index first and
        // falls back to a capture name, so numeric forms that its integer
        // parser accepts (such as `${+1}`) are valid when the index exists.
        let capture = match reference.parse::<usize>() {
            Ok(number) => (number < regex.captures_len()).then_some(number),
            Err(_) => regex
                .capture_names()
                .position(|name| name == Some(reference)),
        };
        let Some(capture) = capture else {
            return Err(Error::InvalidInput(format!(
                "StringCleaner.fit: replacement '{replacement}' for pattern '{pattern}' \
                 references capture '{reference}', which the pattern does not define. \
                 Use a group index below {}, a name declared with (?P<name>...), or escape \
                 a literal dollar sign with '$$'.",
                regex.captures_len()
            )));
        };
        if literal_start < index {
            parts.push(ReplacementPart::Literal(literal_start..index));
        }
        // Fold runs such as $0$0... so empty captures take constant time
        // per run even when the template repeats them thousands of times.
        match parts.last_mut() {
            Some(ReplacementPart::Capture { index, copies }) if *index == capture => {
                *copies += 1;
            }
            _ => parts.push(ReplacementPart::Capture {
                index: capture,
                copies: 1,
            }),
        }
        index = next;
        literal_start = next;
    }
    if literal_start < replacement.len() {
        parts.push(ReplacementPart::Literal(literal_start..replacement.len()));
    }
    Ok(parts)
}

impl Fit<DataFrame> for StringCleaner {
    type Output = ();

    fn fit(&mut self, x: DataFrame) -> Result<()> {
        self.invalidate_fit();

        if x.height() == 0 || x.width() == 0 {
            return Err(Error::InvalidInput(
                "StringCleaner.fit received an empty DataFrame (0 rows or 0 columns). \
                 Provide data with at least 1 row and 1 column."
                    .into(),
            ));
        }
        if self.columns.is_empty() {
            return Err(Error::InvalidInput(
                "StringCleaner.fit has no selected columns. \
                 Select at least one String column with .columns(&[...])."
                    .into(),
            ));
        }

        for name in &self.columns {
            let column = x.column(name.as_str()).map_err(|error| {
                Error::InvalidInput(format!(
                    "StringCleaner.fit: column '{name}' was not found. {error}"
                ))
            })?;
            if column.dtype() != &DataType::String {
                return Err(Error::InvalidInput(format!(
                    "StringCleaner.fit: column '{name}' has dtype {}; expected String.",
                    column.dtype()
                )));
            }
        }

        self.compile()?;
        self.fitted = true;
        Ok(())
    }
}

impl Transform<DataFrame> for StringCleaner {
    type Output = DataFrame;

    fn transform(&self, x: DataFrame) -> Result<DataFrame> {
        if !self.fitted {
            return Err(Error::NotFitted(
                "StringCleaner has not been fitted. \
                 Call .fit(dataframe) before .transform()."
                    .into(),
            ));
        }

        let budget = ReplacementBudget::new(self.max_replacement_work);
        let mut output = x;
        for name in &self.columns {
            let column = output.column(name.as_str()).map_err(|error| {
                Error::InvalidInput(format!(
                    "StringCleaner.transform: fitted column '{name}' was not found. {error}"
                ))
            })?;
            let strings = column.as_materialized_series().str().map_err(|error| {
                Error::InvalidInput(format!(
                    "StringCleaner.transform: column '{name}' has dtype {}; expected String. {}",
                    column.dtype(),
                    error
                ))
            })?;

            let cleaned = self.clean_column(strings, &budget)?;
            // The dtype is unchanged, so `replace` keeps the frame's cached name
            // index, which `with_column` would drop.
            output
                .replace(name, Column::from(cleaned.into_series()))
                .map_err(|error| {
                    Error::Computation(format!(
                        "StringCleaner.transform: could not replace column '{name}'. {error}"
                    ))
                })?;
        }

        Ok(output)
    }
}

impl FeatureNamesOut for StringCleaner {
    /// Output names are the input names: `transform` rewrites columns in place.
    fn feature_names_out(&self, input_columns: &[String]) -> Result<Vec<String>> {
        let names = identity_names(self.fitted, "StringCleaner", input_columns)?;
        ensure_required_present(input_columns, &self.columns, "StringCleaner")?;
        Ok(names)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(values: &[Option<&str>]) -> DataFrame {
        let text = Column::from(Series::new("text".into(), values));
        let numbers = vec![0_i64; values.len()];
        let number = Column::from(Series::new("number".into(), numbers));
        DataFrame::new(values.len(), vec![text, number]).unwrap()
    }

    fn values(frame: &DataFrame) -> Vec<Option<String>> {
        frame
            .column("text")
            .unwrap()
            .str()
            .unwrap()
            .iter()
            .map(|value| value.map(str::to_owned))
            .collect()
    }

    /// The definition of a cleaned value, one plain pass per operation, and the
    /// bytes its replacements add.
    fn clean_by_definition(cleaner: &StringCleaner, value: &str) -> (String, usize) {
        let mut text = if cleaner.trim { value.trim() } else { value }.to_owned();
        if cleaner.collapse_internal_ws {
            let core = text.trim();
            let start = text.len() - text.trim_start().len();
            let end = start + core.len();
            let collapsed = Regex::new(r"\s+").unwrap().replace_all(core, " ");
            text = format!("{}{collapsed}{}", &text[..start], &text[end..]);
        }
        let titled = |separator: &str| {
            let word = |word: &str| {
                let mut chars = word.chars();
                let first = chars.next().unwrap().to_uppercase();
                first.chain(chars.flat_map(char::to_lowercase)).collect()
            };
            let words: Vec<String> = text.split_whitespace().map(word).collect();
            words.join(separator)
        };
        text = match cleaner.case_style {
            CaseStyle::Original => text,
            CaseStyle::Lower => text.to_lowercase(),
            CaseStyle::Upper => text.to_uppercase(),
            CaseStyle::Title => titled(" "),
            CaseStyle::Camel => titled(""),
        };
        let mut growth = 0;
        for rule in &cleaner.replacements {
            let regex = Regex::new(&rule.pattern).unwrap();
            for captures in regex.captures_iter(&text) {
                let mut expanded = String::new();
                captures.expand(&rule.replacement, &mut expanded);
                growth += expanded.len().saturating_sub(captures[0].len());
            }
            text = regex
                .replace_all(&text, rule.replacement.as_str())
                .into_owned();
        }
        (text, growth)
    }

    /// Clean `rows`, repeated, with the exact budget they need and then with
    /// one byte less.
    fn assert_matches_definition(
        mut cleaner: StringCleaner,
        rows: &[Option<&str>],
        repeats: usize,
    ) {
        let (expected, growths): (Vec<_>, Vec<_>) = rows
            .iter()
            .map(|row| match row {
                Some(value) => {
                    let (text, growth) = clean_by_definition(&cleaner, value);
                    (Some(text), growth)
                }
                None => (None, 0),
            })
            .unzip();
        let growth = growths.iter().sum::<usize>() * repeats;
        let df = frame(&rows.repeat(repeats));

        cleaner = cleaner.max_replacement_work(growth);
        cleaner.fit(df.clone()).unwrap();
        let cleaned = cleaner.transform(df.clone()).unwrap();
        assert_eq!(cleaned.column("text").unwrap().n_chunks(), 1);
        assert_eq!(values(&cleaned), vec![expected; repeats].concat());

        if growth > 0 {
            cleaner = cleaner.max_replacement_work(growth - 1);
            cleaner.fit(df.clone()).unwrap();
            let error = cleaner.transform(df).unwrap_err().to_string();
            assert!(error.contains(&format!("budget of {}.", growth - 1)));
        }
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(64))]

        /// The buffer-reusing passes and the row blocks of the `parallel`
        /// feature give the values, and spend the budget, that the definition
        /// does. The alphabet holds whitespace of each UTF-8 width and
        /// characters whose case mapping depends on context or changes length.
        #[test]
        fn test_transform_matches_definition(
            rows in proptest::collection::vec(
                proptest::option::weighted(0.9, "[ \t\u{85}\u{A0}\u{2003}abTΣσİßǆ1,]{0,16}"),
                1..6,
            ),
            trim: bool,
            collapse: bool,
            case in 0..5usize,
            rules in proptest::sample::subsequence(
                vec![("a", "bb"), ("([a-z])([a-z])", "$2$1$1"), (r"\s", ""), ("^", "é"), ("σ|ς", "$$")],
                0..4,
            ),
        ) {
            use CaseStyle::{Camel, Lower, Original, Title, Upper};
            let mut cleaner = StringCleaner::new()
                .columns(&["text"])
                .case_style([Original, Lower, Upper, Title, Camel][case].clone());
            cleaner.trim = trim;
            cleaner.collapse_internal_ws = collapse;
            for (pattern, replacement) in rules {
                cleaner = cleaner.replace(pattern, replacement);
            }
            // The long row and the repeats make the column large enough for
            // the `parallel` feature to split it. An odd number of repeats
            // keeps the blocks from lining up with them, which would hide
            // blocks joined in the wrong order.
            let long = "Ab  cΣ ".repeat(160);
            let mut rows: Vec<_> = rows.iter().map(Option::as_deref).collect();
            rows.push(Some(&long));
            assert_matches_definition(cleaner, &rows, 257);
        }
    }

    #[test]
    fn test_budget_is_exact_when_single_matches_grow_a_lot() {
        // Each match outgrows what a row block may leave unsettled.
        let cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("x", &"y".repeat(MAX_UNSETTLED_GROWTH + 2));
        let long = "z".repeat(4096);
        assert_matches_definition(cleaner, &[Some("x"), None, Some(&long)], 20);
    }

    #[test]
    fn test_char_whitespace_is_the_regex_whitespace_class() {
        let regex = Regex::new(r"^\s$").unwrap();
        for c in char::MIN..=char::MAX {
            assert_eq!(
                c.is_whitespace(),
                regex.is_match(c.encode_utf8(&mut [0; 4])),
                "{c:?}"
            );
        }
    }

    #[test]
    fn test_trim() {
        let df = frame(&[Some(" hello "), Some("\tworld\n"), Some("")]);
        let mut cleaner = StringCleaner::new().columns(&["text"]).trim();
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![Some("hello".into()), Some("world".into()), Some("".into())]
        );
    }

    #[test]
    fn test_collapse_internal_whitespace() {
        let df = frame(&[Some("a  b   c"), Some("a\tb\nc"), Some("")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .collapse_internal_ws();
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![Some("a b c".into()), Some("a b c".into()), Some("".into())]
        );
    }

    #[test]
    fn test_collapse_preserves_outer_unicode_whitespace_without_trim() {
        // Without trim, leading and trailing runs are outer whitespace and
        // must survive verbatim while interior runs collapse to one ASCII
        // space. The runs mix several Unicode whitespace characters.
        let df = frame(&[
            Some("\u{00A0}\u{2003}alpha\u{3000}\u{00A0}\u{2003}beta\u{202F}gamma\u{00A0}\u{2003}"),
            Some("\u{3000}one\u{2003}two\u{00A0}"),
        ]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .collapse_internal_ws();
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![
                Some("\u{00A0}\u{2003}alpha beta gamma\u{00A0}\u{2003}".into()),
                Some("\u{3000}one two\u{00A0}".into()),
            ]
        );
    }

    #[test]
    fn test_trim_then_collapse_unicode_whitespace_matches_ascii_behaviour() {
        let df = frame(&[
            Some(" \u{00A0} alpha\u{3000}\u{2003}beta \u{00A0} "),
            Some("\u{2003}"),
        ]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .trim()
            .collapse_internal_ws();
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![Some("alpha beta".into()), Some("".into())]
        );
    }

    #[test]
    fn test_all_unicode_whitespace_is_preserved_without_trim() {
        let df = frame(&[Some("\u{00A0}\u{3000}\t "), None]);
        let mut collapse = StringCleaner::new()
            .columns(&["text"])
            .collapse_internal_ws();
        collapse.fit(df.clone()).unwrap();
        assert_eq!(
            values(&collapse.transform(df.clone()).unwrap()),
            vec![Some("\u{00A0}\u{3000}\t ".into()), None]
        );

        let mut trim = StringCleaner::new()
            .columns(&["text"])
            .trim()
            .collapse_internal_ws();
        trim.fit(df.clone()).unwrap();
        assert_eq!(
            values(&trim.transform(df).unwrap()),
            vec![Some("".into()), None]
        );
    }

    #[test]
    fn test_lower_and_upper_case_are_unicode_aware() {
        let df = frame(&[Some("Äpfel"), Some("Straße"), Some("ÉLAN")]);
        let mut lower = StringCleaner::new()
            .columns(&["text"])
            .case_style(CaseStyle::Lower);
        lower.fit(df.clone()).unwrap();
        assert_eq!(
            values(&lower.transform(df.clone()).unwrap()),
            vec![
                Some("äpfel".into()),
                Some("straße".into()),
                Some("élan".into())
            ]
        );

        let mut upper = StringCleaner::new()
            .columns(&["text"])
            .case_style(CaseStyle::Upper);
        upper.fit(df.clone()).unwrap();
        assert_eq!(
            values(&upper.transform(df).unwrap()),
            vec![
                Some("ÄPFEL".into()),
                Some("STRASSE".into()),
                Some("ÉLAN".into())
            ]
        );
    }

    #[test]
    fn test_title_case() {
        let df = frame(&[
            Some("hello world"),
            Some("mIXED   cASE"),
            Some("élan VITAL"),
        ]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .case_style(CaseStyle::Title);
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![
                Some("Hello World".into()),
                Some("Mixed Case".into()),
                Some("Élan Vital".into())
            ]
        );
    }

    #[test]
    fn test_camel_case() {
        let df = frame(&[Some("hello world"), Some("mIXED case"), Some("")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .case_style(CaseStyle::Camel);
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![
                Some("HelloWorld".into()),
                Some("MixedCase".into()),
                Some("".into())
            ]
        );
    }

    #[test]
    fn test_regex_replacement_and_capture_groups() {
        let df = frame(&[Some("abc123"), Some("2026-08"), Some("none")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace(r"[0-9]+", "#")
            .replace(r"([a-z]+)(#)", "${2}-${1}");
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![
                Some("#-abc".into()),
                Some("#-#".into()),
                Some("none".into())
            ]
        );
    }

    #[test]
    fn test_multiple_replacements_run_in_order() {
        let df = frame(&[Some("a"), Some("b"), Some("c")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("a", "b")
            .replace("b", "c");
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![Some("c".into()), Some("c".into()), Some("c".into())]
        );
    }

    #[test]
    fn test_operations_run_in_documented_order() {
        let df = frame(&[Some("  HELLO   WORLD  "), Some(" X "), Some("")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .trim()
            .collapse_internal_ws()
            .case_style(CaseStyle::Lower)
            .replace("hello world", "done");
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![Some("done".into()), Some("x".into()), Some("".into())]
        );
    }

    #[test]
    fn test_null_and_empty_strings_are_preserved() {
        let df = frame(&[Some(" "), None, Some("")]);
        let mut cleaner = StringCleaner::new().columns(&["text"]).trim();
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![Some("".into()), None, Some("".into())]
        );
    }

    #[test]
    fn test_noop_preserves_schema_and_values() {
        let df = frame(&[Some(" A "), None, Some("b")]);
        let mut cleaner = StringCleaner::new().columns(&["text"]);
        cleaner.fit(df.clone()).unwrap();
        let result = cleaner.transform(df.clone()).unwrap();

        assert!(result.equals_missing(&df));
        assert_eq!(result.get_column_names(), df.get_column_names());
    }

    #[test]
    fn test_only_selected_columns_are_cleaned() {
        let first = Column::from(Series::new("first".into(), &[" a ", " b "]));
        let second = Column::from(Series::new("second".into(), &[" x ", " y "]));
        let df = DataFrame::new(2, vec![first, second]).unwrap();
        let mut cleaner = StringCleaner::new().columns(&["first"]).trim();
        cleaner.fit(df.clone()).unwrap();
        let result = cleaner.transform(df).unwrap();

        assert_eq!(
            result.column("first").unwrap().str().unwrap().get(0),
            Some("a")
        );
        assert_eq!(
            result.column("second").unwrap().str().unwrap().get(0),
            Some(" x ")
        );
        assert_eq!(result.get_column_names()[0].as_str(), "first");
        assert_eq!(result.get_column_names()[1].as_str(), "second");
    }

    #[test]
    fn test_duplicate_column_names_are_cleaned_once() {
        let df = frame(&[Some("a"), Some("b"), Some("c")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text", "text"])
            .replace("a", "aa");
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![Some("aa".into()), Some("b".into()), Some("c".into())]
        );
    }

    #[test]
    fn test_replacement_budget_checks_expanded_utf8_bytes() {
        let df = frame(&[Some("é")]);
        // Doubling a two-byte capture adds exactly two UTF-8 bytes.
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("(é)", "$1$1")
            .max_replacement_work(2);
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df.clone()).unwrap()),
            vec![Some("éé".into())]
        );
        let mut tight = cleaner.max_replacement_work(1);
        assert!(matches!(
            tight.transform(df.clone()),
            Err(Error::NotFitted(_))
        ));
        tight.fit(df.clone()).unwrap();
        let error = tight.transform(df).unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)));
        assert!(error.to_string().contains("max_replacement_work"));
    }

    #[test]
    fn test_replacement_budget_is_shared_by_rules_rows_and_columns() {
        let first = Column::from(Series::new("first".into(), [Some("a"), Some("a")]));
        let second = Column::from(Series::new("second".into(), [None, Some("a")]));
        let df = DataFrame::new(2, vec![first, second]).unwrap();
        // Each non-null value grows by one byte in each rule.
        let mut cleaner = StringCleaner::new()
            .columns(&["first", "second"])
            .replace("a", "ab")
            .replace("b", "bc")
            .max_replacement_work(6);
        cleaner.fit(df.clone()).unwrap();

        for _ in 0..2 {
            let cleaned = cleaner.transform(df.clone()).unwrap();
            let second = cleaned.column("second").unwrap().str().unwrap();
            assert_eq!(second.get(0), None);
            assert_eq!(second.get(1), Some("abc"));
        }
        let mut tight = cleaner.max_replacement_work(5);
        tight.fit(df.clone()).unwrap();
        let error = tight.transform(df).unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)));
        assert!(error.to_string().contains("max_replacement_work"));
    }

    #[test]
    fn test_replacement_budget_ignores_unmatched_text_and_non_growing_matches() {
        let input = "a".repeat(4096);
        let df = frame(&[Some(&input)]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("y", "z")
            .replace("a", "b")
            .replace("^b", "")
            .max_replacement_work(0);
        cleaner.fit(df.clone()).unwrap();
        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            [Some("b".repeat(4095))]
        );
    }

    #[test]
    fn test_shorter_match_does_not_subsidize_later_growth() {
        // "aaa" shrinks by one byte and "b" grows by one in the same rule.
        let df = frame(&[Some("aaab")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("aaa|b", "xx")
            .max_replacement_work(0);
        cleaner.fit(df.clone()).unwrap();
        assert!(matches!(cleaner.transform(df), Err(Error::InvalidInput(_))));
    }

    #[test]
    fn test_replacement_budget_rejects_amplification() {
        let df = frame(&[Some("a")]);
        let mut doubling = StringCleaner::new();
        for _ in 0..12 {
            doubling = doubling.replace("a", "aa");
        }
        for cleaner in [
            doubling,
            StringCleaner::new().replace("a", &"$0".repeat(100_000)),
            StringCleaner::new().replace("", &"x".repeat(1025)),
        ] {
            let mut cleaner = cleaner.columns(&["text"]).max_replacement_work(1024);
            cleaner.fit(df.clone()).unwrap();
            let error = cleaner.transform(df.clone()).unwrap_err();
            assert!(matches!(error, Error::InvalidInput(_)));
            assert!(error.to_string().contains("max_replacement_work"));
        }
    }

    #[test]
    fn test_empty_capture_run_costs_no_growth() {
        let df = frame(&[Some("abc")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("", &"$0".repeat(100_000))
            .max_replacement_work(0);
        cleaner.fit(df.clone()).unwrap();
        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            [Some("abc".into())]
        );
    }

    #[test]
    fn test_replacement_matches_regex_for_optional_captures_and_empty_matches() {
        let df = frame(&[Some("é"), Some("")]);
        let pattern = "(?<letter>é)?";
        let template = "$$${letter}-$0";
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace(pattern, template);
        cleaner.fit(df.clone()).unwrap();

        let regex = Regex::new(pattern).unwrap();
        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            ["é", ""]
                .map(|text| Some(regex.replace_all(text, template).into_owned()))
                .to_vec()
        );
    }

    #[test]
    fn test_invalid_regex_errors_at_fit_with_actionable_message() {
        let df = frame(&[Some("a"), Some("b"), Some("c")]);
        let mut cleaner = StringCleaner::new().columns(&["text"]).replace("(", "x");
        let error = cleaner.fit(df).unwrap_err();

        assert!(matches!(error, Error::InvalidInput(_)));
        assert!(error.to_string().contains("Remove this pattern"));
    }

    #[test]
    fn test_undefined_numeric_capture_errors_at_fit() {
        let df = frame(&[Some("abc")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("[a-z]", "$1");
        let error = cleaner.fit(df).unwrap_err();

        assert!(matches!(error, Error::InvalidInput(_)));
        let message = error.to_string();
        assert!(message.contains("references capture '1'"));
        assert!(message.contains("(?P<name>..."));
    }

    #[test]
    fn test_undefined_named_capture_errors_at_fit() {
        let df = frame(&[Some("abc")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("(?P<word>[a-z]+)", "$letter");
        let error = cleaner.fit(df).unwrap_err();

        assert!(matches!(error, Error::InvalidInput(_)));
        assert!(error.to_string().contains("references capture 'letter'"));
    }

    #[test]
    fn test_braced_undefined_capture_errors_at_fit() {
        let df = frame(&[Some("abc")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("([a-z]+)", "${2}");
        let error = cleaner.fit(df).unwrap_err();

        assert!(matches!(error, Error::InvalidInput(_)));
        assert!(error.to_string().contains("references capture '2'"));
    }

    #[test]
    fn test_named_capture_reference_is_expanded() {
        let df = frame(&[Some("Hello"), Some("world")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("(?P<word>[A-Za-z]+)", "<$word>");
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![Some("<Hello>".into()), Some("<world>".into())]
        );
    }

    #[test]
    fn test_unbraced_whole_match_reference_is_expanded() {
        let df = frame(&[Some("abc")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("(abc)", "[$0]");
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![Some("[abc]".into())]
        );
    }

    #[test]
    fn test_unbraced_numeric_capture_reference_is_expanded() {
        let df = frame(&[Some("abc")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("(abc)", "[$1]");
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![Some("[abc]".into())]
        );
    }

    #[test]
    fn test_braced_signed_numeric_capture_reference_is_expanded() {
        let df = frame(&[Some("abc")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("(abc)", "[${+1}]");
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![Some("[abc]".into())]
        );
    }

    #[test]
    fn test_unclosed_brace_replacement_is_literal() {
        let df = frame(&[Some("abc")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("abc", "${x${y");
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![Some("${x${y".into())]
        );
    }

    #[test]
    fn test_unclosed_brace_does_not_hide_later_unbraced_reference() {
        let df = frame(&[Some("abc")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("[a-z]", "${oops $1");
        let error = cleaner.fit(df).unwrap_err();

        assert!(matches!(error, Error::InvalidInput(_)));
        assert!(error.to_string().contains("references capture '1'"));
    }

    #[test]
    fn test_escaped_dollar_is_not_a_capture_reference() {
        let df = frame(&[Some("5"), Some("x")]);
        let mut cleaner = StringCleaner::new().columns(&["text"]).replace("x", "$$1");
        cleaner.fit(df.clone()).unwrap();

        assert_eq!(
            values(&cleaner.transform(df).unwrap()),
            vec![Some("5".into()), Some("$1".into())]
        );
    }

    #[test]
    fn test_not_fitted_errors() {
        let cleaner = StringCleaner::new().columns(&["text"]);
        let error = cleaner
            .transform(frame(&[Some("a"), Some("b"), Some("c")]))
            .unwrap_err();
        assert!(matches!(error, Error::NotFitted(_)));
    }

    #[test]
    fn test_empty_input_errors() {
        let mut cleaner = StringCleaner::new().columns(&["text"]);
        let empty = DataFrame::new(0, Vec::<Column>::new()).unwrap();
        assert!(matches!(cleaner.fit(empty), Err(Error::InvalidInput(_))));
    }

    #[test]
    fn test_empty_columns_errors() {
        let mut cleaner = StringCleaner::new();
        let error = cleaner
            .fit(frame(&[Some("a"), Some("b"), Some("c")]))
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)));
    }

    #[test]
    fn test_missing_and_non_string_fit_columns_error() {
        let df = frame(&[Some("a"), Some("b"), Some("c")]);
        let mut missing = StringCleaner::new().columns(&["missing"]);
        assert!(matches!(
            missing.fit(df.clone()),
            Err(Error::InvalidInput(_))
        ));

        let mut numeric = StringCleaner::new().columns(&["number"]);
        assert!(matches!(numeric.fit(df), Err(Error::InvalidInput(_))));
    }

    #[test]
    fn test_transform_schema_drift_errors() {
        let train = frame(&[Some("a"), Some("b"), Some("c")]);
        let mut cleaner = StringCleaner::new().columns(&["text"]).trim();
        cleaner.fit(train).unwrap();

        let missing = DataFrame::new(
            3,
            vec![Column::from(Series::new("number".into(), &[1_i64, 2, 3]))],
        )
        .unwrap();
        assert!(matches!(
            cleaner.transform(missing),
            Err(Error::InvalidInput(_))
        ));

        let wrong_type = DataFrame::new(
            3,
            vec![Column::from(Series::new("text".into(), &[1_i64, 2, 3]))],
        )
        .unwrap();
        assert!(matches!(
            cleaner.transform(wrong_type),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn test_unbraced_reference_takes_the_full_name() {
        // An unbraced reference consumes every valid name byte, so `$1a`
        // references the group named "1a", not group 1 followed by "a".
        let df = frame(&[Some("abc123")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("([a-z]+)([0-9]+)", "$1a");
        let error = cleaner.fit(df).unwrap_err();

        assert!(matches!(error, Error::InvalidInput(_)));
        assert!(
            error.to_string().contains("$1a"),
            "message names the template: {error}"
        );
    }

    #[test]
    fn test_failed_template_refit_clears_fitted_state() {
        let df = frame(&[Some("abc123")]);
        let mut cleaner = StringCleaner::new()
            .columns(&["text"])
            .replace("[a-z]+", "<$0>");
        cleaner.fit(df.clone()).unwrap();

        // A template failure on re-fit must leave the cleaner unfitted,
        // just like the dtype failure covered by the refit test above.
        cleaner = cleaner.replace("[0-9]+", "$1");
        assert!(matches!(
            cleaner.fit(df.clone()),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(cleaner.transform(df), Err(Error::NotFitted(_))));
    }

    #[test]
    fn test_failed_refit_clears_fitted_state() {
        let df = frame(&[Some("a"), Some("b"), Some("c")]);
        let mut cleaner = StringCleaner::new().columns(&["text"]).trim();
        cleaner.fit(df.clone()).unwrap();

        let invalid = DataFrame::new(
            3,
            vec![Column::from(Series::new("text".into(), &[1_i64, 2, 3]))],
        )
        .unwrap();
        assert!(matches!(cleaner.fit(invalid), Err(Error::InvalidInput(_))));
        assert!(matches!(cleaner.transform(df), Err(Error::NotFitted(_))));
    }

    #[test]
    fn transform_keeps_the_frame_name_index() {
        let columns = ["a", "b", "c", "d", "e", "f"]
            .map(|name| Column::new(name.into(), [" x", "y"]))
            .to_vec();
        let df = DataFrame::new(2, columns).unwrap();
        let mut model = StringCleaner::new().columns(&["a", "f"]).trim();
        model.fit(df.clone()).unwrap();
        // Rebuilding the index once per column is quadratic in the width.
        assert!(model.transform(df).unwrap().cached_schema().is_some());
    }
}
