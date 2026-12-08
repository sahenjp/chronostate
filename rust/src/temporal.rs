//! Gregorian calendar parsing and session-relative date grounding.
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Date {
    year: i32,
    month: u8,
    day: u8,
}

impl Date {
    pub fn new(year: i32, month: u8, day: u8) -> Option<Self> {
        let last = days_in_month(year, month);
        ((1..=9999).contains(&year) && day > 0 && day <= last).then_some(Self { year, month, day })
    }

    pub fn parse(timestamp: &str) -> Option<Self> {
        let mut dates = ground(timestamp, None);
        dates.sort_unstable_by_key(|mention| mention.span.start);
        dates
            .into_iter()
            .find(|mention| mention.period == Period::Day)
            .map(|mention| mention.date)
    }

    pub fn year(self) -> i32 {
        self.year
    }
    pub fn month(self) -> u8 {
        self.month
    }
    pub fn day(self) -> u8 {
        self.day
    }

    // Days since 0001-01-01, a Monday in the proleptic Gregorian calendar.
    pub(crate) fn ordinal(self) -> i32 {
        let y = self.year - 1;
        365 * y + y / 4 - y / 100
            + y / 400
            + DAYS_BEFORE_MONTH[self.month as usize - 1]
            + i32::from(self.month > 2 && leap(self.year))
            + i32::from(self.day - 1)
    }

    fn add_days(self, days: i32) -> Option<Self> {
        let ordinal = self.ordinal().checked_add(days)?;
        if !(0..=3_652_058).contains(&ordinal) {
            return None;
        }
        // First estimate by mean Gregorian year length, then correct at boundaries.
        let mut year = ordinal * 400 / 146_097 + 1;
        while Self::new(year + 1, 1, 1).is_some_and(|next| next.ordinal() <= ordinal) {
            year += 1;
        }
        while Self::new(year, 1, 1)?.ordinal() > ordinal {
            year -= 1;
        }
        let mut remaining = ordinal - Self::new(year, 1, 1)?.ordinal();
        for month in 1..=12 {
            let length = i32::from(days_in_month(year, month));
            if remaining < length {
                return Self::new(year, month, remaining as u8 + 1);
            }
            remaining -= length;
        }
        None
    }

    fn add_months(self, delta: i32) -> Option<Self> {
        let month_index = (self.year * 12 + i32::from(self.month) - 1).checked_add(delta)?;
        let year = month_index.div_euclid(12);
        let month = month_index.rem_euclid(12) as u8 + 1;
        Self::new(year, month, self.day.min(days_in_month(year, month)))
    }
}

impl fmt::Display for Date {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

const DAYS_BEFORE_MONTH: [i32; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];

fn leap(year: i32) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        2 => 28 + u8::from(leap(year)),
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => 0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Period {
    Day,
    Week,
    Month,
    Season,
    Year,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mention {
    pub span: std::ops::Range<usize>,
    pub date: Date,
    pub period: Period,
}

impl Mention {
    pub fn atoms(&self) -> Vec<String> {
        let mut result = vec![format!("year:{:04}", self.date.year)];
        let dates = match self.period {
            Period::Year => return result,
            Period::Day | Period::Month => vec![self.date],
            Period::Week => (0..7).filter_map(|days| self.date.add_days(days)).collect(),
            Period::Season => (0..3)
                .filter_map(|months| self.date.add_months(months))
                .collect(),
        };
        for date in dates {
            let year = format!("year:{:04}", date.year);
            let month = format!("ym:{:04}-{:02}", date.year, date.month);
            if !result.contains(&year) {
                result.push(year);
            }
            if !result.contains(&month) {
                result.push(month);
            }
            if matches!(self.period, Period::Day | Period::Week) {
                result.push(format!("ymd:{date}"));
            }
        }
        result
    }

    pub fn annotation(&self) -> String {
        match self.period {
            Period::Day => format!("ymd:{}", self.date),
            Period::Week => format!(
                "ymd:{}..{}",
                self.date,
                self.date.add_days(6).unwrap_or(self.date)
            ),
            Period::Month => format!("ym:{:04}-{:02}", self.date.year, self.date.month),
            Period::Season => {
                let end = self.date.add_months(2).unwrap_or(self.date);
                format!(
                    "ym:{:04}-{:02}..{:04}-{:02}",
                    self.date.year, self.date.month, end.year, end.month
                )
            }
            Period::Year => format!("year:{:04}", self.date.year),
        }
    }
}

pub fn annotate(text: &str, mentions: &[Mention]) -> String {
    let mut annotated = String::with_capacity(text.len());
    let mut previous = 0;
    for mention in mentions {
        if mention.span.start < previous || text.get(mention.span.clone()).is_none() {
            continue;
        }
        annotated.push_str(&text[previous..mention.span.end]);
        annotated.push_str(" [");
        annotated.push_str(&mention.annotation());
        annotated.push(']');
        previous = mention.span.end;
    }
    annotated.push_str(&text[previous..]);
    annotated
}

fn digits(text: &str) -> Option<(i32, usize, usize)> {
    let (mut value, mut end, mut count) = (0_i32, 0, 0);
    for (offset, ch) in text.char_indices() {
        let number = match ch {
            '0'..='9' => ch as u32 - '0' as u32,
            '０'..='９' => ch as u32 - '０' as u32,
            _ => break,
        };
        value = value.checked_mul(10)?.checked_add(number as i32)?;
        end = offset + ch.len_utf8();
        count += 1;
    }
    (count > 0).then_some((value, end, count))
}

fn numeric_date(text: &str) -> Option<(Date, Period, usize)> {
    let (year, end, width) = digits(text)?;
    if width != 4 {
        return None;
    }
    let tail = &text[end..];
    if let Some(tail) = tail.strip_prefix('年') {
        let year_end = end + '年'.len_utf8();
        if let Some((month, length, _)) = digits(tail) {
            if let Some(after_month) = tail[length..].strip_prefix('月') {
                let month_end = year_end + length + '月'.len_utf8();
                let month = u8::try_from(month).ok()?;
                if let Some((day, length, _)) = digits(after_month) {
                    if after_month[length..].starts_with('日') {
                        return Some((
                            Date::new(year, month, u8::try_from(day).ok()?)?,
                            Period::Day,
                            month_end + length + '日'.len_utf8(),
                        ));
                    }
                }
                return Some((Date::new(year, month, 1)?, Period::Month, month_end));
            }
        }
        return Some((Date::new(year, 1, 1)?, Period::Year, year_end));
    }
    let sep = tail.chars().next().filter(|ch| matches!(ch, '-' | '/'))?;
    let (month, mlen, mwidth) = digits(&tail[1..])?;
    if mwidth > 2 {
        return None;
    }
    let month_end = end + 1 + mlen;
    let suffix = &tail[1 + mlen..];
    let Some(after_month) = suffix.strip_prefix(sep) else {
        return Some((Date::new(year, month as u8, 1)?, Period::Month, month_end));
    };
    let (day, dlen, dwidth) = digits(after_month)?;
    if dwidth > 2 {
        return None;
    }
    Some((
        Date::new(year, month as u8, day as u8)?,
        Period::Day,
        month_end + 1 + dlen,
    ))
}

fn ja_month_day(anchor: Date, text: &str) -> Option<(Date, Period, usize)> {
    let (month, length, width) = digits(text)?;
    if width > 2 {
        return None;
    }
    let tail = text[length..].strip_prefix('月')?;
    let end = length + '月'.len_utf8();
    if let Some((day, length, width)) = digits(tail) {
        if width <= 2 && tail[length..].starts_with('日') {
            return Some((
                Date::new(anchor.year, month as u8, day as u8)?,
                Period::Day,
                end + length + '日'.len_utf8(),
            ));
        }
    }
    Some((Date::new(anchor.year, month as u8, 1)?, Period::Month, end))
}

fn relative(anchor: Date, delta: i32, period: Period) -> Option<Date> {
    match period {
        Period::Day => anchor.add_days(delta),
        Period::Week => anchor.add_days(delta.checked_mul(7)?.checked_sub(anchor.ordinal() % 7)?),
        Period::Month => Date::new(anchor.year, anchor.month, 1)?.add_months(delta),
        Period::Year => Date::new(anchor.year.checked_add(delta)?, 1, 1),
        Period::Season => unreachable!(),
    }
}

fn season(year: i32, season: &str) -> Option<Date> {
    let month = match season {
        "spring" | "春" => 3,
        "summer" | "夏" => 6,
        "autumn" | "fall" | "秋" => 9,
        "winter" | "冬" => 12,
        _ => return None,
    };
    Date::new(year, month, 1)
}

fn ja_named(anchor: Date, text: &str) -> Option<(Date, Period, usize)> {
    use Period::*;
    for (phrase, delta, period) in [
        ("一昨日", -2, Day),
        ("おととい", -2, Day),
        ("昨日", -1, Day),
        ("きのう", -1, Day),
        ("明日", 1, Day),
        ("あした", 1, Day),
        ("今日", 0, Day),
        ("きょう", 0, Day),
        ("先週", -1, Week),
        ("今週", 0, Week),
        ("来週", 1, Week),
        ("先月", -1, Month),
        ("今月", 0, Month),
        ("来月", 1, Month),
        ("去年", -1, Year),
        ("昨年", -1, Year),
        ("今年", 0, Year),
        ("来年", 1, Year),
    ] {
        if let Some(tail) = text.strip_prefix(phrase) {
            if period == Year {
                if let Some(ch) = tail.strip_prefix('の').and_then(|s| s.chars().next()) {
                    if let Some(date) = season(
                        anchor.year + delta,
                        &tail['の'.len_utf8()..'の'.len_utf8() + ch.len_utf8()],
                    ) {
                        return Some((
                            date,
                            Season,
                            phrase.len() + 'の'.len_utf8() + ch.len_utf8(),
                        ));
                    }
                }
            }
            return Some((relative(anchor, delta, period)?, period, phrase.len()));
        }
    }
    None
}

fn ja_quantity(anchor: Date, text: &str) -> Option<(Date, Period, usize)> {
    let (n, end, _) = digits(text)?;
    for (unit, factor, period) in [
        ("日", 1, Period::Day),
        ("週間", 7, Period::Day),
        ("週", 7, Period::Day),
        ("ヶ月", 1, Period::Month),
        ("か月", 1, Period::Month),
        ("カ月", 1, Period::Month),
        ("ヵ月", 1, Period::Month),
        ("箇月", 1, Period::Month),
        ("年", 1, Period::Year),
    ] {
        if let Some(tail) = text[end..].strip_prefix(unit) {
            let (sign, marker) = if tail.starts_with('前') {
                (-1, "前")
            } else if tail.starts_with('後') {
                (1, "後")
            } else {
                continue;
            };
            let delta = n.checked_mul(factor)?.checked_mul(sign)?;
            return Some((
                relative(anchor, delta, period)?,
                period,
                end + unit.len() + marker.len(),
            ));
        }
    }
    None
}

fn month(word: &str) -> Option<u8> {
    [
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    ]
    .iter()
    .position(|full| {
        word == *full || word == &full[..3] || (*full == "september" && word == "sept")
    })
    .map(|index| index as u8 + 1)
}

fn weekday(word: &str) -> Option<i32> {
    [
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    ]
    .iter()
    .position(|full| {
        word == *full
            || word == &full[..3]
            || matches!(
                (*full, word),
                ("tuesday", "tues") | ("wednesday", "weds") | ("thursday", "thur" | "thurs")
            )
    })
    .map(|index| index as i32)
}

fn day(word: &str) -> Option<u8> {
    ["st", "nd", "rd", "th"]
        .iter()
        .find_map(|suffix| word.strip_suffix(suffix))
        .unwrap_or(word)
        .parse()
        .ok()
}

fn english(words: &[&str], anchor: Option<Date>) -> Option<(Date, Period, usize)> {
    use Period::*;
    let word = *words.first()?;
    let next = words.get(1).copied().unwrap_or("");
    let third = words.get(2).copied().unwrap_or("");
    if third.len() == 4 {
        if let Ok(year) = third.parse() {
            if let Some((month, day)) = month(word)
                .zip(day(next))
                .or_else(|| month(next).zip(day(word)))
            {
                return Some((Date::new(year, month, day)?, Day, 3));
            }
        }
    }
    if next.len() == 4 {
        if let Some((month, year)) = month(word).zip(next.parse().ok()) {
            return Some((Date::new(year, month, 1)?, Month, 2));
        }
    }
    if word.len() == 4 && word.bytes().all(|byte| byte.is_ascii_digit()) {
        let year = word.parse::<i32>().ok()?;
        if (1000..=2999).contains(&year) {
            return Some((Date::new(year, 1, 1)?, Year, 1));
        }
    }
    let anchor = anchor?;
    let (delta, period, consumed) = match word {
        "yesterday" => (-1, Day, 1),
        "today" => (0, Day, 1),
        "tomorrow" => (1, Day, 1),
        "last" | "this" | "next" => {
            let delta = match word {
                "last" => -1,
                "next" => 1,
                _ => 0,
            };
            if let Some(day) = weekday(next) {
                let anchor_day = anchor.ordinal() % 7;
                let difference = match delta {
                    -1 => -((anchor_day - day - 1).rem_euclid(7) + 1),
                    1 => (day - anchor_day - 1).rem_euclid(7) + 1,
                    _ => day - anchor_day,
                };
                return Some((anchor.add_days(difference)?, Day, 2));
            }
            if let Some(date) = season(anchor.year + delta, next) {
                return Some((date, Season, 2));
            }
            (
                delta,
                match next {
                    "week" => Week,
                    "month" => Month,
                    "year" => Year,
                    _ => return None,
                },
                2,
            )
        }
        _ => {
            if third != "ago" && third != "later" {
                return None;
            }
            let number = match word {
                "a" | "an" | "one" => 1,
                "two" => 2,
                "three" => 3,
                "four" => 4,
                "five" => 5,
                "six" => 6,
                "seven" => 7,
                "eight" => 8,
                "nine" => 9,
                "ten" => 10,
                _ => word.parse::<i32>().ok()?,
            };
            let (factor, period) = match next {
                "day" | "days" => (1, Day),
                "week" | "weeks" => (7, Day),
                "month" | "months" => (1, Month),
                "year" | "years" => (1, Year),
                _ => return None,
            };
            (
                number.checked_mul(factor * if third == "ago" { -1 } else { 1 })?,
                period,
                3,
            )
        }
    };
    Some((relative(anchor, delta, period)?, period, consumed))
}

/// Resolves nonoverlapping mentions in source order. Weeks start on Monday and
/// seasons use meteorological months in the Northern Hemisphere.
pub fn ground(text: &str, anchor: Option<Date>) -> Vec<Mention> {
    let mut result = Vec::new();
    let mut end_of_match = 0;
    let mut at_word_start = true;
    let mut prev_digit = false;
    for (start, ch) in text.char_indices() {
        let begins_word = at_word_start;
        let begins_number = !prev_digit;
        at_word_start = !ch.is_ascii_alphanumeric();
        prev_digit = matches!(ch, '0'..='9' | '０'..='９');
        if start < end_of_match {
            continue;
        }
        let tail = &text[start..];
        let numeric_start = prev_digit && begins_number && (begins_word || !ch.is_ascii());
        let mut found = if numeric_start {
            anchor
                .and_then(|date| ja_quantity(date, tail))
                .or_else(|| numeric_date(tail))
                .or_else(|| anchor.and_then(|date| ja_month_day(date, tail)))
        } else if !ch.is_ascii()
            && matches!(
                ch,
                '一' | 'お' | '昨' | 'き' | '明' | '今' | '先' | '来' | '去'
            )
        {
            anchor.and_then(|date| ja_named(date, tail))
        } else {
            None
        };
        // Most English words cannot begin a supported phrase. The first byte
        // gate avoids allocating or normalizing words in unrelated text.
        if found.is_none()
            && begins_word
            && (ch.is_ascii_digit()
                || matches!(
                    ch.to_ascii_lowercase(),
                    'y' | 't' | 'l' | 'n' | 'a' | 'f' | 'm' | 'j' | 's' | 'o' | 'd' | 'e'
                ))
        {
            let mut parts = [""; 3];
            let mut ends = [0; 3];
            let mut offset = 0;
            for (index, part) in parts.iter_mut().enumerate() {
                if index > 0 {
                    let trimmed = tail[offset..].trim_start_matches([',', '.', ' ', '\t']);
                    let next = tail.len() - trimmed.len();
                    if next == offset {
                        break;
                    }
                    offset = next;
                }
                let length = tail[offset..]
                    .bytes()
                    .take_while(u8::is_ascii_alphanumeric)
                    .count();
                if length == 0 || length > 12 {
                    break;
                }
                *part = &tail[offset..offset + length];
                offset += length;
                ends[index] = offset;
            }
            let lower = parts.map(|part| {
                if part.bytes().any(|b| b.is_ascii_uppercase()) {
                    std::borrow::Cow::Owned(part.to_ascii_lowercase())
                } else {
                    std::borrow::Cow::Borrowed(part)
                }
            });
            let words = [&*lower[0], &*lower[1], &*lower[2]];
            found = english(&words, anchor)
                .filter(|(_, period, count)| {
                    !(*period == Period::Year
                        && *count == 1
                        && ch.is_ascii_digit()
                        && tail[ends[0]..].starts_with(['-', '/']))
                })
                .map(|(date, period, count)| (date, period, ends[count - 1]));
        }
        if let Some((date, period, end)) = found {
            end_of_match = start + end;
            result.push(Mention {
                span: start..end_of_match,
                date,
                period,
            });
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dataset_and_japanese_dates() {
        for text in [
            "1:56 pm on 8 May, 2024",
            "2024/05/08 (Wed) 23:40",
            "2024-05-08T14:00:00Z",
            "２０２４年５月８日",
            "May 8th, 2024",
        ] {
            assert_eq!(Date::parse(text), Date::new(2024, 5, 8), "{text}");
        }
        assert!(Date::parse("2023-02-29").is_none());
        assert_eq!(Date::parse("2000年2月29日"), Date::new(2000, 2, 29));
    }

    #[test]
    fn grounds_both_languages_with_ranges_and_date_boundaries() {
        let anchor = Date::new(2024, 5, 8);
        for (text, expected) in [
            ("yesterday", "ymd:2024-05-07"),
            ("last Tues", "ymd:2024-05-07"),
            ("last week", "ymd:2024-04-29..2024-05-05"),
            ("3 years ago", "year:2021"),
            ("this summer", "ym:2024-06..2024-08"),
            ("先週", "ymd:2024-04-29..2024-05-05"),
            ("去年の夏", "ym:2023-06..2023-08"),
            ("3ヶ月前", "ym:2024-02"),
            ("３か月前", "ym:2024-02"),
            ("１月", "ym:2024-01"),
            ("5月8日", "ymd:2024-05-08"),
            ("May 2024", "ym:2024-05"),
            ("2024-05", "ym:2024-05"),
            ("おととい", "ymd:2024-05-06"),
            ("2週間前", "ymd:2024-04-24"),
            ("来年の冬", "ym:2025-12..2026-02"),
        ] {
            let mentions = ground(text, anchor);
            assert_eq!(mentions.len(), 1, "{text}");
            assert_eq!(mentions[0].annotation(), expected, "{text}");
            assert_eq!(annotate(text, &mentions), format!("{text} [{expected}]"));
        }
        assert_eq!(
            ground("昨日", Date::new(2024, 3, 1))[0].date,
            Date::new(2024, 2, 29).unwrap()
        );
        assert!(ground("昨日", Date::new(1, 1, 1)).is_empty());
    }
}
