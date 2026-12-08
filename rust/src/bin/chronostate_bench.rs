use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::fs::{self, File};
use std::io::BufReader;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use chronostate_core::{ChronoStateEngine, Date, SearchResult, Turn};
use serde::de::{DeserializeOwned, Error as _, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer as _};

type BenchResult<T> = Result<T, Box<dyn Error>>;

#[derive(Default)]
struct Recall {
    questions: usize,
    valid_turn: usize,
    valid_session: usize,
    strict: usize,
    mean: f64,
    session: usize,
}

impl Recall {
    fn observe(
        &mut self,
        result: &SearchResult<'_>,
        evidence: &HashSet<&str>,
        evidence_sessions: &HashSet<&str>,
    ) {
        self.questions += 1;
        if !evidence.is_empty() {
            let covered = evidence
                .iter()
                .filter(|id| result.turns.iter().any(|turn| turn.turn.id == **id))
                .count();
            self.strict += usize::from(covered == evidence.len());
            self.mean += covered as f64 / evidence.len() as f64;
            self.valid_turn += 1;
        }
        if !evidence_sessions.is_empty() {
            self.session += usize::from(
                evidence_sessions
                    .iter()
                    .all(|id| result.turns.iter().any(|turn| turn.turn.session_id == *id)),
            );
            self.valid_session += 1;
        }
    }

    fn print(&self, label: &str) {
        println!(
            "| {label} | {} | {} | {} | {} |",
            self.questions,
            rate(self.strict as f64, self.valid_turn),
            rate(self.mean, self.valid_turn),
            rate(self.session as f64, self.valid_session),
        );
    }
}

fn rate(numerator: f64, denominator: usize) -> String {
    if denominator == 0 {
        return "n/a".into();
    }
    format!(
        "{:.2}% ({numerator:.2}/{denominator})",
        percent(numerator, denominator)
    )
}

#[derive(Default)]
struct Measurements {
    queries: Vec<f64>,
    recall: Recall,
    categories: std::collections::BTreeMap<&'static str, Recall>,
    violations: usize,
    max_context: usize,
    excerpts: usize,
    verbatim: usize,
}

impl Measurements {
    fn query(&mut self, engine: &ChronoStateEngine, budget: usize, question: &Question<'_>) {
        let start = Instant::now();
        let result = engine.query_at(question.text, budget, question.date);
        self.queries.push(elapsed_ms(start));
        self.violations += usize::from(
            result.estimated_tokens > budget
                || chronostate_core::engine::estimate_tokens(&result.context)
                    != result.estimated_tokens,
        );
        self.max_context = self.max_context.max(result.estimated_tokens);
        if budget <= 1000 {
            let (verbatim, total) = excerpt_integrity(&result);
            self.excerpts += total;
            self.verbatim += verbatim;
        }
        self.recall
            .observe(&result, &question.turns, &question.sessions);
        self.categories
            .entry(question.category)
            .or_default()
            .observe(&result, &question.turns, &question.sessions);
    }

    fn print(&self, name: &str, budget: usize) -> BenchResult<()> {
        println!("{name} @{budget} estimated tokens");
        println!("| Category | Questions | Strict TURN | Mean TURN | Strict SESSION |");
        println!("|---|---:|---:|---:|---:|");
        self.recall.print("Overall");
        for (category, recall) in &self.categories {
            recall.print(category);
        }
        report_latency("query", &self.queries);
        println!(
            "  budget violations={} | largest context={}",
            self.violations, self.max_context
        );
        if budget <= 1000 {
            println!(
                "  verbatim excerpts={}/{} | mean excerpts/query={:.2}",
                self.verbatim,
                self.excerpts,
                self.excerpts as f64 / self.queries.len() as f64
            );
        }
        if self.violations != 0
            || self.verbatim != self.excerpts
            || (budget <= 1000 && self.excerpts == 0)
        {
            return Err(format!("{name} @{budget}: context validation failed").into());
        }
        Ok(())
    }
}

struct Question<'a> {
    text: &'a str,
    date: Option<Date>,
    category: &'static str,
    turns: HashSet<&'a str>,
    sessions: HashSet<&'a str>,
}

#[derive(Default)]
struct IndexMeasurements {
    indexing: Vec<f64>,
    input_tokens: Vec<usize>,
    sessions: Vec<usize>,
}

impl IndexMeasurements {
    fn index(&mut self, engine: &ChronoStateEngine, start: Instant) {
        self.indexing.push(elapsed_ms(start));
        self.input_tokens.push(engine.estimated_text_tokens());
        self.sessions.push(engine.session_count());
    }

    fn print(&self, label: &str) {
        println!("{label} | indexed={}", self.indexing.len());
        report_latency("index", &self.indexing);
        println!(
            "  corpus per index: estimated tokens p50={} | sessions p50={}",
            percentile_usize(&self.input_tokens, 0.5),
            percentile_usize(&self.sessions, 0.5)
        );
    }
}

fn excerpt_integrity(result: &SearchResult<'_>) -> (usize, usize) {
    let matches = result
        .turns
        .iter()
        .filter(|row| {
            row.excerpt.is_some_and(|excerpt| {
                !excerpt.is_empty()
                    && row.turn.text.contains(excerpt)
                    && result.context.contains(excerpt)
            })
        })
        .count();
    (matches, result.turns.len())
}

fn percent(numerator: f64, denominator: usize) -> f64 {
    numerator / denominator as f64 * 100.0
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn rank(length: usize, quantile: f64) -> usize {
    (length as f64 * quantile).ceil() as usize - 1
}

fn percentile_usize(values: &[usize], quantile: f64) -> usize {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted[rank(sorted.len(), quantile)]
}

fn report_latency(label: &str, values: &[f64]) {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
    println!(
        "  {label} ms p50={:.6} p95={:.6} mean={:.6} total={:.6}",
        sorted[rank(sorted.len(), 0.5)],
        sorted[rank(sorted.len(), 0.95)],
        mean,
        sorted.iter().sum::<f64>(),
    );
}

#[derive(Deserialize)]
struct LocomoRow {
    qa: Vec<LocomoQuestion>,
    conversation: HashMap<String, serde_json::Value>,
}

#[derive(Deserialize)]
struct LocomoQuestion {
    question: String,
    category: u8,
    #[serde(default)]
    evidence: Vec<String>,
}

#[derive(Deserialize)]
struct LocomoTurn {
    speaker: String,
    dia_id: String,
    text: String,
    blip_caption: Option<String>,
}

fn locomo(path: &Path) -> BenchResult<()> {
    let mut full = Measurements::default();
    let mut small = Measurements::default();
    let mut index = IndexMeasurements::default();
    read_rows::<LocomoRow>(path, None, |mut row| {
        let mut raw_sessions: Vec<_> = row
            .conversation
            .keys()
            .filter_map(|key| {
                let number = key.strip_prefix("session_")?.parse::<usize>().ok()?;
                Some((number, key.clone()))
            })
            .collect();
        raw_sessions.sort_unstable();
        let mut engine = ChronoStateEngine::new();
        let mut known = HashMap::new();
        let start = Instant::now();
        for (number, key) in raw_sessions {
            let date = row
                .conversation
                .get(&format!("{key}_date_time"))
                .and_then(serde_json::Value::as_str)
                .and_then(Date::parse);
            let session = format!("S{number}");
            let raw = row
                .conversation
                .remove(&key)
                .ok_or("LoCoMo session disappeared")?;
            for turn in serde_json::from_value::<Vec<LocomoTurn>>(raw)? {
                let mut text = turn.text.trim().to_owned();
                if let Some(caption) = turn
                    .blip_caption
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    if !text.is_empty() {
                        text.push(' ');
                    }
                    text.push_str(&format!("[shared {}]", caption.trim_end_matches('.')));
                }
                known.insert(turn.dia_id.clone(), session.clone());
                engine.append_turn(Turn::new(turn.dia_id, &session, turn.speaker, text, date));
            }
        }
        index.index(&engine, start);
        for qa in row.qa {
            let evidence: HashSet<_> = qa
                .evidence
                .iter()
                .map(String::as_str)
                .filter(|id| known.contains_key(*id))
                .collect();
            let sessions: HashSet<_> = evidence.iter().map(|id| known[*id].as_str()).collect();
            let category = match qa.category {
                1 => "MH",
                2 => "Temp",
                3 => "OD",
                4 => "SH",
                5 => "ADV",
                other => return Err(format!("unknown LoCoMo category {other}").into()),
            };
            let question = Question {
                text: &qa.question,
                date: None,
                category,
                turns: evidence,
                sessions,
            };
            if qa.category != 5 {
                full.query(&engine, 4500, &question);
            }
            small.query(&engine, 500, &question);
        }
        Ok(())
    })?;
    if (full.queries.len(), small.queries.len()) != (1540, 1986) {
        return Err(format!(
            "LoCoMo expected 1540/1986 questions, got {}/{}",
            full.queries.len(),
            small.queries.len()
        )
        .into());
    }
    index.print("LoCoMo");
    full.print("LoCoMo", 4500)?;
    small.print("LoCoMo", 500)?;
    Ok(())
}

#[derive(Deserialize)]
struct LongRow {
    question_id: String,
    question_type: String,
    question: String,
    question_date: String,
    answer_session_ids: Vec<String>,
    haystack_dates: Vec<String>,
    haystack_session_ids: Vec<String>,
    haystack_sessions: Vec<Vec<LongTurn>>,
}

#[derive(Deserialize)]
struct LongTurn {
    role: String,
    content: String,
    #[serde(default)]
    has_answer: Option<bool>,
}

fn longmemeval(path: &Path, label: &str, limit: Option<usize>) -> BenchResult<()> {
    let mut index = IndexMeasurements::default();
    let mut full = Measurements::default();
    let mut small = Measurements::default();
    read_rows::<LongRow>(path, limit, |row| {
        if row.haystack_sessions.len() != row.haystack_dates.len()
            || row.haystack_sessions.len() != row.haystack_session_ids.len()
        {
            return Err(format!("mismatched haystack arrays for {}", row.question_id).into());
        }
        let mut evidence_ids = Vec::new();
        let mut engine = ChronoStateEngine::new();
        let start = Instant::now();
        for ((session, date), turns) in row
            .haystack_session_ids
            .into_iter()
            .zip(row.haystack_dates)
            .zip(row.haystack_sessions)
        {
            let date = Date::parse(&date);
            engine.append_session(turns.into_iter().enumerate().map(|(index, turn)| {
                let id = format!("{session}:{}", index + 1);
                if turn.has_answer == Some(true) {
                    evidence_ids.push(id.clone());
                }
                Turn::new(id, &session, turn.role, turn.content, date)
            }));
        }
        index.index(&engine, start);
        let category = match row.question_type.as_str() {
            "single-session-user" => "SSU",
            "single-session-assistant" => "SSA",
            "single-session-preference" => "SSP",
            "multi-session" => "Multi",
            "temporal-reasoning" => "Temp",
            "knowledge-update" => "KU",
            other => return Err(format!("unknown LongMemEval category {other}").into()),
        };
        let question = Question {
            text: &row.question,
            date: Date::parse(&row.question_date),
            category,
            turns: evidence_ids.iter().map(String::as_str).collect(),
            sessions: row.answer_session_ids.iter().map(String::as_str).collect(),
        };
        full.query(&engine, 4500, &question);
        small.query(&engine, 500, &question);
        Ok(())
    })?;
    let expected = limit.unwrap_or(500);
    if full.queries.len() != expected {
        return Err(format!(
            "{label}: expected {expected} questions, got {}",
            full.queries.len()
        )
        .into());
    }
    index.print(label);
    full.print(label, 4500)?;
    small.print(label, 500)?;
    Ok(())
}

/// Serde feeds one owned row at a time through SeqAccess. An intentional stop
/// exits before reading the unread part of a sliced benchmark.
fn read_rows<T: DeserializeOwned>(
    path: &Path,
    limit: Option<usize>,
    mut visit: impl FnMut(T) -> BenchResult<()>,
) -> BenchResult<()> {
    struct Rows<'a, T, F> {
        visit: F,
        limit: Option<usize>,
        stopped: &'a mut bool,
        row: PhantomData<T>,
    }
    impl<'de, T: DeserializeOwned, F: FnMut(T) -> BenchResult<()>> Visitor<'de> for Rows<'_, T, F> {
        type Value = ();
        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a JSON dataset array")
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
            let mut visit = self.visit;
            let mut count = 0;
            while let Some(row) = seq.next_element::<T>()? {
                visit(row).map_err(A::Error::custom)?;
                count += 1;
                if self.limit == Some(count) {
                    *self.stopped = true;
                    return Err(A::Error::custom("requested dataset slice completed"));
                }
            }
            Ok(())
        }
    }

    let file = File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut json =
        serde_json::Deserializer::from_reader(BufReader::with_capacity(128 * 1024, file));
    let mut stopped = false;
    let status = json.deserialize_seq(Rows {
        visit: &mut visit,
        limit,
        stopped: &mut stopped,
        row: PhantomData,
    });
    if !stopped {
        status
            .and_then(|()| json.end())
            .map_err(|error| format!("{}: {error}", path.display()))?;
    }
    Ok(())
}

fn japanese() -> BenchResult<()> {
    let start = Instant::now();
    let mut engine = ChronoStateEngine::new();
    for (id, session, speaker, text, date) in [
        (
            "J1",
            "1",
            "美咲",
            "私は東京に住んでいた。趣味は陶芸です。",
            "2024年2月8日",
        ),
        (
            "J2",
            "1",
            "美咲",
            "去年の夏に札幌で陶芸を始めた。",
            "2024年2月8日",
        ),
        (
            "J3",
            "2",
            "友人",
            "僕は横浜に住んでいます。サッカーが好きです。",
            "2024/04/11",
        ),
        (
            "J4",
            "2",
            "美咲",
            "3ヶ月前に青い陶器を買った。",
            "2024/04/11",
        ),
        ("J5", "3", "美咲", "先月大阪に引っ越した。", "2024年5月8日"),
        (
            "J6",
            "3",
            "美咲",
            "先週、ミロという猫を迎えた。",
            "2024年5月8日",
        ),
        (
            "J7",
            "4",
            "Rin",
            "I live in Kyoto. I love hiking and nature.",
            "2024-05-09",
        ),
        (
            "J8",
            "4",
            "美咲",
            "ミロは大阪の保護施設で出会った猫です。",
            "2024-05-09",
        ),
        (
            "J9",
            "4",
            "美咲",
            "山歩きも好きだけど、一番好きなのは陶芸です。",
            "2024-05-09",
        ),
        (
            "J10",
            "4",
            "友人",
            "私は福岡に旅行する予定です。ラーメンが好きです。",
            "2024-05-09",
        ),
    ] {
        engine.append_turn(Turn::new(id, session, speaker, text, Date::parse(date)));
    }
    let index = elapsed_ms(start);
    let mut times = Vec::new();
    let mut passed = 0;
    let mut verbatim = 0;
    let mut excerpts = 0;
    let mut violations = 0;
    let cases: &[(&str, &str, &[&str], &[&str])] = &[
        (
            "relative week",
            "美咲は先週どんな猫を迎えた？",
            &["J6"],
            &["[ymd:2024-04-29..2024-05-05]", "ミロ"],
        ),
        (
            "relative season",
            "美咲は去年の夏にどこで陶芸を始めた？",
            &["J2"],
            &["[ym:2023-06..2023-08]", "札幌"],
        ),
        (
            "relative month",
            "美咲は1月にどんな陶器を購入した？",
            &["J4"],
            &["[ym:2024-01]", "青い陶器"],
        ),
        (
            "causal update",
            "美咲は以前どこに住んでいて、現在はどこに住んでいる？",
            &["J1", "J5"],
            &["UPDATED 東京 ==> 大阪"],
        ),
        (
            "recommendation",
            "美咲の趣味に合うおすすめの体験は？",
            &["J1"],
            &["preference_hobby 陶芸"],
        ),
        (
            "multi-hop",
            "美咲が先週迎えた猫の名前と出会った場所は？",
            &["J6", "J8"],
            &["ミロ", "大阪の保護施設"],
        ),
        (
            "cross-language concept",
            "Rinにはどんなアウトドアがおすすめ？",
            &["J7"],
            &["hiking and nature"],
        ),
    ];
    for &(label, query, ids, text) in cases {
        let start = Instant::now();
        let result = engine.query_at(query, 500, Date::new(2024, 5, 10));
        times.push(elapsed_ms(start));
        let (valid, total) = excerpt_integrity(&result);
        verbatim += valid;
        excerpts += total;
        let budget_ok = result.estimated_tokens <= 500
            && chronostate_core::engine::estimate_tokens(&result.context)
                == result.estimated_tokens;
        violations += usize::from(!budget_ok);
        let ok = verify_case(&result, ids, text) && budget_ok && valid == total;
        passed += usize::from(ok);
        let retrieved: Vec<_> = result
            .turns
            .iter()
            .map(|item| item.turn.id.as_str())
            .collect();
        println!(
            "  JA {label}: {} | retrieved={retrieved:?}",
            if ok { "PASS" } else { "FAIL" }
        );
        if !ok {
            eprintln!("{}", result.context);
        }
    }
    println!(
        "JA bilingual suite | passed={passed}/{} | index ms={index:.6}",
        cases.len()
    );
    report_latency("query", &times);
    println!(
        "  corpus per index: estimated tokens={} | sessions={}",
        engine.estimated_text_tokens(),
        engine.session_count()
    );
    println!("  budget violations={violations} | verbatim excerpts={verbatim}/{excerpts}");
    if passed != cases.len() {
        return Err("Japanese evidence or annotation check failed".into());
    }
    Ok(())
}

fn verify_case(result: &SearchResult<'_>, ids: &[&str], text: &[&str]) -> bool {
    ids.iter()
        .all(|id| result.turns.iter().any(|item| item.turn.id == *id))
        && text.iter().all(|value| result.context.contains(value))
        && result.estimated_tokens <= 500
}

fn peak_rss() -> Option<f64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let high_water = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?;
    let kib: f64 = high_water.split_whitespace().next()?.parse().ok()?;
    Some(kib / 1024.0)
}

fn main() -> BenchResult<()> {
    let mut args = std::env::args_os().skip(1);
    let data = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../data"));
    let suite = args.next();
    let limit = args
        .next()
        .map(|arg| arg.to_string_lossy().parse::<usize>())
        .transpose()?;
    if limit.is_some_and(|n| !(1..=500).contains(&n)) || args.next().is_some() {
        return Err(
            "Usage: chronostate_bench [data-directory] [ja|locomo|small|medium] [question-limit]"
                .into(),
        );
    }
    let Some(suite) = suite else {
        println!("Recall uses evidence IDs and excludes empty gold sets from recall denominators. Timings exclude JSON input.");
        // Separate processes report independent peak RSS for each suite.
        for name in ["ja", "locomo", "small", "medium"] {
            let status = Command::new(std::env::current_exe()?)
                .arg(&data)
                .arg(name)
                .status()?;
            if !status.success() {
                return Err(format!("{name} benchmark exited with {status}").into());
            }
        }
        return Ok(());
    };
    let result = match suite.to_str() {
        Some("ja") if limit.is_none() => japanese(),
        Some("locomo") if limit.is_none() => locomo(&data.join("locomo10.json")),
        Some("small") => longmemeval(
            &data.join("longmemeval_s_cleaned.json"),
            "LongMemEval-S",
            limit,
        ),
        Some("medium") => longmemeval(
            &data.join("longmemeval_m_cleaned.json"),
            "LongMemEval-M",
            limit,
        ),
        _ => return Err("Unknown suite or unsupported question limit".into()),
    };
    if let Some(mib) = peak_rss() {
        println!("Peak RSS = {mib:.3} MiB");
        if suite == "medium" && mib >= 100.0 {
            return Err("LongMemEval-M peak RSS must be below 100 MiB".into());
        }
    }
    result
}
