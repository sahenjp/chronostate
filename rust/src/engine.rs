//! Streaming postings, evidence scoring and token-bounded context assembly.
use std::collections::HashMap;
use std::fmt::Write;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Mutex;

use crate::features::{self, FeatureKind};
use crate::state_ledger::{self, StateLedger};
use crate::temporal::{self, Date, Mention};

mod packer;
mod wavefront;

#[derive(Clone, Debug)]
pub struct Turn {
    pub id: String,
    pub session_id: String,
    pub speaker: String,
    pub text: String,
    pub date: Option<Date>,
}

impl Turn {
    pub fn new(
        id: impl Into<String>,
        session_id: impl Into<String>,
        speaker: impl Into<String>,
        text: impl Into<String>,
        date: Option<Date>,
    ) -> Self {
        Self {
            id: id.into(),
            session_id: session_id.into(),
            speaker: speaker.into(),
            text: text.into(),
            date,
        }
    }
}

#[derive(Debug)]
pub struct RetrievedTurn<'a> {
    pub turn: &'a Turn,
    pub score: f32,
    /// Exact source substring returned by tight-budget retrieval.
    pub excerpt: Option<&'a str>,
}

#[derive(Debug)]
pub struct SearchResult<'a> {
    pub turns: Vec<RetrievedTurn<'a>>,
    pub context: String,
    pub estimated_tokens: usize,
}

// Feature IDs are already mixed. Session and speaker keys use the standard string hasher.
#[derive(Default)]
struct FeatureHasher(u64);

impl Hasher for FeatureHasher {
    fn finish(&self) -> u64 {
        self.0.rotate_left(17)
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("feature keys are u64")
    }
    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

type FeatureMap<T> = HashMap<u64, T, BuildHasherDefault<FeatureHasher>>;

#[derive(Debug)]
struct Posting {
    turn: u32,
    position: u16,
    count: u8,
}

#[derive(Debug, Default)]
struct Postings {
    hits: Vec<Posting>,
    sessions: usize,
    last_session: usize,
}

impl Postings {
    fn push(&mut self, session: usize, posting: Posting) {
        if self.hits.is_empty() || self.last_session != session {
            self.sessions += 1;
            self.last_session = session;
        }
        self.hits.push(posting);
    }
}

#[derive(Clone, Copy, Debug)]
struct TurnTopology {
    session: u32,
    speaker: u32,
    neighbors: [u32; 2],
    ordinal: i32,
}

impl TurnTopology {
    fn neighbors(self) -> impl Iterator<Item = usize> {
        self.neighbors
            .into_iter()
            .filter(|&id| id != u32::MAX)
            .map(|id| id as usize)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    User,
    Assistant,
    Other,
}

impl Role {
    fn from_speaker(speaker: &str) -> Self {
        if speaker.eq_ignore_ascii_case("user") {
            Self::User
        } else if speaker.eq_ignore_ascii_case("assistant") {
            Self::Assistant
        } else {
            Self::Other
        }
    }
}

#[derive(Debug)]
struct IndexedTurn {
    turn: Turn,
    session: usize,
    position: usize,
    speaker: usize,
    role: Role,
    terms: Box<[u64]>,
    calendar: Vec<Mention>,
    slots: u8,
    estimated_tokens: usize,
    text_tokens: usize,
    length_penalty: f32,
    persona: f32,
}

#[derive(Debug, Default)]
struct Session {
    turns: Vec<usize>,
    date: Option<Date>,
    tokens: usize,
}

#[derive(Debug, Default)]
pub struct ChronoStateEngine {
    turns: Vec<IndexedTurn>,
    topology: Vec<TurnTopology>,
    sessions: Vec<Session>,
    session_ids: HashMap<String, usize>,
    speakers: Vec<String>,
    speaker_ids: HashMap<String, usize>,
    postings: FeatureMap<Postings>,
    last_session: Option<usize>,
    interleaved: bool,
    calendar_cache: HashMap<Date, [u64; 3]>,
    ledger: StateLedger,
    latest: Option<Date>,
    text_tokens: usize,
    query_workspace: Mutex<wavefront::Workspace>,
}

impl ChronoStateEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn turn_count(&self) -> usize {
        self.turns.len()
    }

    pub fn session_count(&self) -> usize {
        self.sessions.len()
    }

    /// Raw conversation size without headers or annotations, using the native token estimator.
    pub fn estimated_text_tokens(&self) -> usize {
        self.text_tokens
    }

    /// Amortized constant time in the number of already-indexed turns. Work is
    /// proportional to the features of this turn plus sorting its feature IDs.
    /// Turns may arrive interleaved across sessions or out of date order.
    pub fn append_turn(&mut self, turn: Turn) -> usize {
        let session = self
            .session_ids
            .get(&turn.session_id)
            .copied()
            .unwrap_or_else(|| self.start_session(&turn));
        self.index_turn(turn, session)
    }

    /// Appends an ordered session occurrence. Imported histories can reuse a
    /// source session ID at different dates, with independent exchanges.
    /// Further incremental appends with that ID target its latest occurrence.
    pub fn append_session(&mut self, turns: impl IntoIterator<Item = Turn>) {
        let mut turns = turns.into_iter();
        let Some(first) = turns.next() else { return };
        let session = self.start_session(&first);
        let first_id = self.index_turn(first, session);
        for turn in turns {
            assert_eq!(turn.session_id, self.turns[first_id].turn.session_id);
            self.index_turn(turn, session);
        }
    }

    fn start_session(&mut self, turn: &Turn) -> usize {
        let session = self.sessions.len();
        self.session_ids.insert(turn.session_id.clone(), session);
        self.sessions.push(Session {
            date: turn.date,
            ..Session::default()
        });
        session
    }

    fn index_turn(&mut self, mut turn: Turn, session: usize) -> usize {
        self.interleaved |= self.last_session.is_some_and(|last| session < last);
        self.last_session = Some(session);
        turn.date = turn.date.or(self.sessions[session].date);
        if self.sessions[session].date.is_none() {
            self.sessions[session].date = turn.date;
        }
        self.latest = self.latest.max(turn.date);
        let speaker = match self.speaker_ids.get(&turn.speaker) {
            Some(&existing) => existing,
            None => {
                let new = self.speakers.len();
                self.speaker_ids.insert(turn.speaker.clone(), new);
                self.speakers.push(turn.speaker.clone());
                new
            }
        };

        let id = self.turns.len();
        let posting_id = u32::try_from(id).expect("ChronoState turn index overflow");
        assert_ne!(posting_id, u32::MAX, "ChronoState turn index overflow");
        let position = self.sessions[session].turns.len();
        let calendar = temporal::ground(&turn.text, turn.date);
        let extracted = features::extract(&turn.text);
        let mut ids: Vec<_> = extracted
            .ids
            .into_iter()
            .zip(
                extracted
                    .positions
                    .into_iter()
                    .map(|position| position.min(u16::MAX as usize) as u16),
            )
            .collect();
        for mention in &calendar {
            ids.extend(
                mention
                    .atoms()
                    .iter()
                    .map(|atom| (features::feature(FeatureKind::Calendar, atom), u16::MAX)),
            );
        }
        if let Some(date) = turn.date {
            let date_features = self.calendar_cache.entry(date).or_insert_with(|| {
                [
                    features::feature(FeatureKind::Calendar, &format!("year:{:04}", date.year())),
                    features::feature(
                        FeatureKind::Calendar,
                        &format!("ym:{:04}-{:02}", date.year(), date.month()),
                    ),
                    features::feature(FeatureKind::Calendar, &format!("ymd:{date}")),
                ]
            });
            ids.extend(date_features.iter().map(|&id| (id, u16::MAX)));
        }
        ids.sort_unstable();
        let mut terms = Vec::new();
        let mut start = 0;
        while start < ids.len() {
            let (feature, position) = ids[start];
            let mut end = start + 1;
            while end < ids.len() && ids[end].0 == feature {
                end += 1;
            }
            let count = (end - start).min(15) as u8;
            self.postings.entry(feature).or_default().push(
                session,
                Posting {
                    turn: posting_id,
                    position,
                    count,
                },
            );
            if matches!(
                features::kind(feature),
                FeatureKind::Content
                    | FeatureKind::Entity
                    | FeatureKind::Number
                    | FeatureKind::Phrase
            ) {
                terms.push(feature);
            }
            start = end;
        }

        let slots = self.ledger.record(
            id,
            session,
            speaker,
            turn.date,
            state_ledger::extract(&turn.text, turn.date),
        );
        let text_tokens = estimate_tokens(&turn.text);
        self.text_tokens += text_tokens;
        let annotation_tokens: usize = calendar
            .iter()
            .map(|mention| estimate_tokens(&mention.annotation()) + 2)
            .sum();
        let estimated_tokens = estimate_tokens(&turn.speaker) + 2 + text_tokens + annotation_tokens;
        let length_penalty = (60.0 / text_tokens.max(60) as f32).powf(0.15);
        let role = Role::from_speaker(&turn.speaker);
        let persona = if role == Role::Assistant {
            0.0
        } else {
            wavefront::persona(&turn.text)
        };
        self.sessions[session].tokens += estimated_tokens;
        let previous = self.sessions[session].turns.last().copied();
        if let Some(previous) = previous {
            self.topology[previous].neighbors[1] = posting_id;
        }
        self.topology.push(TurnTopology {
            session: session as u32,
            speaker: speaker as u32,
            neighbors: [previous.map_or(u32::MAX, |id| id as u32), u32::MAX],
            ordinal: turn.date.map_or(-1, Date::ordinal),
        });
        self.sessions[session].turns.push(id);
        self.query_workspace.get_mut().unwrap().push_turn();
        self.turns.push(IndexedTurn {
            turn,
            session,
            position,
            speaker,
            role,
            terms: terms.into_boxed_slice(),
            calendar,
            slots,
            estimated_tokens,
            text_tokens,
            length_penalty,
            persona,
        });
        id
    }

    pub fn query(&self, text: &str, budget: usize) -> SearchResult<'_> {
        self.query_at(text, budget, None)
    }

    /// Queries prior turns, optionally bounding source timestamps and anchoring query dates.
    pub fn query_at(&self, text: &str, budget: usize, as_of: Option<Date>) -> SearchResult<'_> {
        if budget == 0 || self.turns.is_empty() || text.trim().is_empty() {
            return SearchResult {
                turns: Vec::new(),
                context: String::new(),
                estimated_tokens: 0,
            };
        }
        // Only take the lock to borrow storage. Concurrent reads can allocate
        // their own workspace and proceed independently.
        let mut workspace = std::mem::take(&mut *self.query_workspace.lock().unwrap());
        let mut wave = wavefront::score(self, text, as_of, &mut workspace);
        let result = packer::pack(self, &wave, budget, as_of);
        workspace.evidence = std::mem::take(&mut wave.evidence);
        let mut stored = self.query_workspace.lock().unwrap();
        if stored.evidence.capacity() < workspace.evidence.capacity() {
            *stored = workspace;
        }
        result
    }

    fn adjacent(&self, id: usize, distance: usize) -> [Option<usize>; 2] {
        let doc = &self.turns[id];
        let rows = &self.sessions[doc.session].turns;
        [
            doc.position
                .checked_sub(distance)
                .map(|position| rows[position]),
            rows.get(doc.position + distance).copied(),
        ]
    }

    /// Renders cross-session speaker state updates up to the supplied calendar date.
    pub fn compiled_facts(&self, as_of: Option<Date>) -> String {
        state_update_card(self.ledger.lines(&self.speakers, as_of, 0, |_| true), 90)
    }
}

fn state_update_card(lines: Vec<String>, token_budget: usize) -> String {
    let mut card = "[State Updates]\n".to_owned();
    let mut accepted = false;
    for line in lines {
        if card.lines().count() >= 3 {
            break;
        }
        let candidate_card = format!("{card}{line}\n");
        let card_cost = estimate_tokens(&candidate_card);
        if card_cost > 90 || card_cost > token_budget {
            break;
        }
        card = candidate_card;
        accepted = true;
    }
    if accepted {
        card
    } else {
        String::new()
    }
}

fn strongest(scores: &[f32], limit: usize) -> Vec<usize> {
    let mut ids: Vec<_> = (0..scores.len()).filter(|&id| scores[id] > 0.0).collect();
    let order = |&a: &usize, &b: &usize| scores[b].total_cmp(&scores[a]).then(a.cmp(&b));
    if ids.len() > limit {
        ids.select_nth_unstable_by(limit, order);
        ids.truncate(limit);
    }
    ids.sort_unstable_by(order);
    ids
}

/// Dependency-free conservative budget estimator. ASCII digits count
/// individually because modern BPE tokenizers frequently emit one token per
/// digit. Lowercase ASCII words are bounded at four characters per token,
/// while uppercase or mixed-case runs are split at case transitions and
/// uppercase runs use three characters per two tokens. Three- and four-byte
/// UTF-8 characters count as two tokens because rare CJK codepoints often
/// exceed one BPE token per character. Other punctuation and non-ASCII
/// characters count individually. A newline takes one unit.
pub fn estimate_tokens(text: &str) -> usize {
    let mut count = 0;
    let mut offset = 0;
    let bytes = text.as_bytes();
    while offset < bytes.len() {
        let byte = bytes[offset];
        if byte.is_ascii_alphabetic() || byte.is_ascii_digit() {
            let start = offset;
            let digit = byte.is_ascii_digit();
            let uppercase = byte.is_ascii_uppercase();
            offset += 1;
            while offset < bytes.len()
                && if digit {
                    bytes[offset].is_ascii_digit()
                } else if uppercase {
                    bytes[offset].is_ascii_uppercase()
                } else {
                    bytes[offset].is_ascii_lowercase()
                }
            {
                offset += 1;
            }
            let length = offset - start;
            count += if digit {
                length
            } else if uppercase {
                (2 * length).div_ceil(3)
            } else {
                length.div_ceil(4)
            };
            continue;
        }
        if byte >= 0xe0 {
            count += 2;
        } else if byte == b'\n' || (!byte.is_ascii_whitespace() && byte & 0xc0 != 0x80) {
            count += 1;
        }
        offset += 1;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn appends_live_and_respects_dates_and_context_budget() {
        let mut engine = ChronoStateEngine::new();
        let old = Date::new(2024, 5, 4);
        let new = Date::new(2024, 6, 4);
        engine.append_turn(Turn::new("d1", "s1", "Mika", "私は東京に住んでいた。", old));
        let before = engine.query("ミカはどこに住んでいた？", 500);
        assert!(before.context.contains("東京"));
        engine.append_turn(Turn::new("d2", "s2", "Mika", "先月大阪に引っ越した。", new));
        engine.append_turn(Turn::new("d3", "s1", "Mika", "犬を飼っています。", None));
        assert_eq!(engine.session_count(), 2);
        assert_eq!(engine.turn_count(), 3);
        let after = engine.query("現在どこに住んでいますか？", 500);
        assert!(after.context.contains("UPDATED 東京 ==> 大阪"));
        assert!(after.context.find("東京").unwrap() < after.context.find("大阪").unwrap());
        assert!(after.context.contains("[ym:2024-05]"));
        assert_eq!(after.estimated_tokens, estimate_tokens(&after.context));
        for budget in 0..100 {
            let found = engine.query("現在どこに住んでいますか？", budget);
            assert!(found.estimated_tokens <= budget);
        }
        assert!(!engine
            .query_at("現在どこに住んでいますか？", 500, old)
            .context
            .contains("大阪"));
    }

    #[test]
    fn repeated_source_session_ids_do_not_join_exchanges() {
        let mut engine = ChronoStateEngine::new();
        engine.append_session([
            Turn::new("old", "reused", "user", "Meteorite fragment found.", None),
            Turn::new(
                "old-reply",
                "reused",
                "assistant",
                "Found near the crater.",
                None,
            ),
        ]);
        engine.append_session([Turn::new(
            "new",
            "reused",
            "user",
            "Bonsai roots need watering.",
            None,
        )]);
        engine.append_turn(Turn::new(
            "new-reply",
            "reused",
            "assistant",
            "Check the soil first.",
            None,
        ));
        assert_eq!(engine.session_count(), 2);
        let found = engine.query("meteorite", 500);
        let ids: Vec<_> = found
            .turns
            .iter()
            .map(|item| item.turn.id.as_str())
            .collect();
        assert_eq!(ids, ["old", "old-reply"]);
        let found = engine.query("bonsai", 500);
        let ids: Vec<_> = found
            .turns
            .iter()
            .map(|item| item.turn.id.as_str())
            .collect();
        assert_eq!(ids, ["new", "new-reply"]);
    }

    #[test]
    fn tight_excerpts_keep_unicode_source_boundaries() {
        let mut engine = ChronoStateEngine::new();
        let message = format!(
            "{} 群青の陶器は札幌で買った。{}",
            "話の前置き。".repeat(80),
            "Details. ".repeat(80)
        );
        engine.append_turn(Turn::new("1", "s1", "美咲", message, None));
        let found = engine.query("群青の陶器", 65);
        assert_eq!(found.turns.len(), 1);
        let row = &found.turns[0];
        let excerpt = row.excerpt.unwrap();
        assert!(excerpt.contains("群青"));
        assert!(excerpt.len() < row.turn.text.len());
        assert!(row.turn.text.contains(excerpt) && found.context.contains(excerpt));
        assert_eq!(found.estimated_tokens, estimate_tokens(&found.context));
        assert!(found.estimated_tokens <= 65);
    }

    #[test]
    fn lexical_evidence_propagates_across_the_exchange() {
        let mut engine = ChronoStateEngine::new();
        engine.append_turn(Turn::new("1", "s1", "user", "What about Tynemouth?", None));
        engine.append_turn(Turn::new(
            "2",
            "s1",
            "assistant",
            "The exhibition is on Tuesday.",
            None,
        ));
        engine.append_turn(Turn::new(
            "3",
            "s2",
            "assistant",
            "This session is unrelated.",
            None,
        ));
        let found = engine.query("Tynemouth", 450);
        let ids: Vec<_> = found
            .turns
            .iter()
            .map(|turn| turn.turn.id.as_str())
            .collect();
        assert_eq!(ids, ["1", "2"]);
    }
    #[test]
    fn state_updates_are_cross_session_only_and_bounded() {
        let mut engine = ChronoStateEngine::new();
        engine.append_session([
            Turn::new(
                "a1",
                "same",
                "Alice",
                "I lived in Austin.",
                Date::new(2024, 1, 1),
            ),
            Turn::new(
                "a2",
                "same",
                "Alice",
                "I moved to Seattle.",
                Date::new(2024, 1, 1),
            ),
        ]);
        assert_eq!(engine.compiled_facts(None), "");
        engine.append_session([Turn::new(
            "b1",
            "next",
            "Alice",
            "I moved to Portland.",
            Date::new(2024, 2, 1),
        )]);
        let card = engine.compiled_facts(None);
        assert!(card.starts_with(
            "[State Updates]
"
        ));
        assert!(card.contains("Seattle ==> Portland"));
        assert!(!card.contains("Austin ==> Seattle"));
        assert!(card.lines().count() <= 3);
        assert!(estimate_tokens(card.trim_end()) <= 90);

        let mut crowded = ChronoStateEngine::new();
        for (pos, speaker) in ["Alice", "Beth", "Carol"].into_iter().enumerate() {
            crowded.append_session([Turn::new(
                format!("old-{pos}"),
                format!("first-{pos}"),
                speaker,
                "I lived in Austin.",
                Date::new(2024, 1, 1),
            )]);
            crowded.append_session([Turn::new(
                format!("new-{pos}"),
                format!("second-{pos}"),
                speaker,
                "I moved to Portland.",
                Date::new(2024, 2, 1),
            )]);
        }
        let crowded_card = crowded.compiled_facts(None);
        assert!(crowded_card.lines().count() <= 3);
        assert!(estimate_tokens(crowded_card.trim_end()) <= 90);
    }

    #[test]
    fn newline_in_speaker_names_cannot_expand_state_update_cards() {
        let mut engine = ChronoStateEngine::new();
        engine.append_session([Turn::new(
            "old",
            "first",
            "Alice\nMallory",
            "I lived in Austin.",
            Date::new(2024, 1, 1),
        )]);
        engine.append_session([Turn::new(
            "new",
            "second",
            "Alice\nMallory",
            "I moved to Portland.",
            Date::new(2024, 2, 1),
        )]);

        let card = engine.compiled_facts(None);
        assert!(card.contains("Alice Mallory location UPDATED Austin ==> Portland"));
        assert!(card.lines().count() <= 3);
        assert!(estimate_tokens(&card) <= 90);
    }

    #[test]
    fn state_update_card_measures_exact_rendered_boundary() {
        let mut widest = None;
        for width in 0..200 {
            let line = format!("Alice location UPDATED {} ==> Portland", "1".repeat(width));
            let card = state_update_card(vec![line], 90);
            if card.is_empty() {
                break;
            }
            widest = Some(card);
        }
        let card = widest.expect("a short state-update card must fit");
        assert_eq!(estimate_tokens(&card), 90);
        assert!(card.lines().count() <= 3);

        let boundary_line = card
            .lines()
            .nth(1)
            .expect("the fitted card contains one update line")
            .to_owned()
            + "1";
        assert!(state_update_card(vec![boundary_line], 90).is_empty());
    }

    #[test]
    fn token_estimator_counts_digits_and_words_conservatively() {
        assert_eq!(estimate_tokens("1234567890"), 10);
        assert_eq!(estimate_tokens("abcd"), 1);
        assert_eq!(estimate_tokens("abcde"), 2);
        assert_eq!(estimate_tokens("supercalifragilistic"), 5);
        assert!(estimate_tokens("2024-06-03") >= 10);
        assert_eq!(estimate_tokens("東京"), 4);
        assert!(estimate_tokens("私は東京に住んでいます。") >= 8);
        assert!(estimate_tokens("AB12CD") >= 4);
        assert!(estimate_tokens("aBaBaBaB") >= 6);
    }
}
