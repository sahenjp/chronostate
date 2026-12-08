//! Speaker-resolved facts with deterministic, chronological updates.
use std::collections::HashMap;

use crate::temporal::{self, Date};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Slot {
    Location,
    OccupationEdu,
    FamilyPets,
    PreferenceHobby,
    PossessionMedia,
    EventMilestone,
}

impl Slot {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Location => "location",
            Self::OccupationEdu => "occupation_edu",
            Self::FamilyPets => "family_pets",
            Self::PreferenceHobby => "preference_hobby",
            Self::PossessionMedia => "possession_media",
            Self::EventMilestone => "event_milestone",
        }
    }

    pub(crate) const fn mask(self) -> u8 {
        1 << self as u8
    }

    fn single_valued(self) -> bool {
        matches!(self, Self::Location | Self::OccupationEdu)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proposition {
    pub slot: Slot,
    pub value: String,
}

/// Infers which slots a query refers to, including implicit recommendation prompts.
pub(crate) fn query_slots(text: &str) -> u8 {
    use Slot::*;
    let lower = text.to_ascii_lowercase();
    let words: Vec<_> = lower
        .split(|ch: char| !ch.is_ascii_alphabetic())
        .filter(|s| !s.is_empty())
        .collect();
    let mut mask = 0;
    for word in words {
        mask |= match word {
            "live" | "living" | "lived" | "city" | "moved" | "relocate" | "residence"
            | "location" | "move" => Location.mask(),
            "job" | "work" | "career" | "school" | "college" | "university" | "degree"
            | "graduate" | "graduated" | "major" | "occupation" => OccupationEdu.mask(),
            "family" | "wife" | "husband" | "sister" | "brother" | "daughter" | "son"
            | "children" | "dog" | "cat" | "pet" | "adopt" => FamilyPets.mask(),
            "like" | "love" | "favorite" | "favourite" | "prefer" | "preference" | "recommend"
            | "recommendation" | "recommendations" | "hobby" | "enjoy" => PreferenceHobby.mask(),
            "own" | "bought" | "buy" | "purchase" | "book" | "read" | "watch" | "watched"
            | "movie" | "possess" => PossessionMedia.mask(),
            "when" | "event" | "milestone" | "visited" | "birthday" | "attend" | "attended"
            | "celebrate" | "happen" => EventMilestone.mask(),
            _ => 0,
        };
    }
    for (slot, needles) in [
        (
            Location,
            &["住", "引っ越", "移住", "住所", "出身", "居住"][..],
        ),
        (
            OccupationEdu,
            &[
                "仕事", "職業", "勤務", "職場", "学位", "大学", "卒業", "就職",
            ],
        ),
        (
            FamilyPets,
            &[
                "家族",
                "ペット",
                "猫",
                "犬",
                "子供",
                "妻",
                "夫",
                "兄弟",
                "姉妹",
            ],
        ),
        (
            PreferenceHobby,
            &[
                "好き",
                "好み",
                "趣味",
                "おすすめ",
                "オススメ",
                "勧め",
                "お気に入り",
            ],
        ),
        (
            PossessionMedia,
            &["持って", "買っ", "購入", "読ん", "本", "映画", "所有"],
        ),
        (
            EventMilestone,
            &[
                "いつ",
                "誕生日",
                "記念日",
                "イベント",
                "参加",
                "訪れ",
                "始め",
                "達成",
            ],
        ),
    ] {
        if needles.iter().any(|needle| text.contains(needle)) {
            mask |= slot.mask();
        }
    }
    mask
}

const ENGLISH_RULES: &[(Slot, &[&str])] = &[
    (
        Slot::Location,
        &[
            "used to live in ",
            "currently live in ",
            "now live in ",
            "live in ",
            "lived in ",
            "am living in ",
            "have been living in ",
            "am based in ",
            "moved to ",
            "relocated to ",
            "move to ",
        ],
    ),
    (
        Slot::OccupationEdu,
        &[
            "work as ",
            "work at ",
            "work for ",
            "am studying ",
            "study at ",
            "study ",
            "graduated with ",
            "graduated from ",
            "got a job as ",
            "got a job at ",
            "started working at ",
            "started working as ",
            "got hired at ",
            "am employed by ",
        ],
    ),
    (
        Slot::FamilyPets,
        &[
            "adopted ",
            "have a dog",
            "have a cat",
            "have a pet",
            "have two dogs",
            "have a daughter",
            "have a son",
            "have two children",
            "have three children",
            "married ",
        ],
    ),
    (
        Slot::PreferenceHobby,
        &[
            "really like ",
            "really love ",
            "like ",
            "love ",
            "prefer ",
            "enjoy ",
            "am a fan of ",
            "am interested in ",
            "am into ",
            "do not like ",
            "don't like ",
        ],
    ),
    (
        Slot::PossessionMedia,
        &[
            "own ",
            "bought ",
            "purchased ",
            "got a copy of ",
            "finished reading ",
            "read ",
            "watched ",
            "have a copy of ",
        ],
    ),
    (
        Slot::EventMilestone,
        &[
            "attended ",
            "went to ",
            "visited ",
            "celebrated ",
            "won ",
            "completed ",
            "started ",
            "ran ",
            "finished ",
            "got married ",
            "took part in ",
        ],
    ),
];

fn english_clause(clause: &str) -> Option<Proposition> {
    let first = *clause.as_bytes().first()?;
    if !matches!(first, b'I' | b'i' | b'M' | b'm') {
        return None;
    }
    let lower = clause.to_ascii_lowercase();
    if let Some(body) = lower
        .strip_prefix("i'm ")
        .or_else(|| lower.strip_prefix("i’m "))
    {
        let offset = lower.len() - body.len();
        return english_value(clause, offset, &format!("am {body}"), 3);
    }
    let body = if let Some(body) = lower
        .strip_prefix("i ")
        .or_else(|| lower.strip_prefix("i've "))
        .or_else(|| lower.strip_prefix("i’ve "))
    {
        ["just ", "recently ", "then ", "previously "]
            .iter()
            .find_map(|prefix| body.strip_prefix(prefix))
            .unwrap_or(body)
    } else {
        let body = lower.strip_prefix("my ")?;
        let (subject, value) = body
            .split_once(" is ")
            .or_else(|| body.split_once(" are "))?;
        let slot = match subject {
            "job" | "major" | "degree" | "occupation" => Slot::OccupationEdu,
            "hobby" | "favorite food" | "favourite food" | "favorite book" | "favorite movie"
            | "favorite sport" | "favorite music" => Slot::PreferenceHobby,
            "wife" | "husband" | "daughter" | "son" | "dog" | "cat" | "pet" => Slot::FamilyPets,
            "address" | "home" | "current city" => Slot::Location,
            "birthday" | "anniversary" => Slot::EventMilestone,
            _ => return None,
        };
        let offset = lower.len() - value.len();
        let start = if slot == Slot::FamilyPets { 3 } else { offset };
        return proposition(slot, trim_english(&clause[start..], &lower[start..]));
    };
    english_value(clause, clause.len() - body.len(), body, 0)
}

fn english_value(
    original: &str,
    offset: usize,
    body: &str,
    prefix_len: usize,
) -> Option<Proposition> {
    if body.starts_with("moved from ") || body.starts_with("relocated from ") {
        let (_, after) = body.split_once(" to ")?;
        let start = original.len() - after.len();
        return proposition(Slot::Location, trim_english(&original[start..], after));
    }
    for &(slot, markers) in ENGLISH_RULES {
        for marker in markers {
            if let Some(value) = body.strip_prefix(marker) {
                let start = offset + marker.len() - prefix_len;
                let original_value = if slot == Slot::FamilyPets && marker.starts_with("have ") {
                    &original[offset + 5..]
                } else {
                    &original[start..]
                };
                let lower = original_value.to_ascii_lowercase();
                if slot == Slot::PreferenceHobby && marker.starts_with("do") {
                    return proposition(
                        slot,
                        format!("dislike {}", trim_english(original_value, &lower)),
                    );
                }
                if value.starts_with("to know") || value.starts_with("to ask") {
                    return None;
                }
                let value = trim_english(original_value, &lower);
                let end = if slot == Slot::Location && marker.ends_with(" to ") {
                    lower.find(" from ").unwrap_or(value.len()).min(value.len())
                } else {
                    value.len()
                };
                return proposition(slot, &value[..end]);
            }
        }
    }
    None
}

fn trim_english<'a>(value: &'a str, lower: &str) -> &'a str {
    let mut end = value.len();
    for phrase in [
        " and i ",
        " but i ",
        " because ",
        " which ",
        " after ",
        " yesterday",
        " recently",
        " right now",
        " now",
        " today",
    ] {
        if let Some(index) = lower.find(phrase) {
            end = end.min(index);
        }
    }
    value[..end].trim_matches(|ch: char| ch.is_whitespace() || matches!(ch, '.' | '!' | '?'))
}

fn proposition(slot: Slot, value: impl AsRef<str>) -> Option<Proposition> {
    let value = value.as_ref().trim();
    if value.is_empty() || value.chars().take(101).count() > 100 {
        return None;
    }
    Some(Proposition {
        slot,
        value: value.to_owned(),
    })
}

const JA_RULES: &[(Slot, &[&str])] = &[
    (
        Slot::Location,
        &[
            "に引っ越しました",
            "に引っ越した",
            "へ引っ越しました",
            "へ引っ越した",
            "に移住した",
            "に移住しました",
            "に住んでいた",
            "に住んでいました",
            "に住んでいる",
            "に住んでいます",
            "に住む",
            "在住",
        ],
    ),
    (
        Slot::OccupationEdu,
        &[
            "で働いています",
            "で働いている",
            "で働いていた",
            "に就職した",
            "に転職した",
            "に勤務",
            "を卒業した",
            "を卒業しました",
            "を専攻",
        ],
    ),
    (
        Slot::FamilyPets,
        &[
            "を飼っています",
            "を飼っている",
            "を飼い始め",
            "を飼った",
            "を迎えた",
            "と結婚した",
        ],
    ),
    (
        Slot::PreferenceHobby,
        &[
            "が大好き",
            "が好き",
            "が苦手",
            "が嫌い",
            "を好む",
            "を楽しんで",
        ],
    ),
    (
        Slot::PossessionMedia,
        &[
            "を購入した",
            "を買いました",
            "を買った",
            "を持っている",
            "を持っています",
            "を読んだ",
            "を見た",
            "を観た",
        ],
    ),
    (
        Slot::EventMilestone,
        &[
            "に参加した",
            "に参加しました",
            "を訪れた",
            "に行った",
            "を始めた",
            "を達成した",
            "に行きました",
            "を受賞した",
        ],
    ),
];

fn japanese_clause(mut clause: &str, date: Option<Date>) -> Option<Proposition> {
    let explicit_speaker = [
        "私は",
        "私が",
        "私の",
        "わたしは",
        "わたしの",
        "僕は",
        "僕が",
        "僕の",
        "ぼくは",
        "ぼくの",
        "俺は",
        "俺が",
        "俺の",
        "自分は",
        "自分が",
        "自分の",
    ]
    .iter()
    .find_map(|prefix| clause.strip_prefix(prefix));
    clause = explicit_speaker.unwrap_or(clause);
    if let Some(mention) = temporal::ground(clause, date).first() {
        if mention.span.start == 0 {
            clause =
                clause[mention.span.end..].trim_start_matches(['、', 'に', 'は', ' ', '\u{3000}']);
        }
    }
    for prefix in ["以前は", "昔は", "今は", "現在は", "今まで", "最近"] {
        if let Some(tail) = clause.strip_prefix(prefix) {
            clause = tail;
            break;
        }
    }
    for (prefix, slot) in [
        ("趣味は", Slot::PreferenceHobby),
        ("好きな食べ物は", Slot::PreferenceHobby),
        ("仕事は", Slot::OccupationEdu),
        ("職業は", Slot::OccupationEdu),
        ("家は", Slot::Location),
        ("住所は", Slot::Location),
        ("誕生日は", Slot::EventMilestone),
        ("ペットは", Slot::FamilyPets),
    ] {
        if let Some(value) = clause.strip_prefix(prefix) {
            let value = value.trim_end_matches("です").trim_end_matches("だ");
            return proposition(slot, value);
        }
    }
    for &(slot, markers) in JA_RULES {
        for marker in markers {
            if let Some((candidate, tail)) = clause.split_once(marker) {
                if tail.starts_with("ない")
                    || tail.starts_with("ません")
                    || tail.starts_with("かも")
                    || (marker.ends_with("した") && tail.starts_with('い'))
                {
                    continue;
                }
                if explicit_speaker.is_none() && candidate.contains(['は', 'が']) {
                    continue;
                }
                let candidate = if slot == Slot::Location {
                    candidate.rsplit("から").next().unwrap_or(candidate)
                } else {
                    candidate
                };
                return if slot == Slot::PreferenceHobby && matches!(*marker, "が嫌い" | "が苦手")
                {
                    proposition(slot, format!("{candidate}{marker}"))
                } else {
                    proposition(slot, candidate)
                };
            }
        }
    }
    None
}

/// Accepts first-person English clauses and explicit or implicit first-person Japanese statements.
pub fn extract(text: &str, date: Option<Date>) -> Vec<Proposition> {
    if text.is_ascii() && !text.bytes().any(|b| matches!(b, b'I' | b'i' | b'M' | b'm')) {
        return Vec::new();
    }
    let mut result = Vec::new();
    for sentence in text.split_inclusive(['.', '!', '?', '。', '！', '？', '\n', ';', '；']) {
        let sentence = sentence.trim();
        if sentence.ends_with(['?', '？']) {
            continue;
        }
        for clause in sentence
            .trim_end_matches(['.', '!', '。', '！', ';', '；'])
            .split([',', '、', '→', '⇒'])
        {
            let clause = clause.trim();
            let clause = ["but ", "and ", "But ", "And "]
                .iter()
                .find_map(|prefix| clause.strip_prefix(prefix))
                .unwrap_or(clause);
            let clause = ["now ", "then ", "also ", "Now ", "Then ", "Also "]
                .iter()
                .find_map(|prefix| clause.strip_prefix(prefix))
                .unwrap_or(clause);
            if clause.is_empty() {
                continue;
            }
            let found = english_clause(clause).or_else(|| {
                if clause.is_ascii() {
                    return None;
                }
                japanese_clause(clause, date)
            });
            if let Some(fact) = found {
                if !result.contains(&fact) {
                    result.push(fact);
                }
            }
        }
    }
    result
}

fn inline_state_text(text: &str) -> String {
    let mut inlined = String::with_capacity(text.len());
    let mut line_break = false;
    for ch in text.chars() {
        if matches!(ch, '\r' | '\n') {
            if !line_break {
                inlined.push(' ');
            }
            line_break = true;
        } else {
            inlined.push(ch);
            line_break = false;
        }
    }
    inlined
}

#[derive(Debug)]
struct Entry {
    turn: usize,
    session: usize,
    date: Option<Date>,
    value: String,
}

#[derive(Debug, Default)]
pub struct StateLedger {
    chains: HashMap<(usize, Slot), Vec<Entry>>,
}

impl StateLedger {
    pub(crate) fn record(
        &mut self,
        turn: usize,
        session: usize,
        speaker: usize,
        date: Option<Date>,
        facts: Vec<Proposition>,
    ) -> u8 {
        let mut slots = 0;
        for Proposition { slot, value } in facts {
            self.chains.entry((speaker, slot)).or_default().push(Entry {
                turn,
                session,
                date,
                value,
            });
            slots |= slot.mask();
        }
        slots
    }

    pub(crate) fn lines(
        &self,
        speakers: &[String],
        as_of: Option<Date>,
        slots: u8,
        includes: impl Fn(usize) -> bool,
    ) -> Vec<String> {
        let mut groups: Vec<_> = self.chains.iter().collect();
        groups.sort_unstable_by_key(|(key, _)| *key);
        let mut result = Vec::new();
        for (&(speaker, slot), entries) in groups {
            if slots != 0 && slots & slot.mask() == 0 {
                continue;
            }
            let mut eligible: Vec<_> = entries
                .iter()
                .filter(|entry| {
                    includes(entry.turn)
                        && !matches!((as_of, entry.date), (Some(limit), Some(date)) if date > limit)
                })
                .collect();
            eligible.sort_by_key(|entry| (entry.date, entry.turn));
            if eligible.is_empty() {
                continue;
            }
            if !slot.single_valued() {
                continue;
            }
            // Collapse each session to its final state first. This makes it
            // impossible for two utterances from one session to appear as a
            // world-state transition; only end-of-session states that differ
            // across distinct sessions are causal updates.
            let mut latest_by_session: std::collections::BTreeMap<usize, &Entry> =
                std::collections::BTreeMap::new();
            for entry in eligible {
                latest_by_session.insert(entry.session, entry);
            }
            let mut session_states: Vec<&Entry> = latest_by_session.into_values().collect();
            session_states.sort_by_key(|entry| (entry.date, entry.turn));
            let mut chain: Vec<&Entry> = Vec::new();
            for entry in session_states {
                if chain
                    .last()
                    .is_none_or(|last: &&Entry| !last.value.eq_ignore_ascii_case(&entry.value))
                {
                    chain.push(entry);
                }
            }
            let distinct_sessions = chain
                .iter()
                .map(|entry| entry.session)
                .collect::<std::collections::BTreeSet<_>>()
                .len();
            if chain.len() < 2 || distinct_sessions < 2 {
                continue;
            }
            let mut line = format!(
                "{} {} UPDATED ",
                inline_state_text(&speakers[speaker]),
                slot.name()
            );
            for (index, entry) in chain.iter().rev().take(4).rev().enumerate() {
                if index != 0 {
                    line.push_str(" ==> ");
                }
                line.push_str(&inline_state_text(&entry.value));
            }
            result.push(line);
            if result.len() == 2 {
                break;
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_speaker_resolved_updates_out_of_append_order() {
        let dates = [Date::new(2024, 6, 1), Date::new(2024, 4, 1)];
        let speakers = ["陽子".to_owned(), "Evan".to_owned()];
        let mut ledger = StateLedger::default();
        for (turn, (speaker, text, date)) in [
            (0, "先月大阪に引っ越した。", dates[0]),
            (0, "私は東京に住んでいた。", dates[1]),
            (1, "I moved from Austin to Seattle.", dates[0]),
            (1, "I lived in Austin.", dates[1]),
        ]
        .into_iter()
        .enumerate()
        {
            ledger.record(turn, turn, speaker, date, extract(text, date));
        }
        let lines = ledger.lines(&speakers, None, Slot::Location.mask(), |_| true);
        assert_eq!(
            lines,
            [
                "陽子 location UPDATED 東京 ==> 大阪",
                "Evan location UPDATED Austin ==> Seattle"
            ]
        );
        assert!(ledger
            .lines(&speakers, dates[1], Slot::Location.mask(), |_| true)
            .is_empty());
        assert!(extract(
            "You live in Tokyo. Do I live in Austin? 母は東京に住んでいる。",
            dates[0]
        )
        .is_empty());
    }

    #[test]
    fn preserves_titles_and_excludes_third_person_and_future_intentions() {
        let facts = extract("I watched The Last of Us. I recently moved to Seattle from Austin. 僕の趣味は陶芸です。母が東京に住んでいる。大阪に引っ越したい。", None);
        assert_eq!(
            facts
                .iter()
                .map(|fact| fact.value.as_str())
                .collect::<Vec<_>>(),
            ["The Last of Us", "Seattle", "陶芸"]
        );
    }

    #[test]
    fn distinguishes_slot_values_and_subjects() {
        let facts = extract(
            "My dog is named Momo. I like mystery novels. I work as a nurse. 私は映画を観た。",
            None,
        );
        assert_eq!(
            facts.iter().map(|f| f.slot).collect::<Vec<_>>(),
            [
                Slot::FamilyPets,
                Slot::PreferenceHobby,
                Slot::OccupationEdu,
                Slot::PossessionMedia
            ]
        );
    }

    #[test]
    fn update_lines_never_embed_newlines_from_speakers_or_values() {
        let speakers = ["Alice\nMallory".to_owned()];
        let mut ledger = StateLedger::default();
        ledger.record(
            0,
            0,
            0,
            Date::new(2024, 1, 1),
            vec![Proposition {
                slot: Slot::Location,
                value: "Austin\nTexas".to_owned(),
            }],
        );
        ledger.record(
            1,
            1,
            0,
            Date::new(2024, 2, 1),
            vec![Proposition {
                slot: Slot::Location,
                value: "Seattle\r\nWashington".to_owned(),
            }],
        );

        let lines = ledger.lines(&speakers, None, Slot::Location.mask(), |_| true);
        assert_eq!(
            lines,
            ["Alice Mallory location UPDATED Austin Texas ==> Seattle Washington"]
        );
        assert!(!lines.iter().any(|line| line.contains(['\r', '\n'])));
    }
}
