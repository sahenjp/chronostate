use super::*;
use crate::temporal::Period;

const POISSON: [f32; 16] = [
    0.0, 0.7534, 0.9392, 0.9850, 0.9963, 0.9991, 0.9998, 0.9999, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0,
];
const EXCHANGE: f32 = 0.45;
const SPILLOVER: f32 = 0.16;
const DIFFUSION: [f32; 4] = [0.42, 0.2423, 0.1398, 0.0807];

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Evidence {
    pub score: f32,
    pub exact_score: f32,
    pub exact: u64,
    pub exchange: u64,
    pub bridge: u64,
}

/// Per-turn buffers are retained across queries and can be initialized while
/// indexing. None of the retained storage contributes to later query scores.
#[derive(Debug, Default)]
pub(super) struct Workspace {
    pub evidence: Vec<Evidence>,
    visited: Vec<usize>,
    exact_weight: Vec<f32>,
    positions: Vec<u16>,
    coherence: Vec<f32>,
    base: Vec<f32>,
}

impl Workspace {
    pub(super) fn push_turn(&mut self) {
        self.evidence.push(Evidence::default());
        self.visited.push(0);
        self.exact_weight.push(0.0);
        self.positions.push(u16::MAX);
        self.coherence.push(0.0);
        self.base.push(0.0);
    }

    fn reset(&mut self, turns: usize) {
        fn reset_vec<T: Copy>(values: &mut Vec<T>, length: usize, value: T) {
            values.resize(length, value);
            values.fill(value);
        }

        reset_vec(&mut self.evidence, turns, Evidence::default());
        reset_vec(&mut self.visited, turns, 0);
        reset_vec(&mut self.exact_weight, turns, 0.0);
        reset_vec(&mut self.positions, turns, u16::MAX);
        reset_vec(&mut self.coherence, turns, 0.0);
        reset_vec(&mut self.base, turns, 0.0);
    }
}

pub(super) struct Wave {
    pub evidence: Vec<Evidence>,
    pub weights: Vec<f32>,
    pub bridge_weights: Vec<f32>,
    pub query_atoms: Vec<u64>,
    pub bridge_atoms: Vec<u64>,
    pub slots: u8,
    pub personal: bool,
    pub assistant_recall: bool,
    pub temporal: bool,
}

#[derive(Clone, Copy)]
struct Atom {
    id: u64,
    weight: f32,
    parent: Option<u64>,
}

fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|ch: char| !ch.is_alphabetic())
        .filter(|word| !word.is_empty())
}

pub(super) fn persona(text: &str) -> f32 {
    if text.is_ascii() {
        words(text)
            .filter(|word| {
                matches!(
                    *word,
                    "like"
                        | "love"
                        | "enjoy"
                        | "prefer"
                        | "hobby"
                        | "favorite"
                        | "favourite"
                        | "passionate"
                        | "usually"
                        | "always"
                        | "allergic"
                        | "vegan"
                        | "vegetarian"
                        | "meaningful"
                        | "memorable"
                        | "collect"
                )
            })
            .take(4)
            .count() as f32
            * 0.25
    } else {
        ["好き", "趣味", "お気に入り", "苦手"]
            .iter()
            .filter(|word| text.contains(*word))
            .count() as f32
            * 0.25
    }
}

fn contains_any(text: &str, cues: &[&str]) -> bool {
    cues.iter().any(|cue| text.contains(cue))
}

fn kind_weight(kind: FeatureKind) -> f32 {
    match kind {
        FeatureKind::Content => 1.0,
        FeatureKind::Prefix => 0.45,
        FeatureKind::Phrase => 1.35,
        FeatureKind::Entity => 1.75,
        FeatureKind::Number => 1.75,
        FeatureKind::Concept => 0.55,
        FeatureKind::Calendar => 2.10,
    }
}

fn frequency(engine: &ChronoStateEngine, postings: &Postings) -> usize {
    if engine.interleaved {
        postings
            .hits
            .iter()
            .map(|hit| engine.topology[hit.turn as usize].session)
            .collect::<std::collections::HashSet<_>>()
            .len()
    } else {
        postings.sessions
    }
}

fn surprisal(engine: &ChronoStateEngine, postings: &Postings) -> f32 {
    let sessions =
        (engine.session_count() as f32 + 1.0) / (frequency(engine, postings) as f32 + 0.5);
    let turns = (engine.turn_count() as f32 + 1.0) / (postings.hits.len() as f32 + 0.5);
    0.65 * sessions.log2() + 0.35 * turns.log2()
}

fn query_atoms(engine: &ChronoStateEngine, text: &str, as_of: Option<Date>) -> (Vec<Atom>, bool) {
    let extracted = features::extract(text);
    let mut raw = FeatureMap::default();
    let mut root_at = HashMap::new();
    for (&id, &pos) in extracted.ids.iter().zip(&extracted.positions) {
        if features::kind(id) == FeatureKind::Content {
            root_at.insert(pos, id);
        }
    }
    for (id, pos) in extracted.ids.into_iter().zip(extracted.positions) {
        if features::kind(id) != FeatureKind::Concept {
            let parent = (features::kind(id) == FeatureKind::Prefix)
                .then(|| root_at.get(&pos).copied())
                .flatten();
            raw.insert(id, parent);
        }
    }
    let mentions = temporal::ground(text, as_of.or(engine.latest));
    for mention in &mentions {
        let prefix = match mention.period {
            Period::Day | Period::Week => "ymd:",
            Period::Month | Period::Season => "ym:",
            Period::Year => "year:",
        };
        for atom in mention
            .atoms()
            .into_iter()
            .filter(|atom| atom.starts_with(prefix))
        {
            raw.insert(features::feature(FeatureKind::Calendar, &atom), None);
        }
    }
    let mut atoms: Vec<_> = raw
        .into_iter()
        .filter_map(|(id, parent)| {
            let posting = engine.postings.get(&id)?;
            let weight = surprisal(engine, posting) * kind_weight(features::kind(id));
            (weight > 0.0).then_some(Atom { id, weight, parent })
        })
        .collect();
    atoms.sort_unstable_by(|a, b| b.weight.total_cmp(&a.weight).then(a.id.cmp(&b.id)));
    (atoms, !mentions.is_empty())
}

fn score_direct(
    engine: &ChronoStateEngine,
    atoms: &[Atom],
    eligible: &[bool],
    workspace: &mut Workspace,
) {
    let mut session_visited = vec![0; engine.session_count()];
    let mut session_spill = vec![0.0; engine.session_count()];
    let total = atoms.iter().map(|atom| atom.weight).sum::<f32>().max(1.0);
    let Workspace {
        evidence: field,
        visited,
        exact_weight,
        positions,
        coherence,
        ..
    } = workspace;

    for (index, atom) in atoms.iter().enumerate() {
        let stamp = index + 1;
        let bit = 1_u64.checked_shl(index as u32).unwrap_or(0);
        let hits = &engine.postings[&atom.id].hits;
        let parent_hits = atom
            .parent
            .and_then(|id| engine.postings.get(&id))
            .map(|p| p.hits.as_slice());
        let exchange = EXCHANGE * atom.weight;
        let spill = SPILLOVER * atom.weight;
        for hit in hits {
            let id = hit.turn as usize;
            if !eligible[id] {
                continue;
            }
            let session = engine.topology[id].session as usize;
            if session_visited[session] != stamp {
                session_visited[session] = stamp;
                session_spill[session] += spill;
            }
            visited[id] = stamp;
            let item = &mut field[id];
            item.score -= spill;
            if parent_hits
                .is_some_and(|rows| rows.binary_search_by_key(&hit.turn, |row| row.turn).is_ok())
            {
                continue;
            }
            let exact = atom.weight * POISSON[hit.count as usize];
            item.exact |= bit;
            item.score += exact;
            item.exact_score += exact;
            exact_weight[id] += atom.weight;
            if hit.position != u16::MAX {
                let previous = positions[id];
                if previous != u16::MAX {
                    let bonus = match hit.position.abs_diff(previous) {
                        0 => 0.0,
                        1..=26 => 0.28,
                        27..=65 => 0.18,
                        66..=135 => 0.08,
                        _ => 0.0,
                    };
                    coherence[id] = coherence[id].max(bonus);
                }
                positions[id] = hit.position;
            }
        }
        for hit in hits {
            let id = hit.turn as usize;
            if !eligible[id] {
                continue;
            }
            let node = engine.topology[id];
            for other in node.neighbors() {
                if visited[other] != stamp
                    && eligible[other]
                    && engine.topology[other].speaker != node.speaker
                {
                    visited[other] = stamp;
                    field[other].exchange |= bit;
                    field[other].score += exchange - spill;
                }
            }
        }
    }
    for (id, item) in field.iter_mut().enumerate().filter(|(id, _)| eligible[*id]) {
        let doc = &engine.turns[id];
        let fraction = exact_weight[id] / total;
        item.score = (item.score + session_spill[doc.session]).max(0.0)
            * (1.0 + 0.85 * fraction * fraction)
            * (1.0 + coherence[id])
            * doc.length_penalty;
    }
}

fn bridge_atoms(
    engine: &ChronoStateEngine,
    query: &[Atom],
    field: &[Evidence],
    eligible: &[bool],
) -> FeatureMap<f32> {
    let mut accrued = FeatureMap::<(f32, usize)>::default();
    let query_ids: FeatureMap<_> = query.iter().map(|atom| (atom.id, ())).collect();
    let scores: Vec<_> = field.iter().map(|row| row.score).collect();
    let (seed_limit, neighborhood_limit, atom_limit) = if engine.session_count() >= 128 {
        (6, 64, 20)
    } else if engine.estimated_text_tokens() > 100 * engine.turn_count() {
        (12, 180, 36)
    } else {
        (18, usize::MAX, 42)
    };
    let ranked = strongest(&scores, seed_limit * 4);
    let Some(&first) = ranked.first() else {
        return FeatureMap::default();
    };
    let peak = scores[first];
    let mut per_session = vec![0; engine.session_count()];
    let mut seeds = 0;
    let max_df = (engine.session_count() * 3).div_ceil(10).max(8);
    for id in ranked {
        let doc = &engine.turns[id];
        if seeds == seed_limit || (seeds >= 5 && scores[id] < 0.12 * peak) {
            break;
        }
        if per_session[doc.session] >= 3 {
            continue;
        }
        per_session[doc.session] += 1;
        seeds += 1;
        let strength = scores[id] / peak;
        for other in std::iter::once(id)
            .chain(engine.topology[id].neighbors())
            .filter(|&other| eligible[other])
        {
            let terms = &engine.turns[other].terms;
            let stride = terms.len().div_ceil(neighborhood_limit).max(1);
            for &term in terms.iter().step_by(stride) {
                let hits = &engine.postings[&term];
                if hits.hits.len() < 2 || hits.sessions > max_df {
                    continue;
                }
                let (mass, last_seed) = accrued.entry(term).or_default();
                if *last_seed != seeds {
                    *last_seed = seeds;
                    *mass += strength;
                }
            }
        }
    }
    let mut ranked: Vec<_> = accrued
        .into_iter()
        .filter_map(|(term, (mass, _))| {
            if query_ids.contains_key(&term) {
                return None;
            }
            let hits = &engine.postings[&term];
            let kind = features::kind(term);
            let dfs = frequency(engine, hits);
            if dfs == 1 && !matches!(kind, FeatureKind::Content | FeatureKind::Entity) {
                return None;
            }
            let locality = if dfs >= 2 { 1.0 } else { 0.65 };
            Some((
                term,
                locality * mass * surprisal(engine, hits) * kind_weight(kind),
            ))
        })
        .collect();
    let order = |a: &(u64, f32), b: &(u64, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if ranked.len() > atom_limit {
        ranked.select_nth_unstable_by(atom_limit, order);
        ranked.truncate(atom_limit);
    }
    ranked.sort_unstable_by(order);
    let total: f32 = ranked.iter().map(|&(_, weight)| weight).sum();
    let query_total: f32 = query.iter().map(|atom| atom.weight).sum();
    ranked
        .into_iter()
        .map(|(term, weight)| (term, weight * (0.58 * query_total / total)))
        .collect()
}

/// Estimate positive pointwise mutual information from corpus occurrences of
/// selective query atoms and their immediate exchange neighborhoods.
fn associative_atoms(
    engine: &ChronoStateEngine,
    query: &[Atom],
    eligible: &[bool],
    bridge: &mut FeatureMap<f32>,
) {
    let mut best = FeatureMap::<f32>::default();
    let mut joint = FeatureMap::<(u32, u32)>::default();
    let docs = engine.turn_count() as f32;
    let (seed_limit, frequency_limit, neighborhood_limit) = if engine.session_count() >= 128 {
        (2, 12, 56)
    } else if engine.estimated_text_tokens() > 100 * engine.turn_count() {
        (3, 22, 80)
    } else {
        (4, 32, 100)
    };
    for atom in query
        .iter()
        .filter(|atom| {
            matches!(
                features::kind(atom.id),
                FeatureKind::Content | FeatureKind::Entity
            )
        })
        .filter(|atom| (2..=frequency_limit).contains(&engine.postings[&atom.id].hits.len()))
        .take(seed_limit)
    {
        joint.clear();
        let mut samples = 0;
        for hit in &engine.postings[&atom.id].hits {
            let id = hit.turn as usize;
            if !eligible[id] {
                continue;
            }
            samples += 1;
            for other in std::iter::once(id)
                .chain(engine.topology[id].neighbors())
                .filter(|&other| eligible[other])
            {
                // Cap broad neighborhoods so one verbose response cannot
                // dominate this secondary channel.
                for &term in engine.turns[other]
                    .terms
                    .iter()
                    .filter(|&&term| {
                        matches!(
                            features::kind(term),
                            FeatureKind::Content | FeatureKind::Entity
                        )
                    })
                    .take(neighborhood_limit)
                {
                    let (count, last) = joint.entry(term).or_default();
                    if *last != samples {
                        *count += 1;
                        *last = samples;
                    }
                }
            }
        }
        for (&term, &(count, _)) in &joint {
            if count < 2 || query.iter().any(|atom| atom.id == term) {
                continue;
            }
            let postings = &engine.postings[&term];
            if postings.sessions < 2 {
                continue;
            }
            let pmi = ((count as f32 + 0.5) * docs
                / ((samples as f32 + 1.0) * (postings.hits.len() as f32 * 3.0 + 1.0)))
                .ln();
            if pmi >= 1.5 {
                let gain = (0.08 * atom.weight * pmi).min(0.65);
                let entry = best.entry(term).or_default();
                *entry = entry.max(gain);
            }
        }
    }
    let mut ranked: Vec<_> = best.into_iter().collect();
    let order = |a: &(u64, f32), b: &(u64, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if ranked.len() > 8 {
        ranked.select_nth_unstable_by(8, order);
        ranked.truncate(8);
    }
    for (term, gain) in ranked {
        let entry = bridge.entry(term).or_default();
        *entry = entry.max(gain);
    }
}

fn trigger_atoms(
    engine: &ChronoStateEngine,
    query: &[Atom],
    lower: &str,
    preference: bool,
    bridge: &mut FeatureMap<f32>,
) {
    let observed = query
        .iter()
        .filter(|atom| features::kind(atom.id) == FeatureKind::Content)
        .count();
    let extracted = features::extract(lower);
    let lexical = extracted
        .ids
        .iter()
        .filter(|&&id| features::kind(id) == FeatureKind::Content)
        .count();
    if !preference && observed * 4 > lexical {
        return;
    }
    let general_activity = contains_any(
        lower,
        &[
            "hobby",
            "hobbies",
            "interests",
            "activities",
            "activity",
            "gift",
            "enjoy",
            "recommend",
            "趣味",
            "おすすめ",
        ],
    );
    let relationship = contains_any(lower, &["relationship", "marital", "家族", "関係"]);
    for (index, name) in features::CONCEPTS.into_iter().enumerate() {
        let id = features::feature(FeatureKind::Concept, name);
        if !extracted.ids.contains(&id)
            && !(general_activity && matches!(index, 0..=4 | 7..=12 | 15)
                || relationship && index == 5)
        {
            continue;
        }
        if let Some(postings) = engine.postings.get(&id) {
            bridge.insert(id, (0.55 * surprisal(engine, postings)).min(0.62));
        }
    }
}

fn apply_bridge(
    engine: &ChronoStateEngine,
    field: &mut [Evidence],
    eligible: &[bool],
    bridge: &[(u64, f32)],
    visited: &mut [usize],
) {
    visited.fill(0);
    for (index, &(term, weight)) in bridge.iter().enumerate() {
        let stamp = index + 1;
        let bit = 1_u64 << index;
        let hits = &engine.postings[&term].hits;
        for hit in hits {
            let id = hit.turn as usize;
            if eligible[id] {
                visited[id] = stamp;
                field[id].score += weight * POISSON[hit.count as usize];
                field[id].bridge |= bit;
            }
        }
        // Broad trigger families inform the source turn without amplifying
        // every reply in the same conversation.
        if features::kind(term) == FeatureKind::Concept {
            continue;
        }
        for hit in hits {
            let id = hit.turn as usize;
            if !eligible[id] {
                continue;
            }
            let node = engine.topology[id];
            for other in node.neighbors() {
                if eligible[other]
                    && visited[other] != stamp
                    && node.speaker != engine.topology[other].speaker
                {
                    visited[other] = stamp;
                    field[other].score += weight * 0.38;
                }
            }
        }
    }
}

pub(super) fn score(
    engine: &ChronoStateEngine,
    text: &str,
    as_of: Option<Date>,
    workspace: &mut Workspace,
) -> Wave {
    workspace.reset(engine.turn_count());
    let lower = text.to_ascii_lowercase();
    let query_words: Vec<_> = words(&lower).collect();
    let slots = state_ledger::query_slots(text);
    let preference = query_words.iter().any(|word| {
        matches!(
            *word,
            "likely"
                | "recommend"
                | "recommendation"
                | "recommendations"
                | "suggest"
                | "suggestions"
                | "gift"
                | "gifts"
                | "prefer"
                | "hobby"
                | "hobbies"
                | "favorite"
                | "favourite"
                | "personality"
                | "interested"
                | "advice"
                | "enjoy"
        )
    }) || contains_any(&lower, &["おすすめ", "趣味", "好み"]);
    let personal = query_words
        .iter()
        .any(|word| matches!(*word, "i" | "me" | "my" | "mine" | "we" | "our" | "ours"));
    let assistant_recall = contains_any(
        &lower,
        &[
            "remind",
            "previous chat",
            "earlier chat",
            "previous conversation",
            "our conversation",
            "our chat",
            "you said",
            "you mentioned",
            "you told",
            "you recommend",
            "you provide",
            "you suggest",
            "you share",
            "you gave",
            "you write",
            "you made",
            "what did you",
            "according to",
            "you list",
            "you give",
            "教えてくれ",
        ],
    );
    let user_fact = personal && !assistant_recall;
    let named: Vec<_> = engine
        .speakers
        .iter()
        .map(|speaker| {
            !matches!(speaker.as_str(), "user" | "assistant" | "")
                && if speaker.is_ascii() {
                    let name = speaker.to_ascii_lowercase();
                    lower.match_indices(&name).any(|(start, part)| {
                        !lower[..start].ends_with(|ch: char| ch.is_alphanumeric())
                            && !lower[start + part.len()..]
                                .starts_with(|ch: char| ch.is_alphanumeric())
                    })
                } else {
                    text.contains(speaker)
                }
        })
        .collect();
    let named_any = named.iter().any(|&is_named| is_named);
    let (query, dated) = query_atoms(engine, text, as_of);
    let temporal = dated
        || contains_any(
            &lower,
            &[
                "when ",
                "how long",
                "what date",
                "what year",
                "what month",
                "what day",
                "いつ",
                "何月",
                "何年",
            ],
        );
    let current = contains_any(
        &lower,
        &[
            "currently",
            "now ",
            "latest",
            "most recent",
            "現在",
            "今は",
            "最新",
        ],
    );
    let historical = contains_any(&lower, &["previous", "used to", "before", "以前", "昔"]);
    let ordinal_limit = as_of.map_or(i32::MAX, Date::ordinal);
    let latest = as_of.or(engine.latest).map(Date::ordinal);
    let eligible: Vec<_> = engine
        .topology
        .iter()
        .map(|node| node.ordinal <= ordinal_limit)
        .collect();
    score_direct(engine, &query, &eligible, workspace);
    let evidence = &mut workspace.evidence;
    let mut bridges = bridge_atoms(engine, &query, evidence, &eligible);
    associative_atoms(engine, &query, &eligible, &mut bridges);
    trigger_atoms(engine, &query, &lower, preference, &mut bridges);
    let mut bridge: Vec<_> = bridges.into_iter().collect();
    bridge.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    bridge.truncate(64);
    apply_bridge(engine, evidence, &eligible, &bridge, &mut workspace.visited);
    for (id, item) in evidence
        .iter_mut()
        .enumerate()
        .filter(|(id, _)| eligible[*id])
    {
        let doc = &engine.turns[id];
        let ordinal = engine.topology[id].ordinal;
        let role = doc.role;
        let mut stance = if preference { 0.82 * doc.persona } else { 0.0 };
        if user_fact {
            stance += match role {
                Role::User => 0.45,
                Role::Assistant => -0.24,
                Role::Other => 0.0,
            };
        } else if assistant_recall && role == Role::Assistant && doc.position > 0 {
            stance += 0.12;
        }
        let mut state = 0.0;
        if slots & doc.slots != 0 && (!named_any || named[doc.speaker]) {
            let count = (slots & doc.slots).count_ones() as f32;
            state = count
                * (if named[doc.speaker] || role == Role::User {
                    1.55
                } else {
                    0.80
                });
            if current && !historical {
                if let Some(latest) = latest.filter(|_| ordinal >= 0) {
                    let age = (latest - ordinal).max(0) as f32;
                    state += 1.1 / (1.0 + age / 90.0);
                }
            }
        }
        let calendar = if temporal && !doc.calendar.is_empty() {
            0.12
        } else {
            0.0
        };
        let age = ordinal_limit - ordinal.max(0);
        let recency = if ordinal >= 0 && (0..=30).contains(&age) {
            (-age as f32 / 5.0).exp() * if preference { 2.86 } else { 0.16 }
        } else {
            0.0
        };
        item.score = (item.score + state + calendar + recency) * (1.0 + stance.min(0.85))
            + if named[doc.speaker] { 0.85 } else { 0.0 };
    }
    let base = &mut workspace.base;
    for (score, row) in base.iter_mut().zip(evidence.iter()) {
        *score = row.score;
    }
    for (id, row) in evidence
        .iter_mut()
        .enumerate()
        .filter(|(id, _)| eligible[*id])
    {
        let doc = &engine.turns[id];
        let verbose = user_fact && doc.role == Role::Assistant && doc.estimated_tokens > 320;
        let mut largest = 0.0_f32;
        let mut second = 0.0_f32;
        for (step, &kernel) in DIFFUSION.iter().enumerate() {
            let damping = if verbose && step > 0 { 0.25 } else { 1.0 };
            for other in engine.adjacent(id, step + 1).into_iter().flatten() {
                let contribution = kernel * damping * base[other];
                second = second.max(largest.min(contribution));
                largest = largest.max(contribution);
            }
        }
        row.score += largest + 0.32 * second;
    }
    Wave {
        evidence: std::mem::take(evidence),
        query_atoms: query.iter().take(64).map(|atom| atom.id).collect(),
        bridge_atoms: bridge.iter().map(|&(id, _)| id).collect(),
        weights: query.into_iter().take(64).map(|atom| atom.weight).collect(),
        bridge_weights: bridge.into_iter().map(|(_, weight)| weight).collect(),
        slots,
        personal,
        assistant_recall,
        temporal,
    }
}
