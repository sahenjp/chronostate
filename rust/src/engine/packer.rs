use super::wavefront::{Evidence, Wave};
use super::*;

mod micro_extract;

const TIGHT_BUDGET: usize = 1000;
const TIGHT_CANDIDATES: usize = 120;
const WIDE_CANDIDATES: usize = 280;

#[derive(Clone, Copy)]
struct Row<'a> {
    id: usize,
    excerpt: Option<&'a str>,
}

struct Selection<'a> {
    rows: Vec<Row<'a>>,
    chosen: Vec<bool>,
    session_mass: Vec<usize>,
    saturation: Vec<f32>,
    scale: f32,
    spent: usize,
    tight: bool,
}

impl<'a> Selection<'a> {
    fn new(engine: &ChronoStateEngine, tight: bool, scale: f32) -> Self {
        Self {
            rows: Vec::new(),
            chosen: vec![false; engine.turn_count()],
            session_mass: vec![0; engine.session_count()],
            saturation: vec![1.0; engine.session_count()],
            scale,
            spent: 0,
            tight,
        }
    }

    fn add(
        &mut self,
        id: usize,
        doc: &'a IndexedTurn,
        excerpt: Option<&'a str>,
        limit: usize,
    ) -> bool {
        if self.chosen[id] {
            return false;
        }
        let actual = excerpt.map_or(doc.estimated_tokens, |body| 3 + estimate_tokens(body));
        let cost = self.cost(doc, actual);
        if cost > limit.saturating_sub(self.spent) {
            return false;
        }
        self.spent += cost;
        self.session_mass[doc.session] += cost;
        self.saturation[doc.session] =
            1.0 / (1.0 + (self.session_mass[doc.session] as f32 / self.scale).powf(1.35));
        self.chosen[id] = true;
        self.rows.push(Row { id, excerpt });
        true
    }

    fn cost(&self, doc: &IndexedTurn, body: usize) -> usize {
        body + if self.session_mass[doc.session] == 0 {
            header_cost(doc, self.tight)
        } else {
            0
        }
    }
}

fn header_cost(doc: &IndexedTurn, tight: bool) -> usize {
    let session = if tight {
        estimate_tokens(&format!("S{}", doc.session + 1))
    } else {
        estimate_tokens(&doc.turn.session_id)
    };
    14 + session
}

struct Coverage {
    exact: Vec<f32>,
    bridge: Vec<f32>,
    exact_postings: Vec<Vec<(usize, f32)>>,
    bridge_postings: Vec<Vec<(usize, f32)>>,
}

fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let bit = mask.trailing_zeros();
        mask &= mask - 1;
        Some(bit as usize)
    })
}

impl Coverage {
    fn new(wave: &Wave, candidates: &mut [Candidate]) -> Self {
        let mut coverage = Self {
            exact: wave.weights.clone(),
            bridge: wave.bridge_weights.clone(),
            exact_postings: vec![Vec::new(); wave.weights.len()],
            bridge_postings: vec![Vec::new(); wave.bridge_weights.len()],
        };
        for (index, candidate) in candidates.iter_mut().enumerate() {
            let row = &wave.evidence[candidate.id];
            let mut gain = 0.0;
            for (mask, coefficient) in [(row.exact, 0.83), (row.exchange, 0.108)] {
                for term in bits(mask) {
                    coverage.exact_postings[term].push((index, coefficient));
                    gain += coefficient * coverage.exact[term];
                }
            }
            for term in bits(row.bridge) {
                coverage.bridge_postings[term].push((index, 0.35));
                gain += 0.35 * coverage.bridge[term];
            }
            candidate.gain = gain;
        }
        coverage
    }

    fn diminish(&mut self, row: &Evidence, candidates: &mut [Candidate]) {
        for (mask, decay) in [(row.exact, 0.45), (row.exchange, 0.82)] {
            for term in bits(mask) {
                decay_weight(
                    &mut self.exact[term],
                    decay,
                    &self.exact_postings[term],
                    candidates,
                );
            }
        }
        for term in bits(row.bridge) {
            decay_weight(
                &mut self.bridge[term],
                0.82,
                &self.bridge_postings[term],
                candidates,
            );
        }
    }
}

fn decay_weight(
    weight: &mut f32,
    decay: f32,
    postings: &[(usize, f32)],
    candidates: &mut [Candidate],
) {
    let next = *weight * decay;
    let delta = next - *weight;
    *weight = next;
    for &(index, coefficient) in postings {
        candidates[index].gain += delta * coefficient;
    }
}

fn scores(engine: &ChronoStateEngine, wave: &Wave, tight: bool) -> Vec<f32> {
    wave.evidence
        .iter()
        .enumerate()
        .map(|(id, item)| {
            if item.score <= 0.0 {
                return 0.0;
            }
            let doc = &engine.turns[id];
            let role = doc.role;
            let mut score = item.score;
            if tight {
                score += 0.62 * item.exact_score;
            }
            if wave.assistant_recall && role == Role::Assistant && tight {
                if let Some(prompt) = engine.adjacent(id, 1)[0] {
                    if engine.turns[prompt].role == Role::User {
                        score = 1.10 * score + 0.65 * wave.evidence[prompt].exact_score;
                    }
                }
            } else if wave.assistant_recall && role == Role::User && tight {
                score *= 0.84;
            } else if wave.personal && role == Role::Assistant && !wave.assistant_recall {
                score *= if tight {
                    if doc.estimated_tokens > 160 {
                        0.68
                    } else {
                        0.85
                    }
                } else if doc.estimated_tokens > 300 {
                    0.32
                } else {
                    1.0
                };
            }
            score
        })
        .collect()
}

fn best_candidate(
    selected: &Selection<'_>,
    candidates: &[Candidate],
    limit: usize,
) -> Option<usize> {
    let available = limit.saturating_sub(selected.spent);
    let base = if selected.tight { 0.48 } else { 0.30 };
    candidates
        .iter()
        .filter(|item| !selected.chosen[item.id] && !item.deferred)
        .filter_map(|item| {
            let new_session = selected.session_mass[item.session] == 0;
            let cost = if new_session {
                item.first_cost
            } else {
                item.cost
            };
            if cost > available {
                return None;
            }
            let saturation = selected.saturation[item.session];
            let inverse_cost = if new_session {
                item.first_factor
            } else {
                item.factor
            };
            let priority = (item.gain + base * item.score) * saturation * inverse_cost;
            Some((priority, item.score, item.id))
        })
        .max_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then(a.1.total_cmp(&b.1))
                .then(b.2.cmp(&a.2))
        })
        .map(|(_, _, id)| id)
}

struct Candidate {
    id: usize,
    session: usize,
    cost: usize,
    first_cost: usize,
    score: f32,
    factor: f32,
    first_factor: f32,
    deferred: bool,
    gain: f32,
}

impl Candidate {
    fn new(id: usize, doc: &IndexedTurn, score: f32, body: usize, tight: bool) -> Self {
        let first_cost = body + header_cost(doc, tight);
        Self {
            id,
            session: doc.session,
            cost: body,
            first_cost,
            score,
            factor: (body.max(1) as f32).powf(-0.30),
            first_factor: (first_cost as f32).powf(-0.30),
            deferred: false,
            gain: 0.0,
        }
    }
}

fn pack_tight<'a>(
    engine: &'a ChronoStateEngine,
    wave: &Wave,
    scores: &[f32],
    budget: usize,
) -> Selection<'a> {
    let scale = (0.20 * budget as f32).max(90.0);
    let mut selected = Selection::new(engine, true, scale);
    let ranked = strongest(scores, TIGHT_CANDIDATES);
    let target = match ranked.len() {
        0..=5 => 48,
        6..=12 => 32,
        _ => 6 + budget.saturating_sub(600) / 100,
    };
    let peak = ranked.first().map_or(0.0, |&id| scores[id]);
    let limit_for = |id: usize| {
        let extra = if engine.turns[id].role == Role::Assistant
            && wave.assistant_recall
            && scores[id] >= 0.55 * peak
        {
            4
        } else {
            0
        };
        (target + extra).min(budget.saturating_sub(header_cost(&engine.turns[id], true) + 3))
    };
    let mut candidates: Vec<_> = ranked
        .iter()
        .map(|&id| {
            let doc = &engine.turns[id];
            Candidate::new(
                id,
                doc,
                scores[id],
                3 + doc.text_tokens.min(limit_for(id)),
                true,
            )
        })
        .collect();
    let mut coverage = Coverage::new(wave, &mut candidates);
    let pass1 = budget * 70 / 100;
    while let Some(id) = best_candidate(&selected, &candidates, pass1) {
        let doc = &engine.turns[id];
        if let Some(body) = micro_extract::extract(engine, wave, id, limit_for(id)) {
            if selected.add(id, doc, Some(body), pass1) {
                coverage.diminish(&wave.evidence[id], &mut candidates);
                continue;
            }
        }
        if let Some(item) = candidates.iter_mut().find(|item| item.id == id) {
            item.deferred = true;
        }
    }
    for item in candidates {
        let doc = &engine.turns[item.id];
        if selected.chosen[item.id] || selected.cost(doc, 4) > budget - selected.spent {
            continue;
        }
        let limit =
            limit_for(item.id).min((budget - selected.spent).saturating_sub(selected.cost(doc, 3)));
        if let Some(body) = micro_extract::extract(engine, wave, item.id, limit) {
            selected.add(item.id, doc, Some(body), budget);
        }
    }
    selected
}

fn compact_dialogue(engine: &ChronoStateEngine, budget: usize) -> bool {
    if budget < 1200 {
        return false;
    }
    let mut shape: Vec<_> = engine
        .sessions
        .iter()
        .map(|session| (session.tokens, session.turns.len().max(1)))
        .collect();
    let middle = shape.len() / 2;
    let (_, &mut (mut typical_mass, typical_turns), _) =
        shape.select_nth_unstable_by_key(middle, |&(tokens, _)| tokens);
    typical_mass /= typical_turns;
    typical_mass <= 50
}

fn expand<'a>(
    engine: &'a ChronoStateEngine,
    scores: &[f32],
    selected: &mut Selection<'a>,
    centers: &[usize],
    budget: usize,
    arc_cap: Option<usize>,
    user_fact: bool,
) {
    let mut moves = Vec::new();
    let peak = centers.iter().map(|&id| scores[id]).fold(0.0_f32, f32::max);
    for &center in centers {
        if scores[center] < 0.20 * peak {
            continue;
        }
        for id in engine.adjacent(center, 1).into_iter().flatten() {
            let doc = &engine.turns[id];
            if selected.chosen[id] || scores[id] <= 0.0 {
                continue;
            }
            let cost = doc.estimated_tokens;
            if user_fact && doc.role == Role::Assistant && cost > 300 {
                continue;
            }
            if arc_cap.is_some() || cost <= 225 || scores[id] >= 0.48 * scores[center] {
                moves.push((scores[id] + 0.18 * scores[center], id));
            }
        }
    }
    moves.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    for (_, id) in moves {
        let doc = &engine.turns[id];
        if arc_cap
            .is_none_or(|cap| selected.session_mass[doc.session] + doc.estimated_tokens <= cap)
        {
            selected.add(id, doc, None, budget);
        }
    }
}

fn pack_wide<'a>(
    engine: &'a ChronoStateEngine,
    wave: &Wave,
    scores: &[f32],
    budget: usize,
) -> Selection<'a> {
    let compact = compact_dialogue(engine, budget);
    let user_fact = wave.personal && !wave.assistant_recall;
    let limit = if wave.slots != 0 && engine.turn_count() <= 12 {
        budget.saturating_sub(48)
    } else {
        budget
    };
    let scale = (if compact { 0.09 } else { 0.14 } * limit as f32).max(220.0);
    let mut selected = Selection::new(engine, false, scale);
    let eligible_scores: Vec<_> = scores
        .iter()
        .enumerate()
        .map(|(id, &score)| {
            if selected.cost(&engine.turns[id], engine.turns[id].estimated_tokens) <= limit {
                score
            } else {
                0.0
            }
        })
        .collect();
    let ranked = strongest(&eligible_scores, WIDE_CANDIDATES);
    let coverage_limit = if engine.session_count() >= 128 {
        96
    } else if compact {
        WIDE_CANDIDATES
    } else {
        192
    };
    let mut candidates: Vec<_> = ranked
        .iter()
        .take(coverage_limit)
        .map(|&id| {
            let doc = &engine.turns[id];
            Candidate::new(id, doc, scores[id], doc.estimated_tokens, false)
        })
        .collect();

    let mut coverage = Coverage::new(wave, &mut candidates);
    if let Some(&anchor) = ranked.first() {
        if selected.add(anchor, &engine.turns[anchor], None, limit) {
            coverage.diminish(&wave.evidence[anchor], &mut candidates);
        }
    }
    let pass1 = limit * if compact { 60 } else { 58 } / 100;
    while let Some(id) = best_candidate(&selected, &candidates, pass1) {
        selected.add(id, &engine.turns[id], None, pass1);
        coverage.diminish(&wave.evidence[id], &mut candidates);
    }

    let mut centers: Vec<_> = selected.rows.iter().map(|row| row.id).collect();
    centers.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    centers.truncate(14);
    let arc_cap = compact.then_some((limit * 14 / 100).max(320));
    let expansion_limit = limit.min(selected.spent + limit * if compact { 24 } else { 15 } / 100);
    expand(
        engine,
        scores,
        &mut selected,
        &centers,
        expansion_limit,
        arc_cap,
        user_fact,
    );
    if let Some(cap) = arc_cap {
        // Widen locally from the evidence anchors while a bounded arc still fits.
        let arc_centers: Vec<_> = selected.rows.iter().map(|row| row.id).collect();
        expand(
            engine,
            scores,
            &mut selected,
            &arc_centers,
            expansion_limit,
            Some(cap),
            user_fact,
        );
    }

    let mut fill: Vec<_> = ranked
        .iter()
        .map(|&id| {
            let cost = engine.turns[id].estimated_tokens.max(1) as f32;
            let exponent = if compact || wave.temporal { 0.30 } else { 0.05 };
            (scores[id] * cost.powf(-exponent), id)
        })
        .collect();
    fill.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    for (_, id) in fill {
        selected.add(id, &engine.turns[id], None, limit);
    }
    selected
}

pub(super) fn pack<'a>(
    engine: &'a ChronoStateEngine,
    wave: &Wave,
    budget: usize,
    as_of: Option<Date>,
) -> SearchResult<'a> {
    let tight = budget <= TIGHT_BUDGET;
    let scores = scores(engine, wave, tight);
    let mut selected = if tight {
        pack_tight(engine, wave, &scores, budget)
    } else {
        pack_wide(engine, wave, &scores, budget)
    };
    selected.rows.sort_unstable_by_key(|row| {
        let doc = &engine.turns[row.id];
        (engine.sessions[doc.session].date, doc.session, doc.position)
    });
    let mut context = String::new();
    let mut previous = None;
    let mut snippets = Vec::new();
    for row in &selected.rows {
        let doc = &engine.turns[row.id];
        if previous != Some(doc.session) {
            previous = Some(doc.session);
            let date = engine.sessions[doc.session]
                .date
                .filter(|&date| as_of.is_none_or(|limit| date <= limit))
                .or(doc.turn.date)
                .map_or_else(|| "?".to_owned(), |date| date.to_string());
            if tight {
                writeln!(context, "[S{}|{date}]", doc.session + 1).unwrap();
            } else {
                writeln!(context, "[{}|{date}]", doc.turn.session_id).unwrap();
            }
        }
        if let Some(body) = row.excerpt {
            let label = doc.turn.speaker.chars().next().unwrap_or('?');
            writeln!(context, "{label}: {body}").unwrap();
            if engine.turn_count() <= 12 {
                let offset = body.as_ptr() as usize - doc.turn.text.as_ptr() as usize;
                for mention in &doc.calendar {
                    if mention.span.start >= offset && mention.span.end <= offset + body.len() {
                        snippets.push(format!("[{}]", mention.annotation()));
                    }
                }
            }
        } else {
            writeln!(
                context,
                "{}: {}",
                doc.turn.speaker,
                temporal::annotate(&doc.turn.text, &doc.calendar)
            )
            .unwrap();
        }
    }

    let mut used = estimate_tokens(&context);
    debug_assert!(used <= selected.spent);
    for annotation in snippets {
        let cost = 1 + estimate_tokens(&annotation);
        if used + cost <= budget {
            writeln!(context, "{annotation}").unwrap();
            used += cost;
        }
    }
    if wave.slots != 0 && budget - used >= 10 {
        let facts = engine
            .ledger
            .lines(&engine.speakers, as_of, wave.slots, |id| {
                selected.chosen[id]
            });
        let header = "[State Updates]\n";
        let mut heading_needed = true;
        let mut card_cost = estimate_tokens(header);
        let mut card_lines = 1;
        for line in facts {
            let line_cost = estimate_tokens(&line) + 1;
            if card_lines >= 3 || card_cost + line_cost > 90 {
                break;
            }
            let cost = line_cost
                + if heading_needed {
                    estimate_tokens(header)
                } else {
                    0
                };
            if used + cost <= budget {
                if heading_needed {
                    context.push_str(header);
                    heading_needed = false;
                }
                writeln!(context, "{line}").unwrap();
                used += cost;
                card_cost += line_cost;
                card_lines += 1;
            }
        }
    }
    let turns = selected
        .rows
        .into_iter()
        .map(|row| RetrievedTurn {
            turn: &engine.turns[row.id].turn,
            score: scores[row.id],
            excerpt: row.excerpt,
        })
        .collect();
    SearchResult {
        turns,
        context,
        estimated_tokens: used,
    }
}
