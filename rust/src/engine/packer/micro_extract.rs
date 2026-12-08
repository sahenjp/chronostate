//! Select a single source span, using indexed feature offsets as excerpt anchors.
use super::{bits, estimate_tokens, ChronoStateEngine, Wave};

fn clause_break(ch: char) -> bool {
    matches!(ch, '.' | '?' | '!' | ';' | '。' | '？' | '！' | '；' | '\n')
}

fn excerpt_weight(body: &str) -> f32 {
    let quantity = body.bytes().any(|byte| byte.is_ascii_digit());
    let complete = body.ends_with(clause_break);
    let question = body.ends_with(['?', '？']);
    0.38 * f32::from(quantity) + 0.12 * f32::from(complete) - 0.16 * f32::from(question)
}

fn window<'a>(
    text: &'a str,
    anchor: usize,
    limit: usize,
    weights: &[(usize, f32)],
) -> Option<(&'a str, f32)> {
    if !text.is_char_boundary(anchor) {
        return None;
    }
    let radius = limit.saturating_mul(9).max(35);
    let start = text.ceil_char_boundary(anchor.saturating_sub(radius));
    let end = text.floor_char_boundary((anchor + radius).min(text.len()));
    let local = &text[start..end];
    let mut boundaries = Vec::new();
    let mut word = None;
    for (pos, ch) in local.char_indices() {
        let pos = start + pos;
        if ch.is_whitespace() {
            if let Some(open) = word.take() {
                boundaries.push((open, pos));
            }
        } else {
            let open = *word.get_or_insert(pos);
            if clause_break(ch) || (!ch.is_ascii() && pos - open >= 12) {
                boundaries.push((open, pos + ch.len_utf8()));
                word = None;
            }
        }
    }
    if let Some(open) = word {
        boundaries.push((open, end));
    }
    let mut best = None;
    let mut right = 0;
    let mut cost = 0;
    let costs: Vec<_> = boundaries
        .iter()
        .map(|&(from, to)| estimate_tokens(&text[from..to]))
        .collect();
    for (left, &(from, _)) in boundaries.iter().enumerate() {
        while right < boundaries.len() && cost + costs[right] <= limit {
            if right > left
                && (text[boundaries[right - 1].1..boundaries[right].0].contains('\n')
                    || text[..boundaries[right - 1].1].ends_with(clause_break))
            {
                break;
            }
            cost += costs[right];
            right += 1;
        }
        if right == left {
            right += 1;
            continue;
        }
        let to = boundaries[right - 1].1;
        if (anchor == 0 || (from <= anchor && anchor < to))
            && text[from..to].chars().any(char::is_alphanumeric)
        {
            let body = text[from..to].trim();
            if estimate_tokens(body) <= limit {
                let signal: f32 = weights
                    .iter()
                    .filter(|&&(position, _)| from <= position && position < to)
                    .map(|&(_, weight)| weight)
                    .sum();
                let density = signal + excerpt_weight(body) + 0.045 * cost as f32
                    - (from as f32 * 0.000_015).min(0.15);
                if best.is_none_or(|(_, best_score)| density > best_score) {
                    best = Some((body, density));
                }
            }
        }
        cost -= costs[left];
    }
    best
}

pub(super) fn extract<'a>(
    engine: &'a ChronoStateEngine,
    wave: &Wave,
    id: usize,
    limit: usize,
) -> Option<&'a str> {
    if limit == 0 {
        return None;
    }
    let doc = &engine.turns[id];
    let text = doc.turn.text.trim();
    if text.is_empty() {
        return None;
    }
    if doc.text_tokens <= limit {
        return text.chars().any(char::is_alphanumeric).then_some(text);
    }
    let row = &wave.evidence[id];
    let leading = text.as_ptr() as usize - doc.turn.text.as_ptr() as usize;
    let mut weights = Vec::<(usize, f32)>::new();
    for (term, weight) in bits(row.exact)
        .map(|i| (wave.query_atoms[i], wave.weights[i]))
        .chain(bits(row.bridge).map(|i| (wave.bridge_atoms[i], 0.42 * wave.bridge_weights[i])))
    {
        let hits = &engine.postings[&term].hits;
        if let Ok(at) = hits.binary_search_by_key(&(id as u32), |hit| hit.turn) {
            let pos = hits[at].position;
            if pos != u16::MAX && (pos as usize) >= leading {
                weights.push((pos as usize - leading, weight));
            }
        }
    }
    weights.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut best = window(text, 0, limit, &weights);
    let max_anchors = if engine.session_count() >= 128 { 3 } else { 6 };
    let mut explored = [0_usize; 6];
    let mut explored_count = 1;
    for &(anchor, _) in &weights {
        if explored[..explored_count]
            .iter()
            .any(|&position| position.abs_diff(anchor) < 20)
        {
            continue;
        }
        if let Some(candidate) = window(text, anchor, limit, &weights) {
            if best.is_none_or(|(_, score)| candidate.1 > score) {
                best = Some(candidate);
            }
        }
        explored[explored_count] = anchor;
        explored_count += 1;
        if explored_count == max_anchors {
            break;
        }
    }
    best.map(|(body, _)| body)
}
