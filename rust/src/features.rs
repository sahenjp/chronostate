//! Dictionary-free word and script segmentation, with a small bilingual concept vocabulary.
use std::borrow::Cow;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FeatureKind {
    Content,
    Prefix,
    Phrase,
    Entity,
    Number,
    Concept,
    Calendar,
}

pub(crate) const fn kind(id: u64) -> FeatureKind {
    match id >> 61 {
        0 => FeatureKind::Content,
        1 => FeatureKind::Prefix,
        2 => FeatureKind::Phrase,
        3 => FeatureKind::Entity,
        4 => FeatureKind::Number,
        5 => FeatureKind::Concept,
        _ => FeatureKind::Calendar,
    }
}

pub(crate) fn feature(kind: FeatureKind, value: &str) -> u64 {
    let mut hash = 0xcbf29ce484222325_u64;
    for byte in value.bytes() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    }
    tagged(kind, hash)
}

fn tagged(kind: FeatureKind, hash: u64) -> u64 {
    ((kind as u64) << 61) | (hash & ((1 << 61) - 1))
}

fn phrase(left: u64, right: u64, kind: FeatureKind) -> u64 {
    tagged(
        kind,
        left.rotate_left(13).wrapping_mul(0x9e3779b97f4a7c15) ^ right,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Script {
    Latin,
    Number,
    Kanji,
    Katakana,
    Hiragana,
    Other,
}

pub(crate) fn script(ch: char) -> Script {
    match ch {
        '0'..='9' | '０'..='９' => Script::Number,
        'A'..='Z' | 'a'..='z' | '\u{00c0}'..='\u{024f}' => Script::Latin,
        '々'
        | '〇'
        | '\u{3400}'..='\u{4dbf}'
        | '\u{4e00}'..='\u{9fff}'
        | '\u{f900}'..='\u{faff}'
        | '\u{20000}'..='\u{323af}' => Script::Kanji,
        '\u{30a1}'..='\u{30fa}'
        | 'ー'
        | 'ヽ'
        | 'ヾ'
        | '\u{31f0}'..='\u{31ff}'
        | '\u{ff66}'..='\u{ff9f}' => Script::Katakana,
        '\u{3041}'..='\u{3096}' | 'ゝ' | 'ゞ' => Script::Hiragana,
        _ => Script::Other,
    }
}

fn stopword(word: &str) -> bool {
    matches!(
        word,
        "a" | "an"
            | "the"
            | "and"
            | "or"
            | "if"
            | "but"
            | "yet"
            | "so"
            | "as"
            | "of"
            | "on"
            | "at"
            | "in"
            | "to"
            | "out"
            | "off"
            | "up"
            | "down"
            | "by"
            | "for"
            | "from"
            | "with"
            | "without"
            | "into"
            | "about"
            | "over"
            | "than"
            | "through"
            | "after"
            | "before"
            | "during"
            | "between"
            | "around"
            | "is"
            | "am"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "do"
            | "did"
            | "does"
            | "have"
            | "has"
            | "had"
            | "can"
            | "could"
            | "would"
            | "should"
            | "will"
            | "may"
            | "might"
            | "must"
            | "not"
            | "no"
            | "he"
            | "she"
            | "it"
            | "i"
            | "me"
            | "we"
            | "us"
            | "you"
            | "they"
            | "them"
            | "him"
            | "her"
            | "his"
            | "hers"
            | "its"
            | "my"
            | "mine"
            | "your"
            | "their"
            | "our"
            | "that"
            | "which"
            | "who"
            | "what"
            | "when"
            | "where"
            | "why"
            | "how"
            | "this"
            | "these"
            | "those"
            | "there"
            | "here"
            | "some"
            | "any"
            | "all"
            | "also"
            | "very"
            | "really"
            | "just"
            | "then"
            | "now"
            | "again"
            | "such"
            | "get"
            | "got"
            | "make"
            | "made"
            | "take"
            | "well"
            | "like"
            | "know"
            | "think"
            | "go"
            | "went"
            | "say"
            | "said"
            | "tell"
            | "please"
            | "thing"
            | "things"
            | "something"
            | "anything"
            | "able"
            | "looking"
            | "sure"
            | "recommend"
            | "recommendation"
            | "recommendations"
            | "thanks"
            | "thank"
            | "call"
            | "called"
            | "mention"
            | "mentioned"
            | "happen"
            | "happened"
    )
}

fn root(word: &str) -> Cow<'_, str> {
    let irregular = match word {
        "children" => "child",
        "people" => "person",
        "men" => "man",
        "women" => "woman",
        "mice" => "mouse",
        "ran" => "run",
        "ate" | "eaten" => "eat",
        "bought" | "buying" => "buy",
        "wrote" | "written" => "write",
        "took" | "taken" => "take",
        "drove" | "driven" => "drive",
        "studied" | "studies" => "study",
        "lived" | "living" => "live",
        "moved" | "moving" => "move",
        "hiked" | "hiking" => "hike",
        "baked" | "baking" => "bake",
        "graduated" | "graduating" => "graduate",
        "trained" | "training" => "train",
        _ => "",
    };
    if !irregular.is_empty() {
        return Cow::Borrowed(irregular);
    }
    if !word.is_ascii() {
        return Cow::Borrowed(word);
    }
    if word.len() > 4 {
        if let Some(stem) = word
            .strip_suffix("ies")
            .or_else(|| word.strip_suffix("ied"))
        {
            return Cow::Owned(format!("{stem}y"));
        }
    }
    for suffix in ["ing", "ed"] {
        if let Some(stem) = word.strip_suffix(suffix) {
            if stem.len() >= 3 && stem.bytes().any(|b| b"aeiouy".contains(&b)) {
                let bytes = stem.as_bytes();
                let last = bytes[bytes.len() - 1];
                if b"bdgmnprt".contains(&last) && last == bytes[bytes.len() - 2] {
                    return Cow::Borrowed(&stem[..stem.len() - 1]);
                }
                return Cow::Borrowed(stem);
            }
        }
    }
    if word.len() > 4
        && ["sses", "ches", "shes", "xes", "zzes"]
            .iter()
            .any(|suffix| word.ends_with(suffix))
    {
        return Cow::Borrowed(&word[..word.len() - 2]);
    }
    if word.len() > 3
        && word.ends_with('s')
        && !["ss", "us", "is", "ness"]
            .iter()
            .any(|suffix| word.ends_with(suffix))
    {
        return Cow::Borrowed(&word[..word.len() - 1]);
    }
    Cow::Borrowed(word)
}

pub(crate) const CONCEPTS: [&str; 16] = [
    "art_craft",
    "outdoor_nature",
    "fitness_sport",
    "food_diet",
    "pets_animals",
    "family_relationships",
    "career_education",
    "books_media",
    "music",
    "travel_place",
    "tech_gaming",
    "charity",
    "fashion",
    "finance",
    "health",
    "traits",
];

fn english_concept(word: &str) -> Option<usize> {
    Some(match word {
        "art" | "artist" | "paint" | "draw" | "pottery" | "craft" | "knit" | "sew"
        | "photography" | "sculpture" => 0,
        "hike" | "camp" | "nature" | "garden" | "forest" | "outdoor" | "trail" | "mountain"
        | "kayak" => 1,
        "sport" | "fitness" | "exercise" | "gym" | "yoga" | "run" | "marathon" | "soccer"
        | "swim" | "basketball" | "workout" => 2,
        "food" | "diet" | "cook" | "bake" | "recipe" | "vegan" | "vegetarian" | "meal"
        | "restaurant" | "cuisine" => 3,
        "pet" | "cat" | "dog" | "animal" | "hamster" | "puppy" | "kitten" => 4,
        "family" | "child" | "kid" | "marry" | "wife" | "husband" | "parent" | "daughter"
        | "son" | "friend" | "sister" | "brother" | "partner" => 5,
        "career" | "job" | "work" | "school" | "college" | "study" | "degree" | "graduate"
        | "student" | "teach" | "university" => 6,
        "book" | "read" | "film" | "movie" | "novel" | "show" | "podcast" | "author" | "watch"
        | "series" => 7,
        "music" | "guitar" | "piano" | "sing" | "concert" | "song" | "band" | "violin" => 8,
        "travel" | "trip" | "visit" | "vacation" | "city" | "country" | "move" | "live"
        | "flight" => 9,
        "tech" | "computer" | "software" | "game" | "code" | "program" | "app" | "video"
        | "console" => 10,
        "charity" | "volunteer" | "donate" | "donat" | "nonprofit" | "fundraiser" => 11,
        "fashion" | "cloth" | "clothes" | "wear" | "dress" | "shirt" | "outfit" | "shoe" => 12,
        "finance" | "money" | "budget" | "save" | "bank" | "invest" | "debt" | "salary"
        | "cost" => 13,
        "health" | "doctor" | "therapy" | "medical" | "sick" | "illness" | "mental"
        | "hospital" | "allergy" => 14,
        "trait" | "personality" | "kind" | "patient" | "creative" | "brave" | "shy" | "curious"
        | "friendly" => 15,
        _ => return None,
    })
}

const JAPANESE_CONCEPTS: [&[&str]; 16] = [
    &[
        "絵",
        "芸術",
        "工芸",
        "陶芸",
        "編み物",
        "写真",
        "手芸",
        "イラスト",
    ],
    &[
        "登山",
        "山登",
        "自然",
        "森林",
        "公園",
        "庭",
        "キャンプ",
        "アウトドア",
        "ハイキング",
    ],
    &[
        "運動",
        "水泳",
        "筋トレ",
        "スポーツ",
        "ヨガ",
        "マラソン",
        "ジム",
        "サッカー",
    ],
    &[
        "料理",
        "食事",
        "食べ",
        "食材",
        "寿司",
        "和食",
        "レシピ",
        "レストラン",
        "ヴィーガン",
        "ラーメン",
    ],
    &["猫", "犬", "動物", "ペット", "ハムスター"],
    &[
        "家族",
        "子供",
        "子ども",
        "結婚",
        "両親",
        "息子",
        "娘",
        "友達",
        "兄弟",
        "姉妹",
        "夫",
        "妻",
    ],
    &[
        "仕事",
        "転職",
        "職業",
        "学校",
        "大学",
        "卒業",
        "勉強",
        "学位",
        "キャリア",
    ],
    &[
        "読書",
        "書籍",
        "小説",
        "映画",
        "著者",
        "漫画",
        "テレビ",
        "ドラマ",
        "ポッドキャスト",
    ],
    &[
        "音楽",
        "楽器",
        "歌",
        "演奏",
        "ギター",
        "ピアノ",
        "コンサート",
    ],
    &[
        "旅行",
        "観光",
        "引っ越",
        "移住",
        "住ん",
        "出張",
        "鉄道",
        "温泉",
        "ホテル",
        "ツアー",
    ],
    &[
        "技術",
        "開発",
        "電子",
        "ゲーム",
        "プログラミング",
        "ソフトウェア",
        "パソコン",
        "アプリ",
    ],
    &["寄付", "慈善", "募金", "ボランティア"],
    &["服", "衣装", "靴", "ファッション", "ドレス", "シャツ"],
    &[
        "金融",
        "投資",
        "銀行",
        "予算",
        "貯金",
        "給料",
        "お金",
        "ローン",
    ],
    &[
        "健康",
        "病院",
        "医者",
        "治療",
        "病気",
        "通院",
        "アレルギー",
        "セラピー",
    ],
    &[
        "性格",
        "親切",
        "勇気",
        "好奇心",
        "優しい",
        "人見知",
        "クリエイティブ",
    ],
];

fn hiragana_stem(run: &str) -> &str {
    if matches!(
        run,
        "は" | "が"
            | "を"
            | "に"
            | "で"
            | "と"
            | "の"
            | "も"
            | "へ"
            | "や"
            | "から"
            | "まで"
            | "より"
            | "です"
            | "ます"
            | "した"
            | "して"
            | "する"
            | "いる"
            | "ある"
            | "こと"
            | "もの"
            | "それ"
            | "これ"
            | "あれ"
            | "だった"
            | "でした"
            | "ました"
            | "ています"
            | "ている"
            | "いた"
            | "いました"
            | "ですか"
            | "なの"
            | "には"
            | "では"
            | "とは"
            | "について"
            | "として"
            | "になった"
            | "したい"
    ) {
        return "";
    }
    for suffix in [
        "ていました",
        "ています",
        "でした",
        "ました",
        "です",
        "ます",
        "だった",
    ] {
        if let Some(stem) = run.strip_suffix(suffix) {
            return stem;
        }
    }
    run
}

#[derive(Debug, Default)]
pub struct Features {
    pub(crate) ids: Vec<u64>,
    pub(crate) positions: Vec<usize>,
    position: usize,
}

impl Features {
    /// The number of emitted features, including repeated occurrences.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn contains(&self, kind: FeatureKind, text: &str) -> bool {
        self.ids.contains(&feature(kind, text))
    }

    pub fn concepts(&self) -> impl Iterator<Item = &'static str> + '_ {
        CONCEPTS
            .into_iter()
            .filter(|name| self.contains(FeatureKind::Concept, name))
    }

    fn push_id(&mut self, id: u64) {
        self.ids.push(id);
        self.positions.push(self.position);
    }

    fn push(&mut self, kind: FeatureKind, value: &str) -> u64 {
        let id = feature(kind, value);
        self.push_id(id);
        id
    }
}

fn number_characters(ch: char) -> bool {
    matches!(ch, '.' | ',' | '．' | '，')
}

fn currency(ch: char) -> bool {
    matches!(ch, '$' | '＄' | '¥' | '￥' | '€' | '£')
}

fn normalized_number(raw: &str) -> Cow<'_, str> {
    if raw.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
        return Cow::Borrowed(raw);
    }
    Cow::Owned(
        raw.chars()
            .filter_map(|ch| {
                Some(match ch {
                    ',' | '，' => return None,
                    '．' => '.',
                    '０'..='９' | '＄' => char::from_u32(ch as u32 - 0xfee0).unwrap(),
                    '￥' => '¥',
                    _ => ch,
                })
            })
            .collect(),
    )
}

fn japanese_entity(run: &str, tail: &str) -> bool {
    [
        "さん",
        "さま",
        "くん",
        "氏",
        "様",
        "君",
        "に住",
        "に引っ越",
        "出身",
    ]
    .iter()
    .any(|suffix| tail.starts_with(suffix))
        || ["大学", "高校", "会社", "県", "市", "区", "駅", "株式会社"]
            .iter()
            .any(|suffix| run.ends_with(suffix) && run.len() > suffix.len())
}

fn word_end(text: &str, start: usize, first: char, class: Script) -> usize {
    let after_first = start + first.len_utf8();
    let mut end = after_first;
    let mut rest = text[after_first..].char_indices().peekable();
    while let Some((offset, ch)) = rest.next() {
        let joins = script(ch) == class
            || match class {
                Script::Latin => {
                    matches!(ch, '\'' | '’')
                        && rest
                            .peek()
                            .is_some_and(|(_, next)| script(*next) == Script::Latin)
                }
                Script::Number => {
                    number_characters(ch)
                        && rest
                            .peek()
                            .is_some_and(|(_, next)| script(*next) == Script::Number)
                }
                _ => false,
            };
        if !joins {
            break;
        }
        end = after_first + offset + ch.len_utf8();
    }
    end
}

/// Tokenizes original text directly. Entity candidates are heuristic, and no learned vocabulary is used.
pub fn extract(text: &str) -> Features {
    use FeatureKind::*;
    let mut result = Features::default();
    let mut concepts = 0_u16;
    let mut previous = None;
    let mut previous_entity = None;
    let mut start = 0;
    while start < text.len() {
        let first = text[start..].chars().next().unwrap();
        let class = script(first);
        if class == Script::Other {
            if matches!(first, '.' | '!' | '?' | '。' | '！' | '？' | '\n') {
                previous = None;
            }
            if !first.is_whitespace() || matches!(first, '\n' | '\r') {
                previous_entity = None;
            }
            start += first.len_utf8();
            continue;
        }
        result.position = start;
        let end = word_end(text, start, first, class);
        let run = &text[start..end];
        let tail = &text[end..];
        let entity_before = previous_entity.take();
        let content = match class {
            Script::Latin => {
                let base = run.split(['\'', '’']).next().unwrap();
                let lower = if base
                    .bytes()
                    .all(|b| !b.is_ascii_uppercase() && b.is_ascii())
                {
                    Cow::Borrowed(base)
                } else {
                    Cow::Owned(base.to_lowercase())
                };
                if lower.len() <= 1 || stopword(&lower) {
                    start = end;
                    continue;
                }
                let rooted = root(&lower);
                if let Some(concept) = english_concept(&rooted) {
                    concepts |= 1 << concept;
                }
                if let Some(prefix) = lower.get(..5).filter(|s| s.is_ascii() && lower.len() > 5) {
                    result.push(Prefix, prefix);
                }
                if first.is_uppercase() {
                    let entity = result.push(Entity, &lower);
                    let mut span = entity;
                    if let Some((prior, prior_span)) = entity_before {
                        let pair = phrase(prior, entity, Entity);
                        result.push_id(pair);
                        span = pair;
                        if prior != prior_span {
                            span = phrase(prior_span, entity, Entity);
                            result.push_id(span);
                        }
                    }
                    previous_entity = Some((entity, span));
                }
                result.push(Content, &rooted)
            }
            Script::Number => {
                let normalized = normalized_number(run);
                let preceding = text[..start].chars().next_back().filter(|ch| currency(*ch));
                let following = tail.chars().next().filter(|ch| {
                    matches!(ch, '年' | '月' | '日' | '円' | '個' | '歳' | '%' | '％')
                });
                let id = result.push(Number, &normalized);
                if let Some(unit) = preceding {
                    result.push(Number, &normalized_number(&format!("{unit}{normalized}")));
                }
                if let Some(unit) = following {
                    result.push(Number, &format!("{normalized}{unit}"));
                }
                id
            }
            Script::Kanji | Script::Katakana => {
                let mut chars = run.char_indices();
                let mut left = chars.next().unwrap().0;
                for (right, ch) in chars {
                    let end = right + ch.len_utf8();
                    if left != 0 || end != run.len() {
                        result.push(Content, &run[left..end]);
                    }
                    left = right;
                }
                let id = result.push(Content, run);
                if japanese_entity(run, tail) {
                    result.push(Entity, run);
                }
                id
            }
            Script::Hiragana => {
                let stem = hiragana_stem(run);
                if stem.len() < 6 {
                    start = end;
                    continue;
                }
                result.push(Content, stem)
            }
            Script::Other => unreachable!(),
        };
        if let Some(prior) = previous {
            result.push_id(phrase(prior, content, Phrase));
        }
        previous = Some(content);
        start = end;
    }
    if !text.is_ascii() {
        for (index, words) in JAPANESE_CONCEPTS.iter().enumerate() {
            if words.iter().any(|word| text.contains(word)) {
                concepts |= 1 << index;
            }
        }
    }
    result.position = usize::MAX;
    for (index, name) in CONCEPTS.into_iter().enumerate() {
        if concepts & (1 << index) != 0 {
            result.push(Concept, name);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilingual_features() {
        let english = extract("New York runners bought hiking equipment for $1,000.");
        assert!(english.contains(FeatureKind::Entity, "york"));
        assert!(english.contains(FeatureKind::Content, "buy"));
        assert!(english.contains(FeatureKind::Prefix, "equip"));
        assert!(english.contains(FeatureKind::Number, "$1000"));
        let japanese = extract("大阪市でハイキング。２０２４年５月、犬に1000円のおやつ。");
        assert!(japanese.contains(FeatureKind::Entity, "大阪市"));
        assert!(japanese.contains(FeatureKind::Content, "阪市"));
        assert!(japanese.contains(FeatureKind::Content, "キン"));
        assert!(!japanese.contains(FeatureKind::Content, "で"));
        for number in ["2024年", "5月", "1000円"] {
            assert!(japanese.contains(FeatureKind::Number, number));
        }
        assert!(japanese
            .concepts()
            .any(|concept| concept == "outdoor_nature"));
        assert!(english
            .concepts()
            .any(|concept| concept == "outdoor_nature"));
    }
}
