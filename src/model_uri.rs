use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;
use std::str::FromStr;

/// Specification version implemented by this module (Working Draft 0.2.0 + `timeseries` scope).
pub const SPEC_VERSION: &str = "0.2.0+timeseries";

/// Maximum Model URI length in bytes/ASCII characters per SPEC.md section 2.
pub const MAX_URI_LEN: usize = 128;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    Text,
    Omni,
    Image,
    Video,
    Audio,
    Tts,
    Transcribe,
    Embed,
    Rerank,
    Decision,
    /// Proposed extension toward Model URI 0.3.0 for time-series foundation models.
    Timeseries,
}

impl Scope {
    pub fn as_str(self) -> &'static str {
        match self {
            Scope::Text => "text",
            Scope::Omni => "omni",
            Scope::Image => "image",
            Scope::Video => "video",
            Scope::Audio => "audio",
            Scope::Tts => "tts",
            Scope::Transcribe => "transcribe",
            Scope::Embed => "embed",
            Scope::Rerank => "rerank",
            Scope::Decision => "decision",
            Scope::Timeseries => "timeseries",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "text" => Some(Scope::Text),
            "omni" => Some(Scope::Omni),
            "image" => Some(Scope::Image),
            "video" => Some(Scope::Video),
            "audio" => Some(Scope::Audio),
            "tts" => Some(Scope::Tts),
            "transcribe" => Some(Scope::Transcribe),
            "embed" => Some(Scope::Embed),
            "rerank" => Some(Scope::Rerank),
            "decision" => Some(Scope::Decision),
            "timeseries" => Some(Scope::Timeseries),
            _ => None,
        }
    }
}

impl fmt::Display for Scope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Tier {
    Nano,
    Light,
    Core,
    High,
    Max,
    Ultra,
}

impl Tier {
    pub fn as_str(self) -> &'static str {
        match self {
            Tier::Nano => "nano",
            Tier::Light => "light",
            Tier::Core => "core",
            Tier::High => "high",
            Tier::Max => "max",
            Tier::Ultra => "ultra",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "nano" => Some(Tier::Nano),
            "light" => Some(Tier::Light),
            "core" => Some(Tier::Core),
            "high" => Some(Tier::High),
            "max" => Some(Tier::Max),
            "ultra" => Some(Tier::Ultra),
            _ => None,
        }
    }
}

impl fmt::Display for Tier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Access {
    Restricted,
    Gov,
    Internal,
}

impl Access {
    pub fn as_str(self) -> &'static str {
        match self {
            Access::Restricted => "restricted",
            Access::Gov => "gov",
            Access::Internal => "internal",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "restricted" => Some(Access::Restricted),
            "gov" => Some(Access::Gov),
            "internal" => Some(Access::Internal),
            _ => None,
        }
    }
}

impl fmt::Display for Access {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Weights {
    Weights,
    Open,
}

impl Weights {
    pub fn as_str(self) -> &'static str {
        match self {
            Weights::Weights => "weights",
            Weights::Open => "open",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "weights" => Some(Weights::Weights),
            "open" => Some(Weights::Open),
            _ => None,
        }
    }
}

impl fmt::Display for Weights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DerivationKind {
    Abliterated,
    Ft,
    Merge,
    Distill,
}

impl DerivationKind {
    pub fn as_str(self) -> &'static str {
        match self {
            DerivationKind::Abliterated => "abliterated",
            DerivationKind::Ft => "ft",
            DerivationKind::Merge => "merge",
            DerivationKind::Distill => "distill",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "abliterated" => Some(DerivationKind::Abliterated),
            "ft" => Some(DerivationKind::Ft),
            "merge" => Some(DerivationKind::Merge),
            "distill" => Some(DerivationKind::Distill),
            _ => None,
        }
    }
}

impl fmt::Display for DerivationKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Derivation {
    pub author: String,
    pub kind: DerivationKind,
}

impl fmt::Display for Derivation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}-{}", self.author, self.kind)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseError {
    TooLong,
    InvalidSyntax(String),
    UnknownScope(String),
    UnknownTier(String),
    ClosedSelfHosted { host: String },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // Security requirement (SPEC.md section 6): never echo over-long input strings.
            ParseError::TooLong => write!(
                f,
                "not a valid model URI: longer than {MAX_URI_LEN} characters"
            ),
            ParseError::InvalidSyntax(s) => write!(f, "not a valid model URI: {s}"),
            ParseError::UnknownScope(s) => write!(f, "unknown scope in model URI: {s}"),
            ParseError::UnknownTier(s) => write!(f, "unknown tier in model URI: {s}"),
            ParseError::ClosedSelfHosted { host } => write!(
                f,
                "closed model, no downloadable weights: @{host} needs -open or -weights"
            ),
        }
    }
}

impl std::error::Error for ParseError {}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ModelUri {
    pub publisher: String,
    pub scope: Scope,
    pub tier: Tier,
    pub special: Option<String>,
    pub access: Option<Access>,
    pub weights: Option<Weights>,
    pub size: Option<String>,
    pub quant: Option<String>,
    pub version: Option<String>,
    pub derivation: Option<Derivation>,
    pub host: Option<String>,
}

fn is_valid_slug(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && bytes[0].is_ascii_lowercase()
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn is_valid_host(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && bytes[0].is_ascii_lowercase()
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit())
}

fn is_valid_special(s: &str) -> bool {
    !s.is_empty()
        && s.bytes().all(|b| b.is_ascii_lowercase())
        && Access::parse(s).is_none()
        && Weights::parse(s).is_none()
}

fn is_valid_version(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'.')
}

fn is_valid_params(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 2 {
        return false;
    }
    let unit = *bytes.last().unwrap();
    if !matches!(unit, b'm' | b'b' | b't') {
        return false;
    }
    let num = &s[..s.len() - 1];
    if let Some((int_part, frac_part)) = num.split_once('.') {
        !int_part.is_empty()
            && !frac_part.is_empty()
            && int_part.bytes().all(|b| b.is_ascii_digit())
            && frac_part.bytes().all(|b| b.is_ascii_digit())
    } else {
        !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit())
    }
}

fn is_valid_size(s: &str) -> bool {
    if let Some((total, active)) = s.split_once("-a") {
        is_valid_params(total) && is_valid_params(active)
    } else {
        is_valid_params(s)
    }
}

fn is_valid_quant(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_lowercase() {
        i += 1;
    }
    if i == 0 {
        return false;
    }
    let digit_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == digit_start {
        return false;
    }
    bytes[i..]
        .iter()
        .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit())
}

impl ModelUri {
    /// Parses and validates a Model URI string according to SPEC.md section 2 and rule 8.
    pub fn parse(input: &str) -> Result<Self, ParseError> {
        if input.len() > MAX_URI_LEN {
            return Err(ParseError::TooLong);
        }
        let Some(mut rest) = input.strip_prefix("model:") else {
            return Err(ParseError::InvalidSyntax(input.to_string()));
        };

        let host = if let Some((before, host_str)) = rest.split_once('@') {
            if !is_valid_host(host_str) {
                return Err(ParseError::InvalidSyntax(input.to_string()));
            }
            rest = before;
            Some(host_str.to_string())
        } else {
            None
        };

        let derivation = if let Some((before, deriv_str)) = rest.split_once('~') {
            let Some((author_str, kind_str)) = deriv_str.rsplit_once('-') else {
                return Err(ParseError::InvalidSyntax(input.to_string()));
            };
            let Some(kind) = DerivationKind::parse(kind_str) else {
                return Err(ParseError::InvalidSyntax(input.to_string()));
            };
            if !is_valid_slug(author_str) {
                return Err(ParseError::InvalidSyntax(input.to_string()));
            }
            rest = before;
            Some(Derivation {
                author: author_str.to_string(),
                kind,
            })
        } else {
            None
        };

        let version = if let Some((before, ver_str)) = rest.split_once(':') {
            if !is_valid_version(ver_str) {
                return Err(ParseError::InvalidSyntax(input.to_string()));
            }
            rest = before;
            if ver_str == "latest" {
                None
            } else {
                Some(ver_str.to_string())
            }
        } else {
            None
        };

        let parts: Vec<&str> = rest.split('/').collect();
        if !(3..=5).contains(&parts.len()) {
            return Err(ParseError::InvalidSyntax(input.to_string()));
        }

        let publisher = parts[0];
        if !is_valid_slug(publisher) {
            return Err(ParseError::InvalidSyntax(input.to_string()));
        }

        let scope = Scope::parse(parts[1])
            .ok_or_else(|| ParseError::UnknownScope(parts[1].to_string()))?;

        let mut tier_segs = parts[2].split('-');
        let tier_str = tier_segs
            .next()
            .ok_or_else(|| ParseError::InvalidSyntax(input.to_string()))?;
        let tier = Tier::parse(tier_str)
            .ok_or_else(|| ParseError::UnknownTier(tier_str.to_string()))?;

        let suffixes: Vec<&str> = tier_segs.collect();
        if suffixes.iter().any(|s| s.is_empty()) {
            return Err(ParseError::InvalidSyntax(input.to_string()));
        }

        let mut idx = 0;
        let special = if idx < suffixes.len() && is_valid_special(suffixes[idx]) {
            let val = suffixes[idx].to_string();
            idx += 1;
            Some(val)
        } else {
            None
        };

        let access = if idx < suffixes.len() {
            if let Some(a) = Access::parse(suffixes[idx]) {
                idx += 1;
                Some(a)
            } else {
                None
            }
        } else {
            None
        };

        let weights = if idx < suffixes.len() {
            if let Some(w) = Weights::parse(suffixes[idx]) {
                idx += 1;
                Some(w)
            } else {
                None
            }
        } else {
            None
        };

        if idx != suffixes.len() {
            return Err(ParseError::InvalidSyntax(input.to_string()));
        }

        let (size, quant) = match parts.len() {
            3 => (None, None),
            4 => {
                let p = parts[3];
                if p.as_bytes().first().is_some_and(u8::is_ascii_digit) {
                    if !is_valid_size(p) {
                        return Err(ParseError::InvalidSyntax(input.to_string()));
                    }
                    (Some(p.to_string()), None)
                } else if p.as_bytes().first().is_some_and(u8::is_ascii_lowercase) {
                    if !is_valid_quant(p) {
                        return Err(ParseError::InvalidSyntax(input.to_string()));
                    }
                    (None, Some(p.to_string()))
                } else {
                    return Err(ParseError::InvalidSyntax(input.to_string()));
                }
            }
            5 => {
                let s = parts[3];
                let q = parts[4];
                if !is_valid_size(s) || !is_valid_quant(q) {
                    return Err(ParseError::InvalidSyntax(input.to_string()));
                }
                (Some(s.to_string()), Some(q.to_string()))
            }
            _ => unreachable!(),
        };

        if let Some(ref h) = host {
            if (h == "local" || h == "edge") && weights.is_none() {
                return Err(ParseError::ClosedSelfHosted { host: h.clone() });
            }
        }

        Ok(Self {
            publisher: publisher.to_string(),
            scope,
            tier,
            special,
            access,
            weights,
            size,
            quant,
            version,
            derivation,
            host,
        })
    }

    pub fn is_self_hosted(&self) -> bool {
        matches!(self.host.as_deref(), Some("local" | "edge"))
    }

    /// Slot identity: everything except version, derivation and host (SPEC.md section 3.2).
    pub fn slot_key(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}|{}|{}|{}",
            self.publisher,
            self.scope,
            self.tier,
            self.special.as_deref().unwrap_or(""),
            self.access.map_or("", Access::as_str),
            self.weights.map_or("", Weights::as_str),
            self.size.as_deref().unwrap_or(""),
            self.quant.as_deref().unwrap_or(""),
        )
    }

    pub fn with_quant(mut self, quant: Option<String>) -> Self {
        self.quant = quant;
        self
    }

    pub fn with_host(mut self, host: Option<String>) -> Self {
        self.host = host;
        self
    }
}

impl FromStr for ModelUri {
    type Err = ParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl fmt::Display for ModelUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "model:{}/{}/{}", self.publisher, self.scope, self.tier)?;
        if let Some(ref sp) = self.special {
            write!(f, "-{sp}")?;
        }
        if let Some(acc) = self.access {
            write!(f, "-{acc}")?;
        }
        if let Some(w) = self.weights {
            write!(f, "-{w}")?;
        }
        if let Some(ref sz) = self.size {
            write!(f, "/{sz}")?;
        }
        if let Some(ref q) = self.quant {
            write!(f, "/{q}")?;
        }
        if let Some(ref v) = self.version {
            write!(f, ":{v}")?;
        }
        if let Some(ref d) = self.derivation {
            write!(f, "~{d}")?;
        }
        if let Some(ref h) = self.host {
            write!(f, "@{h}")?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegistryEntry {
    pub uri: String,
    #[serde(default)]
    pub native: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub former_native: Option<BTreeMap<String, String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub released: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
    #[serde(default)]
    pub current: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Registry {
    #[serde(default)]
    pub spec: String,
    #[serde(default)]
    pub updated: String,
    #[serde(default)]
    pub license: String,
    #[serde(default)]
    pub note: String,
    #[serde(default)]
    pub specials: BTreeMap<String, String>,
    pub entries: Vec<RegistryEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedModel {
    pub pinned_uri: ModelUri,
    pub native: String,
    pub license: Option<String>,
    pub hint: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolveError {
    Parse(ParseError),
    DerivedNotInRegistry,
    UnregisteredSpecial(String),
    NotFound(String),
    Withdrawn(String),
    HostNotServed(String),
}

impl From<ParseError> for ResolveError {
    fn from(err: ParseError) -> Self {
        ResolveError::Parse(err)
    }
}

impl fmt::Display for ResolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ResolveError::Parse(e) => e.fmt(f),
            ResolveError::DerivedNotInRegistry => {
                write!(f, "derived models are not in the registry")
            }
            ResolveError::UnregisteredSpecial(sp) => {
                write!(f, "unregistered special: {sp}")
            }
            ResolveError::NotFound(msg)
            | ResolveError::Withdrawn(msg)
            | ResolveError::HostNotServed(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for ResolveError {}

impl Registry {
    pub fn from_json_str(json: &str) -> anyhow::Result<Self> {
        Ok(serde_json::from_str(json)?)
    }

    pub fn from_file(path: &Path) -> anyhow::Result<Self> {
        let raw = fs::read_to_string(path)?;
        Self::from_json_str(&raw)
    }

    /// Built-in seed registry for the official NeoQuasar Kronos checkpoints.
    pub fn kronos_builtin() -> Self {
        let mut specials = BTreeMap::new();
        for (k, v) in [
            ("code", "Published as specialised for code."),
            ("rt", "Real-time streaming or duplex interaction."),
            ("base", "Pre-trained weights without instruction tuning."),
            (
                "guard",
                "Safety, content moderation or prompt-injection guardrails.",
            ),
            (
                "ocr",
                "Document optical character recognition and layout extraction.",
            ),
            ("translate", "Dedicated machine translation."),
            (
                "research",
                "Autonomous multi-step deep research and report synthesis.",
            ),
            (
                "gui",
                "Graphical user interface grounding and control.",
            ),
            (
                "robotics",
                "Embodied robotics reasoning and physical-world control.",
            ),
            (
                "roleplay",
                "Character-driven dialogue and interactive roleplay.",
            ),
            (
                "medical",
                "Clinical, healthcare and biomedical specialisation.",
            ),
            (
                "finance",
                "Financial analysis, markets and accounting specialisation.",
            ),
            (
                "legal",
                "Legal reasoning, statutory analysis and compliance specialisation.",
            ),
            (
                "voiceclone",
                "Voice cloning from a reference speaker sample (on tts).",
            ),
            (
                "voicedesign",
                "Generating a synthetic voice from a text description (on tts).",
            ),
        ] {
            specials.insert(k.to_string(), v.to_string());
        }

        let entry = |uri: &str, hf_repo: &str, released: &str| RegistryEntry {
            uri: uri.to_string(),
            native: BTreeMap::from([("huggingface".to_string(), hf_repo.to_string())]),
            former_native: None,
            released: Some(released.to_string()),
            license: Some("MIT".to_string()),
            tier_source: Some("registry".to_string()),
            evidence: Some(format!("https://huggingface.co/{hf_repo}")),
            current: true,
        };

        Self {
            spec: SPEC_VERSION.to_string(),
            updated: "2026-11-28".to_string(),
            license: "CC0-1.0".to_string(),
            note: "Built-in NeoQuasar Kronos seed registry for kronos-rs.".to_string(),
            specials,
            entries: vec![
                entry(
                    "model:neoquasar/timeseries/core-finance-open:1",
                    "NeoQuasar/Kronos-base",
                    "2025-06-30",
                ),
                entry(
                    "model:neoquasar/timeseries/light-finance-open:1",
                    "NeoQuasar/Kronos-small",
                    "2025-06-30",
                ),
                entry(
                    "model:neoquasar/timeseries/nano-finance-open:1",
                    "NeoQuasar/Kronos-mini",
                    "2025-07-01",
                ),
            ],
        }
    }

    fn find_slot<'a>(&'a self, query: &ModelUri) -> (Vec<(&'a RegistryEntry, ModelUri)>, Option<(&'a RegistryEntry, ModelUri)>) {
        let slot = query.slot_key();
        let in_slot: Vec<(&RegistryEntry, ModelUri)> = self
            .entries
            .iter()
            .filter_map(|e| ModelUri::parse(&e.uri).ok().map(|u| (e, u)))
            .filter(|(_, u)| u.slot_key() == slot)
            .collect();

        let hit = if let Some(ref ver) = query.version {
            in_slot
                .iter()
                .find(|(_, u)| u.version.as_deref() == Some(ver.as_str()))
                .cloned()
        } else {
            in_slot.iter().find(|(e, _)| e.current).cloned()
        };

        (in_slot, hit)
    }

    /// Resolves a Model URI against this registry following `cli/model-uri.mjs` semantics.
    pub fn resolve(&self, input: &str) -> Result<ResolvedModel, ResolveError> {
        let parsed = ModelUri::parse(input)?;
        if parsed.derivation.is_some() {
            return Err(ResolveError::DerivedNotInRegistry);
        }
        if let Some(ref sp) = parsed.special {
            if !self.specials.is_empty() && !self.specials.contains_key(sp) {
                return Err(ResolveError::UnregisteredSpecial(sp.clone()));
            }
        }

        let self_hosted = parsed.is_self_hosted();
        let (in_slot, mut hit) = self.find_slot(&parsed);
        let mut quant_fallback = false;

        if hit.is_none() && self_hosted && parsed.quant.is_some() {
            let plain = parsed.clone().with_quant(None);
            let (_, plain_hit) = self.find_slot(&plain);
            if plain_hit.is_some() {
                hit = plain_hit;
                quant_fallback = true;
            }
        }

        let Some((entry, entry_uri)) = hit else {
            let without_host = input.split('@').next().unwrap_or(input);
            let what = if let Some(ref ver) = parsed.version {
                format!("no release {ver} on this rung")
            } else if !in_slot.is_empty() {
                "this rung has no current model, only older releases; pin a version to use one"
                    .to_string()
            } else {
                "this rung is empty".to_string()
            };
            return Err(ResolveError::NotFound(format!("{what}: {without_host}")));
        };

        if entry.native.is_empty() {
            return Err(ResolveError::Withdrawn(format!(
                "{entry_uri} is no longer served by any host in the registry"
            )));
        }

        let host_key = if self_hosted {
            "huggingface"
        } else {
            parsed.host.as_deref().unwrap_or(&parsed.publisher)
        };

        let Some(native) = entry.native.get(host_key) else {
            let why = if self_hosted {
                format!("{entry_uri} has no published weights repository in the registry")
            } else if let Some(ref h) = parsed.host {
                let known = self.entries.iter().any(|e| e.native.contains_key(h));
                if known {
                    format!("{entry_uri} is not served on {h} in the registry")
                } else {
                    format!("unregistered host: {h}")
                }
            } else {
                "no native name for the publisher's own API".to_string()
            };
            return Err(ResolveError::HostNotServed(why));
        };

        let mut pinned_uri = entry_uri;
        if quant_fallback {
            pinned_uri.quant = parsed.quant.clone();
        }
        pinned_uri.host = parsed.host.clone();

        let hint = if quant_fallback {
            let q = parsed.quant.as_deref().unwrap_or_default();
            Some(format!(
                "the registry lists no {q} release; this is the repository of the weights as published, quantise them yourself or pick a {q} build"
            ))
        } else if parsed.host.as_deref() == Some("bedrock") {
            Some("bedrock-runtime needs a geographic or global inference profile in front of this id (us., eu., global.); the bare id works on bedrock-mantle only.".to_string())
        } else {
            None
        };

        Ok(ResolvedModel {
            pinned_uri,
            native: native.clone(),
            license: entry.license.clone(),
            hint,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KronosModelProfile {
    pub pinned_uri: ModelUri,
    pub hf_model_repo: String,
    pub hf_tokenizer_repo: Option<String>,
    pub local_model_dir: String,
    pub local_tokenizer_dir: String,
    pub default_max_context: usize,
    pub license: Option<String>,
    pub hint: Option<String>,
}

struct BuiltinKronosSpec {
    uri: &'static str,
    hf_model: &'static str,
    hf_tokenizer: &'static str,
    local_model_dir: &'static str,
    local_tokenizer_dir: &'static str,
    max_context: usize,
    official_size: &'static str,
    tier: Tier,
}

const BUILTIN_KRONOS_SPECS: &[BuiltinKronosSpec] = &[
    BuiltinKronosSpec {
        uri: "model:neoquasar/timeseries/core-finance-open:1",
        hf_model: "NeoQuasar/Kronos-base",
        hf_tokenizer: "NeoQuasar/Kronos-Tokenizer-base",
        local_model_dir: "models/base",
        local_tokenizer_dir: "models/tokenizer",
        max_context: 512,
        official_size: "102.3m",
        tier: Tier::Core,
    },
    BuiltinKronosSpec {
        uri: "model:neoquasar/timeseries/light-finance-open:1",
        hf_model: "NeoQuasar/Kronos-small",
        hf_tokenizer: "NeoQuasar/Kronos-Tokenizer-base",
        local_model_dir: "models/small",
        local_tokenizer_dir: "models/tokenizer",
        max_context: 512,
        official_size: "24.7m",
        tier: Tier::Light,
    },
    BuiltinKronosSpec {
        uri: "model:neoquasar/timeseries/nano-finance-open:1",
        hf_model: "NeoQuasar/Kronos-mini",
        hf_tokenizer: "NeoQuasar/Kronos-Tokenizer-2k",
        local_model_dir: "models/mini",
        local_tokenizer_dir: "models/tokenizer-2k",
        max_context: 2048,
        official_size: "4.1m",
        tier: Tier::Nano,
    },
];

/// Resolves a self-hosted Model URI for `kronos-rs`, pairing tokenizer and `max_context`
/// for known NeoQuasar checkpoints and supporting custom registries via `custom_registry`.
pub fn resolve_kronos_model(
    input: &str,
    custom_registry: Option<&Registry>,
) -> Result<KronosModelProfile, ResolveError> {
    let parsed = ModelUri::parse(input)?;
    if !parsed.is_self_hosted() {
        return Err(ResolveError::HostNotServed(
            "kronos-rs runs local/edge inference; append @local or @edge (e.g. model:neoquasar/timeseries/core-finance-open@local)".to_string(),
        ));
    }

    let builtin;
    let registry = match custom_registry {
        Some(reg) => reg,
        None => {
            builtin = Registry::kronos_builtin();
            &builtin
        }
    };

    let resolved = match registry.resolve(input) {
        Ok(r) => r,
        Err(ResolveError::NotFound(orig_err)) => {
            let matches_official_size = parsed.publisher == "neoquasar"
                && parsed.size.as_deref().is_some_and(|sz| {
                    BUILTIN_KRONOS_SPECS
                        .iter()
                        .any(|spec| spec.tier == parsed.tier && spec.official_size == sz)
                });
            if matches_official_size {
                let mut unsized_uri = parsed.clone();
                unsized_uri.size = None;
                registry.resolve(&unsized_uri.to_string())?
            } else {
                return Err(ResolveError::NotFound(orig_err));
            }
        }
        Err(err) => return Err(err),
    };

    let matched = BUILTIN_KRONOS_SPECS
        .iter()
        .find(|spec| spec.hf_model.eq_ignore_ascii_case(&resolved.native));

    let (hf_tokenizer_repo, local_model_dir, local_tokenizer_dir, default_max_context) =
        match matched {
            Some(spec) => (
                Some(spec.hf_tokenizer.to_string()),
                spec.local_model_dir.to_string(),
                spec.local_tokenizer_dir.to_string(),
                spec.max_context,
            ),
            None => (
                None,
                "models/base".to_string(),
                "models/tokenizer".to_string(),
                512,
            ),
        };

    Ok(KronosModelProfile {
        pinned_uri: resolved.pinned_uri,
        hf_model_repo: resolved.native,
        hf_tokenizer_repo,
        local_model_dir,
        local_tokenizer_dir,
        default_max_context,
        license: resolved.license,
        hint: resolved.hint,
    })
}

/// Maps a native Hugging Face repository ID for an official Kronos checkpoint back to its
/// canonical pinned Model URI on the requested self-hosted target (`local` or `edge`).
pub fn lookup_kronos_uri_for_hf_repo(hf_repo: &str, host: &str) -> Option<ModelUri> {
    let spec = BUILTIN_KRONOS_SPECS
        .iter()
        .find(|s| s.hf_model.eq_ignore_ascii_case(hf_repo.trim()))?;
    ModelUri::parse(spec.uri)
        .ok()
        .map(|u| u.with_host(Some(host.to_string())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_scopes_and_rejects_unknown_ones() {
        for scope in [
            "text",
            "omni",
            "image",
            "video",
            "audio",
            "tts",
            "transcribe",
            "embed",
            "rerank",
            "decision",
            "timeseries",
        ] {
            let u = ModelUri::parse(&format!("model:example/{scope}/core")).unwrap();
            assert_eq!(u.scope.as_str(), scope);
        }
        for bad in ["speech", "stt", "realtime", "music"] {
            assert!(matches!(
                ModelUri::parse(&format!("model:example/{bad}/core")),
                Err(ParseError::UnknownScope(_))
            ));
        }
    }

    #[test]
    fn parses_complex_spec_examples_and_normalizes_latest() {
        let u = ModelUri::parse(
            "model:alibaba/text/core-open/35b-a3b/q4:3.6~huihui-abliterated@local",
        )
        .unwrap();
        assert_eq!(u.publisher, "alibaba");
        assert_eq!(u.scope, Scope::Text);
        assert_eq!(u.tier, Tier::Core);
        assert_eq!(u.special, None);
        assert_eq!(u.access, None);
        assert_eq!(u.weights, Some(Weights::Open));
        assert_eq!(u.size.as_deref(), Some("35b-a3b"));
        assert_eq!(u.quant.as_deref(), Some("q4"));
        assert_eq!(u.version.as_deref(), Some("3.6"));
        assert_eq!(
            u.derivation,
            Some(Derivation {
                author: "huihui".to_string(),
                kind: DerivationKind::Abliterated
            })
        );
        assert_eq!(u.host.as_deref(), Some("local"));
        assert_eq!(
            u.to_string(),
            "model:alibaba/text/core-open/35b-a3b/q4:3.6~huihui-abliterated@local"
        );

        let latest = ModelUri::parse("model:neoquasar/timeseries/core-finance-open:latest@local")
            .unwrap();
        assert_eq!(latest.version, None);
        assert_eq!(
            latest.to_string(),
            "model:neoquasar/timeseries/core-finance-open@local"
        );

        let hyphen_deriv = ModelUri::parse("model:p/text/core~my-org-ft").unwrap();
        assert_eq!(
            hyphen_deriv.derivation,
            Some(Derivation {
                author: "my-org".to_string(),
                kind: DerivationKind::Ft
            })
        );
    }

    #[test]
    fn parses_size_quant_and_trillion_variants() {
        assert_eq!(
            ModelUri::parse("model:alibaba/text/core-open/35b-a3b")
                .unwrap()
                .size
                .as_deref(),
            Some("35b-a3b")
        );
        assert_eq!(
            ModelUri::parse("model:alibaba/text/core-open/mxfp4")
                .unwrap()
                .quant
                .as_deref(),
            Some("mxfp4")
        );
        assert_eq!(
            ModelUri::parse("model:mistral/text/ultra/1t:4")
                .unwrap()
                .size
                .as_deref(),
            Some("1t")
        );
        assert_eq!(
            ModelUri::parse("model:alibaba/text/ultra-weights/2.4t-a95b:3.8")
                .unwrap()
                .size
                .as_deref(),
            Some("2.4t-a95b")
        );
        assert_eq!(
            ModelUri::parse("model:neoquasar/timeseries/core-finance-open/102.3m:1@local")
                .unwrap()
                .size
                .as_deref(),
            Some("102.3m")
        );

        for bad in [
            "model:example/text/nano/500k",
            "model:example/text/core/2.4g",
            "model:mistral/text/core-open/8x7b:0.1",
            "model:meta/text/core-weights/17b-16e:4",
            "model:google/text/light-weights/e4b/q4:4",
            "model:openai/text/core/q4/35b",
        ] {
            assert!(ModelUri::parse(bad).is_err(), "{bad} should fail");
        }
    }

    #[test]
    fn rejects_invalid_syntax_suffix_order_overlong_and_closed_self_hosted() {
        for bad in [
            "Model:openai/text/core",
            "model://openai/text/core",
            "model:openai/text",
            "model:openai/text/mid",
            "model:openai/text/core-open-code",
            "model:example/text/core-restricted-code",
            "model:example/text/core-code2",
            "model:example/text/core-Code",
            "model:example/text/core-",
        ] {
            assert!(ModelUri::parse(bad).is_err(), "{bad} should fail");
        }

        let openmath = ModelUri::parse("model:example/text/core-openmath-open").unwrap();
        assert_eq!(openmath.special.as_deref(), Some("openmath"));
        assert_eq!(openmath.weights, Some(Weights::Open));

        let too_long = format!("model:{}", "a".repeat(500));
        let err = ModelUri::parse(&too_long).unwrap_err();
        assert_eq!(err, ParseError::TooLong);
        assert_eq!(
            err.to_string(),
            "not a valid model URI: longer than 128 characters"
        );

        for closed in [
            "model:q/text/max@local",
            "model:q/text/max:1@edge",
            "model:q/text/core-restricted@local",
        ] {
            assert!(matches!(
                ModelUri::parse(closed),
                Err(ParseError::ClosedSelfHosted { .. })
            ));
        }
    }

    #[test]
    fn registry_resolve_matches_spec_semantics() {
        let mut specials = BTreeMap::new();
        specials.insert("code".to_string(), "Code".to_string());
        let reg = Registry {
            spec: "0.2.0".to_string(),
            updated: "2026-11-27".to_string(),
            license: "CC0-1.0".to_string(),
            note: String::new(),
            specials,
            entries: vec![
                RegistryEntry {
                    uri: "model:p/text/core:2".to_string(),
                    native: BTreeMap::from([
                        ("p".to_string(), "p-2".to_string()),
                        ("bedrock".to_string(), "p.p-2".to_string()),
                    ]),
                    former_native: None,
                    released: None,
                    license: Some("proprietary".to_string()),
                    tier_source: None,
                    evidence: None,
                    current: true,
                },
                RegistryEntry {
                    uri: "model:p/text/core:1".to_string(),
                    native: BTreeMap::from([("p".to_string(), "p-1".to_string())]),
                    former_native: None,
                    released: None,
                    license: Some("proprietary".to_string()),
                    tier_source: None,
                    evidence: None,
                    current: false,
                },
                RegistryEntry {
                    uri: "model:p/text/light:1".to_string(),
                    native: BTreeMap::from([("p".to_string(), "p-light-1".to_string())]),
                    former_native: None,
                    released: None,
                    license: Some("proprietary".to_string()),
                    tier_source: None,
                    evidence: None,
                    current: false,
                },
                RegistryEntry {
                    uri: "model:q/text/core-open/35b-a3b:3".to_string(),
                    native: BTreeMap::from([
                        ("q".to_string(), "q-3".to_string()),
                        ("huggingface".to_string(), "Q/Q-3-35B-A3B".to_string()),
                    ]),
                    former_native: None,
                    released: None,
                    license: Some("Apache-2.0".to_string()),
                    tier_source: None,
                    evidence: None,
                    current: true,
                },
                RegistryEntry {
                    uri: "model:example/decision/core:1".to_string(),
                    native: BTreeMap::new(),
                    former_native: None,
                    released: None,
                    license: Some("proprietary".to_string()),
                    tier_source: None,
                    evidence: None,
                    current: false,
                },
            ],
        };

        let r = reg.resolve("model:p/text/core").unwrap();
        assert_eq!(r.pinned_uri.to_string(), "model:p/text/core:2");
        assert_eq!(r.native, "p-2");

        assert_eq!(
            reg.resolve("model:p/text/core:latest")
                .unwrap()
                .pinned_uri
                .to_string(),
            "model:p/text/core:2"
        );
        assert_eq!(reg.resolve("model:p/text/core:1").unwrap().native, "p-1");

        let br = reg.resolve("model:p/text/core@bedrock").unwrap();
        assert_eq!(br.pinned_uri.to_string(), "model:p/text/core:2@bedrock");
        assert_eq!(br.native, "p.p-2");
        assert!(br.hint.unwrap().contains("inference profile"));

        let q = reg
            .resolve("model:q/text/core-open/35b-a3b/mxfp4@local")
            .unwrap();
        assert_eq!(
            q.pinned_uri.to_string(),
            "model:q/text/core-open/35b-a3b/mxfp4:3@local"
        );
        assert_eq!(q.native, "Q/Q-3-35B-A3B");
        assert!(q.hint.unwrap().contains("no mxfp4 release"));

        assert!(matches!(
            reg.resolve("model:q/text/core-open/35b-a3b/mxfp4@bedrock"),
            Err(ResolveError::NotFound(_))
        ));
        assert!(matches!(
            reg.resolve("model:p/text/core~x-ft"),
            Err(ResolveError::DerivedNotInRegistry)
        ));
        assert!(matches!(
            reg.resolve("model:p/text/core-math"),
            Err(ResolveError::UnregisteredSpecial(_))
        ));
        assert!(matches!(
            reg.resolve("model:p/text/light"),
            Err(ResolveError::NotFound(_))
        ));
        assert!(matches!(
            reg.resolve("model:example/decision/core:1"),
            Err(ResolveError::Withdrawn(_))
        ));
        assert!(matches!(
            reg.resolve("model:p/text/core@azure"),
            Err(ResolveError::HostNotServed(_))
        ));
    }

    #[test]
    fn resolves_builtin_kronos_lineup_and_rejects_bad_inputs() {
        let base =
            resolve_kronos_model("model:neoquasar/timeseries/core-finance-open@local", None)
                .unwrap();
        assert_eq!(
            base.pinned_uri.to_string(),
            "model:neoquasar/timeseries/core-finance-open:1@local"
        );
        assert_eq!(base.hf_model_repo, "NeoQuasar/Kronos-base");
        assert_eq!(
            base.hf_tokenizer_repo.as_deref(),
            Some("NeoQuasar/Kronos-Tokenizer-base")
        );
        assert_eq!(base.default_max_context, 512);
        assert_eq!(base.local_model_dir, "models/base");
        assert_eq!(base.local_tokenizer_dir, "models/tokenizer");
        assert_eq!(base.license.as_deref(), Some("MIT"));

        let small = resolve_kronos_model(
            "model:neoquasar/timeseries/light-finance-open/24.7m:1@edge",
            None,
        )
        .unwrap();
        assert_eq!(
            small.pinned_uri.to_string(),
            "model:neoquasar/timeseries/light-finance-open:1@edge"
        );
        assert_eq!(small.hf_model_repo, "NeoQuasar/Kronos-small");
        assert_eq!(small.default_max_context, 512);

        let mini = resolve_kronos_model(
            "model:neoquasar/timeseries/nano-finance-open/bf16@local",
            None,
        )
        .unwrap();
        assert_eq!(
            mini.pinned_uri.to_string(),
            "model:neoquasar/timeseries/nano-finance-open/bf16:1@local"
        );
        assert_eq!(mini.hf_model_repo, "NeoQuasar/Kronos-mini");
        assert_eq!(
            mini.hf_tokenizer_repo.as_deref(),
            Some("NeoQuasar/Kronos-Tokenizer-2k")
        );
        assert_eq!(mini.default_max_context, 2048);
        assert_eq!(mini.local_model_dir, "models/mini");
        assert_eq!(mini.local_tokenizer_dir, "models/tokenizer-2k");

        assert!(matches!(
            resolve_kronos_model(
                "model:neoquasar/timeseries/core-finance-open/7b@local",
                None
            ),
            Err(ResolveError::NotFound(_))
        ));
        assert!(matches!(
            resolve_kronos_model("model:neoquasar/timeseries/core-finance-open", None),
            Err(ResolveError::HostNotServed(_))
        ));

        let looked_up = lookup_kronos_uri_for_hf_repo("NeoQuasar/Kronos-mini", "local").unwrap();
        assert_eq!(
            looked_up.to_string(),
            "model:neoquasar/timeseries/nano-finance-open:1@local"
        );
    }

    #[test]
    fn resolves_against_custom_registry_json() {
        let raw = r#"{
            "spec": "0.2.0+timeseries",
            "updated": "2026-11-28",
            "license": "CC0-1.0",
            "specials": { "finance": "Financial analysis" },
            "entries": [
                {
                    "uri": "model:customorg/timeseries/core-finance-open:2",
                    "native": { "huggingface": "CustomOrg/Kronos-custom-v2" },
                    "license": "Apache-2.0",
                    "current": true
                }
            ]
        }"#;
        let reg = Registry::from_json_str(raw).unwrap();
        let prof = resolve_kronos_model(
            "model:customorg/timeseries/core-finance-open@local",
            Some(&reg),
        )
        .unwrap();
        assert_eq!(
            prof.pinned_uri.to_string(),
            "model:customorg/timeseries/core-finance-open:2@local"
        );
        assert_eq!(prof.hf_model_repo, "CustomOrg/Kronos-custom-v2");
        assert_eq!(prof.hf_tokenizer_repo, None);
        assert_eq!(prof.license.as_deref(), Some("Apache-2.0"));
    }
}
