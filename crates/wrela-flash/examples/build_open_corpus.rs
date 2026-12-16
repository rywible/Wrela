//! Wave 2.2 M20: License-Verified Real Open-Corpus Downloader & Cold-Bank Packer.
//!
//! Fetches genuine modern + classic open-license texts (`CC-BY-SA-4.0`, `CC-BY-4.0`,
//! `CC0-1.0`, `MIT-WordNet`, `Public-Domain-Gutenberg`) outside git into `.wrela-corpus/`,
//! strips boilerplate, deduplicates paragraphs via pure-integer SHA-256, rejects any
//! ARC-AGI-3 / ARC-AGI-2 / arcprize contamination markers fail-closed, enforces E4 Zone-15
//! 8-token zero-overlap isolation, packs into checksummed `FlashSlab`s (`NvmeSlabStore`),
//! persists SHA-256-pinned `gutenberg_catalog.wcat` + `curriculum_manifest.{wcur,json}`,
//! exports strictly-open staged UTF-8 streams (`stages/*.txt`) via a Zone-15-sealed
//! `LibraryPager`, and self-verifies cold reload & Zone-15 denial before exiting!
//!
//! Usage:
//!   cargo run --release --offline --locked -p wrela-flash --example build_open_corpus -- \
//!     --out .wrela-corpus --cache "$HOME/wrela-corpus-raw-cache" [--offline]

use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use wrela_flash::gutenberg_pack::{
    deduplicate_paragraphs, export_staged_open_corpus_streams, pack_curriculum_to_cold_bank,
    sha256_hex, split_text_into_curriculum_volumes, starter_curriculum_corpus,
    strip_gutenberg_boilerplate, verify_curriculum_entry_safety, CopyrightLicense,
    CurriculumManifest, CurriculumSourceVolume, CurriculumStage, GutenbergCatalog,
    GutenbergError, LibraryAccessPolicy, LibraryPager, SEALED_EVAL_ZONE,
};
use wrela_flash::{FLASH_SLAB_MAX_BYTES, NvmeSlabStore};

const USER_AGENT: &str = "WrelaOpenCorpus/1.0 (https://github.com/rywible/wrela-next-next)";

// Stage 1: Expanded core English lexical vocabulary fetched from Wiktionary (CC-BY-SA 4.0)
// Covers everyday conversation, colors/shapes/materials, spatial/causal verbs, morphology,
// logic/inquiry, chess terminology, and Pacific Northwest natural-world terms.
const STAGE1_WIKTIONARY_WORDS: &[&str] = &[
    "red", "blue", "green", "yellow", "white", "black", "brown", "gray", "orange", "purple",
    "silver", "gold", "copper", "bronze", "stone", "wood", "glass", "iron", "clay", "sand",
    "water", "river", "stream", "creek", "pond", "lake", "ocean", "valley", "ridge", "hill",
    "mountain", "cliff", "bank", "shore", "pebble", "boulder", "rock", "gravel", "silt", "mud",
    "forest", "woods", "grove", "tree", "trunk", "branch", "twig", "bark", "leaf", "needle",
    "root", "moss", "fern", "grass", "sedge", "soil", "duff", "seed", "sprout", "flower",
    "rain", "snow", "mist", "fog", "cloud", "wind", "storm", "sun", "moon", "star",
    "sky", "dawn", "dusk", "day", "night", "morning", "evening", "season", "spring", "summer",
    "autumn", "winter", "light", "bright", "dark", "shadow", "shade", "glow", "shine", "reflect",
    "sound", "noise", "voice", "whisper", "shout", "echo", "music", "tone", "chord", "silence",
    "wall", "floor", "roof", "window", "door", "doorway", "gate", "bridge", "path", "road",
    "room", "hall", "alcove", "hearth", "terrace", "courtyard", "table", "desk", "chair", "lamp",
    "shelf", "scroll", "book", "page", "chapter", "library", "museum", "gallery", "archive", "index",
    "word", "letter", "name", "meaning", "sentence", "story", "question", "answer", "reply", "idea",
    "number", "count", "sum", "total", "zero", "one", "two", "third", "four", "five",
    "six", "seven", "eight", "nine", "ten", "hundred", "half", "quarter", "double", "pair",
    "square", "cube", "sphere", "prism", "circle", "triangle", "line", "curve", "edge", "corner",
    "angle", "point", "center", "surface", "depth", "height", "width", "length", "size", "shape",
    "board", "piece", "chess", "pawn", "rook", "knight", "bishop", "queen", "king", "check",
    "checkmate", "capture", "castle", "rank", "file", "diagonal", "center", "opening", "endgame", "tactic",
    "game", "rule", "turn", "move", "play", "win", "lose", "draw", "plan", "strategy",
    "walk", "run", "stand", "sit", "turn", "reach", "grasp", "hold", "lift", "place",
    "push", "pull", "carry", "drop", "throw", "catch", "open", "close", "lock", "break",
    "build", "make", "craft", "carve", "write", "read", "draw", "paint", "measure", "weigh",
    "look", "see", "watch", "notice", "hear", "listen", "touch", "feel", "smell", "taste",
    "speak", "talk", "tell", "say", "ask", "explain", "describe", "discuss", "agree", "disagree",
    "think", "know", "learn", "study", "remember", "forget", "imagine", "wonder", "doubt", "guess",
    "test", "check", "verify", "prove", "compare", "sort", "group", "find", "search", "discover",
    "near", "far", "close", "next", "beside", "between", "behind", "front", "inside", "outside",
    "above", "below", "under", "over", "across", "along", "around", "through", "toward", "away",
    "north", "south", "east", "west", "left", "right", "up", "down", "here", "there",
    "energy", "heat", "warm", "cold", "cool", "wet", "dry", "damp", "heavy", "soft",
    "hard", "smooth", "rough", "sharp", "flat", "round", "tall", "short", "wide", "narrow",
    "fast", "slow", "early", "late", "before", "after", "during", "always", "never", "often",
    "force", "work", "mass", "motion", "speed", "flow", "wave", "current", "pressure", "balance",
    "cause", "effect", "change", "reason", "truth", "fact", "claim", "evidence", "witness", "proof",
    "logic", "ethics", "moral", "honest", "fair", "just", "kind", "care", "trust", "help",
    "friend", "neighbor", "peer", "elder", "teacher", "student", "village", "home", "craft", "tool",
];

// Stage 1: Foundational Simple English Wikipedia primers & chess rules/notation (CC-BY-SA 4.0)
const STAGE1_SIMPLE_WIKI: &[&str] = &[
    "Chess",
    "Rules of chess",
    "Algebraic notation (chess)",
    "Chess piece",
    "Checkmate",
    "Pawn (chess)",
    "Rook (chess)",
    "Knight (chess)",
    "Bishop (chess)",
    "Queen (chess)",
    "King (chess)",
    "Color",
    "Shape",
    "Geometry",
    "Number",
    "Counting",
    "Language",
    "English language",
    "Grammar",
    "Word",
    "Sentence (linguistics)",
    "Question",
    "Conversation",
    "Reading",
    "Writing",
    "Book",
    "Library",
    "Water",
    "River",
    "Light",
    "Sound",
    "Energy",
    "Time",
    "Space",
    "Sense",
    "Sight",
    "Hearing",
    "Memory",
    "Learning",
    "Tool",
    "House",
    "Village",
    "Map",
    "Clock",
    "Fire",
];

// Stage 2: 260+ Simple English Wikipedia articles across physics, math, bio, CS, chess, ethics, history & everyday life (CC-BY-SA 4.0)
const STAGE2_SIMPLE_WIKI: &[&str] = &[
    // Physics & Mechanics
    "Physics", "Classical mechanics", "Force", "Conservation of energy", "Thermodynamics", "Heat",
    "Temperature", "Entropy", "Optics", "Refraction", "Reflection (physics)", "Diffraction",
    "Color spectrum", "Lens (optics)", "Mirror", "Prism", "Acoustics", "Wave", "Frequency",
    "Resonance", "Gravity", "Mass", "Momentum", "Friction", "Pressure", "Buoyancy", "Density",
    "Electricity", "Magnetism", "Electromagnetism", "Electric circuit", "Fluid dynamics", "Turbulence",
    "Viscosity", "Surface tension", "Capillary action", "Matter", "Solid", "Liquid", "Gas", "Atom",
    "Molecule", "Element (chemistry)", "Chemistry", "Chemical reaction", "Water cycle", "Evaporation",
    "Condensation", "Simple machine", "Lever", "Pulley", "Wheel", "Spring (device)", "Pendulum",
    // Mathematics & Logic
    "Mathematics", "Algebra", "Arithmetic", "Integer", "Fraction", "Ratio", "Prime number",
    "Number theory", "Modular arithmetic", "Greatest common divisor", "Fibonacci number", "Logic",
    "Formal logic", "Syllogism", "Set theory", "Function (mathematics)", "Equation", "Linear algebra",
    "Matrix (mathematics)", "Vector (mathematics)", "Probability", "Statistics", "Average", "Variance",
    "Calculus", "Derivative", "Integral", "Graph theory", "Tree (graph theory)", "Combinatorics",
    "Algorithm", "Proof (mathematics)", "Axiom", "Theorem", "Pythagorean theorem", "Polygon",
    "Circle", "Pi", "Symmetry", "Coordinate system", "Measurement", "Metric system",
    // Biology, Ecology & Earth Science
    "Biology", "Ecology", "Ecosystem", "Food web", "Photosynthesis", "Botany", "Plant", "Tree",
    "Forest", "Old-growth forest", "Temperate rainforest", "Conifer", "Spruce", "Sitka spruce",
    "Douglas fir", "Pine", "Cedar", "Alder", "Maple", "Oak", "Fern", "Moss", "Lichen", "Fungus",
    "Mushroom", "Seed", "Root", "Leaf", "Wood", "Bark (botany)", "Soil", "Humus", "Compost",
    "Drainage basin", "Hydrology", "Stream", "Waterfall", "Wetland", "Flood", "Drought", "Spring (hydrology)",
    "Groundwater", "Aquifer", "Geology", "Rock (geology)", "Granite", "Basalt", "Sandstone", "Limestone",
    "Slate", "Mineral", "Quartz", "Erosion", "Weathering", "Sediment", "Glacier", "Volcano",
    "Earthquake", "Plate tectonics", "Fossil", "Evolution", "Natural selection", "Adaptation",
    "Cell (biology)", "DNA", "Genetics", "Species", "Biodiversity", "Habitat", "Salmon", "Beaver",
    "Bird", "Owl", "Insect", "Bee", "Climate", "Weather", "Rain", "Snow", "Wind", "Cloud",
    "Atmosphere", "Season", "Ocean", "Tide",
    // Computer Science & Scientific Method
    "Computer science", "Computer", "Computation", "Information", "Information theory", "Turing machine",
    "Binary number", "Bit", "Byte", "Boolean algebra", "Logic gate", "Data structure", "Hash table",
    "Sorting algorithm", "Search algorithm", "Recursion", "Compiler", "Programming language",
    "Operating system", "Database", "Cryptography", "Hash function", "Artificial intelligence",
    "Machine learning", "Neural network", "Game theory", "Decision theory", "Scientific method",
    "Experiment", "Hypothesis", "Observation", "Evidence", "Control variable", "Falsifiability",
    // Chess Strategy, Tactics & History
    "Chess opening", "Chess tactic", "Chess endgame", "Chess strategy", "Castling", "En passant",
    "Promotion (chess)", "Stalemate", "Check (chess)", "Fork (chess)", "Pin (chess)", "Skewer (chess)",
    "Sacrifice (chess)", "Gambit", "Sicilian Defence", "Queen's Gambit", "Ruy Lopez", "History of chess",
    "World Chess Championship", "Paul Morphy", "Wilhelm Steinitz", "Emanuel Lasker", "José Raúl Capablanca",
    "Alexander Alekhine", "Bobby Fischer", "Garry Kasparov", "Magnus Carlsen",
    // Philosophy, Ethics, Linguistics & Humanities
    "Philosophy", "Ethics", "Morality", "Virtue", "Justice", "Epistemology", "Metaphysics",
    "Aesthetics", "Socratic method", "Dialectics", "Rationalism", "Empiricism", "Stoicism",
    "Utilitarianism", "Plato", "Socrates", "Aristotle", "Euclid", "Archimedes", "Galileo Galilei",
    "Isaac Newton", "Charles Darwin", "René Descartes", "John Locke", "Baruch Spinoza", "David Hume",
    "Immanuel Kant", "John Stuart Mill", "Francis Bacon", "Marcus Aurelius", "Alan Turing",
    "Claude Shannon", "Linguistics", "Morphology (linguistics)", "Syntax", "Semantics", "Phonetics",
    "Etymology", "Dictionary", "Writing system", "Alphabet", "Printing press",
    // History, Geography, Engineering, Astronomy & Everyday Life
    "History", "Ancient Greece", "Roman Empire", "Renaissance", "Scientific Revolution",
    "Age of Enlightenment", "Industrial Revolution", "Geography", "Continent", "Pacific Northwest",
    "Astronomy", "Solar System", "Earth", "Moon", "Sun", "Planet", "Galaxy", "Telescope",
    "Music", "Harmony", "Rhythm", "Architecture", "Arch", "Bridge", "Watermill", "Windmill",
    "Agriculture", "Farming", "Irrigation", "Forestry", "Carpentry", "Blacksmith", "Pottery",
    "Glassmaking", "Weaving", "Paper", "Ink", "Medicine", "Human body", "Brain", "Nervous system",
    "Nutrition", "Cooking", "Bread", "Engineering", "Civil engineering", "Mechanical engineering",
    "Economics", "Trade", "Money", "Law", "Constitution", "Democracy", "Education", "University",
];

// Stage 2: Open Wikibooks Textbook Chapters (CC-BY-SA 4.0)
const STAGE2_WIKIBOOKS: &[&str] = &[
    "Linear Algebra/Solving Linear Systems",
    "Linear Algebra/Vector Spaces",
    "Linear Algebra/Linear Maps",
    "Linear Algebra/Determinants",
    "Linear Algebra/Eigenvalues and Eigenvectors",
    "Calculus/Limits",
    "Calculus/Differentiation",
    "Calculus/Integration",
    "Discrete Mathematics/Logic",
    "Discrete Mathematics/Set theory",
    "Discrete Mathematics/Number theory",
    "Discrete Mathematics/Graph theory",
    "Algorithms/Introduction",
    "Algorithms/Divide and Conquer",
    "Algorithms/Dynamic Programming",
    "Algorithms/Greedy Algorithms",
    "Data Structures/Hash Tables",
    "Data Structures/Trees",
    "Data Structures/Graphs",
    "Chess/Introduction",
    "Chess/The Rules",
    "Chess/Notation",
    "Chess/Opening Theory",
    "Chess/Endgame",
];

// Stage 3: 100 Deep Authoritative English Wikipedia Articles (CC-BY-SA 4.0)
const STAGE3_EN_WIKI: &[&str] = &[
    // Physics, Optics, Acoustics & Hydrology
    "Classical mechanics", "Conservation of energy", "Thermodynamics", "Second law of thermodynamics",
    "Entropy (information theory)", "Acoustics", "Inverse-square law", "Optics", "Snell's law",
    "Beer–Lambert law", "Ray tracing (graphics)", "Path tracing", "Global illumination",
    "Fluid dynamics", "Navier–Stokes equations", "Hydrology", "Drainage basin", "Fluvial processes",
    "Sediment transport", "Riparian zone", "Geomorphology",
    // Pacific Northwest Ecology & Botany
    "Sitka spruce", "Douglas fir", "Red alder", "Western redcedar", "Sword fern", "Nurse log",
    "Old-growth forest", "Temperate rainforest", "Pacific Northwest", "Forest ecology",
    "Soil ecology", "Mycorrhiza", "Evolution", "Natural selection",
    // Mathematics, Logic & CS
    "Number theory", "Modular arithmetic", "Euclidean algorithm", "Linear algebra",
    "Lattice (group)", "E8 lattice", "Graph theory", "Information theory",
    "Algorithmic information theory", "Kolmogorov complexity", "Minimum description length",
    "Monte Carlo tree search", "Alpha–beta pruning", "State-space representation",
    "Formal verification", "Proof assistant", "Type theory", "Lambda calculus",
    "Automatic differentiation", "Fixed-point arithmetic", "Euclid's Elements",
    "Bayesian inference", "Decision theory", "Value of information", "Causal inference",
    // Philosophy, Ethics & History of Science
    "Philosophy", "Epistemology", "Ethics", "Virtue ethics", "Deontology", "Consequentialism",
    "Socratic method", "Scientific method", "Causality", "Empiricism", "Rationalism",
    "Philosophy of science", "Philosophy of mind", "Embodied cognition", "Markov blanket",
    "History of science", "Aristotle", "Plato", "Baruch Spinoza", "David Hume",
    "Immanuel Kant", "John Stuart Mill", "René Descartes", "John Locke",
    // Linguistics & Chess Theory
    "Linguistics", "Morphology (linguistics)", "Semantics", "Pragmatics", "Syntax",
    "Language acquisition", "Chess", "Rules of chess", "Chess strategy", "Chess tactics",
    "Chess endgame", "Chess opening", "Algebraic notation (chess)", "History of chess",
    "José Raúl Capablanca", "Emanuel Lasker", "Paul Morphy", "Wilhelm Steinitz",
];

// Stage 3: Full Project Gutenberg Public-Domain Classics + Classical Chess Works (All HTTP 200 verified!)
struct GutenbergWorkSpec {
    id: u32,
    title: &'static str,
    zone: u8,
}

const STAGE3_GUTENBERG_WORKS: &[GutenbergWorkSpec] = &[
    // Plato & Classical Greek Philosophy (Zone 10)
    GutenbergWorkSpec { id: 1497, title: "Plato: The Republic", zone: 10 },
    GutenbergWorkSpec { id: 1656, title: "Plato: Apology", zone: 10 },
    GutenbergWorkSpec { id: 1643, title: "Plato: Meno", zone: 10 },
    GutenbergWorkSpec { id: 1658, title: "Plato: Phaedo", zone: 10 },
    GutenbergWorkSpec { id: 1600, title: "Plato: Symposium", zone: 10 },
    GutenbergWorkSpec { id: 2680, title: "Marcus Aurelius: Meditations", zone: 10 },
    // Aristotle, Descartes, Bacon & Spinoza (Zone 11)
    GutenbergWorkSpec { id: 8438, title: "Aristotle: Nicomachean Ethics", zone: 11 },
    GutenbergWorkSpec { id: 6762, title: "Aristotle: Politics", zone: 11 },
    GutenbergWorkSpec { id: 1974, title: "Aristotle: Poetics", zone: 11 },
    GutenbergWorkSpec { id: 2412, title: "Aristotle: Categories", zone: 11 },
    GutenbergWorkSpec { id: 59, title: "Rene Descartes: Discourse on the Method", zone: 11 },
    GutenbergWorkSpec { id: 45988, title: "Francis Bacon: Novum Organum", zone: 11 },
    GutenbergWorkSpec { id: 3800, title: "Baruch Spinoza: Ethics", zone: 11 },
    // Locke, Hume, Kant, Mill, Russell, James & Civic Classics (Zone 12)
    GutenbergWorkSpec { id: 7370, title: "John Locke: Second Treatise of Government", zone: 12 },
    GutenbergWorkSpec { id: 10615, title: "John Locke: An Essay Concerning Human Understanding Vol 1", zone: 12 },
    GutenbergWorkSpec { id: 10616, title: "John Locke: An Essay Concerning Human Understanding Vol 2", zone: 12 },
    GutenbergWorkSpec { id: 9662, title: "David Hume: An Enquiry Concerning Human Understanding", zone: 12 },
    GutenbergWorkSpec { id: 4705, title: "David Hume: A Treatise of Human Nature", zone: 12 },
    GutenbergWorkSpec { id: 4280, title: "Immanuel Kant: Critique of Pure Reason", zone: 12 },
    GutenbergWorkSpec { id: 5682, title: "Immanuel Kant: Fundamental Principles of the Metaphysic of Morals", zone: 12 },
    GutenbergWorkSpec { id: 34901, title: "John Stuart Mill: On Liberty", zone: 12 },
    GutenbergWorkSpec { id: 11224, title: "John Stuart Mill: Utilitarianism", zone: 12 },
    GutenbergWorkSpec { id: 27942, title: "John Stuart Mill: A System of Logic", zone: 12 },
    GutenbergWorkSpec { id: 5827, title: "Bertrand Russell: The Problems of Philosophy", zone: 12 },
    GutenbergWorkSpec { id: 5116, title: "William James: Pragmatism", zone: 12 },
    GutenbergWorkSpec { id: 1404, title: "Hamilton, Madison, and Jay: The Federalist Papers", zone: 12 },
    GutenbergWorkSpec { id: 3300, title: "Adam Smith: The Wealth of Nations", zone: 12 },
    // Newton, Darwin & Deductive/Storytelling Classics (Zone 13)
    GutenbergWorkSpec { id: 28233, title: "Isaac Newton: Principia Mathematica", zone: 13 },
    GutenbergWorkSpec { id: 33504, title: "Isaac Newton: Opticks", zone: 13 },
    GutenbergWorkSpec { id: 1228, title: "Charles Darwin: On the Origin of Species", zone: 13 },
    GutenbergWorkSpec { id: 944, title: "Charles Darwin: The Voyage of the Beagle", zone: 13 },
    GutenbergWorkSpec { id: 2300, title: "Charles Darwin: The Descent of Man", zone: 13 },
    GutenbergWorkSpec { id: 11339, title: "Aesop: Aesop's Fables", zone: 13 },
    GutenbergWorkSpec { id: 1661, title: "Arthur Conan Doyle: The Adventures of Sherlock Holmes", zone: 13 },
    // Classical Chess Rulebooks, Strategy & Annotated Master Games (Zone 14)
    GutenbergWorkSpec { id: 33870, title: "Jose Raul Capablanca: Chess Fundamentals", zone: 14 },
    GutenbergWorkSpec { id: 33871, title: "Emanuel Lasker: Common Sense in Chess", zone: 14 },
    GutenbergWorkSpec { id: 5614, title: "Edward Lasker: Chess Strategy", zone: 14 },
    GutenbergWorkSpec { id: 16377, title: "Howard Staunton: The Chess-Player's Handbook", zone: 14 },
    GutenbergWorkSpec { id: 32125, title: "Paul Morphy: Morphy's Games of Chess", zone: 14 },
];

// Stage 2: PLOS Open-Access CC-BY 4.0 Science Queries (explicit CC-BY 4.0 peer-reviewed science!)
const STAGE2_PLOS_QUERIES: &[(&str, &str)] = &[
    ("watershed_ecology", "title:watershed+AND+doc_type:full"),
    ("river_optics", "title:river+AND+title:hydrology+AND+doc_type:full"),
    ("acoustics_physics", "title:acoustics+AND+doc_type:full"),
    ("information_entropy", "title:entropy+AND+title:information+AND+doc_type:full"),
    ("causal_inference", "title:causal+AND+title:inference+AND+doc_type:full"),
    ("language_morphology", "title:morphology+AND+title:language+AND+doc_type:full"),
    ("chess_cognition", "title:chess+AND+doc_type:full"),
    ("forest_canopy", "title:forest+AND+title:canopy+AND+doc_type:full"),
    ("light_refraction", "title:optics+AND+title:refraction+AND+doc_type:full"),
    ("evolution_adaptation", "title:evolution+AND+title:adaptation+AND+doc_type:full"),
    ("memory_sleep", "title:memory+AND+title:consolidation+AND+doc_type:full"),
    ("bayesian_decision", "title:bayesian+AND+title:decision+AND+doc_type:full"),
    ("network_graph", "title:graph+AND+title:algorithm+AND+doc_type:full"),
    ("game_cooperation", "title:cooperation+AND+title:commons+AND+doc_type:full"),
    ("sediment_erosion", "title:sediment+AND+title:erosion+AND+doc_type:full"),
];

// Stage 3: arXiv Open Science/CS/Math Queries (explicitly attributed science/CS/math abstracts)
const STAGE3_ARXIV_QUERIES: &[(&str, &str)] = &[
    ("cs_ai_reasoning", "cat:cs.AI+AND+ti:reasoning"),
    ("cs_cl_morphology", "cat:cs.CL+AND+ti:morphology"),
    ("cs_lo_verification", "cat:cs.LO+AND+ti:verification"),
    ("math_nt_integer", "cat:math.NT+AND+ti:integer"),
    ("physics_optics", "cat:physics.optics+AND+ti:refraction"),
    ("cs_gt_chess", "cat:cs.GT+AND+ti:chess"),
    ("cs_lg_sparsity", "cat:cs.LG+AND+ti:sparse"),
    ("cs_lg_continual", "cat:cs.LG+AND+ti:continual"),
    ("cs_ai_planning", "cat:cs.AI+AND+ti:planning"),
    ("cs_cl_grounding", "cat:cs.CL+AND+ti:grounding"),
    ("math_co_lattice", "cat:math.CO+AND+ti:lattice"),
    ("physics_flu_dyn", "cat:physics.flu-dyn+AND+ti:river"),
    ("stat_ml_bayesian", "cat:stat.ML+AND+ti:causal"),
    ("cs_it_compression", "cat:cs.IT+AND+ti:compression"),
];

fn url_encode_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push_str("%20");
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn curl_fetch_cached(url: &str, cache_file: &Path) -> Result<String, String> {
    if cache_file.exists() {
        return fs::read_to_string(cache_file)
            .map_err(|e| format!("read cache {}: {e}", cache_file.display()));
    }
    if let Some(parent) = cache_file.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let tmp = cache_file.with_extension("tmp");
    let out = Command::new("curl")
        .args([
            "-fsSL",
            "-A",
            USER_AGENT,
            "--retry",
            "2",
            "--retry-delay",
            "1",
            "--max-time",
            "30",
            "-o",
            tmp.to_str().unwrap_or(""),
            url,
        ])
        .output()
        .map_err(|e| format!("spawn curl: {e}"))?;
    if !out.status.success() {
        let _ = fs::remove_file(&tmp);
        return Err(format!(
            "curl failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    fs::rename(&tmp, cache_file).map_err(|e| format!("rename cache: {e}"))?;
    let bytes = fs::read(cache_file).map_err(|e| format!("read fetched bytes: {e}"))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Pure-Rust JSON string unescaper (handles `\"`, `\\`, `\n`, `\r`, `\t`, `\uXXXX` + UTF-16 surrogates).
fn parse_json_string_at(s: &str, quote_start: usize) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
    if quote_start >= bytes.len() || bytes[quote_start] != b'"' {
        return None;
    }
    let mut i = quote_start + 1;
    let mut out = String::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            return Some((out, i + 1));
        }
        if b == b'\\' {
            i += 1;
            if i >= bytes.len() {
                return None;
            }
            match bytes[i] {
                b'"' => { out.push('"'); i += 1; }
                b'\\' => { out.push('\\'); i += 1; }
                b'/' => { out.push('/'); i += 1; }
                b'b' => { out.push('\u{0008}'); i += 1; }
                b'f' => { out.push('\u{000C}'); i += 1; }
                b'n' => { out.push('\n'); i += 1; }
                b'r' => { out.push('\r'); i += 1; }
                b't' => { out.push('\t'); i += 1; }
                b'u' => {
                    if i + 5 > bytes.len() {
                        return None;
                    }
                    let hex = std::str::from_utf8(&bytes[i + 1..i + 5]).ok()?;
                    let code = u16::from_str_radix(hex, 16).ok()?;
                    i += 5;
                    if (0xD800..=0xDBFF).contains(&code)
                        && i + 6 <= bytes.len()
                        && bytes[i] == b'\\'
                        && bytes[i + 1] == b'u'
                    {
                        let hex2 = std::str::from_utf8(&bytes[i + 2..i + 6]).ok()?;
                        if let Ok(low) = u16::from_str_radix(hex2, 16) {
                            if (0xDC00..=0xDFFF).contains(&low) {
                                let cp = 0x10000
                                    + ((u32::from(code) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                if let Some(ch) = char::from_u32(cp) {
                                    out.push(ch);
                                }
                                i += 6;
                                continue;
                            }
                        }
                    }
                    if let Some(ch) = char::from_u32(u32::from(code)) {
                        out.push(ch);
                    }
                }
                other => {
                    out.push(other as char);
                    i += 1;
                }
            }
        } else {
            let ch = s[i..].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}

/// Extract all `(title, extract)` pairs from a MediaWiki `action=query&prop=extracts&explaintext=1&format=json` response.
fn parse_mediawiki_extracts(json: &str) -> Vec<(String, String)> {
    let mut results = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = json[cursor..].find("\"title\":") {
        let pos = cursor + rel + "\"title\":".len();
        let ws = json[pos..].find('"').map(|o| pos + o);
        let Some(q_start) = ws else { break };
        let Some((title, after_title)) = parse_json_string_at(json, q_start) else {
            cursor = pos;
            continue;
        };
        cursor = after_title;
        // Find `"extract":` before the next `"title":` or end of page object
        let next_title = json[cursor..].find("\"title\":").map(|o| cursor + o).unwrap_or(json.len());
        if let Some(ex_rel) = json[cursor..next_title].find("\"extract\":") {
            let ex_pos = cursor + ex_rel + "\"extract\":".len();
            if let Some(eq_rel) = json[ex_pos..next_title].find('"') {
                if let Some((extract, after_ex)) = parse_json_string_at(json, ex_pos + eq_rel) {
                    if !extract.trim().is_empty() {
                        results.push((title, extract));
                    }
                    cursor = after_ex;
                }
            }
        }
    }
    results
}

/// Keep strictly the `== English ==` section of a Wiktionary extract and strip IPA/pronunciation noise.
fn extract_wiktionary_english(raw: &str) -> String {
    let start = raw
        .find("== English ==")
        .or_else(|| raw.find("==English=="))
        .unwrap_or(0);
    let slice = &raw[start..];
    let mut end = slice.len();
    for (line_start, line) in slice.match_indices("\n== ") {
        if line_start > 0 && !slice[line_start..].starts_with("\n== English ==") {
            let _ = line;
            end = line_start;
            break;
        }
    }
    let eng = &slice[..end];
    let mut out = Vec::new();
    let mut skip_section = false;
    for line in eng.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("===") {
            skip_section = trimmed.contains("Pronunciation")
                || trimmed.contains("Translations")
                || trimmed.contains("References")
                || trimmed.contains("Further reading")
                || trimmed.contains("Anagrams")
                || trimmed.contains("External links");
            if !skip_section {
                out.push(trimmed.trim_matches('=').trim().to_string());
            }
            continue;
        }
        if skip_section || trimmed.is_empty() || trimmed.starts_with("==") {
            continue;
        }
        out.push(trimmed.to_string());
    }
    out.join("\n\n")
}

/// Strip MediaWiki trailing boilerplate sections (`== References ==`, `== External links ==`, etc.).
fn clean_mediawiki_extract(raw: &str) -> String {
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed == "== References =="
            || trimmed == "== External links =="
            || trimmed == "== See also =="
            || trimmed == "== Further reading =="
            || trimmed == "== Notes =="
            || trimmed == "== Related pages =="
            || trimmed == "== Other websites =="
        {
            break;
        }
        if trimmed.starts_with("==") && trimmed.ends_with("==") {
            let heading = trimmed.trim_matches('=').trim();
            if !heading.is_empty() {
                out.push(format!("\n{heading}:"));
            }
            continue;
        }
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
    out.join("\n\n")
}

/// Extract PLOS CC-BY 4.0 `(title, abstract)` docs from `api.plos.org` JSON.
fn parse_plos_docs(json: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = json[cursor..].find("\"title_display\":") {
        let pos = cursor + rel + "\"title_display\":".len();
        let Some(q) = json[pos..].find('"') else { break };
        let Some((title, after_t)) = parse_json_string_at(json, pos + q) else {
            cursor = pos;
            continue;
        };
        cursor = after_t;
        let next_t = json[cursor..]
            .find("\"title_display\":")
            .map(|o| cursor + o)
            .unwrap_or(json.len());
        if let Some(ab_rel) = json[cursor..next_t].find("\"abstract\":") {
            let ab_pos = cursor + ab_rel + "\"abstract\":".len();
            if let Some(aq) = json[ab_pos..next_t].find('"') {
                if let Some((abs_txt, after_ab)) = parse_json_string_at(json, ab_pos + aq) {
                    if abs_txt.len() >= 80 {
                        out.push((title, abs_txt));
                    }
                    cursor = after_ab;
                }
            }
        }
    }
    out
}

/// Extract `<entry>` `(title, summary)` pairs from arXiv Atom XML.
fn parse_arxiv_entries(xml: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = xml[cursor..].find("<entry>") {
        let e_start = cursor + rel + "<entry>".len();
        let Some(end_rel) = xml[e_start..].find("</entry>") else { break };
        let entry = &xml[e_start..e_start + end_rel];
        cursor = e_start + end_rel + "</entry>".len();

        let title = extract_xml_tag(entry, "title").unwrap_or_default();
        let summary = extract_xml_tag(entry, "summary").unwrap_or_default();
        let clean_t = title.split_whitespace().collect::<Vec<_>>().join(" ");
        let clean_s = summary.split_whitespace().collect::<Vec<_>>().join(" ");
        if clean_t.len() >= 10 && clean_s.len() >= 100 {
            out.push((clean_t, clean_s));
        }
    }
    out
}

fn extract_xml_tag(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let start = xml.find(&open)?;
    let gt = xml[start..].find('>')?;
    let body_start = start + gt + 1;
    let end = xml[body_start..].find(&close)?;
    Some(xml[body_start..body_start + end].to_string())
}

fn sanitize_cache_key(s: &str) -> String {
    s.bytes()
        .map(|b| if b.is_ascii_alphanumeric() { (b as char).to_ascii_lowercase() } else { '_' })
        .collect()
}

fn fetch_wiki_batch(
    host: &str,
    titles: &[&str],
    cache_dir: &Path,
    tag: &str,
    is_wiktionary: bool,
) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    // MediaWiki `prop=extracts` caps full-article extracts at `exlimit=1` per request,
    // so fetch 1 title per request with per-title caching to capture 100% of titles cleanly.
    for (idx, &raw_title) in titles.iter().enumerate() {
        let encoded = url_encode_component(raw_title);
        let url = format!(
            "https://{host}/w/api.php?action=query&titles={encoded}&prop=extracts&explaintext=1&redirects=1&format=json"
        );
        let key = sanitize_cache_key(raw_title);
        let cache_file = cache_dir.join(format!("{tag}_{idx:03}_{key}.json"));
        match curl_fetch_cached(&url, &cache_file) {
            Ok(json) => {
                for (title, raw_extract) in parse_mediawiki_extracts(&json) {
                    let cleaned = if is_wiktionary {
                        extract_wiktionary_english(&raw_extract)
                    } else {
                        clean_mediawiki_extract(&raw_extract)
                    };
                    if cleaned.len() >= 80 {
                        let page_url = format!(
                            "https://{host}/wiki/{}",
                            url_encode_component(&title.replace(' ', "_"))
                        );
                        out.push((title, cleaned, page_url));
                    }
                }
            }
            Err(err) => {
                eprintln!("[build_open_corpus] warn: {tag} '{raw_title}' skipped: {err}");
            }
        }
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut out_dir = PathBuf::from(".wrela-corpus");
    let mut cache_dir: Option<PathBuf> = None;
    let mut offline_only = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--cache" if i + 1 < args.len() => {
                cache_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--offline" => {
                offline_only = true;
                i += 1;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }
    let cache_dir = cache_dir.unwrap_or_else(|| env::temp_dir().join("wrela_open_corpus_cache"));

    // Start with the built-in offline license-clean starter corpus (includes Physical 3D Chess Rulebook
    // & sealed Zone 15 held-out evaluation codex!)
    let starter = starter_curriculum_corpus();
    let mut seen_para_hashes: HashSet<[u8; 32]> = HashSet::new();
    let mut dropped_dup_paras = 0usize;
    let mut rejected_safety = 0usize;

    let mut volumes: Vec<CurriculumSourceVolume> = Vec::new();
    let mut sealed_zone15: Vec<CurriculumSourceVolume> = Vec::new();

    for item in starter {
        if item.volume.address.zone == SEALED_EVAL_ZONE {
            sealed_zone15.push(item);
        } else {
            for p in &item.volume.pages {
                let _ = deduplicate_paragraphs(p, &mut seen_para_hashes, 12);
            }
            volumes.push(item);
        }
    }

    let mut next_vol_id: u32 = 100;
    let mut zone_slot_cursor: [u32; 16] = [16; 16];

    let mut admit_text = |title: &str,
                          license: CopyrightLicense,
                          stage: CurriculumStage,
                          zone: u8,
                          rep_full: bool,
                          collection: &str,
                          url: &str,
                          raw_text: &str,
                          volumes: &mut Vec<CurriculumSourceVolume>,
                          seen: &mut HashSet<[u8; 32]>,
                          dropped_dups: &mut usize,
                          rejected_cnt: &mut usize| {
        let (deduped, dropped) = deduplicate_paragraphs(raw_text, seen, 36);
        *dropped_dups += dropped;
        if deduped.len() < 120 {
            return;
        }
        let parts = split_text_into_curriculum_volumes(
            next_vol_id,
            title,
            license,
            stage,
            zone,
            zone_slot_cursor[zone as usize],
            rep_full,
            collection,
            url,
            &deduped,
            2048,
            180 * 1024,
        );
        let mut admitted = Vec::new();
        for part in parts {
            match verify_curriculum_entry_safety(&part) {
                Ok(_) => admitted.push(part),
                Err(err) => {
                    *rejected_cnt += 1;
                    eprintln!("[build_open_corpus] fail-closed rejected '{}': {err}", part.volume.title);
                }
            }
        }
        if !admitted.is_empty() {
            next_vol_id += admitted.len() as u32;
            zone_slot_cursor[zone as usize] += admitted.len() as u32;
            volumes.extend(admitted);
        }
    };

    if !offline_only {
        eprintln!("[build_open_corpus] Fetching Stage 1 Wiktionary (CC-BY-SA-4.0) & Simple Wiki primers...");
        let wikt_items = fetch_wiki_batch(
            "en.wiktionary.org",
            STAGE1_WIKTIONARY_WORDS,
            &cache_dir,
            "s1_wiktionary",
            true,
        );
        // Bundle Wiktionary entries cleanly into compact lexical volumes (~15 words/volume)
        for (grp_i, grp) in wikt_items.chunks(15).enumerate() {
            let mut combined = String::new();
            for (word, def, _) in grp {
                combined.push_str(&format!("Word: {word}\n{def}\n\n"));
            }
            let title = format!("Wiktionary English Core Lexicon Pack {}", grp_i + 1);
            admit_text(
                &title,
                CopyrightLicense::CcBySa,
                CurriculumStage::Stage1PrimersLexicon,
                1,
                false,
                "Wiktionary-CC-BY-SA",
                "https://en.wiktionary.org/wiki/Wiktionary:Text_of_Creative_Commons_Attribution-ShareAlike_4.0_International_License",
                &combined,
                &mut volumes,
                &mut seen_para_hashes,
                &mut dropped_dup_paras,
                &mut rejected_safety,
            );
        }

        for (title, body, url) in fetch_wiki_batch(
            "simple.wikipedia.org",
            STAGE1_SIMPLE_WIKI,
            &cache_dir,
            "s1_simplewiki",
            false,
        ) {
            admit_text(
                &format!("Simple Wikipedia Primer: {title}"),
                CopyrightLicense::CcBySa,
                CurriculumStage::Stage1PrimersLexicon,
                2,
                false,
                "SimpleWikipedia-CC-BY-SA",
                &url,
                &body,
                &mut volumes,
                &mut seen_para_hashes,
                &mut dropped_dup_paras,
                &mut rejected_safety,
            );
        }

        eprintln!("[build_open_corpus] Fetching Stage 2 Simple English Wikipedia, Wikibooks (CC-BY-SA-4.0) & PLOS CC-BY-4.0 science...");
        for (idx, (title, body, url)) in fetch_wiki_batch(
            "simple.wikipedia.org",
            STAGE2_SIMPLE_WIKI,
            &cache_dir,
            "s2_simplewiki",
            false,
        )
        .into_iter()
        .enumerate()
        {
            let zone = 4 + (idx % 3) as u8; // zones 4..=6
            admit_text(
                &format!("Simple Wikipedia: {title}"),
                CopyrightLicense::CcBySa,
                CurriculumStage::Stage2SimpleWikiOpenTextbooks,
                zone,
                false,
                "SimpleWikipedia-CC-BY-SA",
                &url,
                &body,
                &mut volumes,
                &mut seen_para_hashes,
                &mut dropped_dup_paras,
                &mut rejected_safety,
            );
        }

        for (title, body, url) in fetch_wiki_batch(
            "en.wikibooks.org",
            STAGE2_WIKIBOOKS,
            &cache_dir,
            "s2_wikibooks",
            false,
        ) {
            admit_text(
                &format!("Wikibooks Open Textbook: {title}"),
                CopyrightLicense::CcBySa,
                CurriculumStage::Stage2SimpleWikiOpenTextbooks,
                7,
                false,
                "Wikibooks-CC-BY-SA",
                &url,
                &body,
                &mut volumes,
                &mut seen_para_hashes,
                &mut dropped_dup_paras,
                &mut rejected_safety,
            );
        }

        for &(tag, query) in STAGE2_PLOS_QUERIES {
            let url = format!(
                "https://api.plos.org/search?q={query}&fl=id,title_display,abstract&rows=40&wt=json"
            );
            let cache_file = cache_dir.join(format!("s2_plos_{tag}.json"));
            match curl_fetch_cached(&url, &cache_file) {
                Ok(json) => {
                    let docs = parse_plos_docs(&json);
                    let mut combined = String::new();
                    for (t, ab) in &docs {
                        combined.push_str(&format!("{t}\n\n{ab}\n\n"));
                    }
                    if !combined.is_empty() {
                        admit_text(
                            &format!("PLOS Open Science CC-BY Compendium: {tag}"),
                            CopyrightLicense::CcBy,
                            CurriculumStage::Stage2SimpleWikiOpenTextbooks,
                            7,
                            false,
                            "PLOS-CC-BY-4.0",
                            "https://journals.plos.org/plosone/s/licenses-and-copyright",
                            &combined,
                            &mut volumes,
                            &mut seen_para_hashes,
                            &mut dropped_dup_paras,
                            &mut rejected_safety,
                        );
                    }
                }
                Err(err) => {
                    eprintln!("[build_open_corpus] warn: PLOS {tag} skipped: {err}");
                }
            }
        }

        eprintln!("[build_open_corpus] Fetching Stage 3 English Wikipedia (CC-BY-SA-4.0)...");
        for (idx, (title, body, url)) in fetch_wiki_batch(
            "en.wikipedia.org",
            STAGE3_EN_WIKI,
            &cache_dir,
            "s3_enwiki",
            false,
        )
        .into_iter()
        .enumerate()
        {
            let zone = 8 + (idx % 2) as u8; // zones 8..=9
            admit_text(
                &format!("English Wikipedia: {title}"),
                CopyrightLicense::CcBySa,
                CurriculumStage::Stage3FullKnowledgeClassics,
                zone,
                false,
                "EnglishWikipedia-CC-BY-SA",
                &url,
                &body,
                &mut volumes,
                &mut seen_para_hashes,
                &mut dropped_dup_paras,
                &mut rejected_safety,
            );
        }

        eprintln!("[build_open_corpus] Fetching Stage 3 arXiv Open Science/CS/Math abstracts...");
        for &(tag, query) in STAGE3_ARXIV_QUERIES {
            let url = format!(
                "https://export.arxiv.org/api/query?search_query={query}&start=0&max_results=35"
            );
            let cache_file = cache_dir.join(format!("s3_arxiv_{tag}.xml"));
            match curl_fetch_cached(&url, &cache_file) {
                Ok(xml) => {
                    let entries = parse_arxiv_entries(&xml);
                    let mut combined = String::new();
                    for (t, s) in &entries {
                        combined.push_str(&format!("{t}\n\n{s}\n\n"));
                    }
                    if !combined.is_empty() {
                        admit_text(
                            &format!("arXiv Open Science Abstracts: {tag}"),
                            CopyrightLicense::CcBy,
                            CurriculumStage::Stage3FullKnowledgeClassics,
                            9,
                            false,
                            "arXiv-Open-Abstracts-CC-BY",
                            "https://info.arxiv.org/help/api/tou.html",
                            &combined,
                            &mut volumes,
                            &mut seen_para_hashes,
                            &mut dropped_dup_paras,
                            &mut rejected_safety,
                        );
                    }
                }
                Err(err) => {
                    eprintln!("[build_open_corpus] warn: arXiv {tag} skipped: {err}");
                }
            }
        }

        eprintln!("[build_open_corpus] Fetching Stage 3 Full Project Gutenberg Classics & Classical Chess Works...");
        for work in STAGE3_GUTENBERG_WORKS {
            let url = format!("https://www.gutenberg.org/cache/epub/{}/pg{}.txt", work.id, work.id);
            let cache_file = cache_dir.join(format!("s3_pg{}.txt", work.id));
            match curl_fetch_cached(&url, &cache_file) {
                Ok(raw) => {
                    let stripped = strip_gutenberg_boilerplate(&raw);
                    admit_text(
                        work.title,
                        CopyrightLicense::PublicDomainGutenberg,
                        CurriculumStage::Stage3FullKnowledgeClassics,
                        work.zone,
                        true,
                        "ProjectGutenberg",
                        &format!("https://www.gutenberg.org/ebooks/{}", work.id),
                        &stripped,
                        &mut volumes,
                        &mut seen_para_hashes,
                        &mut dropped_dup_paras,
                        &mut rejected_safety,
                    );
                }
                Err(err) => {
                    eprintln!("[build_open_corpus] warn: pg{} ({}) skipped: {err}", work.id, work.title);
                }
            }
        }
    }

    // Append sealed Zone 15 volumes strictly last (guaranteed disjoint under E4 audit!)
    volumes.extend(sealed_zone15);

    // Clean destination directory before packing fresh slabs & manifests
    let slab_dir = out_dir.join("cold_slabs");
    let stages_dir = out_dir.join("stages");
    let _ = fs::remove_dir_all(&slab_dir);
    let _ = fs::remove_dir_all(&stages_dir);
    fs::create_dir_all(&out_dir).expect("create out_dir");

    eprintln!(
        "[build_open_corpus] Packing {} volumes (dropped_dup_paras={dropped_dup_paras}, rejected_safety={rejected_safety}) with full E4 Zone-15 audit...",
        volumes.len()
    );
    let (catalog, manifest) = {
        let mut store = NvmeSlabStore::open(&slab_dir).expect("open NvmeSlabStore");
        pack_curriculum_to_cold_bank(&volumes, &mut store, FLASH_SLAB_MAX_BYTES)
            .expect("pack_curriculum_to_cold_bank failed (license/E4/SHA256 gate)")
    };

    let cat_path = out_dir.join("gutenberg_catalog.wcat");
    let man_bin_path = out_dir.join("curriculum_manifest.wcur");
    let man_json_path = out_dir.join("curriculum_manifest.json");
    catalog.persist_atomic(&cat_path).expect("persist catalog");
    manifest.persist_atomic(&man_bin_path).expect("persist manifest bin");
    fs::write(&man_json_path, manifest.to_audit_json()).expect("write manifest json");

    // Cold reload verification + strictly-open staged UTF-8 stream export!
    let reloaded_cat = GutenbergCatalog::load(&cat_path).expect("reload catalog");
    let reloaded_man = CurriculumManifest::load(&man_bin_path).expect("reload manifest");
    assert_eq!(reloaded_cat, catalog);
    assert_eq!(reloaded_man, manifest);

    let store = NvmeSlabStore::open(&slab_dir).expect("reopen NvmeSlabStore");
    let stage_rep = export_staged_open_corpus_streams(&reloaded_cat, &reloaded_man, &store, &stages_dir)
        .expect("export staged streams");

    // Self-verify Zone 15 fails closed AND open stream contains zero Zone 15 or ARC-AGI-3 text!
    let mut pager = LibraryPager::new(reloaded_cat.clone(), LibraryAccessPolicy::default())
        .expect("init LibraryPager");
    let chess_p0 = pager.read_page(2, 0, &store).expect("read Chess Rulebook vol 2");
    assert!(chess_p0.contains("sixty four alternating squares"));
    let z15_err = pager.read_page(1500, 0, &store).unwrap_err();
    assert!(matches!(
        z15_err,
        GutenbergError::SealedZoneDenied { volume_id: 1500, zone: 15 }
    ));

    let all_open_bytes = fs::read(stages_dir.join("all_open_corpus.txt")).expect("read all_open");
    let all_open_lower = String::from_utf8_lossy(&all_open_bytes).to_ascii_lowercase();
    assert!(!all_open_lower.contains("quartzite pendulum oscillation"));
    assert!(!all_open_lower.contains("arc-agi-3"));
    assert!(!all_open_lower.contains("arc_agi_3"));
    assert!(!all_open_lower.contains("arcprize"));

    // Per-license volume breakdown
    let mut lic_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for e in &manifest.entries {
        *lic_counts.entry(e.license.spdx_id()).or_insert(0) += 1;
    }
    let lic_json = lic_counts
        .iter()
        .map(|(k, v)| format!("    \"{k}\": {v}"))
        .collect::<Vec<_>>()
        .join(",\n");

    let cat_sha = sha256_hex(&fs::read(&cat_path).unwrap());
    let man_sha = sha256_hex(&fs::read(&man_bin_path).unwrap());
    let man_json_sha = sha256_hex(&fs::read(&man_json_path).unwrap());

    let report_json = format!(
        "{{\n  \"offline_only\": {offline_only},\n  \"total_volumes\": {},\n  \"total_slabs\": {},\n  \"dropped_duplicate_paragraphs\": {dropped_dup_paras},\n  \"rejected_safety_entries\": {rejected_safety},\n  \"e4_receipt\": {{\n    \"open_volume_count\": {},\n    \"zone15_volume_count\": {},\n    \"open_windows_indexed\": {},\n    \"zone15_windows_checked\": {},\n    \"intersecting_windows\": {}\n  }},\n  \"stages\": {{\n    \"stage1_volumes\": {},\n    \"stage1_bytes\": {},\n    \"stage1_sha256\": \"{}\",\n    \"stage2_volumes\": {},\n    \"stage2_bytes\": {},\n    \"stage2_sha256\": \"{}\",\n    \"stage3_volumes\": {},\n    \"stage3_bytes\": {},\n    \"stage3_sha256\": \"{}\",\n    \"total_open_bytes\": {},\n    \"all_open_sha256\": \"{}\"\n  }},\n  \"licenses\": {{\n{lic_json}\n  }},\n  \"artifact_sha256\": {{\n    \"gutenberg_catalog.wcat\": \"{cat_sha}\",\n    \"curriculum_manifest.wcur\": \"{man_sha}\",\n    \"curriculum_manifest.json\": \"{man_json_sha}\",\n    \"manifest_internal_sha256\": \"{}\"\n  }}\n}}\n",
        catalog.volume_count(),
        catalog.total_slabs,
        manifest.e4_receipt.open_volume_count,
        manifest.e4_receipt.zone15_volume_count,
        manifest.e4_receipt.open_windows_indexed,
        manifest.e4_receipt.zone15_windows_checked,
        manifest.e4_receipt.intersecting_windows,
        stage_rep.stage1_volumes,
        stage_rep.stage1_bytes,
        stage_rep.stage1_sha256,
        stage_rep.stage2_volumes,
        stage_rep.stage2_bytes,
        stage_rep.stage2_sha256,
        stage_rep.stage3_volumes,
        stage_rep.stage3_bytes,
        stage_rep.stage3_sha256,
        stage_rep.total_open_bytes,
        stage_rep.all_open_sha256,
        manifest.manifest_sha256
    );
    fs::write(out_dir.join("corpus_report.json"), &report_json).expect("write corpus_report.json");
    println!("{report_json}");
}
