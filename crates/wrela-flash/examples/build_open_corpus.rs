//! Wave 2.2 M20 + Wave 4 M25: High-Signal License-Verified Open-Corpus Builder (`250-500 MB`)
//! & Cold-Bank 3D Library Packer.
//!
//! Fetches genuine modern + classic open-license texts (`CC-BY-SA-4.0`, `CC-BY-4.0`,
//! `CC0-1.0`, `MIT-WordNet`, `Public-Domain-Gutenberg`) strictly outside git:
//! - Stage 1 (`Zones 0..=3`, ~45-60 MB): Clean Simple English Wikipedia (`simplewiki` bulk dump,
//!   ruthlessly stripped of markup/tables/stubs `< 1500 B`), Wiktionary core lexicon, Socratic
//!   primers, and the physical 3D Chess Rulebook.
//! - Stage 2 (`Zones 4..=7`, ~150-220 MB): English Wikipedia Featured & Vital Articles (batched
//!   `prop=revisions` 50 articles/request), Wikibooks open textbooks (`enwikibooks` bulk dump),
//!   PLOS CC-BY-4.0 peer-reviewed science, and arXiv CC-BY open science/math/CS.
//! - Stage 3 (`Zones 8..=14`, ~90-130 MB): ~105 curated high-craft Philosophy, Science, Chess,
//!   and Literature Public-Domain classics aggressively stripped of Gutenberg legal headers/footers.
//! - Held-Out Validation (`stages/heldout_val_modern.txt`, ~1.5-2.0 MB): Disjoint modern English
//!   prose programmatically verified to share ZERO 24-byte n-grams with ALL open shelves `Zones 0..14`.
//! - Sealed Zone 15 (`Zone 15`): 100% hermetically excluded (`intersecting_windows == 0`).
//!
//! Usage:
//!   cargo run --release --locked -p wrela-flash --example build_open_corpus -- \
//!     --out "$HOME/wrela-corpus-v2" --cache "$HOME/wrela-corpus-raw-cache" --cleanup-raw

use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use wrela_flash::gutenberg_pack::{
    clean_wikitext_to_prose, deduplicate_paragraphs, export_staged_open_corpus_streams,
    filter_and_verify_zero_ngram_overlap, is_high_signal_prose, pack_curriculum_to_cold_bank,
    sha256_file_hex, split_text_into_curriculum_volumes, starter_curriculum_corpus,
    strip_gutenberg_boilerplate, verify_curriculum_entry_safety, CopyrightLicense,
    CurriculumManifest, CurriculumSourceVolume, CurriculumStage, GutenbergCatalog,
    GutenbergError, LibraryAccessPolicy, LibraryPager, SEALED_EVAL_ZONE,
};
use wrela_flash::{FLASH_SLAB_MAX_BYTES, NvmeSlabStore};

const USER_AGENT: &str = "WrelaOpenCorpus/2.0 (https://github.com/rywible/wrela-next-next)";
const SIMPLEWIKI_DUMP_URL: &str =
    "https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2";
const ENWIKIBOOKS_DUMP_URL: &str =
    "https://dumps.wikimedia.org/enwikibooks/latest/enwikibooks-latest-pages-articles.xml.bz2";

// Stage 1: Core English lexical vocabulary fetched from Wiktionary (CC-BY-SA 4.0)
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
    "checkmate", "capture", "castle", "rank", "file", "diagonal", "opening", "endgame", "tactic",
    "game", "rule", "turn", "move", "play", "win", "lose", "draw", "plan", "strategy",
    "walk", "run", "stand", "sit", "reach", "grasp", "hold", "lift", "place", "push",
    "pull", "carry", "drop", "throw", "catch", "open", "close", "lock", "break", "build",
    "make", "craft", "carve", "write", "read", "paint", "measure", "weigh", "forge", "smelt",
    "look", "see", "watch", "notice", "hear", "listen", "touch", "feel", "smell", "taste",
    "speak", "talk", "tell", "say", "ask", "explain", "describe", "discuss", "agree", "disagree",
    "think", "know", "learn", "study", "remember", "forget", "imagine", "wonder", "doubt", "guess",
    "test", "verify", "prove", "compare", "sort", "group", "find", "search", "discover", "observe",
    "near", "far", "next", "beside", "between", "behind", "front", "inside", "outside", "above",
    "below", "under", "over", "across", "along", "around", "through", "toward", "away", "north",
    "south", "east", "west", "left", "right", "up", "down", "here", "there", "where",
    "energy", "heat", "warm", "cold", "cool", "wet", "dry", "damp", "heavy", "soft",
    "hard", "smooth", "rough", "sharp", "flat", "round", "tall", "short", "wide", "narrow",
    "fast", "slow", "early", "late", "before", "after", "during", "always", "never", "often",
    "force", "work", "mass", "motion", "speed", "flow", "wave", "current", "pressure", "balance",
    "cause", "effect", "change", "reason", "truth", "fact", "claim", "evidence", "witness", "proof",
    "logic", "ethics", "moral", "honest", "fair", "just", "kind", "care", "trust", "help",
    "friend", "neighbor", "peer", "elder", "teacher", "student", "village", "home", "tool", "kiln",
    "charcoal", "steel", "ceramic", "weir", "dam", "anvil", "hammer", "bellows", "ember", "ash",
];

// Stage 2: Priority curated English Wikipedia articles (science, math, philosophy, ecology, chess, craft)
const STAGE2_EN_WIKI_PRIORITY: &[&str] = &[
    "Classical mechanics", "Conservation of energy", "Thermodynamics", "Second law of thermodynamics",
    "Entropy (information theory)", "Acoustics", "Inverse-square law", "Optics", "Snell's law",
    "Beer-Lambert law", "Ray tracing (graphics)", "Path tracing", "Global illumination",
    "Fluid dynamics", "Navier-Stokes equations", "Hydrology", "Drainage basin", "Fluvial processes",
    "Sediment transport", "Riparian zone", "Geomorphology", "Weir", "Watermill", "Bloomery",
    "Charcoal", "Pyrolysis", "Smelting", "Steelmaking", "Pottery", "Kiln", "Metallurgy",
    "Sitka spruce", "Douglas fir", "Red alder", "Western redcedar", "Sword fern", "Nurse log",
    "Old-growth forest", "Temperate rainforest", "Pacific Northwest", "Forest ecology",
    "Soil ecology", "Mycorrhiza", "Evolution", "Natural selection", "Photosynthesis", "Ecology",
    "Number theory", "Modular arithmetic", "Euclidean algorithm", "Linear algebra",
    "Lattice (group)", "E8 lattice", "Graph theory", "Information theory",
    "Algorithmic information theory", "Kolmogorov complexity", "Minimum description length",
    "Monte Carlo tree search", "Alpha-beta pruning", "State-space representation",
    "Formal verification", "Proof assistant", "Type theory", "Lambda calculus",
    "Automatic differentiation", "Fixed-point arithmetic", "Euclid's Elements",
    "Bayesian inference", "Decision theory", "Value of information", "Causal inference",
    "Philosophy", "Epistemology", "Ethics", "Virtue ethics", "Deontology", "Consequentialism",
    "Socratic method", "Scientific method", "Causality", "Empiricism", "Rationalism",
    "Philosophy of science", "Philosophy of mind", "Embodied cognition", "Markov blanket",
    "History of science", "Aristotle", "Plato", "Baruch Spinoza", "David Hume",
    "Immanuel Kant", "John Stuart Mill", "Rene Descartes", "John Locke", "Bertrand Russell",
    "Charles Sanders Peirce", "William James", "Henri Poincare", "Michael Faraday",
    "Linguistics", "Morphology (linguistics)", "Semantics", "Pragmatics", "Syntax",
    "Language acquisition", "Chess", "Rules of chess", "Chess strategy", "Chess tactics",
    "Chess endgame", "Chess opening", "Algebraic notation (chess)", "History of chess",
    "Jose Raul Capablanca", "Emanuel Lasker", "Paul Morphy", "Wilhelm Steinitz",
    "Aron Nimzowitsch", "Richard Reti", "Siegbert Tarrasch", "Alexander Alekhine",
    "Pawn structure", "King and pawn versus king endgame", "Rook and pawn versus rook endgame",
    "Pin (chess)", "Fork (chess)", "Skewer (chess)", "Discovered attack", "Zugzwang",
];

// Stage 2: Wikimedia categories to harvest deep vetted modern English prose via batched revisions API
const STAGE2_EN_WIKI_CATEGORIES: &[(&str, usize)] = &[
    ("Category:Featured_articles", 5500),
    ("Category:Good_articles_on_physics", 350),
    ("Category:Good_articles_on_mathematics", 350),
    ("Category:Good_articles_on_philosophy", 350),
    ("Category:Good_articles_on_chess", 250),
    ("Category:Good_articles_on_biology", 400),
    ("Category:Good_articles_on_chemistry", 350),
    ("Category:Good_articles_on_engineering_and_technology", 350),
];

// Dedicated unseen Good Articles category strictly reserved for `heldout_val_modern.txt`
// (NEVER admitted into open shelves Zones 0..14; programmatically filtered for ZERO 24-byte n-grams!).
const HELDOUT_EN_WIKI_CATEGORY: &str = "Category:Good_articles";
const STAGE2_PLOS_QUERIES: &[(&str, &str)] = &[
    ("watershed_ecology", "title:watershed+AND+doc_type:full"),
    ("river_hydrology", "title:river+AND+title:hydrology+AND+doc_type:full"),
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
    ("thermodynamics_heat", "title:thermodynamics+AND+doc_type:full"),
    ("soil_microbiome", "title:soil+AND+title:forest+AND+doc_type:full"),
    ("climate_atmosphere", "title:climate+AND+title:precipitation+AND+doc_type:full"),
    ("metallurgy_materials", "title:iron+AND+title:alloy+AND+doc_type:full"),
    ("synaptic_plasticity", "title:synaptic+AND+title:plasticity+AND+doc_type:full"),
    ("language_acquisition", "title:language+AND+title:acquisition+AND+doc_type:full"),
    ("spatial_navigation", "title:spatial+AND+title:navigation+AND+doc_type:full"),
    ("visual_perception", "title:visual+AND+title:perception+AND+doc_type:full"),
    ("ecological_succession", "title:ecological+AND+title:succession+AND+doc_type:full"),
];

// Stage 2: arXiv Open Science/CS/Math Queries
const STAGE2_ARXIV_QUERIES: &[(&str, &str)] = &[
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
    ("physics_geo_ph", "cat:physics.geo-ph+AND+ti:erosion"),
    ("q_bio_nc", "cat:q-bio.NC+AND+ti:memory"),
];

// Stage 3: Curated High-Craft Project Gutenberg Public-Domain Classics (Philosophy, Science, Chess & Literature)
struct GutenbergWorkSpec {
    id: u32,
    title: &'static str,
    zone: u8,
}

const STAGE3_GUTENBERG_WORKS: &[GutenbergWorkSpec] = &[
    // Classical Philosophy & Logic (Zone 10)
    GutenbergWorkSpec { id: 1497, title: "Plato: The Republic", zone: 10 },
    GutenbergWorkSpec { id: 1656, title: "Plato: Apology", zone: 10 },
    GutenbergWorkSpec { id: 1643, title: "Plato: Meno", zone: 10 },
    GutenbergWorkSpec { id: 1658, title: "Plato: Phaedo", zone: 10 },
    GutenbergWorkSpec { id: 1600, title: "Plato: Symposium", zone: 10 },
    GutenbergWorkSpec { id: 1572, title: "Plato: Timaeus", zone: 10 },
    GutenbergWorkSpec { id: 1636, title: "Plato: Phaedrus", zone: 10 },
    GutenbergWorkSpec { id: 1672, title: "Plato: Gorgias", zone: 10 },
    GutenbergWorkSpec { id: 1750, title: "Plato: Laws", zone: 10 },
    GutenbergWorkSpec { id: 2680, title: "Marcus Aurelius: Meditations", zone: 10 },
    GutenbergWorkSpec { id: 10661, title: "Epictetus: Discourses", zone: 10 },
    GutenbergWorkSpec { id: 785, title: "Lucretius: On the Nature of Things", zone: 10 },
    // Early Modern Philosophy & Epistemology (Zone 11)
    GutenbergWorkSpec { id: 8438, title: "Aristotle: Nicomachean Ethics", zone: 11 },
    GutenbergWorkSpec { id: 6762, title: "Aristotle: Politics", zone: 11 },
    GutenbergWorkSpec { id: 1974, title: "Aristotle: Poetics", zone: 11 },
    GutenbergWorkSpec { id: 2412, title: "Aristotle: Categories", zone: 11 },
    GutenbergWorkSpec { id: 3600, title: "Michel de Montaigne: Essays", zone: 11 },
    GutenbergWorkSpec { id: 59, title: "Rene Descartes: Discourse on the Method", zone: 11 },
    GutenbergWorkSpec { id: 45988, title: "Francis Bacon: Novum Organum", zone: 11 },
    GutenbergWorkSpec { id: 3800, title: "Baruch Spinoza: Ethics", zone: 11 },
    GutenbergWorkSpec { id: 4723, title: "George Berkeley: Three Dialogues Between Hylas and Philonous", zone: 11 },
    // Enlightenment, Logic, Pragmatism & Civic Philosophy (Zone 12)
    GutenbergWorkSpec { id: 7370, title: "John Locke: Second Treatise of Government", zone: 12 },
    GutenbergWorkSpec { id: 10615, title: "John Locke: Essay Concerning Human Understanding Vol 1", zone: 12 },
    GutenbergWorkSpec { id: 10616, title: "John Locke: Essay Concerning Human Understanding Vol 2", zone: 12 },
    GutenbergWorkSpec { id: 9662, title: "David Hume: Enquiry Concerning Human Understanding", zone: 12 },
    GutenbergWorkSpec { id: 4705, title: "David Hume: Treatise of Human Nature", zone: 12 },
    GutenbergWorkSpec { id: 4280, title: "Immanuel Kant: Critique of Pure Reason", zone: 12 },
    GutenbergWorkSpec { id: 5682, title: "Immanuel Kant: Fundamental Principles of the Metaphysic of Morals", zone: 12 },
    GutenbergWorkSpec { id: 5683, title: "Immanuel Kant: Critique of Practical Reason", zone: 12 },
    GutenbergWorkSpec { id: 34901, title: "John Stuart Mill: On Liberty", zone: 12 },
    GutenbergWorkSpec { id: 11224, title: "John Stuart Mill: Utilitarianism", zone: 12 },
    GutenbergWorkSpec { id: 27942, title: "John Stuart Mill: A System of Logic", zone: 12 },
    GutenbergWorkSpec { id: 5827, title: "Bertrand Russell: The Problems of Philosophy", zone: 12 },
    GutenbergWorkSpec { id: 5116, title: "William James: Pragmatism", zone: 12 },
    GutenbergWorkSpec { id: 57628, title: "William James: The Principles of Psychology Vol 1", zone: 12 },
    GutenbergWorkSpec { id: 57634, title: "William James: The Principles of Psychology Vol 2", zone: 12 },
    GutenbergWorkSpec { id: 16643, title: "Ralph Waldo Emerson: Essays First Series", zone: 12 },
    GutenbergWorkSpec { id: 205, title: "Henry David Thoreau: Walden", zone: 12 },
    GutenbergWorkSpec { id: 1404, title: "Hamilton, Madison, and Jay: The Federalist Papers", zone: 12 },
    GutenbergWorkSpec { id: 3300, title: "Adam Smith: The Wealth of Nations", zone: 12 },
    // Classic Science, Physics, Math & Natural History (Zone 13)
    GutenbergWorkSpec { id: 37729, title: "Galileo Galilei: Dialogues Concerning Two New Sciences", zone: 13 },
    GutenbergWorkSpec { id: 14474, title: "Michael Faraday: The Chemical History of a Candle", zone: 13 },
    GutenbergWorkSpec { id: 14986, title: "Michael Faraday: Experimental Researches in Electricity Vol 1", zone: 13 },
    GutenbergWorkSpec { id: 28233, title: "Isaac Newton: Principia Mathematica", zone: 13 },
    GutenbergWorkSpec { id: 33504, title: "Isaac Newton: Opticks", zone: 13 },
    GutenbergWorkSpec { id: 1228, title: "Charles Darwin: On the Origin of Species", zone: 13 },
    GutenbergWorkSpec { id: 944, title: "Charles Darwin: The Voyage of the Beagle", zone: 13 },
    GutenbergWorkSpec { id: 2300, title: "Charles Darwin: The Descent of Man", zone: 13 },
    GutenbergWorkSpec { id: 33224, title: "Charles Lyell: Principles of Geology Vol 1", zone: 13 },
    GutenbergWorkSpec { id: 10396, title: "James Clerk Maxwell: Theory of Heat", zone: 13 },
    // High-Craft World Literature (Zones 8 & 9)
    GutenbergWorkSpec { id: 100, title: "William Shakespeare: Complete Works", zone: 8 },
    GutenbergWorkSpec { id: 1342, title: "Jane Austen: Pride and Prejudice", zone: 8 },
    GutenbergWorkSpec { id: 158, title: "Jane Austen: Emma", zone: 8 },
    GutenbergWorkSpec { id: 161, title: "Jane Austen: Sense and Sensibility", zone: 8 },
    GutenbergWorkSpec { id: 105, title: "Jane Austen: Persuasion", zone: 8 },
    GutenbergWorkSpec { id: 2701, title: "Herman Melville: Moby-Dick", zone: 8 },
    GutenbergWorkSpec { id: 84, title: "Mary Shelley: Frankenstein", zone: 8 },
    GutenbergWorkSpec { id: 1400, title: "Charles Dickens: Great Expectations", zone: 8 },
    GutenbergWorkSpec { id: 98, title: "Charles Dickens: A Tale of Two Cities", zone: 8 },
    GutenbergWorkSpec { id: 766, title: "Charles Dickens: David Copperfield", zone: 8 },
    GutenbergWorkSpec { id: 1260, title: "Charlotte Bronte: Jane Eyre", zone: 8 },
    GutenbergWorkSpec { id: 768, title: "Emily Bronte: Wuthering Heights", zone: 8 },
    GutenbergWorkSpec { id: 145, title: "George Eliot: Middlemarch", zone: 8 },
    GutenbergWorkSpec { id: 2600, title: "Leo Tolstoy: War and Peace", zone: 9 },
    GutenbergWorkSpec { id: 1399, title: "Leo Tolstoy: Anna Karenina", zone: 9 },
    GutenbergWorkSpec { id: 28054, title: "Fyodor Dostoevsky: The Brothers Karamazov", zone: 9 },
    GutenbergWorkSpec { id: 2554, title: "Fyodor Dostoevsky: Crime and Punishment", zone: 9 },
    GutenbergWorkSpec { id: 135, title: "Victor Hugo: Les Miserables", zone: 9 },
    GutenbergWorkSpec { id: 996, title: "Miguel de Cervantes: Don Quixote", zone: 9 },
    GutenbergWorkSpec { id: 1727, title: "Homer: The Odyssey", zone: 9 },
    GutenbergWorkSpec { id: 6130, title: "Homer: The Iliad", zone: 9 },
    GutenbergWorkSpec { id: 829, title: "Jonathan Swift: Gulliver's Travels", zone: 9 },
    GutenbergWorkSpec { id: 521, title: "Daniel Defoe: Robinson Crusoe", zone: 9 },
    GutenbergWorkSpec { id: 120, title: "Robert Louis Stevenson: Treasure Island", zone: 9 },
    GutenbergWorkSpec { id: 1661, title: "Arthur Conan Doyle: The Adventures of Sherlock Holmes", zone: 9 },
    GutenbergWorkSpec { id: 2852, title: "Arthur Conan Doyle: The Hound of the Baskervilles", zone: 9 },
    GutenbergWorkSpec { id: 76, title: "Mark Twain: Adventures of Huckleberry Finn", zone: 9 },
    GutenbergWorkSpec { id: 74, title: "Mark Twain: The Adventures of Tom Sawyer", zone: 9 },
    GutenbergWorkSpec { id: 219, title: "Joseph Conrad: Heart of Darkness", zone: 9 },
    GutenbergWorkSpec { id: 5658, title: "Joseph Conrad: Lord Jim", zone: 9 },
    GutenbergWorkSpec { id: 35, title: "H. G. Wells: The Time Machine", zone: 9 },
    GutenbergWorkSpec { id: 36, title: "H. G. Wells: The War of the Worlds", zone: 9 },
    GutenbergWorkSpec { id: 164, title: "Jules Verne: Twenty Thousand Leagues under the Sea", zone: 9 },
    GutenbergWorkSpec { id: 103, title: "Jules Verne: Around the World in Eighty Days", zone: 9 },
    GutenbergWorkSpec { id: 11339, title: "Aesop: Aesop's Fables", zone: 9 },
    // Classical Chess Rulebooks, Strategy, Endgames & Annotated Master Games (Zone 14)
    GutenbergWorkSpec { id: 33870, title: "Jose Raul Capablanca: Chess Fundamentals", zone: 14 },
    GutenbergWorkSpec { id: 33871, title: "Emanuel Lasker: Common Sense in Chess", zone: 14 },
    GutenbergWorkSpec { id: 5614, title: "Edward Lasker: Chess Strategy", zone: 14 },
    GutenbergWorkSpec { id: 16377, title: "Howard Staunton: The Chess-Player's Handbook", zone: 14 },
    GutenbergWorkSpec { id: 32125, title: "Paul Morphy: Morphy's Games of Chess", zone: 14 },
    GutenbergWorkSpec { id: 50034, title: "James Mason: The Principles of Chess in Theory and Practice", zone: 14 },
    GutenbergWorkSpec { id: 49904, title: "James Mason: The Art of Chess", zone: 14 },
    GutenbergWorkSpec { id: 51110, title: "James Mason: Social Chess", zone: 14 },
    GutenbergWorkSpec { id: 50134, title: "E. Freeborough and C. E. Ranken: Chess Openings Ancient and Modern", zone: 14 },
    GutenbergWorkSpec { id: 4913, title: "Franklin K. Young: The Minor Tactics of Chess", zone: 14 },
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

fn curl_download_cached(url: &str, cache_file: &Path, max_secs: &str) -> Result<PathBuf, String> {
    if cache_file.exists() {
        return Ok(cache_file.to_path_buf());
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
            "3",
            "--retry-delay",
            "2",
            "--max-time",
            max_secs,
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
    Ok(cache_file.to_path_buf())
}

fn curl_fetch_cached(url: &str, cache_file: &Path) -> Result<String, String> {
    let path = curl_download_cached(url, cache_file, "45")?;
    let bytes = fs::read(&path).map_err(|e| format!("read fetched bytes: {e}"))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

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

fn extract_json_field_str(json: &str, key: &str, start: usize) -> Option<(String, usize)> {
    let needle = format!("\"{key}\":");
    let rel = json[start..].find(&needle)?;
    let pos = start + rel + needle.len();
    let q = json[pos..].find('"')?;
    parse_json_string_at(json, pos + q)
}

fn parse_mediawiki_extracts(json: &str) -> Vec<(String, String)> {
    let mut results = Vec::new();
    let mut cursor = 0usize;
    while let Some((title, after_title)) = extract_json_field_str(json, "title", cursor) {
        cursor = after_title;
        let next_title = json[cursor..].find("\"title\":").map(|o| cursor + o).unwrap_or(json.len());
        if let Some((extract, after_ex)) = extract_json_field_str(&json[..next_title], "extract", cursor) {
            if !extract.trim().is_empty() {
                results.push((title, extract));
            }
            cursor = after_ex;
        }
    }
    results
}

/// Extract `(title, wikitext)` pairs from MediaWiki `prop=revisions&rvprop=content&rvslots=main&format=json&formatversion=2`.
fn parse_mediawiki_revisions(json: &str) -> Vec<(String, String)> {
    let mut results = Vec::new();
    let mut cursor = 0usize;
    while let Some((title, after_title)) = extract_json_field_str(json, "title", cursor) {
        cursor = after_title;
        let next_title = json[cursor..].find("\"title\":").map(|o| cursor + o).unwrap_or(json.len());
        if let Some((content, after_c)) = extract_json_field_str(&json[..next_title], "content", cursor) {
            if !content.trim().is_empty() {
                results.push((title, content));
            }
            cursor = after_c;
        }
    }
    results
}

fn extract_wiktionary_english(raw: &str) -> String {
    let start = raw
        .find("== English ==")
        .or_else(|| raw.find("==English=="))
        .unwrap_or(0);
    let slice = &raw[start..];
    let mut end = slice.len();
    for (line_start, _) in slice.match_indices("\n== ") {
        if line_start > 0 && !slice[line_start..].starts_with("\n== English ==") {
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

fn parse_plos_docs(json: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some((title, after_t)) = extract_json_field_str(json, "title_display", cursor) {
        cursor = after_t;
        let next_t = json[cursor..]
            .find("\"title_display\":")
            .map(|o| cursor + o)
            .unwrap_or(json.len());
        if let Some((abs_txt, after_ab)) = extract_json_field_str(&json[..next_t], "abstract", cursor) {
            if abs_txt.len() >= 120 {
                out.push((title, abs_txt));
            }
            cursor = after_ab;
        }
    }
    out
}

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
        if clean_t.len() >= 10 && clean_s.len() >= 120 {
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

fn decode_xml_entities(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

fn sanitize_cache_key(s: &str) -> String {
    s.bytes()
        .map(|b| if b.is_ascii_alphanumeric() { (b as char).to_ascii_lowercase() } else { '_' })
        .collect()
}

/// Stream-parse a Wikimedia `*-pages-articles.xml.bz2` dump via `bzip2 -dc` (zero intermediate XML on disk!)
/// invoking `on_article(title, clean_prose)` for every namespace-0 article passing `is_high_signal_prose`.
fn stream_wikimedia_bz2_dump<F>(
    bz2_path: &Path,
    min_prose_bytes: usize,
    mut on_article: F,
) -> Result<usize, String>
where
    F: FnMut(String, String) -> bool,
{
    let mut child = Command::new("bzip2")
        .args(["-dc", bz2_path.to_str().unwrap_or("")])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("spawn bzip2 -dc: {e}"))?;
    let stdout = child.stdout.take().ok_or("missing bzip2 stdout")?;
    let mut reader = BufReader::with_capacity(512 * 1024, stdout);
    let mut line = String::new();
    let mut in_page = false;
    let mut in_text = false;
    let mut title = String::new();
    let mut ns_ok = false;
    let mut raw_text = String::new();
    let mut emitted = 0usize;

    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| format!("read bzip2: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if !in_page {
            if trimmed == "<page>" {
                in_page = true;
                in_text = false;
                title.clear();
                ns_ok = false;
                raw_text.clear();
            }
            continue;
        }
        if !in_text {
            if trimmed == "</page>" {
                in_page = false;
                continue;
            }
            if trimmed.starts_with("<title>") && trimmed.ends_with("</title>") {
                title = decode_xml_entities(&trimmed[7..trimmed.len() - 8]);
            } else if trimmed == "<ns>0</ns>" {
                ns_ok = true;
            } else if trimmed.starts_with("<text") {
                if !ns_ok || trimmed.ends_with("/>") {
                    continue;
                }
                if let Some(gt) = trimmed.find('>') {
                    let body = &trimmed[gt + 1..];
                    if let Some(end_p) = body.find("</text>") {
                        raw_text.push_str(&body[..end_p]);
                        let decoded = decode_xml_entities(&raw_text);
                        let cleaned = clean_wikitext_to_prose(&decoded);
                        if is_high_signal_prose(&cleaned, min_prose_bytes) {
                            emitted += 1;
                            if !on_article(std::mem::take(&mut title), cleaned) {
                                break;
                            }
                        }
                        raw_text.clear();
                    } else {
                        raw_text.push_str(body);
                        raw_text.push('\n');
                        in_text = true;
                    }
                }
            }
        } else if let Some(end_p) = line.find("</text>") {
            raw_text.push_str(&line[..end_p]);
            in_text = false;
            if ns_ok && !title.is_empty() && raw_text.len() >= min_prose_bytes {
                let decoded = decode_xml_entities(&raw_text);
                let cleaned = clean_wikitext_to_prose(&decoded);
                if is_high_signal_prose(&cleaned, min_prose_bytes) {
                    emitted += 1;
                    if !on_article(std::mem::take(&mut title), cleaned) {
                        break;
                    }
                }
            }
            raw_text.clear();
        } else if raw_text.len() < 400 * 1024 {
            raw_text.push_str(&line);
        }
    }

    let _ = child.kill();
    let _ = child.wait();
    Ok(emitted)
}

/// Enumerate up to `limit` namespace-0 titles from a MediaWiki category (`cmlimit=500` per request).
fn fetch_category_titles(
    host: &str,
    category: &str,
    limit: usize,
    cache_dir: &Path,
) -> Vec<String> {
    let mut titles = Vec::new();
    let mut cmcontinue: Option<String> = None;
    let cat_enc = url_encode_component(category);
    let cat_key = sanitize_cache_key(category);
    let mut page_idx = 0usize;

    while titles.len() < limit {
        let mut url = format!(
            "https://{host}/w/api.php?action=query&list=categorymembers&cmtitle={cat_enc}&cmnamespace=0&cmlimit=500&format=json"
        );
        if let Some(ref cont) = cmcontinue {
            url.push_str("&cmcontinue=");
            url.push_str(&url_encode_component(cont));
        }
        let cache_file = cache_dir.join(format!("cat_{cat_key}_{page_idx:03}.json"));
        let Ok(json) = curl_fetch_cached(&url, &cache_file) else {
            break;
        };
        let mut cursor = 0usize;
        let mut found_any = false;
        while let Some((title, after)) = extract_json_field_str(&json, "title", cursor) {
            cursor = after;
            if !title.starts_with("List of ") && !title.starts_with("Index of ") {
                titles.push(title);
                found_any = true;
                if titles.len() >= limit {
                    break;
                }
            }
        }
        if !found_any {
            break;
        }
        if let Some((cont, _)) = extract_json_field_str(&json, "cmcontinue", 0) {
            cmcontinue = Some(cont);
            page_idx += 1;
        } else {
            break;
        }
    }
    titles
}

/// Fetch full MediaWiki wikitext in batches of 50 articles per HTTP call (`prop=revisions&rvprop=content`).
fn fetch_enwiki_revisions_batched<F>(
    titles: &[String],
    cache_dir: &Path,
    tag: &str,
    min_prose_bytes: usize,
    mut on_article: F,
) where
    F: FnMut(String, String, String) -> bool,
{
    for (batch_idx, chunk) in titles.chunks(50).enumerate() {
        let joined = chunk.join("|");
        let encoded = url_encode_component(&joined);
        let url = format!(
            "https://en.wikipedia.org/w/api.php?action=query&titles={encoded}&prop=revisions&rvprop=content&rvslots=main&redirects=1&format=json&formatversion=2"
        );
        let cache_file = cache_dir.join(format!("{tag}_b{batch_idx:04}.json"));
        match curl_fetch_cached(&url, &cache_file) {
            Ok(json) => {
                for (title, raw_wiki) in parse_mediawiki_revisions(&json) {
                    let cleaned = clean_wikitext_to_prose(&raw_wiki);
                    if is_high_signal_prose(&cleaned, min_prose_bytes) {
                        let page_url = format!(
                            "https://en.wikipedia.org/wiki/{}",
                            url_encode_component(&title.replace(' ', "_"))
                        );
                        if !on_article(title, cleaned, page_url) {
                            return;
                        }
                    }
                }
            }
            Err(err) => {
                eprintln!("[build_open_corpus] warn: {tag} batch {batch_idx} skipped: {err}");
            }
        }
    }
}

fn fetch_wiktionary_batch(
    words: &[&str],
    cache_dir: &Path,
    tag: &str,
) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (idx, &raw_word) in words.iter().enumerate() {
        let encoded = url_encode_component(raw_word);
        let url = format!(
            "https://en.wiktionary.org/w/api.php?action=query&titles={encoded}&prop=extracts&explaintext=1&redirects=1&format=json"
        );
        let key = sanitize_cache_key(raw_word);
        let cache_file = cache_dir.join(format!("{tag}_{idx:03}_{key}.json"));
        if let Ok(json) = curl_fetch_cached(&url, &cache_file) {
            for (title, raw_extract) in parse_mediawiki_extracts(&json) {
                let cleaned = extract_wiktionary_english(&raw_extract);
                if cleaned.len() >= 80 {
                    out.push((title, cleaned));
                }
            }
        }
    }
    out
}

/// Streaming scan of a large UTF-8 text file verifying ZERO forbidden contamination markers (`O(1)` RAM).
fn verify_stream_zero_forbidden_markers(path: &Path, markers: &[&str]) -> Result<(), String> {
    let max_m = markers.iter().map(|m| m.len()).max().unwrap_or(0);
    let mut reader = BufReader::with_capacity(512 * 1024, fs::File::open(path).map_err(|e| e.to_string())?);
    let mut buf = vec![0u8; 1024 * 1024 + max_m];
    let mut carry = 0usize;
    loop {
        let n = reader.read(&mut buf[carry..]).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let total = carry + n;
        let low = String::from_utf8_lossy(&buf[..total]).to_ascii_lowercase();
        for &m in markers {
            if low.contains(m) {
                return Err(format!("forbidden marker '{m}' found in {}", path.display()));
            }
        }
        carry = max_m.min(total);
        buf.copy_within(total - carry..total, 0);
    }
    Ok(())
}

fn push_heldout_paragraphs(text: &str, dest: &mut Vec<String>, dest_bytes: &mut usize, cap_bytes: usize) {
    if *dest_bytes >= cap_bytes {
        return;
    }
    for raw_p in text.split("\n\n") {
        let p = raw_p.split_whitespace().collect::<Vec<_>>().join(" ");
        if p.len() < 80 || p.ends_with(':') {
            continue;
        }
        // Split long multi-sentence paragraphs into clean 1-2 sentence blocks (>= 80 B) so one
        // ubiquitous 24-byte English phrase doesn't discard 8 otherwise completely novel sentences.
        let mut cur = String::new();
        for sent in p.split(". ") {
            let s = sent.trim();
            if s.len() < 45 {
                continue;
            }
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(s);
            if !cur.ends_with('.') && !cur.ends_with('?') && !cur.ends_with('!') {
                cur.push('.');
            }
            if cur.len() >= 110 {
                *dest_bytes += cur.len() + 2;
                dest.push(std::mem::take(&mut cur));
                if *dest_bytes >= cap_bytes {
                    return;
                }
            }
        }
        if cur.len() >= 80 {
            *dest_bytes += cur.len() + 2;
            dest.push(cur);
            if *dest_bytes >= cap_bytes {
                return;
            }
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut out_dir = PathBuf::from(".wrela-corpus");
    let mut cache_dir: Option<PathBuf> = None;
    let mut offline_only = false;
    let mut cleanup_raw = false;
    let mut refresh_heldout_only = false;
    let mut stage1_cap_bytes: usize = 56 * 1024 * 1024;
    let mut stage2_cap_bytes: usize = 210 * 1024 * 1024;
    let mut stage3_cap_bytes: usize = 120 * 1024 * 1024;
    let mut heldout_target_bytes: usize = 1600 * 1024;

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
            "--cleanup-raw" => {
                cleanup_raw = true;
                i += 1;
            }
            "--refresh-heldout-only" => {
                refresh_heldout_only = true;
                i += 1;
            }
            "--stage1-mb" if i + 1 < args.len() => {
                stage1_cap_bytes = args[i + 1].parse::<usize>().expect("stage1-mb") * 1024 * 1024;
                i += 2;
            }
            "--stage2-mb" if i + 1 < args.len() => {
                stage2_cap_bytes = args[i + 1].parse::<usize>().expect("stage2-mb") * 1024 * 1024;
                i += 2;
            }
            "--stage3-mb" if i + 1 < args.len() => {
                stage3_cap_bytes = args[i + 1].parse::<usize>().expect("stage3-mb") * 1024 * 1024;
                i += 2;
            }
            "--heldout-kb" if i + 1 < args.len() => {
                heldout_target_bytes = args[i + 1].parse::<usize>().expect("heldout-kb") * 1024;
                i += 2;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }
    let cache_dir = cache_dir.unwrap_or_else(|| env::temp_dir().join("wrela_open_corpus_cache"));

    // Fast path: regenerate strictly 0-overlap `stages/heldout_val_modern.txt` (~1.5 MB)
    // against an already-packed `out_dir/stages/all_open_corpus.txt` and update `corpus_report.json`!
    if refresh_heldout_only {
        let all_open_path = out_dir.join("stages/all_open_corpus.txt");
        let heldout_path = out_dir.join("stages/heldout_val_modern.txt");
        assert!(all_open_path.exists(), "missing {}", all_open_path.display());
        let mut excl: HashSet<String> = HashSet::new();
        for &t in STAGE2_EN_WIKI_PRIORITY {
            excl.insert(t.to_string());
        }
        for &(cat, lim) in STAGE2_EN_WIKI_CATEGORIES {
            for t in fetch_category_titles("en.wikipedia.org", cat, lim, &cache_dir) {
                excl.insert(t);
            }
        }
        let ga_titles: Vec<String> = fetch_category_titles(
            "en.wikipedia.org",
            HELDOUT_EN_WIKI_CATEGORY,
            2400,
            &cache_dir,
        )
        .into_iter()
        .filter(|t| !excl.contains(t))
        .collect();
        eprintln!(
            "[build_open_corpus] Harvesting {} disjoint Good Articles for ~{} KB zero-24-byte-ngram heldout shard...",
            ga_titles.len(),
            heldout_target_bytes / 1024
        );
        // Oversample 5x candidate prose so even after dropping every sentence with ANY 24-byte match
        // against 340 MB of open shelves, we retain >= 1.5 MB of strictly 0-overlap modern English!
        let cand_cap = heldout_target_bytes * 5;
        let mut cands: Vec<String> = Vec::new();
        let mut cand_bytes = 0usize;
        fetch_enwiki_revisions_batched(&ga_titles, &cache_dir, "val_enwiki_ga", 2000, |_title, prose, _url| {
            push_heldout_paragraphs(&prose, &mut cands, &mut cand_bytes, cand_cap);
            cand_bytes < cand_cap
        });
        eprintln!(
            "[build_open_corpus] Filtering {} candidate sentences ({:.2} MB) against {}...",
            cands.len(),
            cand_bytes as f64 / 1_048_576.0,
            all_open_path.display()
        );
        let zero_overlap = filter_and_verify_zero_ngram_overlap(
            &cands,
            &all_open_path,
            &heldout_path,
            24,
        )
        .expect("zero-24-byte-ngram heldout verification failed");
        assert_eq!(zero_overlap.intersecting_ngrams, 0);
        // If kept_bytes exceeds heldout_target_bytes * 2, trim cleanly to ~heldout_target_bytes and re-verify!
        let final_rec = if zero_overlap.heldout_bytes > heldout_target_bytes + 256 * 1024 {
            let kept_all = fs::read_to_string(&heldout_path).unwrap();
            let mut trimmed_paras = Vec::new();
            let mut tb = 0usize;
            for p in kept_all.split("\n\n") {
                if tb + p.len() + 2 > heldout_target_bytes && tb >= 1_200_000 {
                    break;
                }
                tb += p.len() + 2;
                trimmed_paras.push(p.to_string());
            }
            filter_and_verify_zero_ngram_overlap(&trimmed_paras, &all_open_path, &heldout_path, 24)
                .expect("re-verify trimmed heldout")
        } else {
            zero_overlap
        };
        assert_eq!(final_rec.intersecting_ngrams, 0);
        let heldout_json = format!(
            "  \"heldout_val_modern\": {{\n    \"path\": \"stages/heldout_val_modern.txt\",\n    \"ngram_bytes\": {},\n    \"candidate_paragraphs\": {},\n    \"kept_paragraphs\": {},\n    \"dropped_colliding_paragraphs\": {},\n    \"heldout_bytes\": {},\n    \"heldout_windows_checked\": {},\n    \"open_bytes_scanned\": {},\n    \"intersecting_ngrams\": {},\n    \"heldout_sha256\": \"{}\"\n  }}",
            final_rec.ngram_bytes,
            final_rec.candidate_paragraphs,
            final_rec.kept_paragraphs,
            final_rec.dropped_colliding_paragraphs,
            final_rec.heldout_bytes,
            final_rec.heldout_windows_checked,
            final_rec.open_bytes_scanned,
            final_rec.intersecting_ngrams,
            final_rec.heldout_sha256,
        );
        // Patch `heldout_val_modern` block inside existing `corpus_report.json` cleanly
        let rep_path = out_dir.join("corpus_report.json");
        if let Ok(old_rep) = fs::read_to_string(&rep_path) {
            if let (Some(s_idx), Some(e_rel)) = (
                old_rep.find("  \"heldout_val_modern\": {"),
                old_rep.find("  \"stages\": {"),
            ) {
                let updated = format!("{}{},\n{}", &old_rep[..s_idx], heldout_json, &old_rep[e_rel..]);
                fs::write(&rep_path, &updated).expect("update corpus_report.json");
            }
        }
        println!("{{\n{heldout_json}\n}}");
        return;
    }

    // Start with the built-in offline license-clean starter corpus (Physical 3D Chess Rulebook + sealed Zone 15!)
    let starter = starter_curriculum_corpus();
    let mut seen_para_hashes: HashSet<[u8; 32]> = HashSet::new();
    let mut dropped_dup_paras = 0usize;
    let mut rejected_safety = 0usize;

    let mut volumes: Vec<CurriculumSourceVolume> = Vec::new();
    let mut sealed_zone15: Vec<CurriculumSourceVolume> = Vec::new();
    let mut heldout_candidates: Vec<String> = Vec::new();
    let mut heldout_cand_bytes: usize = 0;

    let mut stage1_bytes = 0usize;
    let mut stage2_bytes = 0usize;
    let mut stage3_bytes = 0usize;

    for item in starter {
        if item.volume.address.zone == SEALED_EVAL_ZONE {
            sealed_zone15.push(item);
        } else {
            let b_len: usize = item.volume.pages.iter().map(|p| p.len()).sum();
            match item.stage {
                CurriculumStage::Stage1PrimersLexicon => stage1_bytes += b_len,
                CurriculumStage::Stage2SimpleWikiOpenTextbooks => stage2_bytes += b_len,
                CurriculumStage::Stage3FullKnowledgeClassics => stage3_bytes += b_len,
                CurriculumStage::SealedEvalZone15 => {}
            }
            for p in &item.volume.pages {
                let _ = deduplicate_paragraphs(p, &mut seen_para_hashes, 12);
            }
            volumes.push(item);
        }
    }

    // Open external volumes start at 2000 so they never collide with starter IDs (0..13) or sealed Zone 15 (1500..1599).
    let mut next_vol_id: u32 = 2000;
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
                          rejected_cnt: &mut usize|
     -> usize {
        let (deduped, dropped) = deduplicate_paragraphs(raw_text, seen, 40);
        *dropped_dups += dropped;
        if deduped.len() < 400 {
            return 0;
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
        let mut admitted_bytes = 0usize;
        for part in parts {
            match verify_curriculum_entry_safety(&part) {
                Ok(_) => {
                    admitted_bytes += part.volume.pages.iter().map(|p| p.len()).sum::<usize>();
                    admitted.push(part);
                }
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
        admitted_bytes
    };

    let mut raw_archives_to_cleanup: Vec<PathBuf> = Vec::new();

    if !offline_only {
        // =========================================================================
        // STAGE 1 (~45-60 MB, Zones 0..=3): Wiktionary + Bulk Simple English Wiki
        // =========================================================================
        eprintln!("[build_open_corpus] Stage 1a: Wiktionary Core English Lexicon (CC-BY-SA-4.0)...");
        let wikt_items = fetch_wiktionary_batch(STAGE1_WIKTIONARY_WORDS, &cache_dir, "s1_wiktionary");
        for (grp_i, grp) in wikt_items.chunks(16).enumerate() {
            let mut combined = String::new();
            for (word, def) in grp {
                combined.push_str(&format!("Word: {word}\n{def}\n\n"));
            }
            stage1_bytes += admit_text(
                &format!("Wiktionary English Core Lexicon Pack {}", grp_i + 1),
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

        eprintln!("[build_open_corpus] Stage 1b: Downloading & streaming Simple English Wikipedia dump (CC-BY-SA-4.0)...");
        let simple_bz2 = cache_dir.join("simplewiki-latest-pages-articles.xml.bz2");
        if let Ok(path) = curl_download_cached(SIMPLEWIKI_DUMP_URL, &simple_bz2, "600") {
            raw_archives_to_cleanup.push(path.clone());
            let mut s1_bundle = String::with_capacity(160 * 1024);
            let mut s1_pack_idx = 0usize;
            let mut s1_art_count = 0usize;
            let mut held_simple_bytes = 0usize;
            let held_simple_cap = heldout_target_bytes / 4; // ~512 KB Simple Wiki in held-out val
            let _ = stream_wikimedia_bz2_dump(&path, 1500, |title, prose| {
                if stage1_bytes >= stage1_cap_bytes && held_simple_bytes >= held_simple_cap {
                    return false;
                }
                s1_art_count += 1;
                // Deterministic 1-in-40 holdout slice NEVER admitted into open shelves Zones 0..14!
                if s1_art_count % 40 == 7 && held_simple_bytes < held_simple_cap {
                    push_heldout_paragraphs(&prose, &mut heldout_candidates, &mut heldout_cand_bytes, heldout_target_bytes);
                    held_simple_bytes += prose.len();
                    return true;
                }
                if stage1_bytes >= stage1_cap_bytes {
                    return true;
                }
                s1_bundle.push_str(&format!("{title}\n\n{prose}\n\n"));
                if s1_bundle.len() >= 140 * 1024 {
                    s1_pack_idx += 1;
                    let zone = 2 + (s1_pack_idx % 2) as u8; // Zones 2..=3
                    let added = admit_text(
                        &format!("Simple English Wikipedia Compendium {s1_pack_idx:04}"),
                        CopyrightLicense::CcBySa,
                        CurriculumStage::Stage1PrimersLexicon,
                        zone,
                        false,
                        "SimpleWikipedia-CC-BY-SA",
                        "https://simple.wikipedia.org/wiki/Wikipedia:Text_of_the_Creative_Commons_Attribution-ShareAlike_4.0_International_License",
                        &s1_bundle,
                        &mut volumes,
                        &mut seen_para_hashes,
                        &mut dropped_dup_paras,
                        &mut rejected_safety,
                    );
                    stage1_bytes += added;
                    s1_bundle.clear();
                }
                true
            });
            if !s1_bundle.is_empty() && stage1_bytes < stage1_cap_bytes {
                s1_pack_idx += 1;
                stage1_bytes += admit_text(
                    &format!("Simple English Wikipedia Compendium {s1_pack_idx:04}"),
                    CopyrightLicense::CcBySa,
                    CurriculumStage::Stage1PrimersLexicon,
                    2,
                    false,
                    "SimpleWikipedia-CC-BY-SA",
                    "https://simple.wikipedia.org/wiki/Wikipedia:Text_of_the_Creative_Commons_Attribution-ShareAlike_4.0_International_License",
                    &s1_bundle,
                    &mut volumes,
                    &mut seen_para_hashes,
                    &mut dropped_dup_paras,
                    &mut rejected_safety,
                );
            }
            eprintln!("[build_open_corpus] Stage 1 complete: {:.2} MB across {s1_art_count} clean Simple Wiki articles.", stage1_bytes as f64 / 1_048_576.0);
        } else {
            eprintln!("[build_open_corpus] warn: simplewiki dump download failed");
        }

        // =========================================================================
        // STAGE 2 (~150-220 MB, Zones 4..=7): Wikibooks + Featured/Good EnWiki + PLOS + arXiv
        // =========================================================================
        eprintln!("[build_open_corpus] Stage 2a: Downloading & streaming Wikibooks open textbooks dump (CC-BY-SA-4.0)...");
        let wb_bz2 = cache_dir.join("enwikibooks-latest-pages-articles.xml.bz2");
        let wb_cap = stage2_cap_bytes / 4; // ~52 MB open textbooks
        let mut wb_bytes = 0usize;
        if let Ok(path) = curl_download_cached(ENWIKIBOOKS_DUMP_URL, &wb_bz2, "600") {
            raw_archives_to_cleanup.push(path.clone());
            let mut wb_bundle = String::with_capacity(160 * 1024);
            let mut wb_pack_idx = 0usize;
            let mut wb_art_count = 0usize;
            let mut held_wb_bytes = 0usize;
            let held_wb_cap = heldout_target_bytes / 4; // ~512 KB open textbook prose in held-out val
            let _ = stream_wikimedia_bz2_dump(&path, 1500, |title, prose| {
                if wb_bytes >= wb_cap && held_wb_bytes >= held_wb_cap {
                    return false;
                }
                wb_art_count += 1;
                if wb_art_count % 35 == 5 && held_wb_bytes < held_wb_cap {
                    push_heldout_paragraphs(&prose, &mut heldout_candidates, &mut heldout_cand_bytes, heldout_target_bytes);
                    held_wb_bytes += prose.len();
                    return true;
                }
                if wb_bytes >= wb_cap {
                    return true;
                }
                wb_bundle.push_str(&format!("{title}\n\n{prose}\n\n"));
                if wb_bundle.len() >= 140 * 1024 {
                    wb_pack_idx += 1;
                    let added = admit_text(
                        &format!("Wikibooks Open Textbook Compendium {wb_pack_idx:04}"),
                        CopyrightLicense::CcBySa,
                        CurriculumStage::Stage2SimpleWikiOpenTextbooks,
                        7,
                        false,
                        "Wikibooks-CC-BY-SA",
                        "https://en.wikibooks.org/wiki/Wikibooks:Text_of_Creative_Commons_Attribution-ShareAlike_4.0_International_License",
                        &wb_bundle,
                        &mut volumes,
                        &mut seen_para_hashes,
                        &mut dropped_dup_paras,
                        &mut rejected_safety,
                    );
                    wb_bytes += added;
                    stage2_bytes += added;
                    wb_bundle.clear();
                }
                true
            });
            if !wb_bundle.is_empty() && wb_bytes < wb_cap {
                wb_pack_idx += 1;
                let added = admit_text(
                    &format!("Wikibooks Open Textbook Compendium {wb_pack_idx:04}"),
                    CopyrightLicense::CcBySa,
                    CurriculumStage::Stage2SimpleWikiOpenTextbooks,
                    7,
                    false,
                    "Wikibooks-CC-BY-SA",
                    "https://en.wikibooks.org/wiki/Wikibooks:Text_of_Creative_Commons_Attribution-ShareAlike_4.0_International_License",
                    &wb_bundle,
                    &mut volumes,
                    &mut seen_para_hashes,
                    &mut dropped_dup_paras,
                    &mut rejected_safety,
                );
                wb_bytes += added;
                stage2_bytes += added;
            }
            eprintln!("[build_open_corpus] Stage 2a Wikibooks complete: {:.2} MB across {wb_art_count} clean textbook chapters.", wb_bytes as f64 / 1_048_576.0);
        }

        eprintln!("[build_open_corpus] Stage 2b: Harvesting English Wikipedia Featured & Good Articles (50/req batched revisions, CC-BY-SA-4.0)...");
        let mut en_titles_seen: HashSet<String> = HashSet::new();
        let mut en_titles: Vec<String> = Vec::new();
        for &t in STAGE2_EN_WIKI_PRIORITY {
            if en_titles_seen.insert(t.to_string()) {
                en_titles.push(t.to_string());
            }
        }
        for &(cat, lim) in STAGE2_EN_WIKI_CATEGORIES {
            for t in fetch_category_titles("en.wikipedia.org", cat, lim, &cache_dir) {
                if en_titles_seen.insert(t.clone()) {
                    en_titles.push(t);
                }
            }
        }
        eprintln!("[build_open_corpus] Collected {} unique vetted English Wikipedia titles; fetching batched revisions...", en_titles.len());
        let mut en_bundle = String::with_capacity(160 * 1024);
        let mut en_pack_idx = 0usize;
        let mut en_art_count = 0usize;
        let enwiki_cap = stage2_cap_bytes.saturating_sub(stage2_bytes + 8 * 1024 * 1024);
        let mut enwiki_bytes = 0usize;
        fetch_enwiki_revisions_batched(&en_titles, &cache_dir, "s2_enwiki_rev", 2500, |title, prose, _url| {
            if enwiki_bytes >= enwiki_cap && heldout_cand_bytes >= heldout_target_bytes {
                return false;
            }
            en_art_count += 1;
            // Hold out every 30th Featured/Good article strictly for heldout_val_modern.txt (NEVER admitted to Zones 0..14!)
            if en_art_count > 120 && en_art_count % 30 == 13 && heldout_cand_bytes < heldout_target_bytes {
                push_heldout_paragraphs(&prose, &mut heldout_candidates, &mut heldout_cand_bytes, heldout_target_bytes);
                return true;
            }
            if enwiki_bytes >= enwiki_cap {
                return true;
            }
            en_bundle.push_str(&format!("{title}\n\n{prose}\n\n"));
            if en_bundle.len() >= 150 * 1024 {
                en_pack_idx += 1;
                let zone = 4 + (en_pack_idx % 3) as u8; // Zones 4..=6
                let added = admit_text(
                    &format!("English Wikipedia Featured Knowledge Compendium {en_pack_idx:04}"),
                    CopyrightLicense::CcBySa,
                    CurriculumStage::Stage2SimpleWikiOpenTextbooks,
                    zone,
                    false,
                    "EnglishWikipedia-Featured-CC-BY-SA",
                    "https://en.wikipedia.org/wiki/Wikipedia:Text_of_the_Creative_Commons_Attribution-ShareAlike_4.0_International_License",
                    &en_bundle,
                    &mut volumes,
                    &mut seen_para_hashes,
                    &mut dropped_dup_paras,
                    &mut rejected_safety,
                );
                enwiki_bytes += added;
                stage2_bytes += added;
                en_bundle.clear();
            }
            true
        });
        if !en_bundle.is_empty() && enwiki_bytes < enwiki_cap {
            en_pack_idx += 1;
            let added = admit_text(
                &format!("English Wikipedia Featured Knowledge Compendium {en_pack_idx:04}"),
                CopyrightLicense::CcBySa,
                CurriculumStage::Stage2SimpleWikiOpenTextbooks,
                4,
                false,
                "EnglishWikipedia-Featured-CC-BY-SA",
                "https://en.wikipedia.org/wiki/Wikipedia:Text_of_the_Creative_Commons_Attribution-ShareAlike_4.0_International_License",
                &en_bundle,
                &mut volumes,
                &mut seen_para_hashes,
                &mut dropped_dup_paras,
                &mut rejected_safety,
            );
            enwiki_bytes += added;
            stage2_bytes += added;
        }
        eprintln!("[build_open_corpus] Stage 2b EnWiki Featured/Good complete: {:.2} MB across {en_art_count} articles.", enwiki_bytes as f64 / 1_048_576.0);

        // Harvest dedicated unseen Good Articles for strictly 0-overlap `stages/heldout_val_modern.txt` (~1.5 MB)
        let ga_held_titles: Vec<String> = fetch_category_titles(
            "en.wikipedia.org",
            HELDOUT_EN_WIKI_CATEGORY,
            2400,
            &cache_dir,
        )
        .into_iter()
        .filter(|t| !en_titles_seen.contains(t))
        .collect();
        let cand_cap = heldout_target_bytes * 5;
        fetch_enwiki_revisions_batched(&ga_held_titles, &cache_dir, "val_enwiki_ga", 2000, |_title, prose, _url| {
            push_heldout_paragraphs(&prose, &mut heldout_candidates, &mut heldout_cand_bytes, cand_cap);
            heldout_cand_bytes < cand_cap
        });

        eprintln!("[build_open_corpus] Stage 2c: PLOS CC-BY-4.0 & arXiv CC-BY open science...");
        for &(tag, query) in STAGE2_PLOS_QUERIES {
            let url = format!(
                "https://api.plos.org/search?q={query}&fl=id,title_display,abstract&rows=80&wt=json"
            );
            let cache_file = cache_dir.join(format!("s2_plos_{tag}.json"));
            if let Ok(json) = curl_fetch_cached(&url, &cache_file) {
                let docs = parse_plos_docs(&json);
                let mut combined = String::new();
                for (t, ab) in &docs {
                    combined.push_str(&format!("{t}\n\n{ab}\n\n"));
                }
                if !combined.is_empty() {
                    stage2_bytes += admit_text(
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
        }
        for &(tag, query) in STAGE2_ARXIV_QUERIES {
            let url = format!(
                "https://export.arxiv.org/api/query?search_query={query}&start=0&max_results=50"
            );
            let cache_file = cache_dir.join(format!("s2_arxiv_{tag}.xml"));
            if let Ok(xml) = curl_fetch_cached(&url, &cache_file) {
                let entries = parse_arxiv_entries(&xml);
                let mut combined = String::new();
                for (t, s) in &entries {
                    combined.push_str(&format!("{t}\n\n{s}\n\n"));
                }
                if !combined.is_empty() {
                    stage2_bytes += admit_text(
                        &format!("arXiv Open Science Abstracts: {tag}"),
                        CopyrightLicense::CcBy,
                        CurriculumStage::Stage2SimpleWikiOpenTextbooks,
                        7,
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
        }
        eprintln!("[build_open_corpus] Stage 2 total: {:.2} MB.", stage2_bytes as f64 / 1_048_576.0);

        // =========================================================================
        // STAGE 3 (~90-120 MB, Zones 8..=14): Curated High-Craft Gutenberg Classics
        // =========================================================================
        eprintln!("[build_open_corpus] Stage 3: Fetching {} curated Project Gutenberg classics (Public Domain)...", STAGE3_GUTENBERG_WORKS.len());
        for work in STAGE3_GUTENBERG_WORKS {
            if stage3_bytes >= stage3_cap_bytes {
                break;
            }
            let url = format!("https://www.gutenberg.org/cache/epub/{}/pg{}.txt", work.id, work.id);
            let cache_file = cache_dir.join(format!("s3_pg{}.txt", work.id));
            match curl_fetch_cached(&url, &cache_file) {
                Ok(raw) => {
                    let stripped = strip_gutenberg_boilerplate(&raw);
                    if !is_high_signal_prose(&stripped, 2000) {
                        continue;
                    }
                    stage3_bytes += admit_text(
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
        eprintln!("[build_open_corpus] Stage 3 total: {:.2} MB.", stage3_bytes as f64 / 1_048_576.0);
    } else {
        // Offline deterministic heldout prose (strictly disjoint from starter_curriculum_corpus)
        heldout_candidates.push(
            "Autumn fog drifts gently above basalt canyon ledges while cold snowmelt meanders across cobbled bends.".into(),
        );
        heldout_candidates.push(
            "Careful observers compare experimental measurements against rival hypotheses using transparent quantitative records.".into(),
        );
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
        "[build_open_corpus] Packing {} volumes (dropped_dup_paras={dropped_dup_paras}, rejected_safety={rejected_safety}) with streaming E4 Zone-15 audit...",
        volumes.len()
    );
    let (catalog, manifest) = {
        let mut store = NvmeSlabStore::open(&slab_dir).expect("open NvmeSlabStore");
        pack_curriculum_to_cold_bank(&volumes, &mut store, FLASH_SLAB_MAX_BYTES)
            .expect("pack_curriculum_to_cold_bank failed (license/E4/SHA256 gate)")
    };
    drop(volumes); // Release source volume RAM before streaming export & n-gram audit!

    let cat_path = out_dir.join("gutenberg_catalog.wcat");
    let man_bin_path = out_dir.join("curriculum_manifest.wcur");
    let man_json_path = out_dir.join("curriculum_manifest.json");
    catalog.persist_atomic(&cat_path).expect("persist catalog");
    manifest.persist_atomic(&man_bin_path).expect("persist manifest bin");
    fs::write(&man_json_path, manifest.to_audit_json()).expect("write manifest json");

    // Cold reload verification + streaming strictly-open staged UTF-8 stream export!
    let reloaded_cat = GutenbergCatalog::load(&cat_path).expect("reload catalog");
    let reloaded_man = CurriculumManifest::load(&man_bin_path).expect("reload manifest");
    assert_eq!(reloaded_cat, catalog);
    assert_eq!(reloaded_man, manifest);

    let store = NvmeSlabStore::open(&slab_dir).expect("reopen NvmeSlabStore");
    let stage_rep = export_staged_open_corpus_streams(&reloaded_cat, &reloaded_man, &store, &stages_dir)
        .expect("export staged streams");

    // Self-verify Zone 15 fails closed AND streaming scan proves zero Zone 15 / ARC-AGI-3 contamination!
    let mut pager = LibraryPager::new(reloaded_cat.clone(), LibraryAccessPolicy::default())
        .expect("init LibraryPager");
    let chess_p0 = pager.read_page(2, 0, &store).expect("read Chess Rulebook vol 2");
    assert!(chess_p0.contains("sixty four alternating squares"));
    let z15_err = pager.read_page(1500, 0, &store).unwrap_err();
    assert!(matches!(
        z15_err,
        GutenbergError::SealedZoneDenied { volume_id: 1500, zone: 15 }
    ));

    let all_open_path = stages_dir.join("all_open_corpus.txt");
    verify_stream_zero_forbidden_markers(
        &all_open_path,
        &["quartzite pendulum oscillation", "arc-agi-3", "arc_agi_3", "arcprize"],
    )
    .expect("contamination scan failed");

    // Programmatically verify ZERO 24-byte n-gram overlap on stages/heldout_val_modern.txt!
    let heldout_path = stages_dir.join("heldout_val_modern.txt");
    eprintln!(
        "[build_open_corpus] Auditing {} held-out modern English candidate paragraphs for ZERO 24-byte n-gram overlap...",
        heldout_candidates.len()
    );
    let zero_overlap = filter_and_verify_zero_ngram_overlap(
        &heldout_candidates,
        &all_open_path,
        &heldout_path,
        24,
    )
    .expect("zero-24-byte-ngram heldout verification failed");
    assert_eq!(zero_overlap.intersecting_ngrams, 0);

    // Optional cleanup of large raw Wikimedia `.xml.bz2` download archives after packing!
    if cleanup_raw {
        for raw_p in raw_archives_to_cleanup {
            if raw_p.exists() {
                let _ = fs::remove_file(&raw_p);
                eprintln!("[build_open_corpus] cleaned up raw archive {}", raw_p.display());
            }
        }
    }

    let mut lic_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for e in &manifest.entries {
        *lic_counts.entry(e.license.spdx_id()).or_insert(0) += 1;
    }
    let lic_json = lic_counts
        .iter()
        .map(|(k, v)| format!("    \"{k}\": {v}"))
        .collect::<Vec<_>>()
        .join(",\n");

    let cat_sha = sha256_file_hex(&cat_path).unwrap();
    let man_sha = sha256_file_hex(&man_bin_path).unwrap();
    let man_json_sha = sha256_file_hex(&man_json_path).unwrap();

    let report_json = format!(
        "{{\n  \"offline_only\": {offline_only},\n  \"total_volumes\": {},\n  \"total_slabs\": {},\n  \"dropped_duplicate_paragraphs\": {dropped_dup_paras},\n  \"rejected_safety_entries\": {rejected_safety},\n  \"e4_receipt\": {{\n    \"open_volume_count\": {},\n    \"zone15_volume_count\": {},\n    \"open_windows_indexed\": {},\n    \"zone15_windows_checked\": {},\n    \"intersecting_windows\": {}\n  }},\n  \"heldout_val_modern\": {{\n    \"path\": \"stages/heldout_val_modern.txt\",\n    \"ngram_bytes\": {},\n    \"candidate_paragraphs\": {},\n    \"kept_paragraphs\": {},\n    \"dropped_colliding_paragraphs\": {},\n    \"heldout_bytes\": {},\n    \"heldout_windows_checked\": {},\n    \"open_bytes_scanned\": {},\n    \"intersecting_ngrams\": {},\n    \"heldout_sha256\": \"{}\"\n  }},\n  \"stages\": {{\n    \"stage1_volumes\": {},\n    \"stage1_bytes\": {},\n    \"stage1_sha256\": \"{}\",\n    \"stage2_volumes\": {},\n    \"stage2_bytes\": {},\n    \"stage2_sha256\": \"{}\",\n    \"stage3_volumes\": {},\n    \"stage3_bytes\": {},\n    \"stage3_sha256\": \"{}\",\n    \"total_open_bytes\": {},\n    \"all_open_sha256\": \"{}\"\n  }},\n  \"licenses\": {{\n{lic_json}\n  }},\n  \"artifact_sha256\": {{\n    \"gutenberg_catalog.wcat\": \"{cat_sha}\",\n    \"curriculum_manifest.wcur\": \"{man_sha}\",\n    \"curriculum_manifest.json\": \"{man_json_sha}\",\n    \"manifest_internal_sha256\": \"{}\"\n  }}\n}}\n",
        catalog.volume_count(),
        catalog.total_slabs,
        manifest.e4_receipt.open_volume_count,
        manifest.e4_receipt.zone15_volume_count,
        manifest.e4_receipt.open_windows_indexed,
        manifest.e4_receipt.zone15_windows_checked,
        manifest.e4_receipt.intersecting_windows,
        zero_overlap.ngram_bytes,
        zero_overlap.candidate_paragraphs,
        zero_overlap.kept_paragraphs,
        zero_overlap.dropped_colliding_paragraphs,
        zero_overlap.heldout_bytes,
        zero_overlap.heldout_windows_checked,
        zero_overlap.open_bytes_scanned,
        zero_overlap.intersecting_ngrams,
        zero_overlap.heldout_sha256,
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
