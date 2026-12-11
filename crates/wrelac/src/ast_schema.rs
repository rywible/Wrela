//! Canonical AST node-kind schema (machine-checked copy of `std/ast_schema.txt`).
//!
//! The `.Wrela` compiler (`std/wrelac/arenas.Wrela`, `ND_*` kinds) and the spec
//! oracle / DST generator (`std/wrela_spec/main.Wrela`, `NK_*` kinds) each
//! define their own kind constants. This module pins both sets so drift is a
//! test failure instead of a silent ABI break, and asserts that packed AST
//! body indices (`(len << 20) | body`) cannot overflow `BODY_MASK`.

/// Compiler AST (`ND_*`) node kinds: (name, id).
pub const COMPILER_NODES: &[(&str, i32)] = &[
    ("ND_INT", 1),
    ("ND_VAR", 2),
    ("ND_NEG", 3),
    ("ND_BIN", 4),
    ("ND_CALL", 5),
    ("ND_INDEX", 6),
    ("ND_FIELD", 7),
    ("ND_STRUCT_LIT", 8),
    ("ND_ENUM_LIT", 9),
    ("ND_REF", 10),
    ("ND_IF_EXPR", 11),
    ("ND_MATCH", 12),
    ("ND_MATCH_ARM", 13),
    ("ND_BLOCK", 14),
    ("ND_COMPTIME_CALL", 15),
    ("ND_COMPTIME_BLOCK", 16),
    ("ND_BAKE_LUT4", 17),
    ("ND_LET", 40),
    ("ND_ASSIGN", 41),
    ("ND_REVOP", 42),
    ("ND_SWAP", 43),
    ("ND_IF_STMT", 44),
    ("ND_WHILE", 45),
    ("ND_FOR", 46),
    ("ND_BREAK", 47),
    ("ND_RETURN", 48),
    ("ND_EXPR_STMT", 49),
    ("ND_COMPTIME_FOR", 50),
];

/// Spec/DST CoreProgram (`NK_*`) node kinds: (name, id).
pub const SPEC_NODES: &[(&str, i32)] = &[
    ("NK_INT", 1),
    ("NK_LOCAL", 2),
    ("NK_BINOP", 3),
    ("NK_UNOP", 4),
    // Kinds 5,6 retired: select/clamp desugared out of CoreProgram (INV-17).
    ("NK_BUF_LOAD", 7),
    ("NK_CALL", 8),
    ("NK_STRUCT_LIT", 9),
    ("NK_FIELD_GET", 10),
    ("NK_ENUM_LIT", 11),
    ("NK_IF_EXPR", 12),
    ("NK_REF", 13),
    ("NK_DEREF", 14),
    ("NK_SLICE_LOAD", 15),
    ("NK_BUF_SLICE", 16),
    ("NK_CONSUME", 17),
    ("NK_BLOCK_EXPR", 18),
    ("NK_BLOCK", 30),
    ("NK_LET", 31),
    ("NK_ASSIGN", 32),
    ("NK_FIELD_SET", 33),
    ("NK_BUF_STORE", 34),
    ("NK_DEREF_SET", 35),
    ("NK_SLICE_STORE", 36),
    ("NK_IF", 37),
    ("NK_WHILE", 38),
    ("NK_FOR", 39),
    ("NK_MATCH", 40),
    ("NK_BREAK", 41),
    ("NK_RETURN", 42),
    ("NK_EXPR_STMT", 43),
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::PathBuf;

    fn repo_file(rel: &str) -> String {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        std::fs::read_to_string(root.join(rel))
            .unwrap_or_else(|e| panic!("read {rel}: {e}"))
    }

    fn parse_consts(src: &str, prefix: &str) -> HashMap<String, i64> {
        let mut out = HashMap::new();
        for line in src.lines() {
            let t = line.trim_start();
            if let Some(rest) = t.strip_prefix("const ") {
                let rest = rest.trim_start();
                if let Some(eq) = rest.find('=') {
                    let name = rest[..eq].split(':').next().unwrap_or("").trim();
                    if name.starts_with(prefix) {
                        let val: String = rest[eq + 1..]
                            .trim_start()
                            .chars()
                            .take_while(|c| c.is_ascii_digit() || *c == '-' || *c == '+')
                            .collect();
                        if let Ok(v) = val.trim().parse::<i64>() {
                            out.insert(name.to_string(), v);
                        }
                    }
                }
            }
        }
        out
    }

    fn check_table(rel: &str, prefix: &str, table: &[(&str, i32)]) {
        let src = repo_file(rel);
        let consts = parse_consts(&src, prefix);
        for (name, id) in table {
            match consts.get(*name) {
                Some(v) => assert_eq!(*v, *id as i64, "{rel}: {name} = {v}, schema says {id}"),
                None => panic!("{rel}: missing const {name} (schema id {id})"),
            }
        }
        for name in consts.keys() {
            assert!(
                table.iter().any(|(n, _)| n == name),
                "{rel}: const {name} not in ast_schema (add it to std/ast_schema.txt and ast_schema.rs)"
            );
        }
    }

    #[test]
    fn ast_schema_matches_wrela_constants() {
        check_table("std/wrelac/arenas.Wrela", "ND_", COMPILER_NODES);
        check_table("std/wrela_spec/main.Wrela", "NK_", SPEC_NODES);
    }

    #[test]
    fn grammar_covers_dst_generator() {
        use std::collections::HashSet;
        let grammar = repo_file("std/wrela_spec/grammar.ebnf");
        let gen_src = repo_file("std/wrela_dst/gen.Wrela");
        // Lexical categories, not generator productions.
        let lexical: HashSet<&str> = ["ident", "integer"].into_iter().collect();

        let spec_db = repo_file("std/spec_db.txt");
        let mut defined: HashSet<String> = HashSet::new();
        let mut productions: Vec<(String, String, bool)> = Vec::new();
        let mut in_full = false;
        let mut in_comment = false;
        for line in grammar.lines() {
            let t = line.trim_start();
            if in_comment {
                if t.contains("*)") {
                    in_comment = false;
                }
                continue;
            }
            if t.contains("FULL-LANGUAGE PRODUCTIONS") {
                in_full = true;
            }
            if t.starts_with("(*") {
                if !t.contains("*)") {
                    in_comment = true;
                }
                continue;
            }
            if t.starts_with('*') || t.is_empty() {
                continue;
            }
            if let Some((lhs, rhs)) = t.split_once("::=") {
                let lhs = lhs.trim().to_string();
                assert!(defined.insert(lhs.clone()), "duplicate grammar production: {lhs}");
                productions.push((lhs, rhs.to_string(), in_full));
            } else if let Some(last) = productions.last_mut() {
                // Continuation line (`|` alternatives / wrapped RHS).
                last.1.push(' ');
                last.1.push_str(t);
            }
        }
        assert!(!productions.is_empty(), "grammar.ebnf has no productions");

        for (lhs, rhs, is_full) in &productions {
            // Strip quoted terminals, then scan bare words.
            let mut bare = String::new();
            let mut in_q = false;
            for c in rhs.chars() {
                if c == '"' {
                    in_q = !in_q;
                } else if !in_q {
                    bare.push(c);
                }
            }
            for tok in bare.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-')) {
                if tok.is_empty() || lexical.contains(tok) || defined.contains(tok) {
                    continue;
                }
                if tok.chars().any(|c| c.is_ascii_lowercase()) {
                    panic!("grammar: production {lhs} references undefined nonterminal {tok}");
                }
            }
            let snake = lhs.replace('-', "_");
            if *is_full {
                // Full-language productions are anchored by spec_db FULL rows,
                // not by the Core DST generator (see std/spec_db.txt).
                assert!(
                    spec_db.contains(&format!("FULL {lhs} ")),
                    "full-language grammar production {lhs} has no FULL row in std/spec_db.txt"
                );
            } else {
                assert!(
                    gen_src.contains(lhs.as_str()) || gen_src.contains(&snake),
                    "grammar production {lhs} ({snake}) not covered by std/wrela_dst/gen.Wrela"
                );
            }
        }
    }

    #[test]
    fn packed_body_capacity_holds() {
        let src = repo_file("std/wrelac/arenas.Wrela");
        let consts = parse_consts(&src, "");
        // parse_consts with empty prefix keeps every const it can parse; pick the two we need.
        let node_cap = *consts.get("NODE_CAP").expect("NODE_CAP const") as i64;
        let body_mask = *consts.get("BODY_MASK").expect("BODY_MASK const") as i64;
        assert!(
            node_cap <= body_mask + 1,
            "NODE_CAP ({node_cap}) exceeds BODY_MASK+1 ({}): packed `(len<<20)|body` would corrupt",
            body_mask + 1
        );
        // The txt schema must list every kind in both tables.
        let txt = repo_file("std/ast_schema.txt");
        for (name, _) in COMPILER_NODES.iter().chain(SPEC_NODES.iter()) {
            assert!(txt.contains(name), "std/ast_schema.txt missing {name}");
        }
    }
}
