//! Canonical spec database (`std/spec_db.txt`) completeness pins.
//!
//! `spec_db.txt` is the single declarative registry for invariants (INV-1..17),
//! fault classes, metamorphic law kernels, Core grammar coverage, full-language
//! anchors outside the locked oracle, optimizer counters, and boundary
//! obligations. These tests fail when any of those drift: a grammar production
//! without a PROD row, an invariant whose implementation anchor vanished, a
//! fault class whose error code no longer matches the oracle, a law kernel
//! token missing from `print.Wrela`, or a documented invariant missing from
//! `docs/SPEC_DB.md`. Adding a language feature without a database row (and
//! anchor) therefore breaks CI mechanically.

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    use std::path::PathBuf;

    fn repo_file(rel: &str) -> String {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        std::fs::read_to_string(root.join(rel))
            .unwrap_or_else(|e| panic!("{rel}: {e}"))
    }

    /// Non-comment, non-empty rows of spec_db.txt.
    fn db_rows() -> Vec<Vec<String>> {
        repo_file("std/spec_db.txt")
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with("//"))
            .map(|l| l.split_whitespace().map(str::to_string).collect())
            .collect()
    }

    fn rows_with(prefix: &str) -> Vec<Vec<String>> {
        db_rows().into_iter().filter(|r| r[0] == prefix).collect()
    }

    fn assert_anchor(file: &str, token: &str, what: &str) {
        let src = repo_file(file);
        assert!(
            src.contains(token),
            "spec_db anchor for {what}: token {token:?} not found in {file}"
        );
    }

    #[test]
    fn spec_db_invariants_contiguous_and_anchored() {
        let inv_rows: Vec<_> = db_rows()
            .into_iter()
            .filter(|r| r[0].starts_with("INV-"))
            .collect();
        assert_eq!(inv_rows.len(), 17, "expected INV-1..INV-17 rows");
        for (i, row) in inv_rows.iter().enumerate() {
            let expect_id = format!("INV-{}", i + 1);
            assert_eq!(row[0], expect_id, "INV rows must be contiguous from INV-1");
            assert_eq!(row.len(), 4, "INV row shape: INV-<n> <NAME> <file> <token>: {row:?}");
            assert_anchor(&row[2], &row[3], &row[0]);
        }
    }

    #[test]
    fn spec_db_fault_classes_match_oracle_errors() {
        let rows = rows_with("FAULT");
        assert_eq!(rows.len(), 18, "expected fault classes 0..17");
        let fault_src = repo_file("std/wrela_dst/fault.Wrela");
        let oracle_src = repo_file("std/wrela_spec/main.Wrela");
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row[1], i.to_string(), "FAULT rows must be contiguous from 0");
            let err = &row[2];
            assert!(err.starts_with("ERR_"), "FAULT err must be an ERR_* code: {err}");
            assert!(
                oracle_src.contains(&format!("const {err}")),
                "oracle must define {err}"
            );
            assert!(
                fault_src.contains(err.as_str()),
                "fault.Wrela must reference {err} (class {i})"
            );
        }
    }

    #[test]
    fn spec_db_law_kernels_match_print() {
        let rows = rows_with("LAW");
        assert_eq!(rows.len(), 10, "expected law kernel kinds 0..9");
        let print_src = repo_file("std/wrela_dst/print.Wrela");
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row[1], i.to_string(), "LAW rows must be contiguous from 0");
            // INV-<n> rows anchor by invariant id; OPT_PROD rows anchor by counter only.
            if row[2].starts_with("INV-") {
                assert!(
                    print_src.contains(&row[2]),
                    "LAW kind {i}: INV token {:?} not found in print.Wrela",
                    row[2]
                );
            }
            assert!(
                print_src.contains(&row[3]),
                "LAW kind {i}: token {:?} not found in print.Wrela",
                row[3]
            );
        }
    }

    #[test]
    fn spec_db_productions_match_core_grammar() {
        // Parse grammar productions exactly like ast_schema::grammar_covers_dst_generator,
        // splitting Core productions from the trailing FULL-LANGUAGE section.
        let grammar = repo_file("std/wrela_spec/grammar.ebnf");
        let mut productions = BTreeSet::new();
        let mut full_productions = BTreeSet::new();
        let mut in_full = false;
        for line in grammar.lines() {
            let t = line.trim_start();
            if t.contains("FULL-LANGUAGE PRODUCTIONS") {
                in_full = true;
                continue;
            }
            if t.starts_with("(*") || t.starts_with('*') || t.is_empty() {
                continue;
            }
            if let Some((lhs, _)) = t.split_once("::=") {
                if in_full {
                    full_productions.insert(lhs.trim().to_string());
                } else {
                    productions.insert(lhs.trim().to_string());
                }
            }
        }
        let mut db_prods = BTreeSet::new();
        for row in rows_with("PROD") {
            assert_eq!(row[2], "ORACLE", "Core PROD rows are oracle-covered: {row:?}");
            assert!(db_prods.insert(row[1].clone()), "duplicate PROD row {}", row[1]);
        }
        assert_eq!(
            db_prods, productions,
            "spec_db PROD rows must exactly cover Core grammar.ebnf productions \
             (missing: {:?}, extra: {:?})",
            productions.difference(&db_prods).collect::<Vec<_>>(),
            db_prods.difference(&productions).collect::<Vec<_>>()
        );
        // FULL rows must exactly cover the full-language grammar section.
        let db_full: BTreeSet<String> =
            rows_with("FULL").into_iter().map(|r| r[1].clone()).collect();
        assert_eq!(
            db_full, full_productions,
            "spec_db FULL rows must exactly cover grammar.ebnf FULL-LANGUAGE productions \
             (missing: {:?}, extra: {:?})",
            full_productions.difference(&db_full).collect::<Vec<_>>(),
            db_full.difference(&full_productions).collect::<Vec<_>>()
        );
    }

    #[test]
    fn spec_db_full_language_rows_anchored() {
        let rows = rows_with("FULL");
        assert!(!rows.is_empty(), "expected FULL rows outside the Core oracle");
        let mut seen = BTreeSet::new();
        for row in &rows {
            assert_eq!(row.len(), 5, "FULL row shape: FULL <prod> <class> <file> <token>: {row:?}");
            assert!(
                ["ORACLE", "LAW", "PARITY", "GOLDEN"].contains(&row[2].as_str()),
                "FULL coverage class must be ORACLE/LAW/PARITY/GOLDEN: {row:?}"
            );
            assert!(seen.insert(row[1].clone()), "duplicate FULL row {}", row[1]);
            assert_anchor(&row[3], &row[4], &row[1]);
        }
    }

    #[test]
    fn spec_db_opt_counters_match_compiler_arenas() {
        let arenas = repo_file("std/wrelac/arenas.Wrela");
        for prefix in ["OPT", "OPT2"] {
            for row in rows_with(prefix) {
                assert!(
                    arenas.contains(&row[2]),
                    "{prefix} counter {} ({}) not found in std/wrelac/arenas.Wrela",
                    row[1], row[2]
                );
            }
        }
        assert_eq!(rows_with("OPT").len(), 15, "opt_stats[1..15]");
        assert_eq!(rows_with("OPT2").len(), 9, "opt_stats2[0..8]");
    }

    #[test]
    fn spec_db_obligations_anchored() {
        let rows = rows_with("OBLIG");
        assert!(!rows.is_empty(), "expected boundary obligations");
        let mut by_name: HashMap<String, String> = HashMap::new();
        for row in &rows {
            // Token is the remainder of the line (may contain spaces/backticks).
            let token = row[3..].join(" ");
            assert_anchor(&row[2], &token, &row[1]);
            by_name.insert(row[1].clone(), token);
        }
        for required in [
            "bce_ihi_eq_dlen",
            "bce_ilo_eq_minus1",
            "shift_bounds_31_63",
            "corner_i32_values",
            "spec_gen_nonleaf",
        ] {
            assert!(by_name.contains_key(required), "missing obligation {required}");
        }
    }

    #[test]
    fn spec_db_adv_families_match_generator() {
        let rows = rows_with("ADV");
        assert_eq!(rows.len(), 6, "expected adv families 0..5 (A-F)");
        let adv_src = repo_file("std/wrela_dst/adv_gen.Wrela");
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row[1], i.to_string(), "ADV rows must be contiguous from 0");
            assert_eq!(
                row[2],
                format!("cov_hit({})", 176 + i),
                "ADV fam {i} must anchor its ledger slot token"
            );
            assert!(
                adv_src.contains(&row[2]),
                "adv_gen.Wrela must contain {} for family {i}",
                row[2]
            );
        }
    }

    #[test]
    fn spec_db_gen_rows_match_generated_tables() {
        use std::collections::HashMap;
        let id_by_name: HashMap<&str, i32> = crate::ast_schema::SPEC_NODES
            .iter()
            .map(|(n, id)| (*n, *id))
            .collect();
        let rows = rows_with("GEN");
        assert!(!rows.is_empty(), "expected GEN generation rows");
        let tables = repo_file("std/wrela_dst/spec_tables.Wrela");
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row.len(), 4, "GEN row shape: GEN <NK_name> <pattern> <class>: {row:?}");
            let id = id_by_name
                .get(row[1].as_str())
                .unwrap_or_else(|| panic!("GEN kind {} not in SPEC_NODES schema", row[1]));
            for expect in [
                format!("genkinds[{i}] = {id};"),
                format!("genpat[{id}] = {};", row[2]),
                format!("gencls[{id}] = {};", row[3]),
            ] {
                assert!(
                    tables.contains(&expect),
                    "spec_tables.Wrela must contain generated line {expect:?} (GEN row {})",
                    row[1]
                );
            }
        }
        assert!(
            tables.contains(&format!("SPEC_GEN_NKINDS: i32 = {};", rows.len())),
            "SPEC_GEN_NKINDS must equal GEN row count {}",
            rows.len()
        );
    }

    #[test]
    fn spec_db_docs_pin_every_invariant() {
        let docs = repo_file("docs/SPEC_DB.md");
        let mut ids = BTreeMap::new();
        for row in db_rows().into_iter().filter(|r| r[0].starts_with("INV-")) {
            ids.insert(row[0].clone(), row[1].clone());
        }
        for (id, name) in &ids {
            assert!(docs.contains(id.as_str()), "docs/SPEC_DB.md must mention {id}");
            assert!(docs.contains(name.as_str()), "docs/SPEC_DB.md must mention {name} ({id})");
        }
    }
}
