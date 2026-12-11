// SPDX-FileCopyrightText: 2026 purrdf contributors
// SPDX-License-Identifier: MIT OR Apache-2.0 OR MulanPSL-2.0

//! The read trace of a validation (`purrdf_shapes::read_trace`), end to end.
//!
//! The property under test: a `(shape, focus node)` result computed over a graph
//! `G` may be kept for an edited graph `G'` whenever the result's trace says the
//! edit touches none of its reads. Every test compares a kept result against a
//! fresh validation of `G'`, so a read the recorder never saw shows up as a kept
//! result that the fresh validation contradicts.
//!
//! * The hand-written cases pair an edit no trace matches (the results are kept,
//!   and equal the fresh ones) with an edit a trace matches (the result is
//!   reported affected, and really does change).
//! * `no_read_bypasses_the_recorder_on_the_conformance_corpora` removes and
//!   re-adds every quad of every data graph of the vendored W3C and first-party
//!   suites, one at a time, and holds every kept result and every kept target set
//!   to the fresh validation. A read path that bypasses the recorder makes some
//!   result depend on a quad its trace does not name, and removing or adding
//!   that quad fails the test.
//! * A construct the recorder cannot bound (a SPARQL constraint or target, a
//!   `sh:uniqueValuesFor` grouping, a node expression) must be recorded as "read
//!   everything", beside a neighbouring shape that must not be.
//!
//! Fixture IRIs are under `example.org`: PurRDF mints no vocabulary IRIs.

#[path = "support/turtle.rs"]
mod turtle;

use std::collections::BTreeMap;
use std::sync::Arc;

use purrdf_rdf::{DatasetMut, MutableDataset, QuadValues, RdfDataset, TermValue};
use purrdf_shapes::data_view::ShaclDatasetView;
use purrdf_shapes::engine::{PreparedShapes, project_dataset};
use purrdf_shapes::read_trace::{
    ReadRecorder, ReadSink, ReadTrace, TraceGraph, TracedShape, TracedValidation, quad_mentions,
};
use purrdf_shapes::report::ValidationResult;
use purrdf_shapes::shacl_corpora::shacl12::{Body, shacl12_cases};
use purrdf_shapes::shacl_corpora::{file_iri, first_party_cases, parse_turtle_file, w3c_cases};
use purrdf_shapes::shapes::Shapes;

const PREFIXES: &str = "
@prefix ex:   <http://example.org/ns#> .
@prefix rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix sh:   <http://www.w3.org/ns/shacl#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .
";

const EX: &str = "http://example.org/ns#";

/// `ex:local` as a term value.
macro_rules! ex {
    ($local:literal) => {
        TermValue::iri(concat!("http://example.org/ns#", $local))
    };
}

/// The triple `(ex:s, ex:p, ex:o)` of the default graph.
fn triple(s: &str, p: &str, o: &str) -> QuadValues {
    let [s, p, o] = [s, p, o].map(|local| TermValue::iri(format!("{EX}{local}")));
    QuadValues::triple(s, p, o)
}

/// The results of one pair, as comparable text.
fn rendered(results: &[ValidationResult]) -> Vec<String> {
    results.iter().map(|result| format!("{result:?}")).collect()
}

/// A SHACL-projected data graph: plain default-graph quads, which is what a
/// binding reads and what an edit is stated over here.
fn projected(data: &RdfDataset) -> Arc<RdfDataset> {
    project_dataset(data).expect("the data graph projects")
}

/// `base` with `removed` taken out and `added` put in.
fn edited(base: &Arc<RdfDataset>, removed: &[QuadValues], added: &[QuadValues]) -> Arc<RdfDataset> {
    let mut mutation = MutableDataset::new(Arc::clone(base));
    for quad in removed {
        assert!(
            mutation.remove(quad),
            "the removed quad is in the graph: {quad:?}"
        );
    }
    for quad in added {
        assert!(
            mutation
                .insert(quad.clone())
                .expect("the added quad is admissible"),
            "the added quad is new: {quad:?}"
        );
    }
    projected(&mutation.freeze().expect("the edited graph freezes"))
}

/// Validate `data` with tracing, and hold the traced report to the untraced one.
fn traced(prepared: &PreparedShapes, data: &Arc<RdfDataset>) -> Result<TracedValidation, String> {
    let validator = prepared
        .bind_projected_dataset(Arc::clone(data))
        .map_err(String::from)?;
    let traced = validator.validate_traced()?;
    let plain = validator.validate()?;
    assert_eq!(
        rendered(&traced.report.results),
        rendered(&plain.results),
        "a traced validation reports what an untraced one does"
    );
    assert_eq!(traced.report.conforms, plain.conforms);
    let by_pair: usize = traced
        .shapes
        .iter()
        .flat_map(|shape| &shape.focus_nodes)
        .map(|focus| focus.results.len())
        .sum();
    assert_eq!(
        by_pair,
        plain.results.len(),
        "the per-pair results are the report's results"
    );
    Ok(traced)
}

/// What one comparison of a stored validation against a fresh one found.
#[derive(Debug, Default, Clone, Copy)]
struct Tally {
    /// Pairs whose trace the edit does not touch: kept, and checked equal.
    kept: usize,
    /// Pairs whose trace the edit touches.
    affected: usize,
    /// Pairs whose trace stands for "read everything".
    unbounded: usize,
    /// Target sets the edit does not touch: kept, and checked equal.
    targets_kept: usize,
}

impl Tally {
    fn add(&mut self, other: Self) {
        self.kept += other.kept;
        self.affected += other.affected;
        self.unbounded += other.unbounded;
        self.targets_kept += other.targets_kept;
    }
}

fn focus_terms(shape: &TracedShape) -> Vec<String> {
    shape
        .focus_nodes
        .iter()
        .map(|focus| focus.focus.to_string())
        .collect()
}

/// Hold every result and target set of `stored` that the edit leaves untouched
/// to the `fresh` validation of the edited graph `after`.
fn compare(
    stored: &TracedValidation,
    fresh: &TracedValidation,
    after: &RdfDataset,
    removed: &[QuadValues],
    added: &[QuadValues],
) -> Result<Tally, String> {
    let interned_after = |term: &TermValue| after.term_id_by_value(term).is_some();
    let fresh_shapes: BTreeMap<String, &TracedShape> = fresh
        .shapes
        .iter()
        .map(|shape| (shape.shape.to_string(), shape))
        .collect();
    let mut tally = Tally::default();
    for shape in &stored.shapes {
        let name = shape.shape.to_string();
        let fresh_shape = fresh_shapes
            .get(&name)
            .ok_or_else(|| format!("shape {name} is missing from the fresh validation"))?;
        let targets_affected =
            stored.are_targets_affected_by(shape, removed, added, interned_after);
        if !targets_affected {
            tally.targets_kept += 1;
            if focus_terms(shape) != focus_terms(fresh_shape) {
                return Err(format!(
                    "shape {name}: the target trace is untouched by the edit, but the focus \
                     nodes moved from {:?} to {:?}\n  target trace: {:?}",
                    focus_terms(shape),
                    focus_terms(fresh_shape),
                    shape.targets
                ));
            }
        }
        let fresh_results: BTreeMap<String, Vec<String>> = fresh_shape
            .focus_nodes
            .iter()
            .map(|focus| (focus.focus.to_string(), rendered(&focus.results)))
            .collect();
        for focus in &shape.focus_nodes {
            if focus.trace.is_everything() || stored.binding.is_everything() {
                tally.unbounded += 1;
                continue;
            }
            if stored.is_focus_affected_by(focus, removed, added, interned_after) {
                tally.affected += 1;
                continue;
            }
            let node = focus.focus.to_string();
            let Some(fresh) = fresh_results.get(&node) else {
                // The node left the target set; the target trace must have said so.
                if targets_affected {
                    continue;
                }
                return Err(format!(
                    "shape {name}: focus node {node} vanished unannounced"
                ));
            };
            if &rendered(&focus.results) != fresh {
                return Err(format!(
                    "shape {name}, focus node {node}: the trace is untouched by the edit, but \
                     the results changed\n  stored: {:?}\n  fresh:  {fresh:?}\n  trace: {:?}",
                    rendered(&focus.results),
                    focus.trace
                ));
            }
            tally.kept += 1;
        }
    }
    Ok(tally)
}

/// The traced focus node `local` of the first shape of `validation`.
fn focus<'a>(
    validation: &'a TracedValidation,
    local: &str,
) -> &'a purrdf_shapes::read_trace::TracedFocus {
    let wanted = format!("<{EX}{local}>");
    validation
        .shapes
        .iter()
        .flat_map(|shape| &shape.focus_nodes)
        .find(|focus| focus.focus.to_string() == wanted)
        .unwrap_or_else(|| panic!("{wanted} is a focus node"))
}

const PERSON_SHAPES: &str = "
ex:PersonShape a sh:NodeShape ;
    sh:targetClass ex:Person ;
    sh:property [ sh:path ex:name ; sh:minCount 1 ; sh:datatype xsd:string ] ;
    sh:property [ sh:path ex:knows ; sh:class ex:Person ] ;
    sh:property [ sh:path ( ex:worksFor ex:locatedIn ) ; sh:maxCount 1 ] ;
    sh:property [ sh:path [ sh:inversePath ex:manages ] ; sh:maxCount 1 ] .
";

const PERSON_DATA: &str = "
ex:Employee rdfs:subClassOf ex:Person .
ex:alice a ex:Person ; ex:name \"Alice\" ; ex:knows ex:bob ; ex:worksFor ex:acme .
ex:bob a ex:Employee ; ex:name \"Bob\" .
ex:carol a ex:Person ; ex:name \"Carol\" ; ex:nick ex:caz .
ex:acme ex:locatedIn ex:paris .
ex:dave ex:nick ex:dee .
";

fn person_fixture() -> (PreparedShapes, Arc<RdfDataset>) {
    let shapes: Shapes = turtle::loads(PREFIXES, PERSON_SHAPES);
    let data = projected(&turtle::data(PREFIXES, PERSON_DATA));
    (PreparedShapes::new(Arc::new(shapes)), data)
}

/// (a) An edit no trace matches keeps every stored result, and each kept result
/// equals the fresh validation of the edited graph.
#[test]
fn results_whose_trace_the_edit_misses_equal_a_fresh_validation() {
    let (prepared, before) = person_fixture();
    let stored = traced(&prepared, &before).expect("the base validates");
    assert!(stored.report.conforms, "{:?}", stored.report.results);
    assert!(!stored.binding.is_everything());

    // Triples about nodes and predicates no shape reads.
    let removed = [
        triple("dave", "nick", "dee"),
        triple("carol", "nick", "caz"),
    ];
    let added = [triple("dave", "nick", "dd"), triple("erin", "nick", "ee")];
    let after = edited(&before, &removed, &added);
    let fresh = traced(&prepared, &after).expect("the edited graph validates");

    let tally = compare(&stored, &fresh, &after, &removed, &added).expect("kept results hold");
    assert_eq!(
        tally.kept, 3,
        "alice, bob and carol are all kept: {tally:?}"
    );
    assert_eq!(tally.affected, 0);
    assert_eq!(tally.unbounded, 0);
    assert_eq!(tally.targets_kept, 1);
}

/// (b) An edit that matches a recorded pattern is reported as affecting exactly
/// the results that read it, and those results really do change.
#[test]
fn an_edit_matching_a_recorded_pattern_is_detected() {
    let (prepared, before) = person_fixture();
    let stored = traced(&prepared, &before).expect("the base validates");

    // carol loses her only name: her own result changes, nobody else's does.
    let removed = [QuadValues::triple(
        ex!("carol"),
        ex!("name"),
        TermValue::simple_literal("Carol"),
    )];
    let after = edited(&before, &removed, &[]);
    let fresh = traced(&prepared, &after).expect("the edited graph validates");
    let interned = |term: &TermValue| after.term_id_by_value(term).is_some();
    assert!(stored.is_focus_affected_by(focus(&stored, "carol"), &removed, &[], interned));
    assert!(!stored.is_focus_affected_by(focus(&stored, "alice"), &removed, &[], interned));
    assert!(!stored.is_focus_affected_by(focus(&stored, "bob"), &removed, &[], interned));
    assert!(focus(&stored, "carol").results.is_empty());
    assert_eq!(
        focus(&fresh, "carol").results.len(),
        1,
        "carol now violates"
    );
    let tally = compare(&stored, &fresh, &after, &removed, &[]).expect("kept results hold");
    assert_eq!((tally.kept, tally.affected), (2, 1), "{tally:?}");

    // bob stops being a Person: alice's `sh:class` result read his types, and the
    // target set read them too.
    let removed = [QuadValues::triple(
        ex!("bob"),
        TermValue::iri(purrdf_iri::vocab::rdf::TYPE),
        ex!("Employee"),
    )];
    let after = edited(&before, &removed, &[]);
    let fresh = traced(&prepared, &after).expect("the edited graph validates");
    let interned = |term: &TermValue| after.term_id_by_value(term).is_some();
    assert!(stored.is_focus_affected_by(focus(&stored, "alice"), &removed, &[], interned));
    assert!(
        !stored.is_focus_affected_by(focus(&stored, "carol"), &removed, &[], interned),
        "{:?}",
        focus(&stored, "carol").trace
    );
    assert!(stored.are_targets_affected_by(&stored.shapes[0], &removed, &[], interned));
    assert_eq!(
        focus(&fresh, "alice").results.len(),
        1,
        "alice now violates"
    );
    assert_eq!(
        fresh.shapes[0].focus_nodes.len(),
        2,
        "bob left the target set"
    );
    compare(&stored, &fresh, &after, &removed, &[]).expect("kept results hold");

    // The subclass edge the class answer walked is a recorded read as well.
    let removed = [QuadValues::triple(
        ex!("Employee"),
        TermValue::iri(purrdf_iri::vocab::rdfs::SUB_CLASS_OF),
        ex!("Person"),
    )];
    let after = edited(&before, &removed, &[]);
    let fresh = traced(&prepared, &after).expect("the edited graph validates");
    let interned = |term: &TermValue| after.term_id_by_value(term).is_some();
    assert!(stored.is_focus_affected_by(focus(&stored, "alice"), &removed, &[], interned));
    // It was also the graph's ONLY `rdfs:subClassOf` triple, so the edited graph
    // no longer interns that term: the binding found it interned, and every
    // result reads through the binding. carol's own trace does not name the edge,
    // but she is reported affected, which is the safe direction.
    assert!(
        !focus(&stored, "carol")
            .trace
            .is_affected_by(&removed, &[], interned)
    );
    assert!(stored.binding.is_affected_by(&removed, &[], interned));
    assert!(stored.is_focus_affected_by(focus(&stored, "carol"), &removed, &[], interned));
    assert_eq!(
        focus(&fresh, "alice").results.len(),
        1,
        "alice now violates"
    );
    compare(&stored, &fresh, &after, &removed, &[]).expect("kept results hold");
}

/// A dictionary MISS is a read: the base graph interns no `ex:manages`, so no
/// probe for it was ever made, and the first triple that uses it has to be seen.
#[test]
fn a_term_the_graph_starts_to_intern_is_detected() {
    let (prepared, before) = person_fixture();
    let stored = traced(&prepared, &before).expect("the base validates");
    let manages = ex!("manages");
    assert!(
        stored
            .binding
            .lookups()
            .any(|(term, found)| term == &manages && !found),
        "the binding recorded the miss"
    );

    let added = [
        triple("zed", "manages", "alice"),
        triple("yan", "manages", "alice"),
    ];
    assert!(quad_mentions(&added[0], &manages));
    let after = edited(&before, &[], &added);
    let fresh = traced(&prepared, &after).expect("the edited graph validates");
    let interned = |term: &TermValue| after.term_id_by_value(term).is_some();
    for local in ["alice", "bob", "carol"] {
        assert!(stored.is_focus_affected_by(focus(&stored, local), &[], &added, interned));
    }
    assert_eq!(
        focus(&fresh, "alice").results.len(),
        1,
        "alice has two managers"
    );
    // The reverse edit removes the last mention of the term, which a trace that
    // found it interned has to notice as well.
    let interned = |term: &TermValue| before.term_id_by_value(term).is_some();
    assert!(fresh.is_focus_affected_by(focus(&fresh, "alice"), &added, &[], interned));
    assert!(fresh.is_focus_affected_by(focus(&fresh, "carol"), &added, &[], interned));
}

/// What the recorder writes down for a plain property shape: patterns over term
/// VALUES in the source graph's terms, and nothing unbounded.
#[test]
fn a_trace_names_the_patterns_read_by_value() {
    let (prepared, before) = person_fixture();
    let stored = traced(&prepared, &before).expect("the base validates");
    let alice = &focus(&stored, "alice").trace;
    assert_eq!(alice.everything(), None);
    let has = |s: TermValue, p: TermValue| {
        alice
            .patterns()
            .any(|pattern| pattern.s.as_ref() == Some(&s) && pattern.p.as_ref() == Some(&p))
    };
    assert!(has(ex!("alice"), ex!("name")), "{alice:?}");
    assert!(has(ex!("alice"), ex!("knows")), "{alice:?}");
    assert!(has(ex!("alice"), ex!("worksFor")), "{alice:?}");
    assert!(has(ex!("acme"), ex!("locatedIn")), "{alice:?}");
    // A binding over an already-projected dataset reads it unprojected, so each
    // pattern names the graph it was asked for; none names a graph by IRI.
    assert!(
        alice
            .patterns()
            .all(|pattern| matches!(pattern.g, TraceGraph::Any | TraceGraph::Default))
    );
    assert!(
        alice
            .patterns()
            .all(|pattern| pattern.s != Some(ex!("carol"))),
        "alice's result read nothing about carol: {alice:?}"
    );
}

const UNBOUNDED_SHAPES: &str = "
ex:PlainShape a sh:NodeShape ;
    sh:targetClass ex:Person ;
    sh:property [ sh:path ex:name ; sh:minCount 1 ] .

ex:QueryShape a sh:NodeShape ;
    sh:targetClass ex:Person ;
    sh:sparql [
        sh:message \"a person must not name themselves\" ;
        sh:select \"\"\"
            SELECT $this WHERE { $this <http://example.org/ns#knows> $this }
        \"\"\" ;
    ] .

ex:QueryTargetShape a sh:NodeShape ;
    sh:target [
        a sh:SPARQLTarget ;
        sh:select \"\"\"
            SELECT ?this WHERE { ?this <http://example.org/ns#name> ?name }
        \"\"\" ;
    ] ;
    sh:property [ sh:path ex:name ; sh:maxCount 1 ] .

ex:UniqueShape a sh:NodeShape ;
    sh:targetClass ex:Person ;
    sh:uniqueValuesFor ( ex:name ) .
";

/// A construct whose reads no set of patterns describes is recorded as "read
/// everything", and the plain shape beside it is not.
#[test]
fn unbounded_constructs_read_everything() {
    let shapes: Shapes = turtle::loads(PREFIXES, UNBOUNDED_SHAPES);
    let prepared = PreparedShapes::new(Arc::new(shapes));
    let data = projected(&turtle::data(PREFIXES, PERSON_DATA));
    let stored = traced(&prepared, &data).expect("the base validates");
    let shape = |local: &str| {
        let wanted = format!("<{EX}{local}>");
        stored
            .shapes
            .iter()
            .find(|shape| shape.shape.to_string() == wanted)
            .unwrap_or_else(|| panic!("{wanted} is a traced shape"))
    };
    let unrelated = [triple("dave", "nick", "dee")];

    // The control: a Core shape is bounded, and an unrelated edit leaves it alone.
    assert!(!stored.binding.is_everything());
    let plain = shape("PlainShape");
    assert_eq!(plain.focus_nodes.len(), 3);
    assert!(!plain.targets.is_everything());
    for focus in &plain.focus_nodes {
        assert_eq!(focus.trace.everything(), None, "{}", focus.focus);
        assert!(!stored.is_focus_affected_by(focus, &unrelated, &[], |_| true));
    }

    // `sh:sparql`: every result of the shape read everything; its Core target
    // did not.
    let query = shape("QueryShape");
    assert_eq!(query.focus_nodes.len(), 3);
    assert!(!query.targets.is_everything());
    for focus in &query.focus_nodes {
        let reason = focus
            .trace
            .everything()
            .expect("a SPARQL constraint is unbounded");
        assert!(reason.contains("SPARQL"), "{reason}");
        assert_eq!(focus.trace.patterns().count(), 0);
        assert!(stored.is_focus_affected_by(focus, &unrelated, &[], |_| true));
        assert!(stored.is_focus_affected_by(focus, &[], &[], |_| true));
    }

    // A SPARQL target: the TARGET SET read everything, while the Core constraint
    // evaluated on each focus node is bounded.
    let target = shape("QueryTargetShape");
    assert!(
        target
            .targets
            .everything()
            .is_some_and(|reason| reason.contains("SPARQL"))
    );
    assert_eq!(target.focus_nodes.len(), 3);
    assert!(stored.are_targets_affected_by(target, &unrelated, &[], |_| true));
    for focus in &target.focus_nodes {
        assert_eq!(focus.trace.everything(), None, "{}", focus.focus);
    }

    // `sh:uniqueValuesFor` compares a node with every other target.
    let unique = shape("UniqueShape");
    for focus in &unique.focus_nodes {
        let reason = focus
            .trace
            .everything()
            .expect("a unique-values grouping is unbounded");
        assert!(reason.contains("uniqueValuesFor"), "{reason}");
    }
}

/// A sink is installed for one recording at a time, is told about probes and
/// lookups while installed, and hears nothing once its guard is dropped.
#[test]
fn a_sink_hears_reads_only_while_installed() {
    use purrdf_rdf::{DatasetView, GraphMatch};
    use purrdf_shapes::data_view::ShaclRead;

    let data = projected(&turtle::data(PREFIXES, PERSON_DATA));
    let view = ShaclDatasetView::project(Arc::clone(&data));
    let name = view
        .term_id_by_iri(&format!("{EX}name"))
        .expect("ex:name is interned");

    let recorder = Arc::new(ReadRecorder::default());
    let sink: Arc<dyn ReadSink> = Arc::clone(&recorder) as Arc<dyn ReadSink>;
    {
        let _installed = view
            .install_read_sink(Arc::clone(&sink))
            .expect("the slot is free");
        assert!(
            view.install_read_sink(Arc::clone(&sink)).is_none(),
            "a second recording is refused while the first is installed"
        );
        // A consumer that stops at the first row has still read the pattern.
        let _ = view
            .quads_for_pattern(None, Some(name), None, GraphMatch::Default)
            .next();
        assert!(view.term_id_by_iri(&format!("{EX}absent")).is_none());
    }
    let trace: ReadTrace = recorder.take();
    assert_eq!(trace.everything(), None);
    let patterns: Vec<_> = trace.patterns().collect();
    assert_eq!(patterns.len(), 1, "{trace:?}");
    assert_eq!(patterns[0].p, Some(ex!("name")));
    assert_eq!((&patterns[0].s, &patterns[0].o), (&None, &None));
    assert_eq!(
        trace.lookups().collect::<Vec<_>>(),
        vec![(&ex!("absent"), false)],
        "the miss is recorded; the lookup made before the install is not"
    );

    // Uninstalled: reads are answered and nothing is recorded.
    assert_eq!(
        view.quads_for_pattern(None, Some(name), None, GraphMatch::Default)
            .count(),
        3
    );
    let _ = view.term_count();
    assert_eq!(recorder.take(), ReadTrace::default());

    // Installed again, a read no pattern describes is "read everything".
    let _installed = view
        .install_read_sink(sink)
        .expect("the slot is free again");
    let _ = view.term_count();
    assert!(recorder.take().is_everything());
}

/// One corpus case: a shapes graph and the data graph it is validated over.
struct Case {
    id: String,
    prepared: PreparedShapes,
    data: Arc<RdfDataset>,
}

/// Load a case, or `None` when its shapes graph is one the loader refuses (the
/// suites hold cases that expect exactly that).
fn load_case(
    id: String,
    shapes_path: &std::path::Path,
    data_path: &std::path::Path,
    shapes_graph_iri: Option<String>,
) -> Option<Case> {
    let text = std::fs::read_to_string(shapes_path).ok()?;
    let document =
        purrdf_shapes::text_ingest::parse_turtle_document(&text, Some(&file_iri(shapes_path)))
            .ok()?;
    let shapes = purrdf_shapes::shapes::from_dataset_with_base(
        &document.dataset,
        None,
        &document.prefixes,
        None,
        shapes_graph_iri,
        &purrdf_shapes::ShapesImports::new(),
    )
    .ok()?;
    let data = if data_path == shapes_path {
        document.dataset
    } else {
        parse_turtle_file(data_path).ok()?
    };
    Some(Case {
        id,
        prepared: PreparedShapes::new(Arc::new(shapes)),
        data: project_dataset(&data).ok()?,
    })
}

/// Remove, and then re-add, every quad of the case's data graph, one at a time,
/// holding everything the traces keep to the fresh validation.
fn sweep(case: &Case, failures: &mut Vec<String>) -> Tally {
    let mut tally = Tally::default();
    // A case whose base graph does not validate has no results to keep.
    let Ok(stored) = traced(&case.prepared, &case.data) else {
        return tally;
    };
    for quad in QuadValues::surface_of(&case.data) {
        let change = [quad];
        let after = edited(&case.data, &change, &[]);
        // An edit that makes validation fail outright leaves nothing to compare.
        let Ok(fresh) = traced(&case.prepared, &after) else {
            continue;
        };
        for (direction, outcome) in [
            ("removing", compare(&stored, &fresh, &after, &change, &[])),
            ("adding", compare(&fresh, &stored, &case.data, &[], &change)),
        ] {
            match outcome {
                Ok(found) => tally.add(found),
                Err(error) => {
                    failures.push(format!(
                        "[{}] {direction} {:?}: {error}",
                        case.id, change[0]
                    ));
                }
            }
        }
    }
    tally
}

/// The bypass detector. Every data-graph read a result depends on must be in its
/// trace, or the result is recorded as "read everything": so removing or adding
/// any ONE quad either touches the trace or leaves the result as it was.
#[test]
fn no_read_bypasses_the_recorder_on_the_conformance_corpora() {
    let mut cases: Vec<Case> = Vec::new();
    for tc in w3c_cases() {
        cases.extend(load_case(
            format!("w3c/{}", tc.id),
            &tc.shapes_path,
            &tc.data_path,
            tc.shapes_graph_iri.clone(),
        ));
    }
    for case in shacl12_cases() {
        if let Body::Validate(tc) = &case.body {
            cases.extend(load_case(
                format!("w3c12/{}", case.id),
                &tc.shapes_path,
                &tc.data_path,
                tc.shapes_graph_iri.clone(),
            ));
        }
    }
    for case in first_party_cases() {
        cases.extend(load_case(
            format!("corpus/{}", case.name),
            &case.shapes_path,
            &case.data_path,
            None,
        ));
    }
    // 364 cases load today; a corpus that silently loses cases fails here.
    assert!(
        cases.len() >= 360,
        "the corpora loaded: {} cases",
        cases.len()
    );

    let mut failures = Vec::new();
    let mut total = Tally::default();
    for case in &cases {
        total.add(sweep(case, &mut failures));
    }
    println!(
        "read-trace sweep over {} cases: {} results kept and equal, {} affected, {} read \
         everything, {} target sets kept and equal",
        cases.len(),
        total.kept,
        total.affected,
        total.unbounded,
        total.targets_kept
    );
    assert!(
        failures.is_empty(),
        "{} kept result(s) contradicted by a fresh validation:\n{}",
        failures.len(),
        failures
            .iter()
            .take(20)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n\n")
    );
    // The sweep is not vacuous: most results are bounded and kept, some edits do
    // touch a trace, and some target sets are kept.
    assert!(total.kept > 10_000, "{total:?}");
    assert!(total.affected > 1_000, "{total:?}");
    assert!(total.targets_kept > 10_000, "{total:?}");
}
