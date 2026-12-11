// SPDX-FileCopyrightText: 2026 purrdf contributors
// SPDX-License-Identifier: MIT OR Apache-2.0 OR MulanPSL-2.0

//! Recording of the data-graph reads a validation makes.
//!
//! A [`ReadSink`] installed on a [`ShaclDatasetView`] is told about every read the
//! view answers: each quad-pattern probe, each dictionary lookup (hit or miss), and
//! each read that is not expressible as a pattern, which is reported as "read
//! everything". [`ReadRecorder`] is the sink this crate ships; it turns the
//! view-local ids of those reads into term values, so a recorded [`ReadTrace`] can
//! be compared against a change to the graph without the view it was recorded on.
//!
//! [`PreparedValidator::validate_traced`](crate::engine::PreparedValidator::validate_traced)
//! scopes one trace to each `(shape, focus node)` result, one to each shape's
//! target resolution, and one to the binding every result reads through.
//!
//! # What a trace promises
//!
//! Let a result be computed over a graph `G` with trace `T`, and let `G'` differ
//! from `G` by a set of removed and added quads. If
//! [`ReadTrace::is_affected_by`] answers `false` for that change, every read in
//! `T` has the same answer over `G'`, so a deterministic evaluator that reads the
//! graph only through the recorded interface computes the same result over `G'`.
//!
//! The promise is stated over SETS of rows. A read whose consumer depends on row
//! order, on the clock, on entropy or on state outside the data graph cannot keep
//! it, and is recorded as "read everything": [`ReadTrace::everything`] then names
//! the reason and [`ReadTrace::is_affected_by`] answers `true` for every change.
//!
//! # Changed quads under the statement projection
//!
//! A view that projects RDF 1.2 statements reads a reifier declaration as the
//! triple `(reifier, rdf:reifies, triple term)` and an annotation as
//! `(reifier, predicate, object)`. A caller comparing a trace recorded on such a
//! view against a change must list changed reifier and annotation rows as
//! [`QuadValues`] of that form.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use ::purrdf_rdf::{
    BlankScope, FastSet, GraphMatch, QuadValues, RdfTextDirection, TermBox, TermId, TermValue,
};

use crate::data_view::ShaclDatasetView;
use crate::report::{ValidationReport, ValidationResult};
use crate::term::Term;

/// A dictionary lookup, as the view was asked it.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum TermLookup<'a> {
    /// An IRI, by spelling.
    Iri(&'a str),
    /// A scope-qualified blank node.
    Blank {
        /// The blank-node label.
        label: &'a str,
        /// The scope the label is local to.
        scope: BlankScope,
    },
    /// A literal, by its complete RDF 1.2 identity.
    Literal {
        /// The lexical form.
        lexical: &'a str,
        /// The datatype IRI.
        datatype: &'a str,
        /// The language tag, when there is one.
        language: Option<&'a str>,
        /// The base direction, when there is one.
        direction: Option<RdfTextDirection>,
    },
    /// A triple term, by the view-local ids of its constituents.
    Triple {
        /// The quoted subject.
        s: TermId,
        /// The quoted predicate.
        p: TermId,
        /// The quoted object.
        o: TermId,
    },
    /// Any term, by value.
    Value(&'a TermValue),
}

/// The receiver of every data-graph read a [`ShaclDatasetView`] answers while it
/// is installed ([`ShaclDatasetView::install_read_sink`]).
///
/// Ids are local to `view`; [`ShaclDatasetView::read_pattern`] and
/// [`ShaclDatasetView::lookup_value`] turn them into term values. A sink is
/// called on whichever thread performs the read, before the read is answered.
pub trait ReadSink: Send + Sync + fmt::Debug {
    /// A quad-pattern probe of `view`, with the logical pattern the view was asked.
    fn probe(
        &self,
        view: &ShaclDatasetView,
        s: Option<TermId>,
        p: Option<TermId>,
        o: Option<TermId>,
        g: GraphMatch,
    );

    /// A dictionary lookup of `view`, and whether the term was interned.
    fn term_lookup(&self, view: &ShaclDatasetView, term: TermLookup<'_>, found: bool);

    /// A read that no pattern describes, or one whose answer depends on more than
    /// the set of rows a pattern matches. `reason` names it.
    fn everything(&self, reason: &'static str);
}

/// The graph a recorded pattern reads, in the terms of the view's SOURCE dataset.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TraceGraph {
    /// Every graph, default and named.
    Any,
    /// The default graph alone.
    Default,
    /// One named graph.
    Named(TermValue),
}

/// Whether `quad` names `term` in any position, including inside a triple term
/// and as a literal's datatype: exactly the terms a dataset interns in order to
/// hold the quad.
#[must_use]
pub fn quad_mentions(quad: &QuadValues, term: &TermValue) -> bool {
    let mut pending: Vec<&TermValue> = vec![&quad.s, &quad.p, &quad.o];
    pending.extend(quad.g.as_ref());
    while let Some(current) = pending.pop() {
        if current == term {
            return true;
        }
        match current {
            TermValue::Literal { datatype, .. } => {
                if matches!(term, TermValue::Iri(iri) if iri == datatype) {
                    return true;
                }
            }
            TermValue::Triple { s, p, o } => {
                pending.push(s);
                pending.push(p);
                pending.push(o);
            }
            TermValue::Iri(_) | TermValue::Blank { .. } => {}
        }
    }
    false
}

/// One recorded quad-pattern read: a `None` position matched every term.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QuadPattern {
    /// The bound subject, if any.
    pub s: Option<TermValue>,
    /// The bound predicate, if any.
    pub p: Option<TermValue>,
    /// The bound object, if any.
    pub o: Option<TermValue>,
    /// The graph of the source dataset the pattern read.
    pub g: TraceGraph,
}

impl QuadPattern {
    /// Whether `quad` is a row this pattern reads.
    #[must_use]
    pub fn matches(&self, quad: &QuadValues) -> bool {
        let position = |bound: &Option<TermValue>, value: &TermValue| {
            bound.as_ref().is_none_or(|bound| bound == value)
        };
        let graph = match &self.g {
            TraceGraph::Any => true,
            TraceGraph::Default => quad.g.is_none(),
            TraceGraph::Named(name) => quad.g.as_ref() == Some(name),
        };
        graph
            && position(&self.s, &quad.s)
            && position(&self.p, &quad.p)
            && position(&self.o, &quad.o)
    }
}

/// The data-graph reads behind one result.
///
/// See the [module documentation](self) for what a trace promises.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReadTrace {
    /// Why this trace stands for "read everything", when it does.
    everything: Option<&'static str>,
    /// The quad patterns read.
    patterns: BTreeSet<QuadPattern>,
    /// The terms looked up in the dictionary, with whether each was interned.
    lookups: BTreeMap<TermValue, bool>,
}

impl ReadTrace {
    /// Why this trace stands for "read everything", or `None` when its patterns
    /// and lookups are the whole of what was read.
    #[must_use]
    pub const fn everything(&self) -> Option<&'static str> {
        self.everything
    }

    /// Whether this trace stands for "read everything".
    #[must_use]
    pub const fn is_everything(&self) -> bool {
        self.everything.is_some()
    }

    /// The quad patterns read, in a deterministic order. Empty for a trace that
    /// stands for "read everything".
    pub fn patterns(&self) -> impl Iterator<Item = &QuadPattern> + '_ {
        self.patterns.iter()
    }

    /// The dictionary lookups made, in a deterministic order, each with whether
    /// the term was interned. Empty for a trace that stands for "read everything".
    pub fn lookups(&self) -> impl Iterator<Item = (&TermValue, bool)> + '_ {
        self.lookups.iter().map(|(term, found)| (term, *found))
    }

    /// Mark this trace as "read everything" for `reason`, dropping its patterns
    /// and lookups. The first reason recorded is the one kept.
    pub fn record_everything(&mut self, reason: &'static str) {
        if self.everything.is_none() {
            self.everything = Some(reason);
        }
        self.patterns.clear();
        self.lookups.clear();
    }

    /// Add every read of `other` to this trace.
    pub fn merge(&mut self, other: &Self) {
        if self.everything.is_some() {
            return;
        }
        if let Some(reason) = other.everything {
            self.record_everything(reason);
            return;
        }
        self.patterns.extend(other.patterns.iter().cloned());
        for (term, found) in &other.lookups {
            self.record_lookup(term.clone(), *found);
        }
    }

    /// Record one pattern.
    fn record_pattern(&mut self, pattern: QuadPattern) {
        if self.everything.is_none() {
            self.patterns.insert(pattern);
        }
    }

    /// Record one lookup. Two views of one validation can disagree about a term
    /// (the SPARQL view may hold the shapes graph); a trace that saw both answers
    /// cannot state either, so it becomes "read everything".
    fn record_lookup(&mut self, term: TermValue, found: bool) {
        if self.everything.is_some() {
            return;
        }
        if self
            .lookups
            .insert(term, found)
            .is_some_and(|earlier| earlier != found)
        {
            self.record_everything("a term was interned by one view and not by another");
        }
    }

    /// Whether a change to the graph can alter any read of this trace.
    ///
    /// `removed` and `added` are the quads the change takes out of and puts into
    /// the source dataset. `interned_after` answers whether the changed dataset
    /// still interns a term; it is asked only about a term this trace found
    /// interned and a removed quad names, and a caller that cannot answer passes
    /// `|_| false`, which is the conservative answer.
    ///
    /// `true` when this trace stands for "read everything"; when a changed quad
    /// matches a recorded pattern; when an added quad names a term a lookup
    /// MISSED; or when a removed quad names a term a lookup found and
    /// `interned_after` says the term is gone.
    #[must_use]
    pub fn is_affected_by(
        &self,
        removed: &[QuadValues],
        added: &[QuadValues],
        interned_after: impl Fn(&TermValue) -> bool,
    ) -> bool {
        if self.everything.is_some() {
            return true;
        }
        let matched = |quad: &QuadValues| self.patterns.iter().any(|pattern| pattern.matches(quad));
        if removed.iter().any(matched) || added.iter().any(matched) {
            return true;
        }
        self.lookups.iter().any(|(term, found)| {
            if *found {
                removed.iter().any(|quad| quad_mentions(quad, term)) && !interned_after(term)
            } else {
                added.iter().any(|quad| quad_mentions(quad, term))
            }
        })
    }
}

/// The key one recorded probe is deduplicated under: the view's address and the
/// view-local pattern.
type ProbeKey = (
    usize,
    Option<TermId>,
    Option<TermId>,
    Option<TermId>,
    u8,
    Option<TermId>,
);

/// What a [`ReadRecorder`] has seen since it was last drained.
#[derive(Debug, Default)]
struct Recording {
    /// The probes already resolved into [`Self::trace`].
    seen: FastSet<ProbeKey>,
    /// The reads so far, as values.
    trace: ReadTrace,
}

/// The [`ReadSink`] this crate ships: it accumulates the reads it is told about
/// as a [`ReadTrace`] of term values, and hands them over on [`Self::take`].
///
/// One recorder may be installed on several views at once; reads of all of them
/// land in the same trace.
#[derive(Debug, Default)]
pub struct ReadRecorder {
    recording: Mutex<Recording>,
}

impl ReadRecorder {
    /// The recording, whether or not a reader panicked while holding it: a trace
    /// is plain data, so a poisoned lock still guards a usable value.
    fn recording(&self) -> MutexGuard<'_, Recording> {
        self.recording
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The reads recorded since the last call, leaving the recorder empty.
    #[must_use]
    pub fn take(&self) -> ReadTrace {
        std::mem::take(&mut *self.recording()).trace
    }
}

impl ReadSink for ReadRecorder {
    fn probe(
        &self,
        view: &ShaclDatasetView,
        s: Option<TermId>,
        p: Option<TermId>,
        o: Option<TermId>,
        g: GraphMatch,
    ) {
        let mut recording = self.recording();
        if recording.trace.is_everything() {
            return;
        }
        let (graph_kind, graph_id) = match g {
            GraphMatch::Any => (0, None),
            GraphMatch::Default => (1, None),
            GraphMatch::Named(id) => (2, Some(id)),
        };
        let key = (
            std::ptr::from_ref(view).addr(),
            s,
            p,
            o,
            graph_kind,
            graph_id,
        );
        if !recording.seen.insert(key) {
            return;
        }
        if let Some(pattern) = view.read_pattern(s, p, o, g) {
            recording.trace.record_pattern(pattern);
        }
    }

    fn term_lookup(&self, view: &ShaclDatasetView, term: TermLookup<'_>, found: bool) {
        let mut recording = self.recording();
        if recording.trace.is_everything() {
            return;
        }
        recording
            .trace
            .record_lookup(view.lookup_value(term), found);
    }

    fn everything(&self, reason: &'static str) {
        let mut recording = self.recording();
        recording.trace.record_everything(reason);
        recording.seen.clear();
    }
}

/// The slot a [`ShaclDatasetView`] keeps its installed [`ReadSink`] in.
///
/// A view allocates its slot when a sink is first installed, so a read of a view
/// that was never traced costs one atomic load, and a read of one that was costs
/// two; the lock is taken only while a sink is installed.
#[derive(Debug, Default)]
pub(crate) struct TraceSlot {
    /// Whether [`Self::sink`] holds a sink. Read on every probe and lookup.
    active: AtomicBool,
    /// The installed sink.
    sink: Mutex<Option<Arc<dyn ReadSink>>>,
}

impl TraceSlot {
    fn slot(&self) -> MutexGuard<'_, Option<Arc<dyn ReadSink>>> {
        self.sink.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether a sink is installed.
    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    /// The installed sink, if any.
    #[inline]
    pub(crate) fn sink(&self) -> Option<Arc<dyn ReadSink>> {
        if !self.is_active() {
            return None;
        }
        self.slot().clone()
    }

    /// Install `sink`, or return `None` when one is installed already.
    pub(crate) fn install(&self, sink: Arc<dyn ReadSink>) -> Option<ReadSinkGuard<'_>> {
        let mut slot = self.slot();
        if slot.is_some() {
            return None;
        }
        *slot = Some(sink);
        self.active.store(true, Ordering::Relaxed);
        drop(slot);
        Some(ReadSinkGuard { slot: self })
    }
}

/// An installed [`ReadSink`]: dropping it removes the sink from its view.
#[derive(Debug)]
#[must_use = "the sink is removed when this guard is dropped"]
pub struct ReadSinkGuard<'a> {
    slot: &'a TraceSlot,
}

impl Drop for ReadSinkGuard<'_> {
    fn drop(&mut self) {
        let mut slot = self.slot.slot();
        self.slot.active.store(false, Ordering::Relaxed);
        *slot = None;
    }
}

impl ShaclDatasetView {
    /// The recorded form of a probe of this view: its bound terms as values, and
    /// the graph of the SOURCE dataset it reads. `None` when the view answers the
    /// probe empty whatever the source holds (a named graph asked of a view that
    /// exposes none).
    ///
    /// A projected view reads every graph of its source, and a view of one
    /// selected graph reads that graph, whatever graph the probe named.
    #[must_use]
    pub fn read_pattern(
        &self,
        s: Option<TermId>,
        p: Option<TermId>,
        o: Option<TermId>,
        g: GraphMatch,
    ) -> Option<QuadPattern> {
        let graph = self.read_graph(g)?;
        Some(QuadPattern {
            s: s.map(|id| self.resident_value(id)),
            p: p.map(|id| self.resident_value(id)),
            o: o.map(|id| self.resident_value(id)),
            g: graph,
        })
    }

    /// The value a dictionary lookup of this view asked about.
    #[must_use]
    pub fn lookup_value(&self, term: TermLookup<'_>) -> TermValue {
        match term {
            TermLookup::Iri(iri) => TermValue::iri(iri),
            TermLookup::Blank { label, scope } => TermValue::Blank {
                label: label.to_owned(),
                scope,
            },
            TermLookup::Literal {
                lexical,
                datatype,
                language,
                direction,
            } => TermValue::Literal {
                lexical_form: lexical.to_owned(),
                datatype: datatype.to_owned(),
                language: language.map(str::to_owned),
                direction,
            },
            TermLookup::Triple { s, p, o } => TermValue::Triple {
                s: TermBox::new(self.resident_value(s)),
                p: TermBox::new(self.resident_value(p)),
                o: TermBox::new(self.resident_value(o)),
            },
            TermLookup::Value(value) => value.clone(),
        }
    }
}

/// One focus node of a traced validation: the results the shape produced for it
/// and the reads they were computed from.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TracedFocus {
    /// The focus node.
    pub focus: Term,
    /// The validation results of this `(shape, focus node)` pair, in the
    /// report's canonical order. Empty when the focus node conforms.
    pub results: Vec<ValidationResult>,
    /// The reads behind [`Self::results`], beside
    /// [`TracedValidation::binding`], which every pair also reads.
    pub trace: ReadTrace,
}

/// One active node shape of a traced validation.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TracedShape {
    /// The shape's node in the shapes graph.
    pub shape: Term,
    /// The reads that decided WHICH nodes are this shape's focus nodes, beside
    /// [`TracedValidation::binding`]. A change that affects it can add or remove
    /// focus nodes, so the shape's target set has to be resolved again.
    pub targets: ReadTrace,
    /// The shape's focus nodes, in canonical order.
    pub focus_nodes: Vec<TracedFocus>,
}

/// A validation with the reads behind each of its results
/// ([`PreparedValidator::validate_traced`](crate::engine::PreparedValidator::validate_traced)).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TracedValidation {
    /// The report [`PreparedValidator::validate`](crate::engine::PreparedValidator::validate)
    /// returns for the same binding.
    pub report: ValidationReport,
    /// The reads made once for the whole binding and consulted by every shape and
    /// focus node: the dictionary lookup of every term the shapes graph names.
    /// A change that affects it affects every result and every target set.
    pub binding: ReadTrace,
    /// Every active node shape, in shapes-graph order.
    pub shapes: Vec<TracedShape>,
}

impl TracedValidation {
    /// Whether a change can alter the results of the `(shape, focus node)` pair
    /// `focus` of `shape`: [`ReadTrace::is_affected_by`] over the binding's reads
    /// and the pair's own.
    #[must_use]
    pub fn is_focus_affected_by(
        &self,
        focus: &TracedFocus,
        removed: &[QuadValues],
        added: &[QuadValues],
        interned_after: impl Fn(&TermValue) -> bool,
    ) -> bool {
        self.binding.is_affected_by(removed, added, &interned_after)
            || focus.trace.is_affected_by(removed, added, &interned_after)
    }

    /// Whether a change can alter the focus-node set of `shape`:
    /// [`ReadTrace::is_affected_by`] over the binding's reads and the shape's
    /// target reads.
    #[must_use]
    pub fn are_targets_affected_by(
        &self,
        shape: &TracedShape,
        removed: &[QuadValues],
        added: &[QuadValues],
        interned_after: impl Fn(&TermValue) -> bool,
    ) -> bool {
        self.binding.is_affected_by(removed, added, &interned_after)
            || shape
                .targets
                .is_affected_by(removed, added, &interned_after)
    }
}
