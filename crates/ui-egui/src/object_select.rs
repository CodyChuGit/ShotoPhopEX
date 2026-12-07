//! The Object Selection tool's SAM 3.1 mode (ShotoPhopEX): with a generative server that
//! answers, the tool works the way the detector wants to be used.
//!
//! - **Object finder**: when the pointer rests over the picture the detector is asked what a
//!   click there would select (`select.probe`, a quiet background job that selects nothing) and
//!   the answer tints the object under the pointer, as Photoshop's Object Finder does. The click
//!   that follows applies that probe without another round trip (`select.byPoint {probe}`).
//! - **Click** selects the object under the pointer; **drag** a box around an object and the
//!   detector finds it inside the box (`select.byPoint {box}`); ⇧ adds the object to the
//!   selection and ⌥ subtracts it, as the classical tool does.
//! - **Refine** (the options bar's second mode; Ctrl is the Move tool's, as in Photoshop): a
//!   click adds a spot the object must include, ⌥-click one it must not. The last query runs
//!   again with every point so far, replacing its own result (one undo step comes back, one goes
//!   in), so the mask grows or shrinks instead of accumulating separate detections.
//! - **Refine edge** (the options bar) softens the detector's hard edge with the classical
//!   refinement, as Remove Background does.
//!
//! Everything is engine commands; the UI keeps the pointer's cell, the pending probe, the mask
//! texture and the last query's points. Without a server, or with one that is down, the tool
//! stays the classical rectangle finder.

use base64::Engine as _;
use egui::{Color32, Rect, pos2};
use photocraft_doc::DocId;
use photocraft_engine::jobs::{JobEvent, JobId, JobOutcome};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::canvas::ViewXform;
use crate::retouch_ui::{server_configured, server_online};
use crate::state::Tool;

/// Seconds the pointer rests before the finder asks. A quarter of a second (and 80 ms on the
/// native engine) tinted whatever the pointer crossed; the owner wanted to rest on a spot a
/// little before anything is picked (2026-11-05).
pub const PROBE_DELAY: f64 = 0.45;
/// Pointer positions this close (document pixels) count as the same spot.
const CELL: f64 = 6.0;
/// How often an answering server is re-checked (seconds).
const ONLINE_RECHECK: f64 = 10.0;
/// How strongly the finder tints the object.
const TINT_ALPHA: f32 = 0.45;
/// The finder's tints, one per object (a clown pass): different objects in turn get different
/// colours, and the same object found again keeps its own.
pub const OBJECT_COLORS: [Color32; 8] = [
    Color32::from_rgb(0x3d, 0x8b, 0xff),
    Color32::from_rgb(0xff, 0x5a, 0x5f),
    Color32::from_rgb(0x2e, 0xc4, 0x7a),
    Color32::from_rgb(0xff, 0xb0, 0x20),
    Color32::from_rgb(0xb0, 0x6c, 0xff),
    Color32::from_rgb(0x1f, 0xc8, 0xd8),
    Color32::from_rgb(0xff, 0x6f, 0xc8),
    Color32::from_rgb(0xa8, 0xd8, 0x30),
];
/// Objects the finder remembers the colours of.
const REMEMBERED_COLORS: usize = 16;
/// Two probes whose bounds overlap this much (intersection over union) are the same object.
const SAME_OBJECT: f64 = 0.8;

/// A probe's answer, ready to draw.
#[derive(Clone)]
pub struct Probe {
    pub cell: [i64; 2],
    /// The engine's probe id (`select.byPoint {probe}` applies it).
    pub id: u64,
    pub doc: DocId,
    /// Canvas pixels.
    pub bounds: [i32; 4],
    /// Index into [`OBJECT_COLORS`].
    pub color: usize,
    /// Asked for a part (the options bar's Parts), not the whole.
    part: bool,
    /// The mask over the canvas (width × height, 255 = the object), so a pointer still on the
    /// object neither asks again nor changes what a click applies. It comes at the probe's
    /// request size (at most 768², smaller than most canvases)…
    mask: std::sync::Arc<(usize, usize, Vec<u8>)>,
    /// …so the canvas size it spans, to look a canvas point up in it.
    canvas: [f64; 2],
    tex: egui::TextureHandle,
}

impl Probe {
    /// Whether the canvas point `p` lies on the object.
    fn covers(&self, p: [f64; 2]) -> bool {
        let (w, h, m) = &*self.mask;
        if p[0] < 0.0 || p[1] < 0.0 {
            return false;
        }
        let (x, y) = ((p[0] * *w as f64 / self.canvas[0].max(1.0)) as usize, (p[1] * *h as f64 / self.canvas[1].max(1.0)) as usize);
        x < *w && y < *h && m.get(y * w + x).is_some_and(|v| *v >= 128)
    }
}

impl PartialEq for Probe {
    fn eq(&self, o: &Self) -> bool {
        self.id == o.id && self.doc == o.doc
    }
}

impl std::fmt::Debug for Probe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Probe({} at {:?})", self.id, self.cell)
    }
}

/// The last detection the tool ran, for Ctrl-click refinement.
#[derive(Clone, Debug, PartialEq)]
pub struct LastQuery {
    pub doc: DocId,
    pub positives: Vec<[f64; 2]>,
    pub negatives: Vec<[f64; 2]>,
    pub bbox: Option<[f64; 4]>,
    pub mode: String,
    /// Which of a single click's meanings it selected (`candidate`; 0 the detector's best);
    /// `None`: the plain click's whole object, so Next Match starts at 0 (the whole object is
    /// usually the same mask as 1).
    pub candidate: Option<u32>,
    /// The document's history length after it ran (another edit since ends the refinement).
    pub past_len: usize,
    /// The background job still applying it: `past_len` is taken when it ends ([`on_event`]),
    /// as the result lands in the history only then (Next Match found a click's history one
    /// step longer than recorded and refused, 2026-11-06).
    pub job: Option<u64>,
}

/// The background job a command's answer names while it runs.
fn pending_job(v: &Value) -> Option<u64> {
    v.get("pending").and_then(Value::as_bool).filter(|p| *p).and_then(|_| v.get("job").and_then(Value::as_u64))
}

/// The tool's state in `UiState::object_select`. Never saved.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ObjectSelectUi {
    /// Where the pointer rests: its cell and since when (egui time).
    hover: Option<([i64; 2], f64)>,
    /// The probe job in flight and the cell it is for.
    pending: Option<(u64, [i64; 2])>,
    /// A probe answer waiting for a frame to become a texture.
    incoming: Option<([i64; 2], Value)>,
    pub probe: Option<Probe>,
    pub last: Option<LastQuery>,
    /// The last health check: the server asked, answering, and when (egui time).
    online: Option<(String, bool, f64)>,
    /// Probes asked this session (inspect, tests).
    pub probes_asked: u32,
    /// The objects found lately and their colours (bounds, index into [`OBJECT_COLORS`]),
    /// newest last.
    colors: Vec<([i32; 4], usize)>,
}

/// Intersection over union of two `[x, y, w, h]` boxes.
fn iou(a: [i32; 4], b: [i32; 4]) -> f64 {
    let ix = (a[0] + a[2]).min(b[0] + b[2]) - a[0].max(b[0]);
    let iy = (a[1] + a[3]).min(b[1] + b[3]) - a[1].max(b[1]);
    if ix <= 0 || iy <= 0 {
        return 0.0;
    }
    let inter = f64::from(ix) * f64::from(iy);
    let union = f64::from(a[2]) * f64::from(a[3]) + f64::from(b[2]) * f64::from(b[3]) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// The colour for an object with `bounds`: its own when it was found lately, else the next one
/// in turn (never the colour of the object shown before it).
fn color_for(o: &mut ObjectSelectUi, bounds: [i32; 4]) -> usize {
    if let Some(i) = o.colors.iter().rposition(|(b, _)| iou(*b, bounds) >= SAME_OBJECT) {
        let (_, c) = o.colors.remove(i);
        o.colors.push((bounds, c));
        return c;
    }
    let shown = o.probe.as_ref().map(|p| p.color);
    let last = o.colors.last().map(|(_, c)| *c);
    let mut c = last.map_or(0, |c| (c + 1) % OBJECT_COLORS.len());
    if Some(c) == shown {
        c = (c + 1) % OBJECT_COLORS.len();
    }
    o.colors.push((bounds, c));
    if o.colors.len() > REMEMBERED_COLORS {
        o.colors.remove(0);
    }
    c
}

fn cell_of(p: [f64; 2]) -> [i64; 2] {
    [(p[0] / CELL).floor() as i64, (p[1] / CELL).floor() as i64]
}

/// Seconds the pointer rests before the finder asks ([`PROBE_DELAY`] on every engine: the
/// native one answers in tens of milliseconds, but asking after 80 ms tinted everything the
/// pointer crossed).
pub fn probe_delay(_app: &PhotocraftApp) -> f64 {
    PROBE_DELAY
}

/// Is the server answering? Checked at most every [`ONLINE_RECHECK`] seconds (a health request).
pub fn online(app: &mut PhotocraftApp, now: f64) -> bool {
    if !server_configured(app) {
        app.ui.object_select.online = None;
        return false;
    }
    // The answer is for one configuration: the engine and whatever it needs to be reached.
    let i = &app.session.prefs().integrations;
    let url = format!("{}|{}", i.runtime_folders(), i.models_root());
    if let Some((u, ok, at)) = &app.ui.object_select.online
        && *u == url
        && now - at < ONLINE_RECHECK
        && now >= *at
    {
        return *ok;
    }
    let ok = server_online(app);
    app.ui.object_select.online = Some((url, ok, now));
    ok
}

/// Forget the finder's answer and anything in flight (the tool, document or picture changed).
pub fn reset(app: &mut PhotocraftApp) {
    if let Some((job, _)) = app.ui.object_select.pending.take() {
        crate::jobs_ui::cancel(app, JobId(job));
    }
    let o = &mut app.ui.object_select;
    o.hover = None;
    o.incoming = None;
    o.probe = None;
}

/// Each frame, after the canvas knows where the pointer is: run the finder for a resting
/// pointer and turn its answer into the texture the canvas draws.
pub fn tick(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let now = ctx.input(|i| i.time);
    let active_doc = app.session.active().map(|d| d.doc.id);
    let wanted = app.ui.tool == Tool::ObjectSelection && app.ui.tool_options.object_finder && app.drag.is_none() && active_doc.is_some();
    if !wanted {
        if app.ui.object_select.probe.is_some() || app.ui.object_select.pending.is_some() || app.ui.object_select.hover.is_some() {
            reset(app);
        }
        return;
    }
    // A probe of another document, or asked for the whole when Parts is on (or the other way
    // round), is gone with it.
    let part = app.ui.tool_options.object_parts;
    if app.ui.object_select.probe.as_ref().is_some_and(|p| Some(p.doc) != active_doc || p.part != part) {
        app.ui.object_select.probe = None;
    }
    // An answer that arrived: decode its mask into the tint texture.
    if let Some((cell, v)) = app.ui.object_select.incoming.take()
        && let (Some(doc), Some(mask)) = (active_doc, mask_of(&v))
        && let Some(size) = app.session.active().map(|d| d.doc.size)
    {
        let b = v["bounds"].as_array().map(|a| a.iter().filter_map(Value::as_i64).map(|x| x as i32).collect::<Vec<_>>()).unwrap_or_default();
        let bounds = [b.first().copied().unwrap_or(0), b.get(1).copied().unwrap_or(0), b.get(2).copied().unwrap_or(0), b.get(3).copied().unwrap_or(0)];
        let color = color_for(&mut app.ui.object_select, bounds);
        let tex = texture_of(ctx, &mask, OBJECT_COLORS[color]);
        let part = app.ui.tool_options.object_parts;
        app.ui.object_select.probe = Some(Probe {
            cell,
            id: v["probe"].as_u64().unwrap_or(0),
            doc,
            bounds,
            color,
            part,
            mask: std::sync::Arc::new(mask),
            canvas: [f64::from(size.width), f64::from(size.height)],
            tex,
        });
        ctx.request_repaint();
    }
    let inside = app.hover_doc.filter(|p| {
        app.session.active().is_some_and(|d| p[0] >= 0.0 && p[1] >= 0.0 && p[0] < f64::from(d.doc.size.width) && p[1] < f64::from(d.doc.size.height))
    });
    let Some(p) = inside else {
        app.ui.object_select.hover = None;
        return;
    };
    let cell = cell_of(p);
    // Still on the object shown: nothing to ask (the tint stays put while the pointer wanders
    // over it).
    if app.ui.object_select.probe.as_ref().is_some_and(|pr| pr.covers(p)) {
        app.ui.object_select.hover = Some((cell, now));
        return;
    }
    let delay = probe_delay(app);
    match app.ui.object_select.hover {
        Some((c, _)) if c == cell => {}
        _ => {
            app.ui.object_select.hover = Some((cell, now));
            ctx.request_repaint_after(std::time::Duration::from_millis((delay * 1000.0) as u64 + 10));
            return;
        }
    }
    let rested = app.ui.object_select.hover.is_some_and(|(_, since)| now - since >= delay);
    let known = app.ui.object_select.probe.as_ref().is_some_and(|pr| pr.cell == cell);
    if !rested || known {
        return;
    }
    // One probe in flight at a time; a pointer that moved on makes the old one worthless.
    if let Some((job, c)) = app.ui.object_select.pending {
        if c == cell {
            return;
        }
        app.ui.object_select.pending = None;
        crate::jobs_ui::cancel(app, JobId(job));
    }
    if !online(app, now) {
        return;
    }
    let sample_all = app.ui.tool_options.sample_all.object_selection;
    app.ui.object_select.probes_asked += 1;
    let mut q = json!({"x": p[0].round(), "y": p[1].round(), "sampleAllLayers": sample_all});
    if part {
        q["detail"] = json!("part");
    }
    match app.run("select.probe", q) {
        Ok(v) if v.get("job").is_some() => app.ui.object_select.pending = v["job"].as_u64().map(|j| (j, cell)),
        // Inline (tests, no background jobs): the answer is here already.
        Ok(v) => app.ui.object_select.incoming = Some((cell, v)),
        Err(_) => {
            // Nothing under the pointer (or a server hiccup): remember the cell so the pointer
            // has to move before the finder asks again.
            app.ui.object_select.probe = None;
            app.ui.object_select.hover = Some((cell, f64::INFINITY));
        }
    }
}

/// A probe job ended, or the job applying the last click (`jobs_ui::on_event`).
pub fn on_event(app: &mut PhotocraftApp, e: &JobEvent) {
    if e.command == "select.byPoint" {
        let past_len = app.session.active().filter(|d| e.document == Some(d.doc.id)).map(|d| d.history.past_len());
        if let Some(last) = app.ui.object_select.last.as_mut().filter(|l| l.job == Some(e.id.0)) {
            match (&e.outcome, past_len) {
                (JobOutcome::Done(_), Some(n)) => {
                    last.job = None;
                    last.past_len = n;
                }
                _ => app.ui.object_select.last = None,
            }
        }
        return;
    }
    if e.command != "select.probe" {
        return;
    }
    let Some((job, cell)) = app.ui.object_select.pending else { return };
    if job != e.id.0 {
        return;
    }
    app.ui.object_select.pending = None;
    match &e.outcome {
        JobOutcome::Done(v) => app.ui.object_select.incoming = Some((cell, v.clone())),
        _ => {
            app.ui.object_select.probe = None;
            app.ui.object_select.hover = Some((cell, f64::INFINITY));
        }
    }
}

/// The probe's mask: width, height and one byte per pixel.
fn mask_of(v: &Value) -> Option<(usize, usize, Vec<u8>)> {
    let (w, h) = (v["width"].as_u64()? as usize, v["height"].as_u64()? as usize);
    let data = base64::engine::general_purpose::STANDARD.decode(v["mask"].as_str()?).ok()?;
    (w > 0 && h > 0 && data.len() == w * h).then_some((w, h, data))
}

/// The probe's mask as a texture: the object's colour where the object is.
fn texture_of(ctx: &egui::Context, mask: &(usize, usize, Vec<u8>), color: Color32) -> egui::TextureHandle {
    let (w, h, data) = mask;
    let [r, g, b, _] = color.to_array();
    let px: Vec<Color32> = data.iter().map(|m| Color32::from_rgba_unmultiplied(r, g, b, (f32::from(*m) * TINT_ALPHA) as u8)).collect();
    ctx.load_texture("object-finder", egui::ColorImage::new([*w, *h], px), egui::TextureOptions::LINEAR)
}

/// Draw the finder's tint over the object under the pointer (the canvas, before the ants).
pub fn draw(app: &PhotocraftApp, painter: &egui::Painter, xf: &ViewXform) {
    if app.ui.tool != Tool::ObjectSelection || app.drag.is_some() {
        return;
    }
    let Some(pr) = app.ui.object_select.probe.as_ref() else { return };
    let Some(st) = app.session.active().filter(|d| d.doc.id == pr.doc) else { return };
    let rect = xf.doc_rect(st.doc.bounds());
    painter.image(pr.tex.id(), rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
}

/// Object Selection's modifiers: ⌥ subtracts, ⇧ adds (see `tool_feedback::selection_mode`).
fn object_mode(mods: egui::Modifiers) -> &'static str {
    if mods.alt {
        "subtract"
    } else if mods.shift {
        "add"
    } else {
        "replace"
    }
}

/// The gesture ended: a click, a box, or a Ctrl-click refinement; the classical rectangle when
/// no server answers.
/// Without a server: upstream's classical tool. A click (or a sub-2 px nudge) selects the
/// object under it when the Object Finder is on, as hovering highlighted it (#4087; ⇧ adds,
/// ⌥ subtracts, ⇧⌥ intersects); with the finder off it is a Quick Selection dab at the brush
/// size instead of looking dead (⌥ subtracts). A larger drag runs the rectangle GrabCut (⌥
/// subtracts, ⇧ adds, otherwise replaces).
fn classical_finish(app: &mut PhotocraftApp, start: [f64; 2], end: [f64; 2], mods: egui::Modifiers, sample_all: bool) {
    let (x, y) = (start[0].min(end[0]), start[1].min(end[1]));
    let (w, h) = ((end[0] - start[0]).abs(), (end[1] - start[1]).abs());
    let click = w < 2.0 || h < 2.0;
    if click && app.ui.tool_options.object_finder {
        let mode = match (mods.shift, mods.alt) {
            (true, true) => "intersect",
            (true, false) => "add",
            (false, true) => "subtract",
            (false, false) => "replace",
        };
        let r = app.run("select.object", json!({"point": [end[0], end[1]], "mode": mode, "sampleAllLayers": sample_all}));
        crate::object_finder::clear(app);
        crate::retouch_ui::report_smart_result(app, r, tl!("No object found there — drag a rectangle around it"));
        return;
    }
    if click {
        let size = app.session.tools.brush.size;
        let mode = if mods.alt { "subtract" } else { "add" };
        let r = app.run("select.quick", json!({"points": [[end[0], end[1]]], "size": size, "mode": mode, "sampleAllLayers": sample_all}));
        crate::retouch_ui::report_smart_result(app, r, tl!("Quick Selection found nothing there"));
        return;
    }
    let mode = if mods.alt {
        "subtract"
    } else if mods.shift {
        "add"
    } else {
        "replace"
    };
    let r = app.run("select.object", json!({"rect": [x.round(), y.round(), w.round(), h.round()], "mode": mode, "sampleAllLayers": sample_all}));
    crate::retouch_ui::report_smart_result(app, r, tl!("Object Selection found nothing there — try a tighter rectangle"));
}

/// HQ edges' template: Refine edge's matte from PixelMatte (the native worker serves it on CUDA
/// cards of 24 GB and more that have its weights).
pub const HQ_EDGES_TEMPLATE: &str = "pixelmatte/refine";

/// Whether the server serves HQ edges, as the last probe of its templates said (unknown counts
/// as no: the option stays hidden until the server has answered).
pub fn hq_edges_served(app: &PhotocraftApp) -> bool {
    app.ui.generate.catalog.iter().any(|m| m.id == HQ_EDGES_TEMPLATE && m.installed == Some(true))
}

/// Whether a detector query's Refine edge mattes with PixelMatte: HQ edges chosen and served.
pub fn hq_edges(app: &PhotocraftApp) -> bool {
    let o = &app.ui.tool_options;
    o.refine_edge && o.hq_edges && hq_edges_served(app)
}

/// The options bar's mask stack (Widen, Fill Holes, Soften) on a detector query, and HQ edges:
/// only what is set goes along, so a plain click sends what it always did.
pub fn mask_stack(app: &PhotocraftApp, q: &mut Value) {
    if hq_edges(app) {
        q["edges"] = json!("hq");
    }
    let o = &app.ui.tool_options;
    if o.object_widen != 0.0 {
        q["grow"] = json!(o.object_widen);
    }
    if o.object_fill_holes {
        q["fillHoles"] = json!(true);
    }
    if o.object_soften > 0.0 {
        q["soften"] = json!(o.object_soften);
    }
}

pub fn finish(app: &mut PhotocraftApp, start: [f64; 2], end: [f64; 2], mods: egui::Modifiers) {
    // Indexed Color and Bitmap: the reference application's alert with OK (#12867), and nothing runs.
    if let Some(why) = app.session.active().and_then(|st| photocraft_engine::smartselect_cmds::object_mode_refusal(st.doc.mode)) {
        crate::object_finder::clear(app);
        crate::brush_refusal::prompt(app, tl!(why));
        return;
    }
    let (x, y) = (start[0].min(end[0]), start[1].min(end[1]));
    let (w, h) = ((end[0] - start[0]).abs(), (end[1] - start[1]).abs());
    let click = w < 2.0 || h < 2.0;
    let mode = object_mode(mods);
    let o = &app.ui.tool_options;
    let (sample_all, refine) = (o.sample_all.object_selection, o.refine_edge);
    let now = app.ui.object_select.hover.map_or(0.0, |(_, t)| t);
    if !online(app, now) {
        classical_finish(app, start, end, mods, sample_all);
        return;
    }
    let point = [start[0].round(), start[1].round()];
    // Refine mode: a click adds a spot to the last object, ⌥-click excludes one (a new object
    // when there is nothing to refine).
    if click && app.ui.tool_options.object_refine && refine_last(app, point, !mods.alt) {
        return;
    }
    let mut q = json!({"mode": mode, "sampleAllLayers": sample_all, "refine": refine});
    mask_stack(app, &mut q);
    let (positives, bbox) = if click {
        q["points"] = json!([point]);
        if app.ui.tool_options.object_parts {
            q["detail"] = json!("part");
        }
        // The finder's answer applies at once when the click is on the object it shows.
        if let Some(pr) = app.ui.object_select.probe.as_ref().filter(|pr| pr.cell == cell_of(start) || pr.covers(start)) {
            q["probe"] = json!(pr.id);
        }
        (vec![point], None)
    } else {
        let b = [x.round(), y.round(), w.round(), h.round()];
        q["box"] = json!(b);
        (Vec::new(), Some(b))
    };
    let doc = app.session.active().map(|d| d.doc.id);
    match app.run("select.byPoint", q) {
        Ok(v) => {
            if let (Some(doc), Some(past_len)) = (doc, app.session.active().map(|d| d.history.past_len())) {
                let job = pending_job(&v);
                app.ui.object_select.last =
                    Some(LastQuery { doc, positives, negatives: Vec::new(), bbox, mode: mode.to_string(), candidate: None, past_len, job });
            }
            // The picture's selection changed under the probe; the next pause asks again.
            app.ui.object_select.probe = None;
            app.ui.object_select.hover = None;
        }
        Err(e) => crate::notices::error(app, e),
    }
}

/// Run the last query again with `point` added (excluded, or included with `include`),
/// replacing its result. False when there is nothing to refine (then the click is a new one).
fn refine_last(app: &mut PhotocraftApp, point: [f64; 2], include: bool) -> bool {
    let Some(last) = app.ui.object_select.last.clone() else { return false };
    let current = app.session.active().map(|d| (d.doc.id, d.history.past_len()));
    if last.job.is_some() || current != Some((last.doc, last.past_len)) {
        return false;
    }
    // Take the last result back, then ask again with every point so far.
    if app.run("edit.undo", json!({})).is_err() {
        return false;
    }
    let mut next = last.clone();
    if include {
        next.positives.push(point);
    } else {
        next.negatives.push(point);
    }
    let o = &app.ui.tool_options;
    let mut q = json!({"mode": next.mode, "sampleAllLayers": o.sample_all.object_selection, "refine": o.refine_edge, "negativePoints": next.negatives});
    mask_stack(app, &mut q);
    if !next.positives.is_empty() {
        q["points"] = json!(next.positives);
    }
    if let Some(b) = next.bbox {
        q["box"] = json!(b);
    }
    match app.run("select.byPoint", q) {
        Ok(v) => {
            next.past_len = app.session.active().map_or(0, |d| d.history.past_len());
            next.job = pending_job(&v);
            app.ui.object_select.last = Some(next);
            app.ui.object_select.probe = None;
            app.ui.object_select.hover = None;
        }
        Err(e) => crate::notices::error(app, e),
    }
    true
}

/// Next Match: the last single click asked again for its next meaning (SAM's three answers to
/// one point: the best, then the other two largest first), replacing its result; a notice when
/// the last selection was not a single click of this tool.
pub fn next_match(app: &mut PhotocraftApp) {
    let current = app.session.active().map(|d| (d.doc.id, d.history.past_len()));
    let Some(last) = app
        .ui
        .object_select
        .last
        .clone()
        .filter(|l| l.job.is_none() && current == Some((l.doc, l.past_len)) && l.positives.len() == 1 && l.negatives.is_empty() && l.bbox.is_none())
    else {
        crate::notices::post(app, tl!("Click an object first; Next Match swaps what that click selected"), Vec::new(), false, None);
        return;
    };
    if app.run("edit.undo", json!({})).is_err() {
        return;
    }
    let mut next = last.clone();
    next.candidate = Some(last.candidate.map_or(0, |c| (c + 1) % 3));
    let o = &app.ui.tool_options;
    let mut q = json!({"mode": next.mode, "sampleAllLayers": o.sample_all.object_selection, "refine": o.refine_edge, "points": next.positives, "candidate": next.candidate});
    mask_stack(app, &mut q);
    match app.run("select.byPoint", q) {
        Ok(v) => {
            next.past_len = app.session.active().map_or(0, |d| d.history.past_len());
            next.job = pending_job(&v);
            app.ui.object_select.last = Some(next);
            app.ui.object_select.probe = None;
            app.ui.object_select.hover = None;
        }
        Err(e) => crate::notices::error(app, e),
    }
}

/// `ui.inspect.objectSelect`.
pub fn inspect(app: &PhotocraftApp) -> Value {
    let o = &app.ui.object_select;
    json!({
        "probe": o.probe.as_ref().map(|p| json!({"id": p.id, "cell": p.cell, "bounds": p.bounds, "color": p.color})),
        "pending": o.pending.map(|(j, c)| json!({"job": j, "cell": c})),
        "probesAsked": o.probes_asked,
        "last": o.last.as_ref().map(|l| json!({"positives": l.positives, "negatives": l.negatives, "box": l.bbox, "mode": l.mode, "candidate": l.candidate})),
        "online": o.online.as_ref().map(|(_, ok, _)| *ok),
        "refineMode": app.ui.tool_options.object_refine,
    })
}

#[cfg(test)]
#[path = "object_select_tests.rs"]
mod tests;
