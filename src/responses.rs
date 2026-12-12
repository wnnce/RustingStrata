//! The OpenAI Responses API (`POST /v1/responses`, `GET` / `DELETE /v1/responses/{id}`, `GET .../input_items`,
//! `POST /v1/responses/input_tokens`) on top of the chat request:
//! - `request` turns a Responses body (input items, `instructions`, `previous_response_id`, function tools,
//!   `tool_choice`, `max_output_tokens`, `reasoning`, `text.format`) into a chat completions body, and keeps what a
//!   response object repeats back;
//! - `Stream` turns the reply (reasoning, answer, tool calls) into output items and, for a stream, their events
//!   (`response.created` .. `response.completed`, each with its `sequence_number`);
//! - `put` / `get` / `delete` keep recent responses in memory (by API key) for `previous_response_id` and the `GET`
//!   routes. Responses are not kept across server runs, and `background` is not supported.
//!
//! The reasoning goes out as a `reasoning` item: as `summary_text` when the request asks for a summary
//! (`reasoning.summary`), else as `reasoning_text` content (a local model's reasoning is its own text, not a summary).
//! A reasoning item that comes back as input is the assistant turn's reasoning again (`preserve_thinking`).

use crate::chat::{Json, Think};
use anyhow::{Context, bail};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io::Write;
use std::sync::Mutex;

fn s(x: &str) -> Json { Json::Str(x.into()) }
fn obj(v: Vec<(&str, Json)>) -> Json { Json::Obj(v.into_iter().map(|(k, v)| (k.to_string(), v)).collect()) }
fn null(j: &Json) -> bool { matches!(j, Json::Null) }
/// An ordered `Json` as a serde_json value (for the response objects).
pub fn value(j: &Json) -> Value { serde_json::from_str(&j.dump()).unwrap_or(Value::Null) }
fn json_of(v: &Value) -> Json { serde_json::from_str(&v.to_string()).unwrap_or(Json::Null) }

/// A fresh id suffix: 24 hex digits, unique within a run and unlikely to repeat across runs.
pub fn new_id() -> String {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let mut z = t ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    format!("{:016x}{:08x}", z ^ (z >> 31), n as u32)
}

/// A Responses request as the chat request runs it, and what its response repeats.
pub struct Request {
    /// The chat completions body.
    pub chat: Vec<u8>,
    /// This request's input items (with ids), for `GET .../input_items`.
    pub items: Vec<Json>,
    /// The items a later `previous_response_id` continues from: the previous response's history and these items
    /// (the output items are added when the reply is done). `instructions` are not carried over, as with OpenAI.
    pub history: Vec<Json>,
    /// The request fields a response object repeats (`instructions`, `tools`, `reasoning`, `text`, ...).
    pub echo: Value,
    /// The reasoning as `summary_text` (a summary was asked for) or as `reasoning_text` content.
    pub summary: bool,
    pub stream: bool,
    pub store: bool,
}

/// The text of a message's content: a string, or the text parts of an array.
fn part_text(c: &Json) -> String {
    match c {
        Json::Str(t) => t.clone(),
        Json::Arr(a) => a.iter().filter(|p| matches!(p.get("type").as_str(), Some("input_text" | "output_text" | "text" | "refusal" | "summary_text" | "reasoning_text")))
            .map(|p| p.get("text").as_str().or_else(|| p.get("refusal").as_str()).unwrap_or("").to_string()).collect::<Vec<_>>().join("\n"),
        _ => String::new(),
    }
}

/// User-side content (a message, or a function call's output) as chat content parts.
fn user_content(c: &Json) -> anyhow::Result<Json> {
    let Json::Arr(a) = c else {
        return match c { Json::Str(_) => Ok(c.clone()), Json::Null => Ok(s("")), _ => bail!("content must be a string or an array of parts") };
    };
    let mut parts = vec![];
    for p in a {
        match p.get("type").as_str().unwrap_or("") {
            "input_text" | "output_text" | "text" => parts.push(obj(vec![("type", s("text")), ("text", p.get("text").clone())])),
            "input_image" => {
                let url = p.get("image_url").as_str().or_else(|| p.get("image_url").get("url").as_str());
                let Some(url) = url.filter(|u| !u.is_empty()) else {
                    if !null(p.get("file_id")) { bail!("input_image with a file_id is not supported (no Files API); send image_url"); }
                    bail!("input_image without image_url");
                };
                parts.push(obj(vec![("type", s("image_url")), ("image_url", obj(vec![("url", s(url))]))]));
            }
            "input_file" => bail!("input_file is not supported"),
            "input_audio" => bail!("input_audio is not supported"),
            t => bail!("unknown content part type {t:?}"),
        }
    }
    Ok(Json::Arr(parts))
}

/// The reasoning text of a reasoning item: its `reasoning_text` content, else its summary texts.
fn reasoning_text(it: &Json) -> String {
    let c = part_text(it.get("content"));
    if !c.is_empty() { return c; }
    match it.get("summary") { Json::Arr(a) => a.iter().filter_map(|p| p.get("text").as_str()).collect::<Vec<_>>().join("\n\n"), _ => String::new() }
}

/// Input items (with ids) as chat messages: assistant messages, reasoning and function calls of one turn go into one
/// assistant message; function call outputs become tool messages.
fn messages(items: &[Json]) -> anyhow::Result<Vec<Json>> {
    #[derive(Default)]
    struct Turn { text: Vec<String>, reasoning: String, calls: Vec<Json> }
    fn flush(t: &mut Turn, msgs: &mut Vec<Json>) {
        if t.text.is_empty() && t.reasoning.is_empty() && t.calls.is_empty() { return; }
        let t = std::mem::take(t);
        let mut m = vec![("role", s("assistant")), ("content", Json::Str(t.text.join("\n")))];
        if !t.reasoning.is_empty() { m.push(("reasoning_content", Json::Str(t.reasoning))); }
        if !t.calls.is_empty() { m.push(("tool_calls", Json::Arr(t.calls))); }
        msgs.push(obj(m));
    }
    let (mut msgs, mut turn) = (vec![], Turn::default());
    for it in items {
        let ty = it.get("type").as_str().unwrap_or("message");
        match ty {
            "message" => {
                let role = it.get("role").as_str().context("message item without role")?;
                if role == "assistant" {
                    // A reply that already has text and then reasons again starts a new turn.
                    if !turn.calls.is_empty() { flush(&mut turn, &mut msgs); }
                    turn.text.push(part_text(it.get("content")));
                } else {
                    flush(&mut turn, &mut msgs);
                    if !matches!(role, "user" | "system" | "developer") { bail!("unknown message role {role:?}"); }
                    msgs.push(obj(vec![("role", s(role)), ("content", user_content(it.get("content"))?)]));
                }
            }
            "reasoning" => {
                if !turn.text.is_empty() || !turn.calls.is_empty() { flush(&mut turn, &mut msgs); }
                let r = reasoning_text(it);
                if !r.is_empty() {
                    if !turn.reasoning.is_empty() { turn.reasoning.push_str("\n\n"); }
                    turn.reasoning.push_str(&r);
                }
            }
            "function_call" => {
                let name = it.get("name").as_str().context("function_call item without name")?;
                let id = it.get("call_id").as_str().or_else(|| it.get("id").as_str()).unwrap_or("");
                let args = match it.get("arguments") { Json::Null => s("{}"), a => a.clone() };
                turn.calls.push(obj(vec![("id", s(id)), ("type", s("function")), ("function", obj(vec![("name", s(name)), ("arguments", args)]))]));
            }
            "function_call_output" => {
                flush(&mut turn, &mut msgs);
                let id = it.get("call_id").as_str().context("function_call_output item without call_id")?;
                msgs.push(obj(vec![("role", s("tool")), ("tool_call_id", s(id)), ("content", user_content(it.get("output"))?)]));
            }
            t => bail!("input item type {t:?} is not supported (supported: message, reasoning, function_call, function_call_output, item_reference)"),
        }
    }
    flush(&mut turn, &mut msgs);
    Ok(msgs)
}

/// Parses a `POST /v1/responses` (or `/v1/responses/input_tokens`) body; `owner` is the API key's id, whose stored
/// responses `previous_response_id` and `item_reference` may name.
pub fn request(body: &[u8], owner: u64) -> anyhow::Result<Request> {
    let j: Json = serde_json::from_slice(body).context("the body is not JSON")?;
    let v: Value = serde_json::from_slice(body)?;
    if matches!(j.get("background"), Json::Bool(true)) { bail!("background responses are not supported"); }
    if !null(j.get("conversation")) { bail!("conversation is not supported; use previous_response_id"); }
    if !null(j.get("prompt")) { bail!("prompt templates are not supported"); }
    let mut items: Vec<Json> = match j.get("input") {
        Json::Str(t) => vec![obj(vec![("type", s("message")), ("role", s("user")), ("content", s(t))])],
        Json::Arr(a) => a.clone(),
        Json::Null => vec![],
        _ => bail!("input must be a string or an array of items"),
    };
    let prev = match j.get("previous_response_id") {
        Json::Null => None,
        p => { let id = p.as_str().context("previous_response_id must be a string")?; Some(get(id, owner).with_context(|| format!("previous response {id:?} not found"))?) }
    };
    for it in items.iter_mut() {
        let Json::Obj(o) = it else { bail!("each input item must be an object") };
        if !o.iter().any(|(k, _)| k == "type") { o.insert(0, ("type".into(), s("message"))); }
        // An item_reference is the stored item it names.
        if it.get("type").as_str() == Some("item_reference") {
            let id = it.get("id").as_str().context("item_reference without id")?.to_string();
            *it = find_item(&id, owner).with_context(|| format!("item {id:?} not found"))?;
            continue;
        }
        let pre = match it.get("type").as_str() {
            Some("message") => "msg", Some("function_call") => "fc", Some("function_call_output") => "fco", Some("reasoning") => "rs", _ => "item",
        };
        if null(it.get("id")) && let Json::Obj(o) = it { o.push(("id".into(), Json::Str(format!("{pre}_{}", new_id())))); }
    }
    let mut history = prev.as_ref().map_or(vec![], |p| p.history.clone());
    history.extend(items.iter().cloned());
    let mut msgs = vec![];
    match j.get("instructions") {
        Json::Str(t) if !t.is_empty() => msgs.push(obj(vec![("role", s("system")), ("content", s(t))])),
        Json::Arr(a) => msgs.extend(messages(a)?),
        _ => {}
    }
    msgs.extend(messages(&history)?);
    if !msgs.iter().any(|m| m.get("role").as_str() != Some("system")) { bail!("no input"); }

    let mut out = vec![("messages", Json::Arr(msgs))];
    // Function tools, in the Responses form (`name` at the top) or the chat form (`function: {..}`). Built-in tools
    // (web search, file search, code interpreter, MCP, ...) have nothing to run them here and are left out.
    let mut tools = vec![];
    if let Json::Arr(ts) = j.get("tools") {
        for t in ts {
            if t.get("type").as_str() != Some("function") { continue; }
            let f = if null(t.get("function")) { t } else { t.get("function") };
            let name = f.get("name").as_str().context("function tool without name")?;
            tools.push(obj(vec![("type", s("function")), ("function", obj(vec![("name", s(name)), ("description", f.get("description").clone()),
                ("parameters", match f.get("parameters") { Json::Null => obj(vec![("type", s("object")), ("properties", obj(vec![]))]), p => p.clone() })]))]));
        }
    }
    // tool_choice: "auto" / "none" / "required", a function, or allowed_tools (the listed function tools, its mode).
    let tc = j.get("tool_choice");
    match (tc.as_str(), tc.get("type").as_str()) {
        (Some(c @ ("auto" | "none" | "required")), _) => out.push(("tool_choice", s(c))),
        (None, Some("function")) => {
            let name = tc.get("name").as_str().or_else(|| tc.get("function").get("name").as_str()).context("tool_choice function without name")?;
            out.push(("tool_choice", obj(vec![("type", s("function")), ("function", obj(vec![("name", s(name))]))])));
        }
        (None, Some("allowed_tools")) => {
            let names: Vec<String> = match tc.get("tools") { Json::Arr(a) => a.iter().filter_map(|t| t.get("name").as_str().map(Into::into)).collect(), _ => vec![] };
            tools.retain(|t| t.get("function").get("name").as_str().is_some_and(|n| names.iter().any(|x| x == n)));
            out.push(("tool_choice", s(if tc.get("mode").as_str() == Some("required") { "required" } else { "auto" })));
        }
        (None, None) if null(tc) => {}
        _ => bail!("tool_choice must be \"auto\", \"none\", \"required\", a function or allowed_tools"),
    }
    if !tools.is_empty() { out.push(("tools", Json::Arr(tools))); }
    if !null(j.get("max_output_tokens")) { out.push(("max_tokens", j.get("max_output_tokens").clone())); }
    // The sampling fields Responses has, and the llama.cpp ones this server also reads.
    for k in ["temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty", "frequency_penalty", "repeat_penalty", "chat_template_kwargs", "thinking_budget", "stream"] {
        if !null(j.get(k)) { out.push((k, j.get(k).clone())); }
    }
    if let Some(e) = j.get("reasoning").get("effort").as_str() { out.push(("reasoning_effort", s(e))); }
    let f = j.get("text").get("format");
    match f.get("type").as_str() {
        None | Some("text") => {}
        Some("json_object") => out.push(("response_format", obj(vec![("type", s("json_object"))]))),
        Some("json_schema") => out.push(("response_format", obj(vec![("type", s("json_schema")), ("json_schema", obj(vec![
            ("name", f.get("name").clone()), ("schema", f.get("schema").clone()), ("strict", f.get("strict").clone())]))]))),
        Some(t) => bail!("text.format.type {t:?} is not supported (text, json_object or json_schema)"),
    }
    let summary = j.get("reasoning").get("summary").as_str().is_some_and(|x| x != "none")
        || j.get("reasoning").get("generate_summary").as_str().is_some_and(|x| x != "none");
    let or = |k: &str, d: Value| if v[k].is_null() { d } else { v[k].clone() };
    let mut text = if v["text"].is_object() { v["text"].clone() } else { json!({}) };
    if text["format"].is_null() { text["format"] = json!({"type": "text"}); }
    let echo = json!({
        "instructions": or("instructions", Value::Null),
        "max_output_tokens": or("max_output_tokens", Value::Null),
        "max_tool_calls": or("max_tool_calls", Value::Null),
        "metadata": or("metadata", json!({})),
        "parallel_tool_calls": or("parallel_tool_calls", json!(true)),
        "previous_response_id": or("previous_response_id", Value::Null),
        "prompt_cache_key": or("prompt_cache_key", Value::Null),
        "reasoning": {"effort": v["reasoning"]["effort"].clone(), "summary": v["reasoning"]["summary"].clone()},
        "safety_identifier": or("safety_identifier", Value::Null),
        "service_tier": "default",
        "store": or("store", json!(true)),
        "temperature": or("temperature", json!(1.0)),
        "text": text,
        "tool_choice": or("tool_choice", json!("auto")),
        "tools": or("tools", json!([])),
        "top_logprobs": or("top_logprobs", json!(0)),
        "top_p": or("top_p", json!(1.0)),
        "truncation": or("truncation", json!("disabled")),
        "user": or("user", Value::Null),
    });
    Ok(Request { chat: obj(out).dump().into_bytes(), items, history, echo, summary,
        stream: matches!(j.get("stream"), Json::Bool(true)), store: !matches!(j.get("store"), Json::Bool(false)) })
}

/// A response object (`object: "response"`) with the request's echoed fields.
pub fn response(id: &str, created: u64, model: &str, status: &str, output: Vec<Value>, usage: Option<Value>, echo: &Value,
                incomplete: Option<&str>, error: Option<Value>) -> Value {
    let mut r = json!({"id": id, "object": "response", "created_at": created, "status": status, "background": false,
        "error": error, "incomplete_details": incomplete.map(|r| json!({"reason": r})), "model": model, "output": output, "usage": usage});
    if let (Value::Object(r), Value::Object(e)) = (&mut r, echo) { for (k, v) in e { r.insert(k.clone(), v.clone()); } }
    r
}

/// The usage of a response.
pub fn usage(input: usize, cached: usize, output: usize, reasoning: usize) -> Value {
    json!({"input_tokens": input, "input_tokens_details": {"cached_tokens": cached},
        "output_tokens": output, "output_tokens_details": {"reasoning_tokens": reasoning}, "total_tokens": input + output})
}

/// A reply as output items and, written to `w`, their stream events. A whole (non-streamed) reply goes through it too,
/// with a sink, so both have the same items. The reasoning and the answer each become an item when their first piece
/// comes and are done before the next item starts; function calls come last, each whole.
pub struct Stream {
    think: Think,
    seq: u64,
    /// The response id's suffix, which the item ids share.
    base: String,
    summary: bool,
    /// The open item: Some(true) reasoning, Some(false) the message.
    open: Option<bool>,
    text: String,
    items: Vec<Value>,
    reasoning: String,
    /// The reply stopped at `max_output_tokens`: the message is "incomplete".
    pub incomplete: bool,
}

/// One stream event (`event:` line and data).
pub fn sse(w: &mut impl Write, v: &Value) -> anyhow::Result<()> {
    Ok(write!(w, "event: {}\ndata: {v}\n\n", v["type"].as_str().unwrap_or_default())?)
}

impl Stream {
    /// `think_open`: the prompt ends in an open think block, so the reply starts with reasoning.
    pub fn new(think_open: bool, id: &str, summary: bool) -> Stream {
        let base = id.strip_prefix("resp_").unwrap_or(id).to_string();
        Stream { think: Think::new(think_open), seq: 0, base, summary, open: None, text: String::new(), items: vec![], reasoning: String::new(), incomplete: false }
    }
    fn ev(&mut self, w: &mut impl Write, mut v: Value) -> anyhow::Result<()> {
        v["sequence_number"] = self.seq.into();
        self.seq += 1;
        sse(w, &v)
    }
    /// `response.created` and `response.in_progress` with the response as it starts (`in_progress`, no output).
    pub fn start(&mut self, w: &mut impl Write, r: &Value) -> anyhow::Result<()> {
        self.ev(w, json!({"type": "response.created", "response": r}))?;
        self.ev(w, json!({"type": "response.in_progress", "response": r}))
    }
    /// What is safe to send of `t` (a `</think>` split over two pieces waits for the second).
    pub fn feed(&mut self, w: &mut impl Write, t: &str) -> anyhow::Result<()> {
        let p = self.think.feed(t);
        self.send(w, p)
    }
    /// `rest` and what the splitter still holds, then the open item is done.
    pub fn finish(&mut self, w: &mut impl Write, rest: &str) -> anyhow::Result<()> {
        self.feed(w, rest)?;
        let p = self.think.finish();
        self.send(w, p)?;
        self.close(w)
    }
    fn send(&mut self, w: &mut impl Write, (r, a): (String, String)) -> anyhow::Result<()> {
        self.piece(w, true, &r)?;
        self.piece(w, false, &a)
    }
    fn item_id(&self, reasoning: bool) -> String {
        format!("{}_{}_{}", if reasoning { "rs" } else { "msg" }, self.base, self.items.len())
    }
    fn item(&self, reasoning: bool, done: bool) -> Value {
        let (id, t) = (self.item_id(reasoning), if done { self.text.as_str() } else { "" });
        if reasoning {
            let mut it = json!({"type": "reasoning", "id": id, "summary": if self.summary && done { json!([{"type": "summary_text", "text": t}]) } else { json!([]) }});
            if !self.summary { it["content"] = if done { json!([{"type": "reasoning_text", "text": t}]) } else { json!([]) }; }
            it
        } else {
            let status = if !done { "in_progress" } else if self.incomplete { "incomplete" } else { "completed" };
            json!({"type": "message", "id": id, "status": status, "role": "assistant",
                "content": if done { json!([{"type": "output_text", "text": t, "annotations": [], "logprobs": []}]) } else { json!([]) }})
        }
    }
    fn piece(&mut self, w: &mut impl Write, reasoning: bool, t: &str) -> anyhow::Result<()> {
        if t.is_empty() { return Ok(()); }
        if self.open != Some(reasoning) {
            self.close(w)?;
            self.open_item(w, reasoning)?;
        }
        self.text.push_str(t);
        let (id, oi) = (self.item_id(reasoning), self.items.len());
        let ev = match (reasoning, self.summary) {
            (true, true) => json!({"type": "response.reasoning_summary_text.delta", "item_id": id, "output_index": oi, "summary_index": 0, "delta": t}),
            (true, false) => json!({"type": "response.reasoning_text.delta", "item_id": id, "output_index": oi, "content_index": 0, "delta": t}),
            (false, _) => json!({"type": "response.output_text.delta", "item_id": id, "output_index": oi, "content_index": 0, "delta": t, "logprobs": []}),
        };
        self.ev(w, ev)
    }
    fn open_item(&mut self, w: &mut impl Write, reasoning: bool) -> anyhow::Result<()> {
        self.open = Some(reasoning);
        let (id, oi, item) = (self.item_id(reasoning), self.items.len(), self.item(reasoning, false));
        self.ev(w, json!({"type": "response.output_item.added", "output_index": oi, "item": item}))?;
        match (reasoning, self.summary) {
            (true, true) => self.ev(w, json!({"type": "response.reasoning_summary_part.added", "item_id": id, "output_index": oi, "summary_index": 0, "part": {"type": "summary_text", "text": ""}})),
            (true, false) => self.ev(w, json!({"type": "response.content_part.added", "item_id": id, "output_index": oi, "content_index": 0, "part": {"type": "reasoning_text", "text": ""}})),
            (false, _) => self.ev(w, json!({"type": "response.content_part.added", "item_id": id, "output_index": oi, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": [], "logprobs": []}})),
        }
    }
    fn close(&mut self, w: &mut impl Write) -> anyhow::Result<()> {
        let Some(reasoning) = self.open else { return Ok(()) };
        let (id, oi, t) = (self.item_id(reasoning), self.items.len(), self.text.clone());
        match (reasoning, self.summary) {
            (true, true) => {
                self.ev(w, json!({"type": "response.reasoning_summary_text.done", "item_id": id, "output_index": oi, "summary_index": 0, "text": t}))?;
                self.ev(w, json!({"type": "response.reasoning_summary_part.done", "item_id": id, "output_index": oi, "summary_index": 0, "part": {"type": "summary_text", "text": t}}))?;
            }
            (true, false) => {
                self.ev(w, json!({"type": "response.reasoning_text.done", "item_id": id, "output_index": oi, "content_index": 0, "text": t}))?;
                self.ev(w, json!({"type": "response.content_part.done", "item_id": id, "output_index": oi, "content_index": 0, "part": {"type": "reasoning_text", "text": t}}))?;
            }
            (false, _) => {
                self.ev(w, json!({"type": "response.output_text.done", "item_id": id, "output_index": oi, "content_index": 0, "text": t, "logprobs": []}))?;
                self.ev(w, json!({"type": "response.content_part.done", "item_id": id, "output_index": oi, "content_index": 0, "part": {"type": "output_text", "text": t, "annotations": [], "logprobs": []}}))?;
            }
        }
        let item = self.item(reasoning, true);
        self.ev(w, json!({"type": "response.output_item.done", "output_index": oi, "item": item.clone()}))?;
        if reasoning { if !self.reasoning.is_empty() { self.reasoning.push_str("\n\n"); } self.reasoning.push_str(&t); }
        self.items.push(item);
        self.open = None;
        self.text.clear();
        Ok(())
    }
    /// An empty message when the reply has neither text nor calls (so the output still has its assistant message).
    pub fn ensure_message(&mut self, w: &mut impl Write) -> anyhow::Result<()> {
        if self.items.iter().any(|i| i["type"] == "message") { return Ok(()); }
        self.open_item(w, false)?;
        self.close(w)
    }
    /// The function calls, each as a whole `function_call` item.
    pub fn calls(&mut self, w: &mut impl Write, calls: &[(String, String)]) -> anyhow::Result<()> {
        self.close(w)?;
        for (k, (name, args)) in calls.iter().enumerate() {
            let (id, oi) = (format!("fc_{}_{k}", self.base), self.items.len());
            let call_id = format!("call_{}_{k}", self.base);
            let item = |status: &str, a: &str| json!({"type": "function_call", "id": id, "call_id": call_id, "name": name, "arguments": a, "status": status});
            self.ev(w, json!({"type": "response.output_item.added", "output_index": oi, "item": item("in_progress", "")}))?;
            self.ev(w, json!({"type": "response.function_call_arguments.delta", "item_id": id, "output_index": oi, "delta": args}))?;
            self.ev(w, json!({"type": "response.function_call_arguments.done", "item_id": id, "output_index": oi, "name": name, "arguments": args}))?;
            let done = item("completed", args);
            self.ev(w, json!({"type": "response.output_item.done", "output_index": oi, "item": done.clone()}))?;
            self.items.push(done);
        }
        Ok(())
    }
    /// The output items so far.
    pub fn items(&self) -> Vec<Value> { self.items.clone() }
    /// The reply's reasoning (for the reasoning token count).
    pub fn reasoning(&self) -> &str { &self.reasoning }
    /// The last event: `response.completed`, `response.incomplete` or `response.failed`, as the response's status.
    pub fn end(&mut self, w: &mut impl Write, r: &Value) -> anyhow::Result<()> {
        let ty = match r["status"].as_str() { Some("incomplete") => "response.incomplete", Some("failed") => "response.failed", _ => "response.completed" };
        self.ev(w, json!({"type": ty, "response": r}))
    }
}

/// A stored response: its object, its input items, and the history a later `previous_response_id` continues.
#[derive(Clone)]
pub struct Stored { pub id: String, pub owner: u64, pub response: Value, pub input: Vec<Json>, pub history: Vec<Json>, bytes: usize }

/// Recent responses, oldest first, at most `STORE_MAX` and `STORE_BYTES` (of their JSON text).
static STORE: Mutex<VecDeque<Stored>> = Mutex::new(VecDeque::new());
const STORE_MAX: usize = 512;
const STORE_BYTES: usize = 256 << 20;

/// Keeps a response; its history is `history` (the request's) and its output items.
pub fn put(id: &str, owner: u64, response: Value, input: Vec<Json>, mut history: Vec<Json>) {
    if let Value::Array(out) = &response["output"] { history.extend(out.iter().map(json_of)); }
    let bytes = response.to_string().len() + history.iter().map(|h| h.dump().len()).sum::<usize>();
    let mut st = STORE.lock().unwrap();
    st.retain(|x| x.id != id);
    st.push_back(Stored { id: id.into(), owner, response, input, history, bytes });
    let mut total: usize = st.iter().map(|x| x.bytes).sum();
    while st.len() > STORE_MAX || (total > STORE_BYTES && st.len() > 1) {
        if let Some(x) = st.pop_front() { total -= x.bytes; }
    }
}

/// The stored response `id` of API key `owner`.
pub fn get(id: &str, owner: u64) -> Option<Stored> {
    STORE.lock().unwrap().iter().rev().find(|x| x.id == id && x.owner == owner).cloned()
}

/// Forgets the stored response `id` of API key `owner`; false when there is none.
pub fn delete(id: &str, owner: u64) -> bool {
    let mut st = STORE.lock().unwrap();
    let n = st.len();
    st.retain(|x| !(x.id == id && x.owner == owner));
    st.len() != n
}

/// An item of `owner`'s stored responses (input or output) by its id.
fn find_item(id: &str, owner: u64) -> Option<Json> {
    STORE.lock().unwrap().iter().rev().filter(|x| x.owner == owner).find_map(|x| x.history.iter().find(|h| h.get("id").as_str() == Some(id)).cloned())
}

/// `GET /v1/responses/{id}/input_items` of a stored response: `order` (desc, the default, or asc), `limit` (1..100,
/// 20) and `after` (an item id) from the query.
pub fn input_items(st: &Stored, query: &str) -> Value {
    let q = |k: &str| query.split('&').find_map(|p| p.split_once('=').filter(|(a, _)| *a == k).map(|(_, b)| b.to_string()));
    let mut items: Vec<Value> = st.input.iter().map(value).collect();
    if q("order").as_deref() != Some("asc") { items.reverse(); }
    if let Some(a) = q("after") && let Some(i) = items.iter().position(|it| it["id"] == a.as_str()) { items.drain(..=i); }
    let limit = q("limit").and_then(|l| l.parse::<usize>().ok()).unwrap_or(20).clamp(1, 100);
    let has_more = items.len() > limit;
    items.truncate(limit);
    json!({"object": "list", "data": items, "first_id": items.first().map(|i| i["id"].clone()), "last_id": items.last().map(|i| i["id"].clone()), "has_more": has_more})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat(body: &str) -> Value { serde_json::from_slice(&request(body.as_bytes(), 0).unwrap().chat).unwrap() }

    #[test]
    fn string_input_and_instructions() {
        let c = chat(r#"{"model":"m","input":"hi","instructions":"be brief","max_output_tokens":50,"reasoning":{"effort":"low"},"stream":true}"#);
        assert_eq!(c["messages"], json!([{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]));
        assert_eq!((c["max_tokens"].clone(), c["reasoning_effort"].clone(), c["stream"].clone()), (json!(50), json!("low"), json!(true)));
    }

    #[test]
    fn items_become_chat_messages() {
        let c = chat(r#"{"input":[
            {"role":"developer","content":"sys"},
            {"type":"message","role":"user","content":[{"type":"input_text","text":"look"},{"type":"input_image","image_url":"data:image/png;base64,AAAA"}]},
            {"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"think"}]},
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"calling"}]},
            {"type":"function_call","call_id":"call_1","name":"f","arguments":"{\"a\":1}"},
            {"type":"function_call_output","call_id":"call_1","output":"42"},
            {"role":"user","content":"next"}]}"#);
        let m = &c["messages"];
        assert_eq!(m[0], json!({"role": "developer", "content": "sys"}));
        assert_eq!(m[1]["content"][1], json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}));
        assert_eq!(m[2]["role"], "assistant");
        assert_eq!(m[2]["content"], "calling");
        assert_eq!(m[2]["reasoning_content"], "think");
        assert_eq!(m[2]["tool_calls"], json!([{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}}]));
        assert_eq!(m[3], json!({"role": "tool", "tool_call_id": "call_1", "content": "42"}));
        assert_eq!(m[4], json!({"role": "user", "content": "next"}));
        // The chat request reads it.
        let r = request(br#"{"input":[{"role":"user","content":"x"},{"type":"function_call","call_id":"c","name":"f","arguments":"{}"},{"type":"function_call_output","call_id":"c","output":"ok"}]}"#, 0).unwrap();
        assert_eq!(crate::serve::chat_request(&r.chat).unwrap().messages.len(), 3);
    }

    #[test]
    fn tools_choice_and_format() {
        let c = chat(r#"{"input":"x","tools":[{"type":"function","name":"get","description":"d","parameters":{"type":"object","properties":{"z":{"type":"string"},"a":{"type":"number"}}}},{"type":"web_search"}],
            "tool_choice":{"type":"function","name":"get"},"text":{"format":{"type":"json_schema","name":"s","schema":{"type":"object"},"strict":true}}}"#);
        assert_eq!(c["tools"].as_array().unwrap().len(), 1);
        assert_eq!(c["tools"][0]["function"]["name"], "get");
        assert_eq!(c["tool_choice"], json!({"type": "function", "function": {"name": "get"}}));
        assert_eq!(c["response_format"]["json_schema"]["schema"], json!({"type": "object"}));
        // Parameter order is kept (the template prints them as given).
        let r = request(br#"{"input":"x","tools":[{"type":"function","name":"g","parameters":{"type":"object","properties":{"z":{},"a":{}}}}]}"#, 0).unwrap();
        assert!(String::from_utf8(r.chat).unwrap().contains(r#""properties": {"z": {}, "a": {}}"#));
        assert!(request(br#"{"input":"x","background":true}"#, 0).is_err());
        assert!(request(br#"{"input":[{"type":"web_search_call","id":"w"}]}"#, 0).is_err());
    }

    #[test]
    fn previous_response_and_store() {
        let r = request(br#"{"input":"first"}"#, 7).unwrap();
        let out = vec![json!({"type": "message", "id": "msg_x_0", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": "one", "annotations": []}]})];
        let resp = response("resp_a1", 0, "m", "completed", out, None, &r.echo, None, None);
        put("resp_a1", 7, resp, r.items.clone(), r.history.clone());
        let c = chat_for(br#"{"input":"second","previous_response_id":"resp_a1"}"#, 7);
        assert_eq!(c["messages"], json!([{"role": "user", "content": "first"}, {"role": "assistant", "content": "one"}, {"role": "user", "content": "second"}]));
        // Another key does not see it; an item reference finds the stored item.
        assert!(request(br#"{"input":"x","previous_response_id":"resp_a1"}"#, 8).is_err());
        let c = chat_for(br#"{"input":[{"type":"item_reference","id":"msg_x_0"},{"role":"user","content":"again"}]}"#, 7);
        assert_eq!(c["messages"][0], json!({"role": "assistant", "content": "one"}));
        let st = get("resp_a1", 7).unwrap();
        assert_eq!(input_items(&st, "")["data"][0]["content"], "first");
        assert!(delete("resp_a1", 7));
        assert!(get("resp_a1", 7).is_none());
    }

    fn chat_for(body: &[u8], owner: u64) -> Value { serde_json::from_slice(&request(body, owner).unwrap().chat).unwrap() }

    fn events(buf: &[u8]) -> Vec<Value> {
        String::from_utf8_lossy(buf).split("\n\n").filter_map(|e| e.lines().find_map(|l| l.strip_prefix("data: "))).map(|d| serde_json::from_str(d).unwrap()).collect()
    }

    #[test]
    fn stream_events_and_items() {
        for summary in [false, true] {
            let mut st = Stream::new(true, "resp_abc", summary);
            let mut w = Vec::new();
            st.start(&mut w, &json!({"id": "resp_abc", "status": "in_progress"})).unwrap();
            for p in ["Let me ", "think.</th", "ink>The answer", " is 4."] { st.feed(&mut w, p).unwrap(); }
            st.finish(&mut w, "").unwrap();
            st.calls(&mut w, &[("f".into(), "{\"x\":1}".into())]).unwrap();
            st.end(&mut w, &json!({"status": "completed"})).unwrap();
            let ev = events(&w);
            let types: Vec<&str> = ev.iter().map(|e| e["type"].as_str().unwrap()).collect();
            let rdelta = if summary { "response.reasoning_summary_text.delta" } else { "response.reasoning_text.delta" };
            assert_eq!(types.first(), Some(&"response.created"));
            assert_eq!(types.last(), Some(&"response.completed"));
            assert!(types.contains(&rdelta) && types.contains(&"response.output_text.delta") && types.contains(&"response.function_call_arguments.done"));
            // Sequence numbers count up from 0.
            assert!(ev.iter().enumerate().all(|(i, e)| e["sequence_number"] == i as u64));
            let items = st.items();
            assert_eq!(items.iter().map(|i| i["type"].as_str().unwrap()).collect::<Vec<_>>(), ["reasoning", "message", "function_call"]);
            let rt = if summary { &items[0]["summary"][0]["text"] } else { &items[0]["content"][0]["text"] };
            assert_eq!(rt, "Let me think.");
            assert_eq!(items[1]["content"][0]["text"], "The answer is 4.");
            assert_eq!(items[2]["call_id"], "call_abc_0");
            assert_eq!(st.reasoning(), "Let me think.");
            // The deltas add up to the done text.
            let deltas: String = ev.iter().filter(|e| e["type"] == "response.output_text.delta").map(|e| e["delta"].as_str().unwrap()).collect();
            assert_eq!(deltas, "The answer is 4.");
        }
        let mut st = Stream::new(false, "resp_e", false);
        st.finish(&mut std::io::sink(), "").unwrap();
        st.ensure_message(&mut std::io::sink()).unwrap();
        assert_eq!(st.items()[0]["content"][0]["text"], "");
    }
}
