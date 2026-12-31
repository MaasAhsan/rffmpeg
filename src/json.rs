//! Just enough JSON for the tool server.
use std::fmt::Write;
#[derive(Clone, Debug, PartialEq)]
pub enum Json { Null, Bool(bool), Num(f64), Str(String), Arr(Vec<Json>), Obj(Vec<(String, Json)>) }
use Json::*;
impl From<&str> for Json { fn from(s: &str) -> Self { Str(s.into()) } }
impl From<String> for Json { fn from(s: String) -> Self { Str(s) } }
impl From<f64> for Json { fn from(n: f64) -> Self { Num(n) } }
impl From<bool> for Json { fn from(b: bool) -> Self { Bool(b) } }
impl From<Vec<Json>> for Json { fn from(v: Vec<Json>) -> Self { Arr(v) } }
/// `obj!{ "a" => 1.0, "b" => "x" }`
macro_rules! obj { ($($k:expr => $v:expr),* $(,)?) => { $crate::json::Json::Obj(vec![$(($k.to_string(), $crate::json::Json::from($v))),*]) } }
pub(crate) use obj;

impl Json {
    pub fn get(&self, k: &str) -> &Json { if let Obj(o) = self { if let Some(x) = o.iter().rev().find(|x| x.0 == k) { return &x.1 } } &Null }
    pub fn str(&self) -> Option<&str> { if let Str(s) = self { Some(s) } else { None } }
    pub fn parse(s: &str) -> Result<Json, String> { let mut p = Parser { b: s.as_bytes(), at: 0 }; let v = p.value(0)?; p.space(); if p.at < p.b.len() { return Err(p.bad()) } Ok(v) }
}
impl std::fmt::Display for Json {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        fn text(f: &mut std::fmt::Formatter, s: &str) -> std::fmt::Result { f.write_char('"')?; for c in s.chars() { match c { '"' => f.write_str("\\\"")?, '\\' => f.write_str("\\\\")?, '\n' => f.write_str("\\n")?, c if (c as u32) < 32 || c == '\u{2028}' || c == '\u{2029}' => write!(f, "\\u{:04x}", c as u32)?, c => f.write_char(c)? } } f.write_char('"') }
        match self {
            Null => f.write_str("null"), Bool(b) => write!(f, "{b}"), Num(n) if n.is_finite() => write!(f, "{n}"), Num(_) => f.write_str("null"), Str(s) => text(f, s),
            Arr(v) => { f.write_char('[')?; for (i, x) in v.iter().enumerate() { if i > 0 { f.write_char(',')? } write!(f, "{x}")? } f.write_char(']') }
            Obj(v) => { f.write_char('{')?; for (i, (k, x)) in v.iter().enumerate() { if i > 0 { f.write_char(',')? } text(f, k)?; write!(f, ":{x}")? } f.write_char('}') }
        }
    }
}
struct Parser<'a> { b: &'a [u8], at: usize }
impl Parser<'_> {
    fn bad(&self) -> String { format!("bad JSON at byte {}", self.at) }
    fn space(&mut self) { while self.b.get(self.at).is_some_and(|c| b" \t\r\n".contains(c)) { self.at += 1 } }
    fn eat(&mut self, c: u8) -> bool { self.space(); let y = self.b.get(self.at) == Some(&c); self.at += y as usize; y }
    fn word(&mut self, w: &str, v: Json) -> Result<Json, String> { if self.b[self.at..].starts_with(w.as_bytes()) { self.at += w.len(); Ok(v) } else { Err(self.bad()) } }
    fn value(&mut self, depth: usize) -> Result<Json, String> {
        self.space(); if depth > 64 { return Err("JSON nested too deeply".into()) }
        match self.b.get(self.at).copied() {
            Some(b'n') => self.word("null", Null), Some(b't') => self.word("true", Bool(true)), Some(b'f') => self.word("false", Bool(false)), Some(b'"') => self.string().map(Str),
            Some(b'[') => { self.at += 1; let mut v = vec![]; if self.eat(b']') { return Ok(Arr(v)) } loop { v.push(self.value(depth + 1)?); if self.eat(b']') { return Ok(Arr(v)) } if !self.eat(b',') { return Err(self.bad()) } } }
            Some(b'{') => { self.at += 1; let mut v = vec![]; if self.eat(b'}') { return Ok(Obj(v)) } loop { self.space(); let k = self.string()?; if !self.eat(b':') { return Err(self.bad()) } v.push((k, self.value(depth + 1)?)); if self.eat(b'}') { return Ok(Obj(v)) } if !self.eat(b',') { return Err(self.bad()) } } }
            Some(c) if c == b'-' || c.is_ascii_digit() => { let s = self.at; while self.b.get(self.at).is_some_and(|c| b"+-.eE0123456789".contains(c)) { self.at += 1 } std::str::from_utf8(&self.b[s..self.at]).ok().and_then(|t| t.parse().ok()).map(Num).ok_or_else(|| self.bad()) }
            _ => Err(self.bad()),
        }
    }
    fn hex(&mut self) -> Result<u32, String> { let v = self.b.get(self.at..self.at + 4).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u32::from_str_radix(h, 16).ok()).ok_or_else(|| self.bad())?; self.at += 4; Ok(v) }
    fn string(&mut self) -> Result<String, String> {
        if self.b.get(self.at) != Some(&b'"') { return Err(self.bad()) } self.at += 1; let mut o = vec![];
        loop { let c = *self.b.get(self.at).ok_or_else(|| self.bad())?; self.at += 1;
            match c { b'"' => return String::from_utf8(o).map_err(|_| self.bad()),
                b'\\' => { let e = *self.b.get(self.at).ok_or_else(|| self.bad())?; self.at += 1; let ch = match e { b'n' => '\n', b't' => '\t', b'r' => '\r', b'b' => '\u{8}', b'f' => '\u{c}', b'"' | b'\\' | b'/' => e as char,
                    b'u' => { let mut v = self.hex()?; if (0xD800..0xDC00).contains(&v) && self.b[self.at..].starts_with(b"\\u") { self.at += 2; let l = self.hex()?; if (0xDC00..0xE000).contains(&l) { v = 0x10000 + ((v - 0xD800) << 10) + (l - 0xDC00) } } char::from_u32(v).unwrap_or('\u{fffd}') } _ => return Err(self.bad()) };
                    o.extend(ch.encode_utf8(&mut [0; 4]).as_bytes()) }
                0..32 => return Err(self.bad()), c => o.push(c) } }
    }
}
