//! **`3DTILES_metadata` 的 styling**（最小可用：`show` / `color` 表达式）。
//!
//! # 对应 Cesium
//!
//! `Cesium3DTileStyle`（`web/cesium/Cesium.js` 180040）：
//! `show` / `color` / `pointSize`... 都是 **StyleExpression**；
//! `color` 的值是 `color("red")`、`color("#ff0000")`、`color("rgb(255,0,0)")`
//! 这类 CSS 颜色；也支持 `conditions` 数组：
//!
//! ```js
//! style.color = {
//!   conditions: [
//!     ['${height} > 2', 'color("cyan")'],
//!     ['true', 'color("blue")']
//!   ]
//! }
//! ```
//!
//! # 这里支持什么
//!
//! - 表达式求值：`${prop}` 变量、数字/字符串/布尔字面量、
//!   `>` `<` `>=` `<=` `==` `!=`、`&&` `||` `!`、三元 `a ? b : c`、
//!   括号、`color("...")`
//! - `Style`：`show`（bool 或表达式）、`color`（表达式或 `conditions`）
//! - 不在范围内：`pointSize` / `label*` / `distanceDisplayCondition` 等
//!   其余字段（解析不报错，但求值只用 show/color）。

use serde_json::Value as JsonValue;

use crate::metadata::Entity;

/// 一个已求值的颜色（RGBA，0..1）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Color {
    /// 红。
    pub r: f32,
    /// 绿。
    pub g: f32,
    /// 蓝。
    pub b: f32,
    /// 透明度。
    pub a: f32,
}

impl Color {
    /// 构造。
    pub fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    /// CSS 颜色字符串 → `Color`（支持常见命名色 / `#rgb` / `#rrggbb` / `#rrggbbaa`）。
    ///
    /// 对齐 Cesium `Color.fromCssColorString`（38698 行）的常见子集。
    pub fn from_css(s: &str) -> Option<Self> {
        let s = s.trim();
        // 命名色（常见）
        let named = match s.to_ascii_lowercase().as_str() {
            "white" => Some([1.0, 1.0, 1.0, 1.0]),
            "black" => Some([0.0, 0.0, 0.0, 1.0]),
            "red" => Some([1.0, 0.0, 0.0, 1.0]),
            "green" => Some([0.0, 128.0 / 255.0, 0.0, 1.0]),
            "lime" => Some([0.0, 1.0, 0.0, 1.0]),
            "blue" => Some([0.0, 0.0, 1.0, 1.0]),
            "yellow" => Some([1.0, 1.0, 0.0, 1.0]),
            "cyan" => Some([0.0, 1.0, 1.0, 1.0]),
            "magenta" => Some([1.0, 0.0, 1.0, 1.0]),
            "orange" => Some([1.0, 165.0 / 255.0, 0.0, 1.0]),
            "gray" => Some([0.5, 0.5, 0.5, 1.0]),
            "grey" => Some([0.5, 0.5, 0.5, 1.0]),
            _ => None,
        };
        if let Some([r, g, b, a]) = named {
            return Some(Self::new(r, g, b, a));
        }
        // #rgb / #rrggbb / #rrggbbaa
        if let Some(hex) = s.strip_prefix('#') {
            let parse = |h: &str| u8::from_str_radix(h, 16).ok();
            if hex.len() == 3 {
                let r = parse(&hex[0..1])?;
                let g = parse(&hex[1..2])?;
                let b = parse(&hex[2..3])?;
                return Some(Self::new(
                    (r * 17) as f32 / 255.0,
                    (g * 17) as f32 / 255.0,
                    (b * 17) as f32 / 255.0,
                    1.0,
                ));
            }
            if hex.len() == 6 || hex.len() == 8 {
                let r = parse(&hex[0..2])?;
                let g = parse(&hex[2..4])?;
                let b = parse(&hex[4..6])?;
                let a = if hex.len() == 8 {
                    parse(&hex[6..8])?
                } else {
                    255
                };
                return Some(Self::new(
                    r as f32 / 255.0,
                    g as f32 / 255.0,
                    b as f32 / 255.0,
                    a as f32 / 255.0,
                ));
            }
            return None;
        }
        // rgb(r,g,b) / rgba(r,g,b,a)
        let lower = s.to_ascii_lowercase();
        if let Some(inner) = lower
            .strip_prefix("rgb(")
            .or_else(|| lower.strip_prefix("rgba("))
            .and_then(|x| x.strip_suffix(')'))
        {
            let parts: Vec<&str> = inner.split(',').map(|p| p.trim()).collect();
            if parts.len() == 3 || parts.len() == 4 {
                let num = |p: &str| -> Option<f32> {
                    if let Some(pct) = p.strip_suffix('%') {
                        pct.parse::<f32>().ok().map(|v| v / 100.0)
                    } else {
                        p.parse::<f32>().ok().map(|v| v / 255.0)
                    }
                };
                let r = num(parts[0])?;
                let g = num(parts[1])?;
                let b = num(parts[2])?;
                let a = if parts.len() == 4 {
                    parts[3].parse::<f32>().ok()?
                } else {
                    1.0
                };
                return Some(Self::new(r, g, b, a));
            }
            return None;
        }
        None
    }
}

/// 一个求值结果。
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// 数值。
    Number(f64),
    /// 字符串。
    Str(String),
    /// 布尔。
    Bool(bool),
    /// 颜色。
    Color(Color),
    /// 空。
    Null,
}

impl Value {
    /// 转 bool（真值判断）。
    pub fn truthy(&self) -> bool {
        match self {
            Value::Number(n) => *n != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::Bool(b) => *b,
            Value::Color(_) => true,
            Value::Null => false,
        }
    }
}

/// 从一个实体（属性 map）取 `${name}` 变量。
pub type Lookup<'a> = &'a dyn Fn(&str) -> Option<Value>;

/// **求值一个 style 表达式**（`${prop}` 变量、比较、逻辑、三元、`color()`）。
///
/// 支持：
/// - 字面量：数字、`"..."`、`true`/`false`、`null`
/// - 变量：`${height}`（用 `lookup` 取）
/// - 比较：`>` `<` `>=` `<=` `==` `!=`
/// - 逻辑：`&&` `||` `!`
/// - 三元：`cond ? a : b`
/// - `color("...")`
///
/// 返回 None 表示语法错误或求值失败（不 panic）。
pub fn eval(expr: &str, lookup: Lookup<'_>) -> Option<Value> {
    let tokens = tokenize(expr)?;
    let mut p = Parser {
        tokens: &tokens,
        pos: 0,
        lookup,
    };
    let v = p.parse_expr()?;
    if p.pos != p.tokens.len() {
        return None;
    }
    Some(v)
}

/// 一个条件数组：`[ [condition, value], ... ]`。
///
/// 对齐 Cesium 的 `conditions` 形式（`['${height} > 2', 'color("cyan")']`）。
pub fn eval_conditions(conditions: &JsonValue, lookup: Lookup<'_>) -> Option<Value> {
    // `conditions` 可能是 `{ "conditions": [...] }`（Cesium 的 style 对象），
    // 也可能直接就是数组。
    let arr = match conditions {
        JsonValue::Object(_) => conditions.get("conditions")?.as_array()?,
        other => other.as_array()?,
    };
    for item in arr {
        let pair = item.as_array()?;
        if pair.len() != 2 {
            continue;
        }
        let cond = pair[0].as_str()?;
        let value_expr = pair[1].as_str()?;
        let c = eval(cond, lookup)?;
        if c.truthy() {
            return eval(value_expr, lookup);
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Number(f64),
    Str(String),
    Ident(String),
    Var(String), // ${...}
    LParen,
    RParen,
    Question,
    Colon,
    Comma,
    Op(String), // > < >= <= == != && ||
    Bang,
}

fn tokenize(s: &str) -> Option<Vec<Token>> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == '(' {
            out.push(Token::LParen);
            i += 1;
            continue;
        }
        if c == ')' {
            out.push(Token::RParen);
            i += 1;
            continue;
        }
        if c == '?' {
            out.push(Token::Question);
            i += 1;
            continue;
        }
        if c == ':' {
            out.push(Token::Colon);
            i += 1;
            continue;
        }
        if c == ',' {
            out.push(Token::Comma);
            i += 1;
            continue;
        }
        if c == '!' {
            if i + 1 < b.len() && b[i + 1] == b'=' {
                out.push(Token::Op("!=".into()));
                i += 2;
            } else {
                out.push(Token::Bang);
                i += 1;
            }
            continue;
        }
        if c == '&' && i + 1 < b.len() && b[i + 1] == b'&' {
            out.push(Token::Op("&&".into()));
            i += 2;
            continue;
        }
        if c == '|' && i + 1 < b.len() && b[i + 1] == b'|' {
            out.push(Token::Op("||".into()));
            i += 2;
            continue;
        }
        if (c == '>' || c == '<' || c == '=') && i + 1 < b.len() && b[i + 1] == b'=' {
            out.push(Token::Op(format!("{c}=")));
            i += 2;
            continue;
        }
        if c == '>' || c == '<' {
            out.push(Token::Op(c.to_string()));
            i += 1;
            continue;
        }
        if c == '"' || c == '\'' {
            let quote = c;
            let start = i + 1;
            i += 1;
            while i < b.len() && (b[i] as char) != quote {
                i += 1;
            }
            if i >= b.len() {
                return None;
            }
            out.push(Token::Str(s[start..i].to_string()));
            i += 1;
            continue;
        }
        if c == '$' && i + 1 < b.len() && b[i + 1] == b'{' {
            let start = i + 2;
            i += 2;
            while i < b.len() && b[i] != b'}' {
                i += 1;
            }
            if i >= b.len() {
                return None;
            }
            out.push(Token::Var(s[start..i].to_string()));
            i += 1;
            continue;
        }
        if c.is_ascii_digit()
            || (c == '-' && i + 1 < b.len() && (b[i + 1] as char).is_ascii_digit())
        {
            let start = i;
            i += 1;
            while i < b.len() && ((b[i] as char).is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            out.push(Token::Number(s[start..i].parse().ok()?));
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            i += 1;
            while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(Token::Ident(s[start..i].to_string()));
            continue;
        }
        return None;
    }
    Some(out)
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    lookup: Lookup<'a>,
}

impl Parser<'_> {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        let t = self.tokens.get(self.pos)?.clone();
        self.pos += 1;
        Some(t)
    }

    fn parse_expr(&mut self) -> Option<Value> {
        self.parse_ternary()
    }

    fn parse_ternary(&mut self) -> Option<Value> {
        let cond = self.parse_or()?;
        if matches!(self.peek(), Some(Token::Question)) {
            self.next();
            let then = self.parse_expr()?;
            if !matches!(self.next(), Some(Token::Colon)) {
                return None;
            }
            let els = self.parse_expr()?;
            return Some(if cond.truthy() { then } else { els });
        }
        Some(cond)
    }

    fn parse_or(&mut self) -> Option<Value> {
        let mut left = self.parse_and()?;
        while let Some(Token::Op(op)) = self.peek().cloned()
            && op == "||"
        {
            self.next();
            let right = self.parse_and()?;
            left = Value::Bool(left.truthy() || right.truthy());
        }
        Some(left)
    }

    fn parse_and(&mut self) -> Option<Value> {
        let mut left = self.parse_cmp()?;
        while let Some(Token::Op(op)) = self.peek().cloned()
            && op == "&&"
        {
            self.next();
            let right = self.parse_cmp()?;
            left = Value::Bool(left.truthy() && right.truthy());
        }
        Some(left)
    }

    fn parse_cmp(&mut self) -> Option<Value> {
        let left = self.parse_unary()?;
        if let Some(Token::Op(op)) = self.peek().cloned()
            && matches!(op.as_str(), ">" | "<" | ">=" | "<=" | "==" | "!=")
        {
            self.next();
            let right = self.parse_unary()?;
            let (a, b) = (to_number(&left)?, to_number(&right)?);
            let r = match op.as_str() {
                ">" => a > b,
                "<" => a < b,
                ">=" => a >= b,
                "<=" => a <= b,
                "==" => a == b,
                "!=" => a != b,
                _ => return None,
            };
            return Some(Value::Bool(r));
        }
        Some(left)
    }

    fn parse_unary(&mut self) -> Option<Value> {
        if matches!(self.peek(), Some(Token::Bang)) {
            self.next();
            let v = self.parse_unary()?;
            return Some(Value::Bool(!v.truthy()));
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Option<Value> {
        match self.next()? {
            Token::Number(n) => Some(Value::Number(n)),
            Token::Str(s) => Some(Value::Str(s)),
            Token::Var(name) => (self.lookup)(&name),
            Token::Ident(id) => match id.as_str() {
                "true" => Some(Value::Bool(true)),
                "false" => Some(Value::Bool(false)),
                "null" => Some(Value::Null),
                "color" => {
                    if !matches!(self.next(), Some(Token::LParen)) {
                        return None;
                    }
                    let arg = self.next()?;
                    if !matches!(self.next(), Some(Token::RParen)) {
                        return None;
                    }
                    match arg {
                        Token::Str(s) => Color::from_css(&s).map(Value::Color),
                        _ => None,
                    }
                }
                _ => None,
            },
            Token::LParen => {
                let v = self.parse_expr()?;
                if !matches!(self.next(), Some(Token::RParen)) {
                    return None;
                }
                Some(v)
            }
            _ => None,
        }
    }
}

fn to_number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => Some(*n),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

/// 一个 **style**（从 tileset 的 `style` 字段解析；只支持 show/color）。
///
/// 对齐 `Cesium3DTileStyle` 的 `show` / `color`：
/// - 字符串 → 表达式
/// - 对象 `{ conditions: [[cond, val], ...] }` → 条件列表
#[derive(Debug, Clone, Default)]
pub struct Style {
    /// `show` 表达式（原始 JSON）。
    pub show: Option<JsonValue>,
    /// `color` 表达式（原始 JSON）。
    pub color: Option<JsonValue>,
}

impl Style {
    /// 由 JSON 构造。
    pub fn from_json(v: &JsonValue) -> Self {
        Self {
            show: v.get("show").cloned(),
            color: v.get("color").cloned(),
        }
    }

    /// 对一个实体求 `show`（缺省 true）。
    pub fn eval_show(&self, entity: &Entity) -> bool {
        let Some(v) = &self.show else { return true };
        let lookup = |name: &str| entity_lookup(entity, name);
        match v {
            JsonValue::Bool(b) => *b,
            JsonValue::String(s) => eval(s, &lookup).map(|x| x.truthy()).unwrap_or(true),
            JsonValue::Object(_) => eval_conditions(v, &lookup)
                .map(|x| x.truthy())
                .unwrap_or(true),
            _ => true,
        }
    }

    /// 对一个实体求 `color`（缺省 None → 用材质/顶点色）。
    pub fn eval_color(&self, entity: &Entity) -> Option<Color> {
        let v = self.color.as_ref()?;
        let lookup = |name: &str| entity_lookup(entity, name);
        match v {
            JsonValue::String(s) => match eval(s, &lookup)? {
                Value::Color(c) => Some(c),
                Value::Str(cs) => Color::from_css(&cs),
                _ => None,
            },
            JsonValue::Object(_) => match eval_conditions(v, &lookup)? {
                Value::Color(c) => Some(c),
                Value::Str(cs) => Color::from_css(&cs),
                _ => None,
            },
            _ => None,
        }
    }
}

/// 从实体取 `${name}`：properties 里的值（数字/字符串/布尔/颜色）。
fn entity_lookup(entity: &Entity, name: &str) -> Option<Value> {
    let v = entity.properties.get(name)?;
    match v {
        JsonValue::Number(n) => n.as_f64().map(Value::Number),
        JsonValue::String(s) => Some(Value::Str(s.clone())),
        JsonValue::Bool(b) => Some(Value::Bool(*b)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entity(props: serde_json::Value) -> Entity {
        Entity::from_json(&serde_json::json!({
            "class": "c",
            "properties": props
        }))
        .unwrap()
    }

    /// **表达式**：`${height} > 2` → 布尔。
    #[test]
    fn 求值比较表达式() {
        let e = entity(serde_json::json!({"height": 5}));
        let lookup = |n: &str| entity_lookup(&e, n);
        assert_eq!(eval("${height} > 2", &lookup), Some(Value::Bool(true)));
        assert_eq!(eval("${height} < 2", &lookup), Some(Value::Bool(false)));
        assert_eq!(eval("${height} >= 5", &lookup), Some(Value::Bool(true)));
    }

    /// **三元 + color()**：Cesium 的示例
    /// `(${height} > 2) ? color("cyan") : color("blue")`。
    #[test]
    fn 求值三元与color() {
        let e1 = entity(serde_json::json!({"height": 5}));
        let l1 = |n: &str| entity_lookup(&e1, n);
        let v = eval("${height} > 2 ? color(\"cyan\") : color(\"blue\")", &l1).unwrap();
        assert_eq!(v, Value::Color(Color::new(0.0, 1.0, 1.0, 1.0)));

        let e2 = entity(serde_json::json!({"height": 1}));
        let l2 = |n: &str| entity_lookup(&e2, n);
        let v2 = eval("${height} > 2 ? color(\"cyan\") : color(\"blue\")", &l2).unwrap();
        assert_eq!(v2, Value::Color(Color::new(0.0, 0.0, 1.0, 1.0)));
    }

    /// **Style::eval_color 的 conditions 形式**。
    #[test]
    fn style_conditions() {
        let style = Style::from_json(&serde_json::json!({
            "color": {
                "conditions": [
                    ["${height} > 2", "color(\"cyan\")"],
                    ["true", "color(\"blue\")"]
                ]
            }
        }));
        let e = entity(serde_json::json!({"height": 5}));
        assert_eq!(
            style.eval_color(&e),
            Some(Color::new(0.0, 1.0, 1.0, 1.0)),
            "height>2 → cyan"
        );
        let e2 = entity(serde_json::json!({"height": 1}));
        assert_eq!(
            style.eval_color(&e2),
            Some(Color::new(0.0, 0.0, 1.0, 1.0)),
            "fallback → blue"
        );
    }

    /// **CSS 颜色**：命名 / #rrggbb / rgb()。
    #[test]
    fn css颜色() {
        assert_eq!(Color::from_css("red"), Some(Color::new(1.0, 0.0, 0.0, 1.0)));
        assert_eq!(
            Color::from_css("#ff0000"),
            Some(Color::new(1.0, 0.0, 0.0, 1.0))
        );
        assert_eq!(
            Color::from_css("rgb(0, 255, 0)"),
            Some(Color::new(0.0, 1.0, 0.0, 1.0))
        );
        assert_eq!(
            Color::from_css("#000"),
            Some(Color::new(0.0, 0.0, 0.0, 1.0))
        );
        assert!(Color::from_css("notacolor").is_none());
    }

    /// **show 表达式**：`${height} > 2` 决定显隐。
    #[test]
    fn show表达式() {
        let style = Style::from_json(&serde_json::json!({
            "show": "${height} > 2"
        }));
        let e1 = entity(serde_json::json!({"height": 5}));
        assert!(style.eval_show(&e1));
        let e2 = entity(serde_json::json!({"height": 1}));
        assert!(!style.eval_show(&e2));
    }

    /// 语法错误 → None（不 panic）。
    #[test]
    fn 语法错误返回none() {
        let e = entity(serde_json::json!({"height": 5}));
        let l = |n: &str| entity_lookup(&e, n);
        assert_eq!(eval("${height} > ", &l), None);
        assert_eq!(eval("color(", &l), None);
    }
}
