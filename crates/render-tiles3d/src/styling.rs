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
    /// 二维向量（Cesium `Cartesian2`）。
    Vec2([f64; 2]),
    /// 四维向量（Cesium `Cartesian4`）。
    Vec4([f64; 4]),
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
            Value::Vec2(_) => true,
            Value::Vec4(_) => true,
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
        // 算术运算符（Cesium style 语言支持 + - * / %）
        if matches!(c, '+' | '-' | '*' | '/' | '%') {
            // 注意 `-` 后跟数字可能是负数（由下面的数字分支处理）。
            let is_negative_number = c == '-'
                && i + 1 < b.len()
                && ((b[i + 1] as char).is_ascii_digit())
                && (out.is_empty()
                    || matches!(
                        out.last(),
                        Some(Token::LParen | Token::Comma | Token::Question | Token::Colon)
                            | Some(Token::Op(_))
                    ));
            if !is_negative_number {
                out.push(Token::Op(c.to_string()));
                i += 1;
                continue;
            }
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
            // 科学计数法：e/E [+-]? 数字（如 5.5e6、1.5e-3）
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                let mut j = i + 1;
                if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
                    j += 1;
                }
                let digits_start = j;
                while j < b.len() && (b[j] as char).is_ascii_digit() {
                    j += 1;
                }
                if j > digits_start {
                    i = j;
                }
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

    /// 乘除 `* / %`。
    fn parse_mul(&mut self) -> Option<Value> {
        let mut left = self.parse_unary()?;
        while let Some(Token::Op(op)) = self.peek().cloned()
            && matches!(op.as_str(), "*" | "/" | "%")
        {
            self.next();
            let right = self.parse_unary()?;
            let a = to_number(&left)?;
            let b = to_number(&right)?;
            let r = match op.as_str() {
                "*" => a * b,
                "/" => {
                    if b == 0.0 {
                        return None;
                    }
                    a / b
                }
                "%" => {
                    if b == 0.0 {
                        return None;
                    }
                    a % b
                }
                _ => return None,
            };
            left = Value::Number(r);
        }
        Some(left)
    }

    /// 加减 `+ -`。
    fn parse_add(&mut self) -> Option<Value> {
        let mut left = self.parse_mul()?;
        while let Some(Token::Op(op)) = self.peek().cloned()
            && matches!(op.as_str(), "+" | "-")
        {
            self.next();
            let right = self.parse_mul()?;
            let a = to_number(&left)?;
            let b = to_number(&right)?;
            left = Value::Number(match op.as_str() {
                "+" => a + b,
                "-" => a - b,
                _ => return None,
            });
        }
        Some(left)
    }

    fn parse_cmp(&mut self) -> Option<Value> {
        let left = self.parse_add()?;
        if let Some(Token::Op(op)) = self.peek().cloned()
            && matches!(op.as_str(), ">" | "<" | ">=" | "<=" | "==" | "!=")
        {
            self.next();
            let right = self.parse_add()?;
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
            Token::Str(s) => {
                // **字符串内插**（Cesium 的 `VARIABLE_IN_STRING`，168080）：
                // 含 `${` 的字面量按 `${name}` 用 lookup 取值后拼成字符串。
                if s.contains("${") {
                    interpolate_string(&s, self.lookup).map(Value::Str)
                } else {
                    Some(Value::Str(s))
                }
            }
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
                // `vec2(a, b)` / `vec4(a, b, c, d)`（Cesium style 语言的元组）
                "vec2" | "vec3" | "vec4" | "cartesian2" | "cartesian3" | "cartesian4" => {
                    let n = match id.as_str() {
                        "vec2" | "cartesian2" => 2,
                        "vec3" | "cartesian3" => 3,
                        _ => 4,
                    };
                    if !matches!(self.next(), Some(Token::LParen)) {
                        return None;
                    }
                    let mut vals = Vec::new();
                    loop {
                        let v = self.parse_expr()?;
                        vals.push(to_number(&v)?);
                        match self.next()? {
                            Token::Comma => continue,
                            Token::RParen => break,
                            _ => return None,
                        }
                    }
                    if vals.len() != n {
                        return None;
                    }
                    match n {
                        2 => Some(Value::Vec2([vals[0], vals[1]])),
                        3 => Some(Value::Vec4([vals[0], vals[1], vals[2], 0.0])),
                        _ => Some(Value::Vec4([vals[0], vals[1], vals[2], vals[3]])),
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

/// **字符串内插**：`"A (${height}m)"` → 把每个 `${name}` 用 lookup 的值替换掉。
///
/// 对齐 Cesium 的 `VARIABLE_IN_STRING`（`replaceVariables` / `parseLiteral`
/// 168080）：字面量里的 `${x}` 会被解析成变量值，再与其它段拼成字符串。
fn interpolate_string(s: &str, lookup: Lookup<'_>) -> Option<String> {
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find("${") {
        out.push_str(&rest[..i]);
        let after = &rest[i + 2..];
        let j = after.find('}')?;
        let name = &after[..j];
        let v = lookup(name)?;
        out.push_str(&match v {
            Value::Str(s) => s,
            Value::Number(n) => n.to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Color(_) | Value::Vec2(_) | Value::Vec4(_) => "".to_string(),
            Value::Null => String::new(),
        });
        rest = &after[j + 1..];
    }
    out.push_str(rest);
    Some(out)
}

/// 一个 **style**（`Cesium3DTileStyle` 的字段集合）。
///
/// 对齐 `Cesium3DTileStyle`（Cesium.js 180040）：每个字段都是「表达式或
/// conditions 或字面量」。这里**解析不校验类型**，求值时按 Cesium 的返回
/// 类型转换（`eval_number` / `eval_string` / `eval_bool` / `eval_color` /
/// `eval_vec2` / `eval_vec4`）。
///
/// # 支持的字段（Cesium 的全部 style 字段）
///
/// | 字段 | 返回类型 |
/// | --- | --- |
/// | `show` | Boolean |
/// | `color` | Color |
/// | `pointSize` | Number |
/// | `pointOutlineColor` | Color |
/// | `pointOutlineWidth` | Number |
/// | `labelColor` | Color |
/// | `labelOutlineColor` | Color |
/// | `labelOutlineWidth` | Number |
/// | `font` | String |
/// | `labelStyle` | String（LabelStyle） |
/// | `labelText` | String |
/// | `backgroundColor` | Color |
/// | `backgroundPadding` | vec2 |
/// | `backgroundEnabled` | Boolean |
/// | `scaleByDistance` | vec4 |
/// | `translucencyByDistance` | vec4 |
/// | `distanceDisplayCondition` | vec2 |
/// | `heightOffset` | Number |
/// | `anchorLineEnabled` | Boolean |
/// | `anchorLineColor` | Color |
/// | `image` | String |
/// | `disableDepthTestDistance` | Number |
/// | `horizontalOrigin` | String（HorizontalOrigin） |
/// | `verticalOrigin` | String（VerticalOrigin） |
/// | `labelHorizontalOrigin` | String |
/// | `labelVerticalOrigin` | String |
/// | `lineWidth` | Number |
/// | `meta` | 自定义（不求值） |
///
/// 不在 Cesium 字段表里的键会被忽略（与 Cesium 一致）：它们会在
/// `Style::from_json` 里被丢弃。
#[derive(Debug, Clone, Default)]
pub struct Style {
    /// `show` 表达式。
    pub show: Option<JsonValue>,
    /// `color` 表达式。
    pub color: Option<JsonValue>,
    /// `pointSize`（Number）。
    pub point_size: Option<JsonValue>,
    /// `pointOutlineColor`（Color）。
    pub point_outline_color: Option<JsonValue>,
    /// `pointOutlineWidth`（Number）。
    pub point_outline_width: Option<JsonValue>,
    /// `labelColor`（Color）。
    pub label_color: Option<JsonValue>,
    /// `labelOutlineColor`（Color）。
    pub label_outline_color: Option<JsonValue>,
    /// `labelOutlineWidth`（Number）。
    pub label_outline_width: Option<JsonValue>,
    /// `font`（String）。
    pub font: Option<JsonValue>,
    /// `labelStyle`（String: `"FILL"` / `"OUTLINE"` / `"FILL_AND_OUTLINE"`）。
    pub label_style: Option<JsonValue>,
    /// `labelText`（String）。
    pub label_text: Option<JsonValue>,
    /// `backgroundColor`（Color）。
    pub background_color: Option<JsonValue>,
    /// `backgroundPadding`（vec2）。
    pub background_padding: Option<JsonValue>,
    /// `backgroundEnabled`（Boolean）。
    pub background_enabled: Option<JsonValue>,
    /// `scaleByDistance`（vec4）。
    pub scale_by_distance: Option<JsonValue>,
    /// `translucencyByDistance`（vec4）。
    pub translucency_by_distance: Option<JsonValue>,
    /// `distanceDisplayCondition`（vec2）。
    pub distance_display_condition: Option<JsonValue>,
    /// `heightOffset`（Number）。
    pub height_offset: Option<JsonValue>,
    /// `anchorLineEnabled`（Boolean）。
    pub anchor_line_enabled: Option<JsonValue>,
    /// `anchorLineColor`（Color）。
    pub anchor_line_color: Option<JsonValue>,
    /// `image`（String）。
    pub image: Option<JsonValue>,
    /// `disableDepthTestDistance`（Number）。
    pub disable_depth_test_distance: Option<JsonValue>,
    /// `horizontalOrigin`（HorizontalOrigin 字符串）。
    pub horizontal_origin: Option<JsonValue>,
    /// `verticalOrigin`（VerticalOrigin 字符串）。
    pub vertical_origin: Option<JsonValue>,
    /// `labelHorizontalOrigin`。
    pub label_horizontal_origin: Option<JsonValue>,
    /// `labelVerticalOrigin`。
    pub label_vertical_origin: Option<JsonValue>,
    /// `lineWidth`（Number）。
    pub line_width: Option<JsonValue>,
    /// `meta`（自定义变量表；不参与求值，保留原样）。
    pub meta: Option<JsonValue>,
}

impl Style {
    /// 由 JSON 构造（只收 Cesium 的字段；未知键忽略）。
    pub fn from_json(v: &JsonValue) -> Self {
        let g = |k: &str| v.get(k).cloned();
        Self {
            show: g("show"),
            color: g("color"),
            point_size: g("pointSize"),
            point_outline_color: g("pointOutlineColor"),
            point_outline_width: g("pointOutlineWidth"),
            label_color: g("labelColor"),
            label_outline_color: g("labelOutlineColor"),
            label_outline_width: g("labelOutlineWidth"),
            font: g("font"),
            label_style: g("labelStyle"),
            label_text: g("labelText"),
            background_color: g("backgroundColor"),
            background_padding: g("backgroundPadding"),
            background_enabled: g("backgroundEnabled"),
            scale_by_distance: g("scaleByDistance"),
            translucency_by_distance: g("translucencyByDistance"),
            distance_display_condition: g("distanceDisplayCondition"),
            height_offset: g("heightOffset"),
            anchor_line_enabled: g("anchorLineEnabled"),
            anchor_line_color: g("anchorLineColor"),
            image: g("image"),
            disable_depth_test_distance: g("disableDepthTestDistance"),
            horizontal_origin: g("horizontalOrigin"),
            vertical_origin: g("verticalOrigin"),
            label_horizontal_origin: g("labelHorizontalOrigin"),
            label_vertical_origin: g("labelVerticalOrigin"),
            line_width: g("lineWidth"),
            meta: g("meta"),
        }
    }

    /// **通用求值**：对一个字段的 JSON（字面量 / 字符串表达式 / conditions）
    /// 用实体求值，返回 `Option<Value>`。
    ///
    /// 字符串值的处理（Cesium 的 style 语言里往往不带引号，如
    /// `image: "img/icon.png"`、`font: "24px sans-serif"`）：
    /// 1. 先按表达式求值（`${x}` 变量、比较、三元、`color(...)`、`vec2(...)`）
    /// 2. 求值失败 → **原样返回该字符串**（宽容 —— 这些字符串字段本身就是
    ///    「最终字符串」）
    fn eval_field(v: &JsonValue, entity: &Entity) -> Option<Value> {
        let lookup = |name: &str| entity_lookup(entity, name);
        match v {
            JsonValue::Bool(b) => Some(Value::Bool(*b)),
            JsonValue::Number(n) => n.as_f64().map(Value::Number),
            JsonValue::String(s) => Some(eval(s, &lookup).unwrap_or_else(|| Value::Str(s.clone()))),
            JsonValue::Object(_) => eval_conditions(v, &lookup),
            _ => None,
        }
    }

    /// 求 `show`（缺省 true）。
    pub fn eval_show(&self, entity: &Entity) -> bool {
        match &self.show {
            None => true,
            Some(v) => Self::eval_field(v, entity)
                .map(|x| x.truthy())
                .unwrap_or(true),
        }
    }

    /// 求 `color`（缺省 None → 用材质/顶点色）。
    pub fn eval_color(&self, entity: &Entity) -> Option<Color> {
        to_color(Self::eval_field(self.color.as_ref()?, entity)?)
    }

    /// 求 `pointSize`（Number，点云）。
    pub fn eval_point_size(&self, entity: &Entity) -> Option<f64> {
        to_number(&Self::eval_field(self.point_size.as_ref()?, entity)?)
    }

    /// 求 `pointOutlineColor`。
    pub fn eval_point_outline_color(&self, entity: &Entity) -> Option<Color> {
        to_color(Self::eval_field(
            self.point_outline_color.as_ref()?,
            entity,
        )?)
    }

    /// 求 `pointOutlineWidth`。
    pub fn eval_point_outline_width(&self, entity: &Entity) -> Option<f64> {
        to_number(&Self::eval_field(
            self.point_outline_width.as_ref()?,
            entity,
        )?)
    }

    /// 求 `labelColor`。
    pub fn eval_label_color(&self, entity: &Entity) -> Option<Color> {
        to_color(Self::eval_field(self.label_color.as_ref()?, entity)?)
    }

    /// 求 `labelOutlineColor`。
    pub fn eval_label_outline_color(&self, entity: &Entity) -> Option<Color> {
        to_color(Self::eval_field(
            self.label_outline_color.as_ref()?,
            entity,
        )?)
    }

    /// 求 `labelOutlineWidth`。
    pub fn eval_label_outline_width(&self, entity: &Entity) -> Option<f64> {
        to_number(&Self::eval_field(
            self.label_outline_width.as_ref()?,
            entity,
        )?)
    }

    /// 求 `font`（String）。
    pub fn eval_font(&self, entity: &Entity) -> Option<String> {
        to_string(Self::eval_field(self.font.as_ref()?, entity)?)
    }

    /// 求 `labelStyle`（String：`FILL` / `OUTLINE` / `FILL_AND_OUTLINE`）。
    pub fn eval_label_style(&self, entity: &Entity) -> Option<String> {
        to_string(Self::eval_field(self.label_style.as_ref()?, entity)?)
    }

    /// 求 `labelText`（String）。
    pub fn eval_label_text(&self, entity: &Entity) -> Option<String> {
        to_string(Self::eval_field(self.label_text.as_ref()?, entity)?)
    }

    /// 求 `backgroundColor`。
    pub fn eval_background_color(&self, entity: &Entity) -> Option<Color> {
        to_color(Self::eval_field(self.background_color.as_ref()?, entity)?)
    }

    /// 求 `backgroundPadding`（vec2）。
    pub fn eval_background_padding(&self, entity: &Entity) -> Option<[f64; 2]> {
        to_vec2(Self::eval_field(self.background_padding.as_ref()?, entity)?)
    }

    /// 求 `backgroundEnabled`（Boolean）。
    pub fn eval_background_enabled(&self, entity: &Entity) -> Option<bool> {
        Some(Self::eval_field(self.background_enabled.as_ref()?, entity)?.truthy())
    }

    /// 求 `scaleByDistance`（vec4）。
    pub fn eval_scale_by_distance(&self, entity: &Entity) -> Option<[f64; 4]> {
        to_vec4(Self::eval_field(self.scale_by_distance.as_ref()?, entity)?)
    }

    /// 求 `translucencyByDistance`（vec4）。
    pub fn eval_translucency_by_distance(&self, entity: &Entity) -> Option<[f64; 4]> {
        to_vec4(Self::eval_field(
            self.translucency_by_distance.as_ref()?,
            entity,
        )?)
    }

    /// 求 `distanceDisplayCondition`（vec2：`[near, far]`）。
    pub fn eval_distance_display_condition(&self, entity: &Entity) -> Option<[f64; 2]> {
        to_vec2(Self::eval_field(
            self.distance_display_condition.as_ref()?,
            entity,
        )?)
    }

    /// 求 `heightOffset`（Number）。
    pub fn eval_height_offset(&self, entity: &Entity) -> Option<f64> {
        to_number(&Self::eval_field(self.height_offset.as_ref()?, entity)?)
    }

    /// 求 `anchorLineEnabled`（Boolean）。
    pub fn eval_anchor_line_enabled(&self, entity: &Entity) -> Option<bool> {
        Some(Self::eval_field(self.anchor_line_enabled.as_ref()?, entity)?.truthy())
    }

    /// 求 `anchorLineColor`。
    pub fn eval_anchor_line_color(&self, entity: &Entity) -> Option<Color> {
        to_color(Self::eval_field(self.anchor_line_color.as_ref()?, entity)?)
    }

    /// 求 `image`（String）。
    pub fn eval_image(&self, entity: &Entity) -> Option<String> {
        to_string(Self::eval_field(self.image.as_ref()?, entity)?)
    }

    /// 求 `disableDepthTestDistance`（Number）。
    pub fn eval_disable_depth_test_distance(&self, entity: &Entity) -> Option<f64> {
        to_number(&Self::eval_field(
            self.disable_depth_test_distance.as_ref()?,
            entity,
        )?)
    }

    /// 求 `horizontalOrigin`（String）。
    pub fn eval_horizontal_origin(&self, entity: &Entity) -> Option<String> {
        to_string(Self::eval_field(self.horizontal_origin.as_ref()?, entity)?)
    }

    /// 求 `verticalOrigin`（String）。
    pub fn eval_vertical_origin(&self, entity: &Entity) -> Option<String> {
        to_string(Self::eval_field(self.vertical_origin.as_ref()?, entity)?)
    }

    /// 求 `labelHorizontalOrigin`（String）。
    pub fn eval_label_horizontal_origin(&self, entity: &Entity) -> Option<String> {
        to_string(Self::eval_field(
            self.label_horizontal_origin.as_ref()?,
            entity,
        )?)
    }

    /// 求 `labelVerticalOrigin`（String）。
    pub fn eval_label_vertical_origin(&self, entity: &Entity) -> Option<String> {
        to_string(Self::eval_field(
            self.label_vertical_origin.as_ref()?,
            entity,
        )?)
    }

    /// 求 `lineWidth`（Number）。
    pub fn eval_line_width(&self, entity: &Entity) -> Option<f64> {
        to_number(&Self::eval_field(self.line_width.as_ref()?, entity)?)
    }
}

/// `Value` → `Color`（颜色值或 CSS 字符串）。
fn to_color(v: Value) -> Option<Color> {
    match v {
        Value::Color(c) => Some(c),
        Value::Str(s) => Color::from_css(&s),
        _ => None,
    }
}

/// `Value` → `String`。
fn to_string(v: Value) -> Option<String> {
    match v {
        Value::Str(s) => Some(s),
        _ => None,
    }
}

/// `Value` → `[f64; 2]`（vec2）。
fn to_vec2(v: Value) -> Option<[f64; 2]> {
    match v {
        Value::Vec2(a) => Some(a),
        _ => None,
    }
}

/// `Value` → `[f64; 4]`（vec4）。
fn to_vec4(v: Value) -> Option<[f64; 4]> {
    match v {
        Value::Vec4(a) => Some(a),
        _ => None,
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

    /// **pointSize**：`'${height} / 10'`（Cesium 示例）→ 5.0（height=50）。
    #[test]
    fn pointsize表达式() {
        let style = Style::from_json(&serde_json::json!({ "pointSize": "${height} / 10" }));
        let e = entity(serde_json::json!({"height": 50}));
        assert_eq!(style.eval_point_size(&e), Some(5.0));
        // 字面量数字
        let style2 = Style::from_json(&serde_json::json!({ "pointSize": 2.5 }));
        assert_eq!(style2.eval_point_size(&e), Some(2.5));
    }

    /// **labelText**（String）+ **font** + **labelStyle**。
    #[test]
    fn label字段() {
        let style = Style::from_json(&serde_json::json!({
            "labelText": "\"${name} (${height}m)\"",
            "font": "24px sans-serif",
            "labelStyle": "FILL_AND_OUTLINE",
            "labelColor": "color(\"red\")",
            "labelOutlineColor": "color(\"blue\")",
            "labelOutlineWidth": 2.0,
        }));
        let e = entity(serde_json::json!({"name": "A", "height": 12}));
        assert_eq!(
            style.eval_label_text(&e),
            Some("A (12m)".to_string()),
            "labelText 模板字符串"
        );
        assert_eq!(style.eval_font(&e), Some("24px sans-serif".to_string()));
        assert_eq!(
            style.eval_label_style(&e),
            Some("FILL_AND_OUTLINE".to_string())
        );
        assert_eq!(
            style.eval_label_color(&e),
            Some(Color::new(1.0, 0.0, 0.0, 1.0))
        );
        assert_eq!(
            style.eval_label_outline_color(&e),
            Some(Color::new(0.0, 0.0, 1.0, 1.0))
        );
        assert_eq!(style.eval_label_outline_width(&e), Some(2.0));
    }

    /// **distanceDisplayCondition**（vec2）+ **scaleByDistance** / **translucencyByDistance**（vec4）。
    #[test]
    fn 距离与缩放字段() {
        let style = Style::from_json(&serde_json::json!({
            "distanceDisplayCondition": "vec2(0.0, 5.5e6)",
            "scaleByDistance": "vec4(1.5e2, 2.0, 1.5e7, 0.5)",
            "translucencyByDistance": "vec4(1.5e2, 1.0, 1.5e7, 0.2)",
        }));
        let e = entity(serde_json::json!({}));
        assert_eq!(
            style.eval_distance_display_condition(&e),
            Some([0.0, 5.5e6])
        );
        assert_eq!(
            style.eval_scale_by_distance(&e),
            Some([1.5e2, 2.0, 1.5e7, 0.5])
        );
        assert_eq!(
            style.eval_translucency_by_distance(&e),
            Some([1.5e2, 1.0, 1.5e7, 0.2])
        );
    }

    /// **其余字段**：background* / heightOffset / anchorLine* / image /
    /// disableDepthTestDistance / horizontalOrigin / verticalOrigin / lineWidth /
    /// pointOutline*。
    #[test]
    fn 其余字段() {
        let style = Style::from_json(&serde_json::json!({
            "backgroundColor": "color(\"#00ff00\")",
            "backgroundPadding": "vec2(7, 5)",
            "backgroundEnabled": true,
            "heightOffset": "10.0",
            "anchorLineEnabled": true,
            "anchorLineColor": "color(\"red\")",
            "image": "img/icon.png",
            "disableDepthTestDistance": "1000.0",
            "horizontalOrigin": "LEFT",
            "verticalOrigin": "TOP",
            "labelHorizontalOrigin": "CENTER",
            "labelVerticalOrigin": "BOTTOM",
            "lineWidth": "3",
            "pointOutlineColor": "color(\"#ff0000\")",
            "pointOutlineWidth": 2.0,
        }));
        let e = entity(serde_json::json!({}));
        assert_eq!(
            style.eval_background_color(&e),
            Some(Color::new(0.0, 1.0, 0.0, 1.0))
        );
        assert_eq!(style.eval_background_padding(&e), Some([7.0, 5.0]));
        assert_eq!(style.eval_background_enabled(&e), Some(true));
        assert_eq!(style.eval_height_offset(&e), Some(10.0));
        assert_eq!(style.eval_anchor_line_enabled(&e), Some(true));
        assert_eq!(
            style.eval_anchor_line_color(&e),
            Some(Color::new(1.0, 0.0, 0.0, 1.0))
        );
        assert_eq!(style.eval_image(&e), Some("img/icon.png".to_string()));
        assert_eq!(style.eval_disable_depth_test_distance(&e), Some(1000.0));
        assert_eq!(style.eval_horizontal_origin(&e), Some("LEFT".to_string()));
        assert_eq!(style.eval_vertical_origin(&e), Some("TOP".to_string()));
        assert_eq!(
            style.eval_label_horizontal_origin(&e),
            Some("CENTER".to_string())
        );
        assert_eq!(
            style.eval_label_vertical_origin(&e),
            Some("BOTTOM".to_string())
        );
        assert_eq!(style.eval_line_width(&e), Some(3.0));
        assert_eq!(
            style.eval_point_outline_color(&e),
            Some(Color::new(1.0, 0.0, 0.0, 1.0))
        );
        assert_eq!(style.eval_point_outline_width(&e), Some(2.0));
    }

    /// **conditions 用于 pointSize**（Cesium 示例）：
    /// `[['${height} > 2', '1.0'], ['true', '2.0']]`。
    #[test]
    fn pointsize的conditions() {
        let style = Style::from_json(&serde_json::json!({
            "pointSize": {
                "conditions": [
                    ["${height} > 2", "1.0"],
                    ["true", "2.0"]
                ]
            }
        }));
        let e = entity(serde_json::json!({"height": 5}));
        assert_eq!(style.eval_point_size(&e), Some(1.0));
        let e2 = entity(serde_json::json!({"height": 1}));
        assert_eq!(style.eval_point_size(&e2), Some(2.0));
    }

    /// **未设置字段 → None**（不会 panic）。
    #[test]
    fn 未设置字段返回none() {
        let style = Style::from_json(&serde_json::json!({}));
        let e = entity(serde_json::json!({}));
        assert_eq!(style.eval_point_size(&e), None);
        assert_eq!(style.eval_label_text(&e), None);
        assert_eq!(style.eval_distance_display_condition(&e), None);
        assert_eq!(style.eval_scale_by_distance(&e), None);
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
