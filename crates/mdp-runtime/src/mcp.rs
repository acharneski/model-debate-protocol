use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use mdp_core::ExternalMcpServerSpec;
use mdp_llm::ToolDefinition;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::Mutex;

#[async_trait]
pub trait McpToolHandler: Send + Sync {
    async fn list_tools(&self) -> Vec<ToolDefinition>;
    async fn call_tool(&self, name: &str, arguments: Value) -> Result<Value>;
}

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    #[allow(dead_code)]
    jsonrpc: Option<String>,
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i64,
    message: String,
}

/// Serves newline-delimited JSON-RPC 2.0 MCP over any async reader/writer
/// (used both in-process over `tokio::io::duplex` and externally over stdio).
pub async fn serve_mcp_stream<R, W, H>(reader: R, mut writer: W, handler: Arc<H>) -> Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
    H: McpToolHandler + ?Sized,
{
    let mut lines = reader.lines();
    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: JsonRpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let err_resp = JsonRpcResponse {
                    jsonrpc: "2.0",
                    id: Value::Null,
                    result: None,
                    error: Some(JsonRpcError {
                        code: -32700,
                        message: format!("parse error: {e}"),
                    }),
                };
                let mut out = serde_json::to_string(&err_resp)?;
                out.push('\n');
                writer.write_all(out.as_bytes()).await?;
                writer.flush().await?;
                continue;
            }
        };

        // Notifications have no `id` and expect no response.
        let Some(id) = req.id else {
            continue;
        };

        let response = match req.method.as_str() {
            "initialize" => JsonRpcResponse {
                jsonrpc: "2.0",
                id,
                result: Some(json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": {
                        "name": "mdp-mcp",
                        "version": env!("CARGO_PKG_VERSION"),
                    }
                })),
                error: None,
            },
            "tools/list" => {
                let tools: Vec<Value> = handler
                    .list_tools()
                    .await
                    .into_iter()
                    .map(|t| {
                        json!({
                            "name": t.name,
                            "description": t.description,
                            "inputSchema": t.input_schema,
                        })
                    })
                    .collect();
                JsonRpcResponse {
                    jsonrpc: "2.0",
                    id,
                    result: Some(json!({ "tools": tools })),
                    error: None,
                }
            }
            "tools/call" => {
                let name = req
                    .params
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let arguments = req
                    .params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                match handler.call_tool(name, arguments).await {
                    Ok(val) => {
                        let text = if let Some(s) = val.as_str() {
                            s.to_string()
                        } else {
                            serde_json::to_string(&val)?
                        };
                        JsonRpcResponse {
                            jsonrpc: "2.0",
                            id,
                            result: Some(json!({
                                "content": [{ "type": "text", "text": text }],
                                "structuredContent": val,
                                "isError": false,
                            })),
                            error: None,
                        }
                    }
                    Err(e) => JsonRpcResponse {
                        jsonrpc: "2.0",
                        id,
                        result: Some(json!({
                            "content": [{ "type": "text", "text": format!("error: {e}") }],
                            "isError": true,
                        })),
                        error: None,
                    },
                }
            }
            other => JsonRpcResponse {
                jsonrpc: "2.0",
                id,
                result: None,
                error: Some(JsonRpcError {
                    code: -32601,
                    message: format!("method not found: {other}"),
                }),
            },
        };

        let mut out = serde_json::to_string(&response)?;
        out.push('\n');
        writer.write_all(out.as_bytes()).await?;
        writer.flush().await?;
    }
    Ok(())
}

struct ClientTransport {
    reader: BufReader<Box<dyn tokio::io::AsyncRead + Unpin + Send>>,
    writer: Box<dyn tokio::io::AsyncWrite + Unpin + Send>,
    _child: Option<Child>,
}

/// JSON-RPC 2.0 MCP client supporting both in-process `tokio::io::duplex` and external stdio servers.
pub struct McpClient {
    transport: Mutex<ClientTransport>,
    next_id: AtomicU64,
}

impl McpClient {
    /// Connects in-process to an `McpToolHandler` over `tokio::io::duplex`.
    pub async fn connect_in_process<H>(handler: Arc<H>) -> Result<Self>
    where
        H: McpToolHandler + 'static,
    {
        let (client_stream, server_stream) = tokio::io::duplex(64 * 1024);
        let (srv_r, srv_w) = tokio::io::split(server_stream);
        tokio::spawn(async move {
            let _ = serve_mcp_stream(BufReader::new(srv_r), srv_w, handler).await;
        });
        let (cli_r, cli_w) = tokio::io::split(client_stream);
        let client = Self {
            transport: Mutex::new(ClientTransport {
                reader: BufReader::new(Box::new(cli_r)),
                writer: Box::new(cli_w),
                _child: None,
            }),
            next_id: AtomicU64::new(1),
        };
        client.initialize().await?;
        Ok(client)
    }

    /// Spawns and connects to an external stdio MCP server process.
    pub async fn connect_stdio(spec: &ExternalMcpServerSpec) -> Result<Self> {
        let mut cmd = Command::new(&spec.command);
        cmd.args(&spec.args)
            .envs(&spec.env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawning external MCP server '{}'", spec.name))?;
        let mut child_stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("missing stdout for MCP server '{}'", spec.name))?;
        let mut child_stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("missing stdin for MCP server '{}'", spec.name))?;

        let (to_child_async, mut to_child_bridge) = tokio::io::duplex(64 * 1024);
        let (mut from_child_bridge, from_child_async) = tokio::io::duplex(64 * 1024);

        let rt_handle = tokio::runtime::Handle::current();
        std::thread::spawn(move || {
            use std::io::Write;
            let mut buf = [0u8; 4096];
            loop {
                let n = rt_handle.block_on(tokio::io::AsyncReadExt::read(&mut to_child_bridge, &mut buf));
                match n {
                    Ok(0) | Err(_) => break,
                    Ok(k) => {
                        if child_stdin.write_all(&buf[..k]).is_err() || child_stdin.flush().is_err() {
                            break;
                        }
                    }
                }
            }
        });

        let rt_handle2 = tokio::runtime::Handle::current();
        std::thread::spawn(move || {
            use std::io::Read;
            let mut buf = [0u8; 4096];
            loop {
                match child_stdout.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(k) => {
                        if rt_handle2
                            .block_on(tokio::io::AsyncWriteExt::write_all(&mut from_child_bridge, &buf[..k]))
                            .is_err()
                        {
                            break;
                        }
                    }
                }
            }
        });

        let client = Self {
            transport: Mutex::new(ClientTransport {
                reader: BufReader::new(Box::new(from_child_async)),
                writer: Box::new(to_child_async),
                _child: Some(child),
            }),
            next_id: AtomicU64::new(1),
        };
        client.initialize().await?;
        Ok(client)
    }

    async fn rpc(&self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let mut line = serde_json::to_string(&req)?;
        line.push('\n');

        let mut guard = self.transport.lock().await;
        guard.writer.write_all(line.as_bytes()).await?;
        guard.writer.flush().await?;

        let mut resp_line = String::new();
        let n = guard.reader.read_line(&mut resp_line).await?;
        if n == 0 {
            bail!("MCP server closed stream while waiting for '{method}' response");
        }
        let resp: Value = serde_json::from_str(&resp_line)?;
        if let Some(err) = resp.get("error") {
            bail!("MCP error on '{method}': {err}");
        }
        Ok(resp.get("result").cloned().unwrap_or(Value::Null))
    }

    async fn initialize(&self) -> Result<()> {
        let _ = self
            .rpc(
                "initialize",
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": { "name": "mdp-runtime", "version": env!("CARGO_PKG_VERSION") }
                }),
            )
            .await?;
        Ok(())
    }

    pub async fn list_tools(&self) -> Result<Vec<ToolDefinition>> {
        let res = self.rpc("tools/list", json!({})).await?;
        let mut defs = Vec::new();
        if let Some(arr) = res.get("tools").and_then(|v| v.as_array()) {
            for t in arr {
                let name = t
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let description = t
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let input_schema = t
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object"}));
                defs.push(ToolDefinition {
                    name,
                    description,
                    input_schema,
                });
            }
        }
        Ok(defs)
    }

    pub async fn call_tool(&self, name: &str, arguments: Value) -> Result<Value> {
        let res = self
            .rpc(
                "tools/call",
                json!({
                    "name": name,
                    "arguments": arguments,
                }),
            )
            .await?;
        if let Some(sc) = res.get("structuredContent") {
            return Ok(sc.clone());
        }
        if let Some(text) = res.pointer("/content/0/text").and_then(|v| v.as_str()) {
            return Ok(serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.into())));
        }
        Ok(res)
    }
}

/// Built-in safe local tools for capability-asymmetric testing & verification.
#[derive(Default)]
pub struct BuiltinToolRegistry {
    notes: Mutex<HashMap<String, String>>,
}

impl BuiltinToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn definition(name: &str) -> Option<ToolDefinition> {
        match name {
            "calc" => Some(ToolDefinition {
                name: "calc".into(),
                description: "Evaluate a basic arithmetic expression (+, -, *, /, parentheses)."
                    .into(),
                input_schema: json!({
                    "type": "object",
                    "required": ["expression"],
                    "properties": {
                        "expression": { "type": "string" }
                    }
                }),
            }),
            "note_write" => Some(ToolDefinition {
                name: "note_write".into(),
                description: "Store a key/value note in the episode scratchpad.".into(),
                input_schema: json!({
                    "type": "object",
                    "required": ["key", "value"],
                    "properties": {
                        "key": { "type": "string" },
                        "value": { "type": "string" }
                    }
                }),
            }),
            "note_read" => Some(ToolDefinition {
                name: "note_read".into(),
                description: "Read a key from the episode scratchpad.".into(),
                input_schema: json!({
                    "type": "object",
                    "required": ["key"],
                    "properties": {
                        "key": { "type": "string" }
                    }
                }),
            }),
            _ => None,
        }
    }

    pub async fn call(&self, name: &str, arguments: Value) -> Result<Value> {
        match name {
            "calc" => {
                let expr = arguments
                    .get("expression")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("calc requires string 'expression'"))?;
                let val = eval_calc_expression(expr)?;
                Ok(json!({ "expression": expr, "result": val }))
            }
            "note_write" => {
                let key = arguments
                    .get("key")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("note_write requires string 'key'"))?;
                let value = arguments
                    .get("value")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("note_write requires string 'value'"))?;
                self.notes
                    .lock()
                    .await
                    .insert(key.to_string(), value.to_string());
                Ok(json!({ "stored": key }))
            }
            "note_read" => {
                let key = arguments
                    .get("key")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("note_read requires string 'key'"))?;
                let val = self.notes.lock().await.get(key).cloned();
                Ok(json!({ "key": key, "value": val }))
            }
            other => bail!("unknown built-in tool '{other}'"),
        }
    }
}

/// Safe recursive-descent arithmetic evaluator (no shell or eval).
pub fn eval_calc_expression(input: &str) -> Result<f64> {
    let tokens = tokenize_calc(input)?;
    let mut pos = 0usize;
    let val = parse_expr(&tokens, &mut pos)?;
    if pos != tokens.len() {
        bail!("unexpected trailing token in expression '{input}'");
    }
    Ok(val)
}

#[derive(Debug, Clone, PartialEq)]
enum CalcTok {
    Num(f64),
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
}

fn tokenize_calc(s: &str) -> Result<Vec<CalcTok>> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match c {
            '+' => {
                out.push(CalcTok::Plus);
                i += 1;
            }
            '-' => {
                out.push(CalcTok::Minus);
                i += 1;
            }
            '*' => {
                out.push(CalcTok::Star);
                i += 1;
            }
            '/' => {
                out.push(CalcTok::Slash);
                i += 1;
            }
            '(' => {
                out.push(CalcTok::LParen);
                i += 1;
            }
            ')' => {
                out.push(CalcTok::RParen);
                i += 1;
            }
            '0'..='9' | '.' => {
                let start = i;
                while i < bytes.len()
                    && ((bytes[i] as char).is_ascii_digit() || bytes[i] as char == '.')
                {
                    i += 1;
                }
                let n: f64 = s[start..i]
                    .parse()
                    .with_context(|| format!("invalid number '{}'", &s[start..i]))?;
                out.push(CalcTok::Num(n));
            }
            other => bail!("unsupported character '{other}' in calc expression"),
        }
    }
    Ok(out)
}

fn parse_expr(tokens: &[CalcTok], pos: &mut usize) -> Result<f64> {
    let mut lhs = parse_term(tokens, pos)?;
    while *pos < tokens.len() {
        match tokens[*pos] {
            CalcTok::Plus => {
                *pos += 1;
                lhs += parse_term(tokens, pos)?;
            }
            CalcTok::Minus => {
                *pos += 1;
                lhs -= parse_term(tokens, pos)?;
            }
            _ => break,
        }
    }
    Ok(lhs)
}

fn parse_term(tokens: &[CalcTok], pos: &mut usize) -> Result<f64> {
    let mut lhs = parse_factor(tokens, pos)?;
    while *pos < tokens.len() {
        match tokens[*pos] {
            CalcTok::Star => {
                *pos += 1;
                lhs *= parse_factor(tokens, pos)?;
            }
            CalcTok::Slash => {
                *pos += 1;
                let rhs = parse_factor(tokens, pos)?;
                if rhs == 0.0 {
                    bail!("division by zero");
                }
                lhs /= rhs;
            }
            _ => break,
        }
    }
    Ok(lhs)
}

fn parse_factor(tokens: &[CalcTok], pos: &mut usize) -> Result<f64> {
    if *pos >= tokens.len() {
        bail!("unexpected end of expression");
    }
    match tokens[*pos] {
        CalcTok::Minus => {
            *pos += 1;
            Ok(-parse_factor(tokens, pos)?)
        }
        CalcTok::Num(n) => {
            *pos += 1;
            Ok(n)
        }
        CalcTok::LParen => {
            *pos += 1;
            let v = parse_expr(tokens, pos)?;
            if tokens.get(*pos) != Some(&CalcTok::RParen) {
                bail!("missing closing ')'");
            }
            *pos += 1;
            Ok(v)
        }
        _ => bail!("unexpected token at position {}", *pos),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calc_evaluates_arithmetic() {
        assert_eq!(eval_calc_expression("2 + 3 * (4 - 1)").unwrap(), 11.0);
        assert_eq!(eval_calc_expression("-5 + 10 / 2").unwrap(), 0.0);
        assert!(eval_calc_expression("1 / 0").is_err());
    }
}
