use serde_json::{json, Value};

/// JSON Schema for the MCP `handoff` tool defined in `idea.md §6`.
pub fn handoff_tool_schema() -> Value {
    json!({
        "type": "object",
        "required": ["target", "message"],
        "properties": {
            "target": {
                "description": "Target peer agent ID or array of agent IDs for fan-out.",
                "oneOf": [
                    { "type": "string" },
                    {
                        "type": "array",
                        "items": { "type": "string" },
                        "minItems": 1
                    }
                ]
            },
            "message": {
                "type": "string",
                "description": "Focused question, challenge, or evidence request for the target peer(s)."
            },
            "wait": {
                "type": "string",
                "enum": ["reply", "all", "any", "none"],
                "default": "reply",
                "description": "Join policy: 'reply'/'all' waits for all targets, 'any' resumes on first reply, 'none' sends without yielding."
            }
        }
    })
}

/// JSON Schema for the optional `list_peers` capability discovery tool.
pub fn list_peers_tool_schema() -> Value {
    json!({
        "type": "object",
        "properties": {},
        "additionalProperties": false
    })
}
