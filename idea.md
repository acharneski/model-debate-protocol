**LIVE INFERENCE HANDOFF**

A bounded MCP coordination primitive for concurrent, resumable agent reasoning

Concept & protocol sketch  \|  December 2026

| Core idea Treat an agent-to-agent call as a handoff to a named live inference continuation. If the target is still hot and suspended, resume it rather than creating a fresh model invocation. Keep multiple contexts hot only for a bounded TTL, and let each agent retain its own MCP capability set. |
| :---- |

# **Abstract**

Multi-agent systems usually choose between nested specialist calls, transfer of conversation ownership, or durable message passing. This proposal targets a narrower execution primitive: several LLM requests may remain concurrently alive for a short, explicitly bounded interval, preserving their inference context while they wait on tools or one another. An MCP handoff call addresses one of those live contexts. Addressing a suspended context wakes it and gives it the floor; addressing an agent without a live context may start one, subject to the same bounds.

The purpose is efficient multi-perspective reasoning inside a single user-visible turn. Deterministic initial fan-out provides independent reasoning heads; subsequent handoffs enable selective cross-examination and capability routing. Some agents may have web, code, database, filesystem, or other MCP tools while others are pure reasoners. The design deliberately avoids a general durable-agent framework: hot contexts are expensive and temporary, so expiration is normal behavior rather than failure.

# **1\. Problem statement**

A useful multi-agent reasoning runtime wants two properties that are normally in tension. First, multiple heads should begin independently so the system gets genuinely different trajectories rather than one context repeatedly pretending to reconsider itself. Second, those heads should be able to interact once they discover disagreements, missing evidence, or work that another specialist is better equipped to perform.

Naive recursive RPC is a poor control model. If A synchronously calls B, B calls C, and C needs A, the computational dependency is represented as a nested request stack. More importantly, treating each peer call as a fresh agent execution throws away the thing we are trying to exploit: a recently active model context that may still be inexpensive to resume.

| Design constraint Requests have finite lifetimes because preserving active inference state consumes scarce memory. The coordination primitive therefore optimizes a short-lived reasoning episode, not indefinite agent persistence. |
| :---- |

# **2\. The primitive**

The minimal abstraction is a handoff operation exposed as an MCP tool. Conceptually:

| handoff(target, message, wait \= "reply") \-\> response// fan-out varianthandoff(\[critic, researcher, builder\], question, wait \= "all") |
| :---- |

The defining semantic is simple: if target already has a suspended live request in the current reasoning episode, the handoff delivers the message and resumes that request. It does not instantiate another copy of the target. If no live target exists, the runtime may create one if the episode policy permits it.

* RUNNING: the agent currently owns execution capacity and is generating or calling tools.  
* WAITING: its hot context is retained while it waits for a handoff/tool result, up to a TTL.  
* DONE / EXPIRED: the live continuation is no longer resumable; later routing must either start a new invocation or return an explicit expiration result.

This makes the model resemble cooperative multitasking: tool calls and peer calls are yield points, and a peer message can wake a suspended continuation.

# **3\. Conversation start and floor control**

## **3.1 Starting the episode**

A controller begins one user-visible turn and selects a fixed set of initial heads. The point of deterministic fan-out is not deterministic language; it is deterministic coverage of reasoning modes.

| start(problem)  \-\> primary(problem)  \-\> critic(problem)  \-\> alternative(problem)all three may execute concurrently |
| :---- |

A deployment can define different heads, but fixing them at episode start guarantees that one strong early hypothesis does not suppress alternative exploration before it begins.

## **3.2 Giving up and acquiring the floor**

The floor is not a permanent conversation owner. It is simply permission for a hot context to continue inference. Calling handoff is a yield. A handoff to a waiting peer wakes that peer. Multiple peers can run simultaneously when capacity and policy allow it.

| A running  handoff(B, x)A waiting       B running                  handoff(C, y)A waiting       B waiting       C running                                 handoff(A, z)A running       B waiting       C waiting |
| :---- |

The last transition is the important case: C does not create a second A. It addresses the existing suspended A. A resumes with z in its current reasoning context.

## **3.3 Concurrency and joins**

Fan-out is useful enough to justify a small wait policy rather than forcing callers to emulate it through sequential calls. Suggested values are \`all\`, \`any\`, and \`none\`. \`all\` resumes the caller when every live target has replied or expired. \`any\` resumes on the first reply while remaining targets may continue. \`none\` is a send/yield-free notification when the caller should continue.

The runtime, rather than the LLM, should enforce maximum live contexts, episode deadline, per-context TTL, and optional call depth or call count. Those are mechanical resource bounds, not reasoning decisions.

# **4\. Capability-asymmetric agents**

Every participant needs the handoff capability, but other MCP tools may differ by agent. This turns peer routing into both a perspective change and a capability change.

| Agent | Reasoning role | Example MCP surface |
| :---- | :---- | :---- |
| Architect | construct coherent solution | handoff |
| Critic | attack assumptions | handoff \+ web/search |
| Researcher | establish external facts | handoff \+ web \+ corpus |
| Executor | test implementation claims | handoff \+ shell \+ git |
| Verifier | check formal or numeric claims | handoff \+ compute |

This avoids requiring a central router to foresee every subproblem. A critic that encounters an empirical uncertainty can hand off to a researcher; the researcher can use its own tools, then wake the critic with the result. The reasoning graph is adaptive even though the initial multi-heading is fixed.

# **5\. Lifetime and resource semantics**

A live continuation is an optimization opportunity, not durable identity. Its lifetime should track the economics of retaining inference state. The runtime may preserve model-side KV/cache state, provider-side continuation state, or another implementation-specific representation. The protocol should not require a particular cache technology.

* Each live agent has an explicit expiration deadline or TTL.  
* Suspension does not imply indefinite retention. Expiration may happen while another agent is thinking or using a tool.  
* A handoff to an expired target returns a typed outcome or, if policy allows, starts a cold replacement. The two cases should be observable because they have different cost and continuity properties.  
* Resource limits remain global to the episode: maximum concurrent live contexts and a hard outer deadline are sufficient for a minimal first implementation.

This is consistent with Continuum’s observation that agent workloads introduce pauses around tool calls and can benefit from TTL-based retention of KV cache. Continuum studies the serving optimization for multi-turn agents; this proposal uses the same economic fact as the basis of an inter-agent coordination primitive. \[R5\]

# **6\. Mapping onto MCP**

MCP already supplies the right conceptual neighborhood, but not the proposed peer-resume semantic. Multi Round-Trip Requests (MRTR) let a tool return that more input is required, after which the client gathers the requested inputs and retries the tool with input responses and opaque request state. MRTR explicitly avoids requiring shared storage or stateful load balancing. \[R1\]

That makes MRTR a useful related mechanism rather than the same abstraction. MRTR suspends a tool-level operation across request/response round trips. Live inference handoff instead addresses an active model continuation and lets one model continuation wake another. The protocol extension can remain tool-shaped even if the runtime underneath is stateful for a short interval.

| tool: handoffinput:  target: AgentId \| AgentId\[\]  message: Content  wait: reply \| all \| any \| noneoutput:  status: replied \| partial \| expired \| unavailable  replies?: \[{ agent, content }\]  expired?: \[AgentId\] |
| :---- |

This schema is intentionally small. Identifiers for episode, caller, or continuation can be supplied by MCP request metadata or by the host rather than exposed to the model as arguments. A concrete extension would need to specify where those identifiers live and how implementations authenticate which live contexts a caller may address.

# **7\. Related specifications and implementations**

## **7.1 MCP Multi Round-Trip Requests**

The 2026-07-28 MCP specification introduced MRTR for cases where a server needs roots, sampling, elicitation, or other client-provided input before it can complete an operation. The server returns the need for input; the client gathers it and retries. This is the closest MCP-native precedent for yielding and later continuing an operation, but its addressed object is the server operation, not a named live peer agent. \[R1\]

## **7.2 OpenAI agent handoffs and agents-as-tools**

OpenAI documents two distinct orchestration choices: handoffs move conversation control to a specialist, while agents-as-tools keep a manager in control and invoke specialists as bounded capabilities. Agent definitions can carry different instructions, tools, handoffs, and MCP servers. \[R2\]\[R3\] This establishes tool-shaped delegation and capability-asymmetric specialists, but the documented abstraction is ownership/delegation rather than waking a retained peer inference continuation.

## **7.3 Microsoft Agent Framework handoffs**

Microsoft Agent Framework describes handoff orchestration as direct transfer of control among agents in a mesh topology, with agents able to decide when to hand off. It explicitly distinguishes handoff from agent-as-tool based on control flow, task ownership, and context management. \[R4\] This is close at the conversational-control layer, but again the handoff abstraction is transfer of the conversation rather than resumption of an already-hot peer request.

## **7.4 AutoGen group chat**

AutoGen’s group-chat pattern makes floor control explicit: a manager selects the next participant and sends a RequestToSpeak. Its documented example is sequential, with only one participant working at a time. \[R6\] The relevant precedent is explicit speaker selection; the proposed primitive removes the requirement for one global sequential floor and allows several hot contexts to execute concurrently.

## **7.5 Continuum**

Continuum targets the serving layer. It identifies tool-call pauses as a source of poor KV reuse and selectively pins KV cache with a time-to-live value, then permits eviction after expiration. \[R5\] This directly supports the resource premise behind live handoff: short pauses are valuable enough to preserve state, but retention must remain bounded.

# **8\. Proposed distinction**

| Pattern | Addressed object | What happens to prior reasoning context |
| :---- | :---- | :---- |
| Agent as tool | specialist definition / invocation | caller remains owner; specialist returns result |
| Conversation handoff | specialist agent | ownership moves to specialist |
| Group-chat floor | participant | manager selects next speaker |
| MCP MRTR | incomplete tool operation | client retries operation with requested input |
| Live inference handoff (proposal) | named hot inference continuation | waiting peer resumes in retained context |

The novelty claim should therefore be narrow. The proposal is not “agents can hand work to other agents,” which is established. It is not “MCP can coordinate multi-step work,” which is established. The specific proposed abstraction is that an MCP-addressable peer is a temporarily live inference continuation, and addressing a suspended peer wakes that continuation rather than necessarily launching a new model turn from serialized conversation state.

# **9\. Why deterministic multi-heading matters**

The intended workload starts multiple perspectives by rule, before any one branch can dominate the search. A typical configuration might launch a constructive head, an adversarial head, and an alternative-framing head. Independence is maintained initially; cross-talk is allowed only after the branches have produced enough local reasoning to make interaction useful.

This has a different objective from generic “debate.” Consensus is not required. The value is parallel exploration followed by selective communication. If an adversarial branch needs evidence, it can route that question to an evidence-enabled peer. If two branches disagree, either may wake the other with a focused challenge. The outer answer can then synthesize the branches before the episode deadline.

| Useful mental model Deterministic breadth at the start, opportunistic specialization in the middle, hard temporal collapse at the end. |
| :---- |

# **10\. Minimal experimental specification**

## **10.1 Required concepts**

* Episode: one bounded multi-agent reasoning episode associated with an outer request.  
* Agent: a named reasoning configuration with a model/context identity and an MCP capability surface.  
* Live continuation: an agent invocation retained for possible resumption until done or expired.  
* Handoff: delivery of a message to a target agent, resuming its live continuation when one exists.  
* TTL: latest time through which retention/resumption is promised; implementation may evict earlier only if the contract says retention is best-effort.

## **10.2 Required invariants**

* At most one actively generating invocation exists for a given live agent continuation at a time.  
* Addressing a waiting continuation resumes it; it does not create a duplicate continuation.  
* The number of live continuations and the outer episode duration are bounded.  
* Every handoff has an observable terminal result: reply, unavailable, expired, cancellation, or outer timeout.  
* An agent’s non-handoff MCP tools remain local to that agent unless explicitly shared.

## **10.3 Optional extensions**

* Fan-out handoff with any/all join semantics.  
* Cold restart when a target has expired, with an explicit cold/hot indicator.  
* Priority or reserved TTL for the final synthesis head.  
* Capability descriptors so agents can choose peers by available tools rather than hard-coded role names.  
* Streaming peer messages, if the inference provider permits interruption/resumption safely.

# **11\. Open questions**

* Provider semantics: can a platform actually resume a model request/KV state, or must “hot” be approximated through cached prefix reuse? The protocol should expose the semantic without assuming one implementation.  
* Wakeup granularity: should a waiting model resume only at tool-call boundaries, or can an incoming peer message interrupt decoding? The former is much simpler and should be the baseline.  
* Expiry behavior: should a caller automatically cold-start an expired peer, or force the reasoning model to choose after receiving \`expired\`?  
* Security and provenance: a handoff capable of waking another agent effectively crosses a capability boundary. Peer addressing and the message payload need the same policy discipline as other MCP tools.  
* Evaluation: compare deterministic multi-heading plus handoff against independent parallel sampling, sequential debate, and manager/worker agent-as-tool baselines on quality, wall time, tokens, cache retention, and peak memory.

# **References**

**\[R1\] Model Context Protocol, “Multi Round-Trip Requests,” specification 2026-07-28.** https\://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr

**\[R2\] OpenAI, “Orchestration and handoffs,” Agents documentation.** https\://developers.openai.com/api/docs/guides/agents/orchestration

**\[R3\] OpenAI, “Agent definitions,” Agents documentation.** https\://developers.openai.com/api/docs/guides/agents/define-agents

**\[R4\] Microsoft, “Agent Framework Workflows Orchestrations \- Handoff.”** https\://learn.microsoft.com/en-us/agent-framework/workflows/orchestrations/handoff

**\[R5\] Li et al., “Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live,” arXiv:2511.02230.** https\://arxiv.org/abs/2511.02230

**\[R6\] Microsoft AutoGen, “Group Chat,” Core user guide.** https\://microsoft.github.io/autogen/stable/user-guide/core-user-guide/design-patterns/group-chat.html