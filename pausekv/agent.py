"""ReAct-style search agent (Qwen3 native tool-call format), driven step by step.

    a = Agent(lm, q); a.start()
    while True:
        kind, payload = a.run_until_pause()      # ("tool", query) or ("done", answer)
        if kind == "done": break
        ... pause action on a.kv (keep / offload / drop / compress) ...
        text = tool(payload)                     # the agent is paused here
        ... resume action (reload / rebuild) ...
        a.resume(text)
"""
import json
import re
import time

from .kv import ASSISTANT, SYSTEM, TOOL, USER, AgentKV

SYSTEM_PROMPT = (
    "You answer multi-hop questions with a search tool over Wikipedia paragraphs. "
    "Search step by step: read the returned paragraphs and use what you learn to write the next search. "
    "You may search at most {max_searches} times. "
    "Every question needs two or more facts from different paragraphs, and you do not know them yet: "
    "always call the search tool first, and search again for each missing fact. Never answer from memory. "
    "When the paragraphs you found contain every fact you need, reply with one line that starts with "
    "'Final answer:' followed by the answer, as short as possible (an entity name, a date or a number; "
    "for a question that asks whether something is true, a single word). No tool call in the final reply."
)

TOOLS = [{"type": "function", "function": {
    "name": "search",
    "description": "Keyword search over Wikipedia paragraphs. Returns the best matching paragraphs.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "search keywords"}},
                   "required": ["query"]}}}]

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
ASSISTANT_HEADER = "<|im_start|>assistant\n<think>\n\n</think>\n\n"  # what enable_thinking=False adds


class Agent:
    def __init__(self, lm, question, max_searches=6, max_new=256, min_searches=0, max_nudges=2, max_ctx=24000):
        self.lm = lm
        self.question = question
        self.max_searches = max_searches
        self.min_searches = min_searches
        self.nudges = 0
        self.max_nudges = max_nudges   # bound on "search again" messages (an unbounded loop once grew to ~66k tokens)
        self.max_ctx = max_ctx         # hard context cap: past it, the agent must answer
        self.forced = False            # force_answer() was sent: the next reply is final, whatever it is
        self.max_new = max_new
        self.kv = AgentKV()
        self.turn = 0          # turn k = assistant message k (+ its tool response)
        self.n_searches = 0
        self.pending = []      # stop token not yet fed
        self.logits = None
        self.messages = []     # for the chat-template check
        self.gen_tokens = 0
        self.tool_tokens = 0
        self.steps = []        # per-step log
        self.queries = []
        self.malformed = 0

    def start(self):
        tok = self.lm.tok
        sys_msg = {"role": "system", "content": SYSTEM_PROMPT.format(max_searches=self.max_searches)}
        user_msg = {"role": "user", "content": self.question}
        self.messages = [sys_msg, user_msg]
        sys_ids = tok.apply_chat_template([sys_msg], tools=TOOLS, tokenize=True, add_generation_prompt=False,
                                          enable_thinking=False)
        full_ids = tok.apply_chat_template(self.messages, tools=TOOLS, tokenize=True, add_generation_prompt=True,
                                           enable_thinking=False)
        sys_ids, full_ids = _ids(sys_ids), _ids(full_ids)
        assert full_ids[:len(sys_ids)] == sys_ids, "system prompt is not a prefix of the full prompt"
        self.kv.add_span(SYSTEM, 0, 0)
        self.lm.feed(self.kv, sys_ids)
        self.kv.add_span(USER, 0, 0)
        self.logits = self.lm.feed(self.kv, full_ids[len(sys_ids):])
        self.turn = 1

    def run_until_pause(self):
        t0 = time.perf_counter()
        self.kv.add_span(ASSISTANT, self.turn, 0)
        gen, self.pending = self.lm.greedy(self.kv, self.logits, self.max_new)
        self.gen_tokens += len(gen)
        text = self.lm.tok.decode(gen)
        self.messages.append({"role": "assistant", "content": text})
        step = {"turn": self.turn, "gen": len(gen), "logical": self.kv.logical_len, "phys": self.kv.phys_len,
                "gen_s": round(time.perf_counter() - t0, 4)}
        self.steps.append(step)
        m = TOOL_CALL_RE.search(text)
        if self.forced:  # one forced-answer message only; a tool call here is just a (wrong) final answer
            return "done", clean_answer(TOOL_CALL_RE.sub("", text))
        if m:
            try:
                call = json.loads(m.group(1))
                query = str(call.get("arguments", {}).get("query", "")).strip()
            except (json.JSONDecodeError, AttributeError):
                query = ""
            if not query:
                self.malformed += 1
            if self.n_searches < self.max_searches and self.kv.logical_len < self.max_ctx:
                self.n_searches += 1
                self.queries.append(query)
                step["tool_query"] = query
                return "tool", query
            return "limit", None
        if "<tool_call>" in text:
            self.malformed += 1
        if (self.n_searches < self.min_searches and self.nudges < self.max_nudges
                and self.kv.logical_len < self.max_ctx):
            return "nudge", None
        return "done", clean_answer(text)

    def resume(self, tool_text):
        """Feed: stop token + tool response + next assistant header, as one TOOL span of this turn."""
        chunk = ("\n<|im_start|>user\n<tool_response>\n" + tool_text + "\n</tool_response><|im_end|>\n"
                 + ASSISTANT_HEADER)
        self.messages.append({"role": "tool", "content": tool_text})
        ids = self.pending + self.lm.tok(chunk, add_special_tokens=False)["input_ids"]
        self.tool_tokens += len(ids)
        self.kv.add_span(TOOL, self.turn, 0)
        self.logits = self.lm.feed(self.kv, ids)
        self.pending = []
        self.turn += 1

    def nudge(self):
        """Answered before min_searches: send it back to search (counts as a user span)."""
        self.nudges += 1
        self._user_turn("Before answering, search again to check each fact you need.")

    def force_answer(self):
        """Search limit reached: ask for the final answer (counts as a user span). Sent at most once."""
        self.forced = True
        self._user_turn("Search limit reached. Reply now with 'Final answer:' and the answer.")

    def _user_turn(self, msg):
        chunk = "\n<|im_start|>user\n" + msg + "<|im_end|>\n" + ASSISTANT_HEADER
        self.messages.append({"role": "user", "content": msg})
        ids = self.pending + self.lm.tok(chunk, add_special_tokens=False)["input_ids"]
        self.kv.add_span(USER, self.turn, 0)
        self.logits = self.lm.feed(self.kv, ids)
        self.pending = []
        self.turn += 1


def _ids(x):
    if isinstance(x, dict) or hasattr(x, "input_ids"):
        x = x["input_ids"]
    if x and isinstance(x[0], list):
        x = x[0]
    return list(x)


def clean_answer(text):
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.findall(r"final answer\s*[:\-]\s*(.+)", t, flags=re.I)
    if m:
        return m[-1].strip().rstrip(".")
    t = re.sub(r"^(answer)\s*[:\-]\s*", "", t, flags=re.I).strip()
    return t.splitlines()[0].strip().rstrip(".") if t else ""
