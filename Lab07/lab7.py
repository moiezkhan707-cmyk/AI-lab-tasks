"""Lab 7: Campus Helpdesk Assistant (integrated revision of Labs 1-6), single file.

Pipeline: query -> clean/tokenize (Lab 6) -> keyword rules (Lab 1) -> BFS on a support graph (Lab 3)
          -> route + response. A simple reflex agent (Lab 2) wraps these steps.

PEAS (Lab 2)
  Performance : the query is mapped to the right service, a valid route is printed, unknown or
                ambiguous queries get a safe fallback, and no response is presented as official advice.
  Environment : a student typing text queries, and a small campus support map (synthetic).
  Actuators   : printed topic, route (path), visit order and a short guidance message.
  Sensors     : the raw query text (keyboard input).
Environment properties under the stated assumptions: partially observable (only the query text is
seen, not the student's real situation); deterministic (same query and rules always give the same
output); episodic (each query is independent); static; discrete; single agent.

DISCLAIMER: the map, services and messages are synthetic teaching data. The assistant is a small
rule-based demo and its responses are NOT authoritative university advice.

Run:  python lab7.py                 (demo with 11 queries)
      python lab7.py --interactive   (type your own queries, 'exit' to stop)
      python lab7.py --query "How do I pay my fee challan?"
"""
import argparse
import re
import sys
from collections import deque

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ------------------------------------------------------------------ support graph (undirected)
EDGES = [
    ("Helpdesk", "Admin Block"), ("Helpdesk", "IT Support"), ("Helpdesk", "Library"),
    ("Admin Block", "Registration Office"), ("Admin Block", "Accounts Office"),
    ("Admin Block", "Exam Cell"), ("Library", "Student Affairs"),
]
GRAPH = {}
for a, b in EDGES:
    GRAPH.setdefault(a, []).append(b)
    GRAPH.setdefault(b, []).append(a)
START = "Helpdesk"

# ------------------------------------------------------------------ text cleaning (Lab 6 ideas)
STOPWORDS = {"i", "can", "the", "a", "an", "my", "is", "are", "to", "do", "how", "where", "what",
             "when", "with", "for", "of", "and", "or", "in", "on", "at", "will", "be", "get",
             "help", "me", "want", "please", "it", "this", "that", "who", "which", "from"}
# NOTE: 'not' is deliberately kept as a token (negation), although the simple rules do not use it.


def clean(query):
    """Lowercase, keep word-like tokens (letters/digits), drop stopwords. Original text is not changed."""
    words = re.findall(r"\b\w+\b", query.lower(), flags=re.UNICODE)
    return [w for w in words if w not in STOPWORDS]


# ------------------------------------------------------------------ keyword rules (Lab 1: explicit rules)
RULES = {
    "Registration Office": {"register", "registration", "enroll", "enrol", "enrollment", "enrolment",
                            "course", "courses", "add", "drop"},
    "Accounts Office": {"fee", "fees", "pay", "payment", "challan", "dues", "installment", "voucher"},
    "Exam Cell": {"exam", "exams", "result", "results", "datesheet", "transcript", "marks", "grade"},
    "IT Support": {"wifi", "internet", "password", "login", "email", "lms", "portal"},
    "Library": {"book", "books", "library", "journal", "borrow", "thesis"},
    "Student Affairs": {"society", "societies", "event", "events", "club", "clubs", "transport"},
}
GUIDANCE = {
    "Registration Office": "Bring your student ID. Registration deadlines are announced by the department.",
    "Accounts Office": "Keep your fee challan number ready. Payment rules are published by the accounts office.",
    "Exam Cell": "Results and date sheets are announced by the exam cell. Check the notice board.",
    "IT Support": "Describe the problem and your login ID. Never share your password with anyone.",
    "Library": "Carry your library card to borrow books or access journals.",
    "Student Affairs": "Ask about societies, events and transport at the student affairs desk.",
}
LIMIT_NOTE = "(Demo assistant with synthetic data. Not official university advice; confirm with staff.)"


def classify(tokens):
    """Score each service by matching keywords. Returns (ranked list of (service, hits), top services)."""
    scores = []
    for service, words in RULES.items():
        hits = sorted(set(tokens) & words)
        if hits:
            scores.append((service, hits))
    scores.sort(key=lambda s: (-len(s[1]), list(RULES).index(s[0])))
    if not scores:
        return scores, []
    best = len(scores[0][1])
    return scores, [s for s, h in scores if len(h) == best]


# ------------------------------------------------------------------ BFS (Lab 3)
def bfs(start, goal, graph=GRAPH):
    """Return (path, visit_order). Successor order = order in the graph dictionary."""
    queue, seen, order = deque([(start, [start])]), {start}, []
    while queue:
        node, path = queue.popleft()
        order.append(node)
        if node == goal:
            return path, order
        for nxt in graph.get(node, []):
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, path + [nxt]))
    return None, order


# ------------------------------------------------------------------ agent (Lab 2: percept -> action)
def helpdesk_agent(query):
    """Reflex agent: maps the percept (query text) to an action (a result dictionary)."""
    result = {"query": query, "tokens": [], "scores": [], "service": None, "path": None,
              "order": [], "message": "", "status": ""}
    if not query.strip():
        result.update(status="empty", message="Please type a question.")
        return result
    tokens = clean(query)
    result["tokens"] = tokens
    scores, top = classify(tokens)
    result["scores"] = scores
    if not scores:
        result.update(status="unknown", message="Sorry, I could not match your question to a service. "
                      "Please ask the helpdesk staff directly.")
        return result
    if len(top) > 1:
        result.update(status="ambiguous", message="Your question matches several services ("
                      + ", ".join(top) + "). Please ask about one topic at a time.")
        return result
    service = top[0]
    path, order = bfs(START, service)
    result.update(status="routed", service=service, path=path, order=order, message=GUIDANCE[service])
    others = [s for s, h in scores if s != service]
    if others:
        result["message"] += " Note: your question also mentions " + ", ".join(others) + "; ask about it separately."
    return result


def show(result):
    print("Query     :", repr(result["query"]))
    print("Tokens    :", result["tokens"])
    print("Matches   :", {s: h for s, h in result["scores"]} or "none")
    print("Status    :", result["status"])
    if result["status"] == "routed":
        print("Service   :", result["service"])
        print("Route     :", " -> ".join(result["path"]), f"({len(result['path']) - 1} step(s))")
        print("BFS order :", ", ".join(result["order"]))
    print("Response  :", result["message"], LIMIT_NOTE if result["status"] == "routed" else "")
    print("-" * 70)


DEMO = [
    "Where can I get help with registration?",
    "My WiFi password is not working",
    "How do I pay my semester fee challan?",
    "When will the exam result be announced?",
    "I want to borrow a book",
    "How do I join a society?",
    "What is the weather today?",           # unknown -> safe fallback
    "",                                     # empty input
    "wifi problem and fee payment",         # two topics in one query
    "I do not need help with fees",         # negation: a known limitation
    "wifi and fee",                         # equal match for two services -> ask to clarify
]
EXPECTED = ["Registration Office", "IT Support", "Accounts Office", "Exam Cell", "Library",
            "Student Affairs", None, None, "Accounts Office", "Accounts Office", None]


def self_check():
    for q, exp in zip(DEMO, EXPECTED):
        assert helpdesk_agent(q)["service"] == exp, (q, exp)
    for goal in RULES:
        path, _ = bfs(START, goal)
        assert path[0] == START and path[-1] == goal
        assert all(b in GRAPH[a] for a, b in zip(path, path[1:])), "path uses a missing edge"
    assert helpdesk_agent("")["status"] == "empty"
    assert helpdesk_agent("wifi and fee")["status"] == "ambiguous"
    assert helpdesk_agent("What is the weather today?")["status"] == "unknown"
    print("Self-check passed: 11 queries and 6 BFS paths verified.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--query")
    args = ap.parse_args()
    if args.query is not None:
        return show(helpdesk_agent(args.query))
    if args.interactive:
        print("Campus Helpdesk Assistant (demo). Type exit to stop.")
        while True:
            try:
                q = input("You: ")
            except (EOFError, KeyboardInterrupt):
                break
            if q.strip().lower() == "exit":
                break
            show(helpdesk_agent(q))
        return
    print("=== Support graph (adjacency) ===")
    for node, nbrs in GRAPH.items():
        print(f"  {node}: {nbrs}")
    print("\n=== Demo queries ===")
    for q in DEMO:
        show(helpdesk_agent(q))
    self_check()


if __name__ == "__main__":
    main()
