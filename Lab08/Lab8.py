import re
from collections import deque

# ==============================================================================
# Lab 8: Mid-Term Preparation - Student Campus Guide (Integrated Practical)
# Course: CAI601400 - Artificial Intelligence Lab Manual
# ==============================================================================

# 1. Knowledge Representation: Service Keywords, Target Node, and Response
SERVICES = {
    "library": {
        "keywords": ["library", "book", "books", "borrow", "reading", "study"],
        "node": "Library",
        "response": (
            "You can borrow books, use study rooms, and access journals "
            "at the Library (Open 8:00 AM - 8:00 PM)."
        ),
    },
    "registration": {
        "keywords": [
            "registration", "register", "enroll", "enrollment",
            "admission", "course", "fee"
        ],
        "node": "Registration Office",
        "response": (
            "Visit the Registration Office for course enrollment, "
            "fee vouchers, and student ID updates."
        ),
    },
    "computer_lab": {
        "keywords": [
            "lab", "computer", "pc", "coding", "programming",
            "printer", "print", "wifi"
        ],
        "node": "Computer Lab",
        "response": (
            "The Computer Lab is available for practical work, "
            "programming assignments, and printing."
        ),
    },
    "exam_cell": {
        "keywords": [
            "exam", "exams", "result", "results", "midterm",
            "final", "transcript", "date"
        ],
        "node": "Exam Cell",
        "response": (
            "Head to the Exam Cell for date sheets, seating plans, "
            "and official transcripts."
        ),
    },
    "cafeteria": {
        "keywords": [
            "food", "eat", "lunch", "coffee", "tea",
            "chai", "cafeteria", "canteen", "snack"
        ],
        "node": "Cafeteria",
        "response": "The Cafeteria serves meals, snacks, and drinks from 8:00 AM to 6:00 PM.",
    },
}

# 2. Graph Representation: Campus Locations (Adjacency List)
CAMPUS_GRAPH = {
    "Helpdesk": ["Main Corridor", "Cafeteria"],
    "Main Corridor": ["Helpdesk", "Library", "Registration Office", "Computer Lab"],
    "Cafeteria": ["Helpdesk", "Computer Lab"],
    "Library": ["Main Corridor", "Exam Cell"],
    "Registration Office": ["Main Corridor", "Exam Cell"],
    "Computer Lab": ["Main Corridor", "Cafeteria"],
    "Exam Cell": ["Library", "Registration Office"],
}


# 3. Basic NLP Text Processing: Normalization & Tokenization
def preprocess_query(query: str) -> list:
    """Lowercase the text, remove punctuation, and split into word tokens."""
    cleaned = query.lower().strip()
    cleaned = re.sub(r"[^a-z0-9\s]", "", cleaned)
    tokens = cleaned.split()
    return tokens


# 4. Rule-Based Decision Making: Keyword Matching
def identify_service(tokens: list):
    """Return the service key with the most matching keywords, or None."""
    best_service = None
    best_score = 0

    for service_key, info in SERVICES.items():
        score = sum(1 for token in tokens if token in info["keywords"])
        if score > best_score:
            best_score = score
            best_service = service_key

    return best_service


# 5. Uninformed Search: Breadth-First Search (BFS) for Shortest Path
def bfs_route(graph: dict, start: str, goal: str):
    """Find the shortest path (fewest steps) from start to goal using BFS."""
    if start == goal:
        return [start]

    queue = deque([[start]])
    visited = {start}

    while queue:
        path = queue.popleft()
        current = path[-1]

        for neighbor in graph.get(current, []):
            if neighbor not in visited:
                new_path = path + [neighbor]
                if neighbor == goal:
                    return new_path
                visited.add(neighbor)
                queue.append(new_path)

    return None


# 6. Integrated Agent Function
def student_campus_guide(query: str):
    print(f"Student Query : {query}")
    tokens = preprocess_query(query)
    print(f"Tokens        : {tokens}")

    service_key = identify_service(tokens)

    # Fallback for unrecognized or empty input
    if service_key is None:
        print("Service Found : None")
        print(
            "Response      : Sorry, I could not understand your request. "
            "Please ask about the Library, Registration Office, "
            "Computer Lab, Exam Cell, or Cafeteria."
        )
        print("-" * 60)
        return

    service = SERVICES[service_key]
    target_node = service["node"]
    route = bfs_route(CAMPUS_GRAPH, "Helpdesk", target_node)

    print(f"Service Found : {target_node}")
    if route:
        print(f"Route (BFS)   : {' -> '.join(route)}")
    else:
        print("Route (BFS)   : No route found.")
    print(f"Response      : {service['response']}")
    print("-" * 60)


# 7. Test Cases (3 Recognized + 1 Unknown)
if __name__ == "__main__":
    test_queries = [
        "I need help with the library",
        "Where is the registration office?",
        "I want to print my coding assignment in the lab",
        "Where can I park my helicopter?",
    ]

    print("=== STUDENT CAMPUS GUIDE ===\n")
    for q in test_queries:
        student_campus_guide(q)

    # Interactive prompt for viva demonstration
    user_q = input("Ask your own question (or press Enter to exit): ")
    if user_q.strip():
        print()
        student_campus_guide(user_q)
