import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCENARIO = sys.argv[2]
LOG = sys.argv[3]
state = {"n": 0}


def log(entry):
    with open(LOG, "a") as handle:
        handle.write(json.dumps(entry) + "\n")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": "m"}]}).encode())

    def sse(self, headers, deltas, usage, finish):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        for delta in deltas:
            chunk = {"id": "c", "object": "chat.completion.chunk", "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        chunk = {"id": "c", "object": "chat.completion.chunk", "model": "m", "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage}
        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        system = " ".join(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]) for m in body["messages"] if m["role"] == "system")
        summary = "context summarization assistant" in system
        state["n"] += 1
        n = state["n"]
        log({"n": n, "summary": summary, "messages": len(body["messages"]), "chars": len(json.dumps(body["messages"]))})
        big = {"content": f"Notes for step {n}: " + ("lorem ipsum dolor sit amet " * 1200)}
        tool = [big, {"tool_calls": [{"index": 0, "id": f"call{n}", "type": "function", "function": {"name": "ls", "arguments": json.dumps({"path": "."})}}]}]
        if summary:
            self.sse({}, [{"content": "## Goal\nstub summary"}], {"prompt_tokens": 3000, "completion_tokens": 20, "total_tokens": 3020}, "stop")
            return
        if SCENARIO == "target":
            if n <= 4:
                self.sse({"X-Context-Window": "200000", "X-Context-Target": "40000"}, tool, {"prompt_tokens": 20000, "completion_tokens": 30, "total_tokens": 20030}, "tool_calls")
            else:
                self.sse({"X-Context-Window": "40000"}, [{"content": "done"}], {"prompt_tokens": 5000, "completion_tokens": 2, "total_tokens": 5002}, "stop")
            return
        if SCENARIO == "threshold":
            if n <= 4:
                self.sse({"X-Context-Window": "40000"}, tool, {"prompt_tokens": 20000, "completion_tokens": 30, "total_tokens": 20030}, "tool_calls")
            else:
                self.sse({"X-Context-Window": "40000"}, [{"content": "done"}], {"prompt_tokens": 5000, "completion_tokens": 2, "total_tokens": 5002}, "stop")
            return
        if n <= 4:
            self.sse({"X-Context-Window": "200000"}, tool, {"prompt_tokens": 9000, "completion_tokens": 30, "total_tokens": 9030}, "tool_calls")
        elif n == 5:
            message = "This model's maximum context length is 50000 tokens. However, you requested 60000 tokens (59000 in the messages, 1000 in the completion). Please reduce the length of the messages or completion."
            payload = json.dumps({"error": {"message": message, "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded"}}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("X-Context-Window", "200000")
            self.send_header("X-Context-Target", "50000")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.sse({"X-Context-Window": "50000"}, [{"content": "done"}], {"prompt_tokens": 4000, "completion_tokens": 2, "total_tokens": 4002}, "stop")


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
