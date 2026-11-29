"""Wrap the existing graph and record one complete JSONL trace per message."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import json
import os
import time
import uuid
from contextlib import contextmanager

from .common import OUTPUT, adapter_for, arguments, cli, config, seed_value, sessions


def secret(name):
    value = os.environ.get(name)
    if value:
        return value
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret(name)
    except Exception:
        return None


class MessageTracer:
    """Local traces are always durable; Langfuse is an optional mirror."""

    def __init__(self, version, seed, backend="hf", split="smoke", path=None):
        self.path = Path(path) if path is not None else OUTPUT / "traces" / backend / split / f"{version}_s{seed}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a", encoding="utf-8")
        self.client = None
        public, private = secret("LANGFUSE_PUBLIC_KEY"), secret("LANGFUSE_SECRET_KEY")
        if public and private:
            try:
                from langfuse import Langfuse

                kwargs = {"public_key": public, "secret_key": private}
                base = secret("LANGFUSE_BASE_URL")
                if base:
                    kwargs["base_url"] = base
                self.client = Langfuse(**kwargs)
                print("Langfuse enabled; local JSONL backup enabled.")
            except Exception as exc:
                print(f"WARNING: Langfuse unavailable ({type(exc).__name__}); using local JSONL.")
        else:
            print("Langfuse keys absent/incomplete; using local JSONL.")
        print(f"Trace file: {self.path.relative_to(ROOT)}")

    @contextmanager
    def observation(self, record):
        cm, span = None, None
        if self.client is not None:
            try:
                cm = self.client.start_as_current_observation(
                    name=f"{record['version']} message", as_type="generation",
                    trace_context={"trace_id": record["trace_id"]},
                    model=record["model"], input=record["user_message"],
                    metadata={k: record[k] for k in ("version", "seed", "question_id", "question_type")},
                )
                span = cm.__enter__()
            except Exception as exc:
                print(f"WARNING: Langfuse span failed ({type(exc).__name__}); local trace retained.")
                cm = None
        try:
            yield
        finally:
            # Persist locally before attempting any remote update.
            self.file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            self.file.flush()
            if span is not None:
                try:
                    span.update(output=record["final_answer"], metadata=record,
                                usage_details={"input": record["prompt_tokens"] or 0,
                                               "output": record["completion_tokens"] or 0})
                except Exception as exc:
                    print(f"WARNING: Langfuse update failed ({type(exc).__name__}); local trace retained.")
            if cm is not None:
                try:
                    cm.__exit__(None, None, None)
                except Exception as exc:
                    print(f"WARNING: Langfuse export failed ({type(exc).__name__}); local trace retained.")

    def close(self):
        self.file.close()
        if self.client is not None:
            try:
                self.client.flush()
            except Exception as exc:
                print(f"WARNING: Langfuse flush failed ({type(exc).__name__}); local trace retained.")


class RecordingGraph:
    """Capture the full graph output without changing nodes or their results."""

    def __init__(self, graph):
        self.graph, self.last_state = graph, {}

    def invoke(self, *args, **kwargs):
        self.last_state = {}
        out = self.graph.invoke(*args, **kwargs)
        self.last_state = out
        return out

    def __getattr__(self, name):
        return getattr(self.graph, name)


class MonitoredAgent:
    """Respond/reset compatible wrapper, also usable outside the CLI."""

    def __init__(self, agent, writer, version, seed, adapter_path="", question_types=None, split="smoke"):
        self.agent, self.writer = agent, writer
        self.version, self.seed, self.adapter_path = version, seed, adapter_path or ""
        self.question_types, self.split = question_types or {}, split
        self.graph = RecordingGraph(agent.graph)
        agent.graph = self.graph

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def reset(self, session_id):
        return self.agent.reset(session_id)

    @property
    def retriever(self):
        return self.agent.retriever

    @retriever.setter
    def retriever(self, value):
        self.agent.retriever = value

    def respond(self, session_id, turn, user_msg, *, question_type=None, **attrs):
        family = question_type or self.question_types.get(session_id)
        if family not in {"T1", "T2", "T3", "T4", "T5"}:
            raise ValueError("A question_type (T1–T5) is required for every monitored message.")
        record = dict(trace_id=uuid.uuid4().hex, version=self.version, seed=self.seed,
                      question_id=f"{session_id}:{turn}", question_type=family,
                      session_id=session_id, turn=turn, user_message=user_msg,
                      adapter_path=self.adapter_path, backend=self.backend.name, split=self.split,
                      model=self.cfg["model"]["base_model"], memory_read_output=None,
                      retrieved_document_ids=[], retrieved_documents=[], final_answer=None,
                      cited_sections=[], cite_flags=None, prompt_tokens=None, completion_tokens=None,
                      latency_ms=None, status="error", timestamp_ms=int(time.time() * 1000))
        record.update({k: attrs[k] for k in
                       ("run_id", "group_id", "config", "config_hash", "adapter_hash", "prompt_hash")
                       if k in attrs})
        self.graph.last_state = {}
        start = time.perf_counter()
        with self.writer.observation(record):
            try:
                answer, info = self.agent.respond(session_id, turn, user_msg, **attrs)
                out = self.graph.last_state
                record.update(
                    memory_read_output={k: out.get(k) for k in
                                        ("memory_text", "memory_ids", "mem_tokens", "retrieval_hint")},
                    retrieved_document_ids=list(info["retrieved"]),
                    retrieved_documents=[dict(doc_id=h.doc_id, chunk_id=h.chunk_id,
                                              title=h.title, text=h.text) for h in out.get("hits", [])],
                    final_answer=answer.to_dict(), cited_sections=list(answer.citations),
                    cite_flags=dict(info.get("cite_flags", {})),
                    prompt_tokens=info["tokens_in"], completion_tokens=info["tokens_out"], status="ok",
                    latency_ms=info["latency_ms"],
                )
                return answer, info
            except Exception as exc:
                record["error"] = type(exc).__name__
                raise
            finally:
                if record["latency_ms"] is None:
                    record["latency_ms"] = round((time.perf_counter() - start) * 1000, 3)


def main():
    p = arguments(__doc__)
    p.add_argument("--limit-messages", type=int, default=0, help="0 = all; counts messages, not conversations")
    args = p.parse_args()
    cfg = config()
    seed = seed_value(cfg, args.seed)
    adapter = adapter_for(args.version, args.adapter_path)
    if adapter is False:
        return
    if args.limit_messages < 0:
        raise ValueError("--limit-messages must be nonnegative.")
    rows = sessions(cfg, args.split)
    from agent import build_agent
    from agent.graph import HAVE_LANGGRAPH

    if not HAVE_LANGGRAPH:
        raise ModuleNotFoundError("LangGraph is required; install the repo requirements in the existing .venv.")
    # Initialize the model before opening a trace file: failed loads are not chatbot messages.
    print(f"Loading {cfg['model']['base_model']} ({args.backend}) for {args.version}, seed {seed}.", flush=True)
    agent = build_agent(args.version[:2], args.backend, adapter, seed, cfg=cfg)
    writer = MessageTracer(args.version, seed, args.backend, args.split)
    bot = MonitoredAgent(agent, writer, args.version, seed, adapter,
                         {s["session_id"]: s["type"] for s in rows}, args.split)
    count = 0
    try:
        for row in rows:
            bot.reset(row["session_id"])
            for turn, message in enumerate(row["turns"], 1):
                bot.respond(row["session_id"], turn, message["user"])
                count += 1
                print(f"Traced message {count}: {row['session_id']}:{turn}", flush=True)
                if args.limit_messages and count >= args.limit_messages:
                    return
    finally:
        writer.close()


if __name__ == "__main__":
    raise SystemExit(cli(main))
