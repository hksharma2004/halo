"""CPU tests for the cited document-QA pipeline. Standard library + pytest; no network, no GPU.

uv run --no-project --with pytest --with pyyaml pytest competition/citeqa/tests -q
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import build_datasets  # noqa: E402
import common  # noqa: E402
import general  # noqa: E402
import generation  # noqa: E402
import grpo_data  # noqa: E402
import ifeval_checks  # noqa: E402
import make_items  # noqa: E402
import replay  # noqa: E402
from evaluate import aggregate, score_item  # noqa: E402

SECTIONS = [
    {
        "id": "S1",
        "title": "Restart policy",
        "text": "The spec of a Pod has a restartPolicy field with possible values Always, OnFailure, and Never. "
        "The default value is Always.",
    },
    {"id": "S2", "title": "Phases", "text": "A Pod's status field is a PodStatus object, which has a phase field."},
]


# --- citation checks -------------------------------------------------------------------------------------


def test_valid_citation_passes():
    r = 'The default is Always [S1: "The default value is Always"].'
    c = common.check_response(r, SECTIONS)
    assert c["all_valid"] and c["n_valid"] == 1 and c["n_hallucinated"] == 0 and c["claim_coverage"] == 1.0


def test_span_from_wrong_section_is_hallucinated():
    r = 'The default is Always [S2: "The default value is Always"].'
    c = common.check_response(r, SECTIONS)
    assert not c["all_valid"] and c["n_hallucinated"] == 1


def test_unknown_section_and_paraphrased_span_are_hallucinated():
    r = 'Default is Always [S9: "The default value is Always"]. Values vary [S1: "values are Always or Never"].'
    c = common.check_response(r, SECTIONS)
    assert c["n_hallucinated"] == 2 and c["n_valid"] == 0


def test_tiny_span_does_not_count_as_valid():
    c = common.check_response('It is Always [S1: "Always"].', SECTIONS)
    assert not c["all_valid"]


def test_whitespace_and_curly_quotes_normalised():
    r = 'Default [S1: "The default  value\nis Always"].'
    assert common.check_response(r, SECTIONS)["all_valid"]


def test_uncited_sentence_lowers_coverage():
    r = 'The default is Always [S1: "The default value is Always"]. It restarts forever.'
    assert common.check_response(r, SECTIONS)["claim_coverage"] == pytest.approx(0.5)


def test_refusal_exact_and_variants():
    assert common.is_refusal(common.REFUSAL)
    assert common.is_refusal("not found in the provided documents")
    assert not common.is_refusal("Not found in the provided documents, but probably Always.")


def test_sectionize_ignores_headings_in_code_and_merges_tiny():
    md = "# A\n" + "a " * 150 + "\n```\n# not a heading\n```\n## Tiny\nshort\n## B\n" + "b " * 150
    secs = common.sectionize(md)
    assert [s["title"] for s in secs] == ["A", "B"]
    assert "# not a heading" in secs[0]["text"] and "short" in secs[0]["text"]


def test_sectionize_splits_long_sections_on_paragraphs():
    md = "# Long\n" + "\n\n".join("p " * 400 for _ in range(4))
    secs = common.sectionize(md, max_chars=1000)
    assert len(secs) == 4 and all(len(s["text"]) <= 1000 for s in secs)


# --- eval scoring ----------------------------------------------------------------------------------------


def test_eval_scores_answerable_and_unanswerable():
    ans = {"sections": SECTIONS, "answerable": True, "gold_answer": "Always"}
    una = {"sections": SECTIONS, "answerable": False, "gold_answer": common.REFUSAL}
    good = score_item(ans, 'Always [S1: "The default value is Always"].', 10)
    fake = score_item(ans, 'Always [S1: "default is always on"].', 10)
    refused = score_item(una, common.REFUSAL, 5)
    answered_una = score_item(una, 'Always [S1: "The default value is Always"].', 10)
    assert good["correct"] and not fake["correct"] and refused["correct"] and not answered_una["correct"]
    m = aggregate([ans, ans, una, una], [good, fake, refused, answered_una])
    assert m["grounded_accuracy"] == 0.5
    assert m["refusal_recall"] == 0.5 and m["refusal_precision"] == 1.0
    assert m["hallucinated_citation_rate"] == pytest.approx(1 / 3)


# --- generator -------------------------------------------------------------------------------------------


def _doc():
    secs = [{"title": f"T{i}", "text": f"filler section {i} " * 40} for i in range(6)]
    secs[2] = {"title": "Restart policy", "text": SECTIONS[0]["text"] + " " + "more detail here. " * 20}
    return {"doc_id": "d1", "sections": secs, "url": "u", "license": "CC-BY-4.0", "source": "k8s"}


def _fake_chat(question_reply: str, answer_reply: str, check_reply: str = "NO"):
    def chat(provider, messages, temperature=0.7, max_tokens=800):
        content = messages[-1]["content"]
        if "Write a question" in content:
            return question_reply
        if "Can the question be answered" in content:
            return check_reply
        return answer_reply

    return chat


Q_OK = json.dumps(
    {
        "question": "What is the default restartPolicy?",
        "gold_answer": "Always",
        "quotes": ["The default value is Always."],
    }
)


def test_generator_keeps_verified_answerable_item(monkeypatch):
    def answer(provider, messages, temperature=0.7, max_tokens=800):
        content = messages[-1]["content"]
        if "Write a question" in content:
            return Q_OK
        sid = next(s["id"] for s in make_items_ctx["secs"] if "default value" in s["text"])
        return f'The default is Always [{sid}: "The default value is Always"].'

    make_items_ctx = {}
    orig = make_items.make_context

    def spy(*a, **k):
        secs, gold = orig(*a, **k)
        make_items_ctx["secs"] = secs
        return secs, gold

    monkeypatch.setattr(make_items, "chat", answer)
    monkeypatch.setattr(make_items, "make_context", spy)
    it = make_items.item_for(_doc(), 2, True, 0, "nebius", ["nebius"])
    assert it and it["answerable"] and it["gold_sections"] and it["generator"].startswith("nebius: ")
    assert common.check_response(it["response"], it["sections"])["all_valid"]


def test_generator_drops_invented_support_quotes(monkeypatch):
    bad = json.dumps({"question": "q?", "gold_answer": "x", "quotes": ["this sentence is not in the section"]})
    monkeypatch.setattr(make_items, "chat", _fake_chat(bad, "irrelevant"))
    assert make_items.item_for(_doc(), 2, True, 0, "nebius", ["nebius"]) is None


def test_generator_drops_answer_with_fake_citation(monkeypatch):
    monkeypatch.setattr(make_items, "chat", _fake_chat(Q_OK, 'Always [S1: "the default is always always"].'))
    assert make_items.item_for(_doc(), 2, True, 0, "nebius", ["nebius"]) is None


def test_unanswerable_item_excludes_gold_and_needs_every_vote(monkeypatch):
    monkeypatch.setattr(make_items, "chat", _fake_chat(Q_OK, "", "NO"))
    it = make_items.item_for(_doc(), 2, False, 0, "nebius", ["nebius", "openrouter"])
    assert it and it["response"] == common.REFUSAL and it["gold_sections"] == []
    assert not any("default value is Always" in s["text"] for s in it["sections"])

    def split_vote(provider, messages, temperature=0.7, max_tokens=800):
        if "Write a question" in messages[-1]["content"]:
            return Q_OK
        return "NO" if provider == "nebius" else "YES"

    monkeypatch.setattr(make_items, "chat", split_vote)
    assert make_items.item_for(_doc(), 2, False, 0, "nebius", ["nebius", "openrouter"]) is None


def test_context_ranks_by_question_and_respects_budget():
    doc = _doc()
    secs, gold = make_items.make_context(doc["sections"], 2, "restartPolicy default", True, random.Random(0))
    assert len(secs) <= make_items.K_SECTIONS and len(gold) == 1
    assert sum(len(s["text"]) for s in secs) <= make_items.MAX_CONTEXT_CHARS
    assert [s["id"] for s in secs] == [f"S{i + 1}" for i in range(len(secs))]


# --- dataset assembly ------------------------------------------------------------------------------------


def test_build_datasets_drops_contaminated_rows(tmp_path):
    def item(i, doc, q):
        return {
            "id": f"i{i}",
            "doc_id": doc,
            "question": q,
            "sections": SECTIONS,
            "answerable": True,
            "gold_answer": "Always",
            "gold_sections": ["S1"],
            "support_quotes": [],
            "response": "r",
            "url": "u",
            "license": "l",
            "generator": "nebius: m",
            "verifier": {},
        }

    shared = "what is the default value of the restart policy field in the spec of a pod object"
    (tmp_path / "train_items.jsonl").write_text(
        "\n".join(
            json.dumps(x)
            for x in [
                item(1, "dtrain", "a clean training question about something else entirely"),
                item(2, "dtrain", shared + " please"),
                item(3, "deval", "question from a held-out document"),
            ]
        )
    )
    (tmp_path / "train_items_2.jsonl").write_text(
        json.dumps(item(4, "dtrain", "A clean training question, about something else entirely?"))
        + "\n"
        + json.dumps(item(5, "dtrain", "a second pass adds this new question"))
    )
    (tmp_path / "grpo_items.jsonl").write_text(
        json.dumps(item(6, "dtrain", "kept apart for reinforcement learning"))
        + "\n"
        + json.dumps(item(7, "dtrain", "A second pass adds this NEW question"))
    )
    (tmp_path / "eval_items.jsonl").write_text(json.dumps(item(9, "deval", shared)))
    (tmp_path / "splits.json").write_text(
        json.dumps({"train": ["dtrain"], "eval": ["deval"], "test": [], "fresh": []})
    )
    (tmp_path / "docs.jsonl").write_text("")
    out = tmp_path / "release"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "build_datasets.py"),
            "--items-dir",
            str(tmp_path),
            "--replay",
            str(tmp_path / "none.jsonl"),
            "--docs",
            str(tmp_path / "docs.jsonl"),
            "--splits",
            str(tmp_path / "splits.json"),
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    report = json.loads((out / "report.json").read_text())
    assert report["sft_rows"] == 2 and report["dropped_held_doc"] == 1 and report["dropped_ngram_overlap"] == 1
    assert report["dropped_duplicate_question"] == 1
    sft_questions = {json.loads(x)["question"] for x in (out / "citeqa-sft.jsonl").read_text().splitlines()}
    assert "kept apart for reinforcement learning" not in sft_questions
    pool = [json.loads(x)["question"] for x in (out / "citeqa-grpo-pool.jsonl").read_text().splitlines()]
    assert pool == ["kept apart for reinforcement learning"] and report["grpo_dropped"] == 1


# --- general-ability graders -----------------------------------------------------------------------------


def test_ifeval_checks():
    assert ifeval_checks.follows_all("hello world", ["punctuation:no_comma"], [{}])
    assert not ifeval_checks.follows_all("hello, world", ["punctuation:no_comma"], [{}])
    assert ifeval_checks.follows_all(
        "one two three",
        ["length_constraints:number_words"],
        [{"relation": "less than", "num_words": 5, "unused": None}],
    )
    assert not ifeval_checks.is_supported(["language:response_language"])


def test_bfcl_grader():
    gt = [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}]
    ok = '<tool_call>\n{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 5}}\n</tool_call>'
    wrong = '<tool_call>\n{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 6}}\n</tool_call>'
    extra = (
        '<tool_call>\n{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 5, "x": 1}}'
        "\n</tool_call>"
    )
    assert general.grade_tool_call(ok, gt)
    assert not general.grade_tool_call(wrong, gt)
    assert not general.grade_tool_call(extra, gt)
    assert not general.grade_tool_call("The area is 25.", gt)


def test_bfcl_schema_conversion():
    s = general._to_json_schema({"type": "dict", "properties": {"x": {"type": "float"}}})
    assert s["type"] == "object" and s["properties"]["x"]["type"] == "number"


# --- GRPO rewards ----------------------------------------------------------------------------------------


def test_verifier_reward_orders_answers():
    ans = {"sections": SECTIONS, "answerable": True, "gold_answer": "Always"}
    good = grpo_data.verifier_reward(ans, 'The default is Always [S1: "The default value is Always"].')
    fake = grpo_data.verifier_reward(ans, 'The default is Always [S1: "default is surely always"].')
    refuse = grpo_data.verifier_reward(ans, common.REFUSAL)
    assert good > fake > refuse == 0.0
    una = {"sections": SECTIONS, "answerable": False, "gold_answer": common.REFUSAL}
    assert grpo_data.verifier_reward(una, common.REFUSAL) == 1.0


def test_merge_matches_by_text_and_drops_flat_groups(tmp_path):
    rows = [
        {
            "id": "a",
            "prompt": [{"role": "user", "content": "qa"}],
            "answer": "x",
            "completions": [[{"role": "assistant", "content": t}] for t in ("r1", "r2", "r3")],
            "verifier_rewards": [1.0, 0.0, 0.5],
        },
        {
            "id": "b",
            "prompt": [{"role": "user", "content": "qb"}],
            "answer": "x",
            "completions": [[{"role": "assistant", "content": t}] for t in ("s1", "s2")],
            "verifier_rewards": [0.5, 0.5],
        },
    ]
    # the scorer dropped r2 (unscorable) and kept the order of the rest
    scored = [
        {
            "id": "a",
            "prompt": rows[0]["prompt"],
            "completions": [rows[0]["completions"][i] for i in (0, 2)],
            "rewards": [1.0, 0.0],
        },
        {"id": "b", "prompt": rows[1]["prompt"], "completions": rows[1]["completions"], "rewards": [1.0, 1.0]},
    ]
    (tmp_path / "rows.jsonl").write_text("\n".join(map(json.dumps, rows)))
    (tmp_path / "wc.jsonl").write_text("\n".join(map(json.dumps, scored)))
    for weight in (0.5, 0.0):  # arm D, then arm C: the White Circle term weighted, then left out
        out = tmp_path / f"grpo-{weight}.jsonl"
        args = {
            "rows": tmp_path / "rows.jsonl",
            "scored": [tmp_path / "wc.jsonl"],
            "out": out,
            "wc_weight": weight,
            "min_spread": grpo_data.MIN_SPREAD,
        }
        grpo_data.cmd_merge(type("A", (), args))
        got = common.read_jsonl(out)
        assert len(got) == 1 and got[0]["id"] == "a"
        assert got[0]["rewards"] == [1.0 + weight, 0.5]


def test_cleaning_strips_heading_noise_escapes_and_navigation():
    md = (
        "## Navigation\n- index\n- modules |\n- next |\n\n"
        "## Installing crictl Heading self-link\n" + "Download the archive for your platform. " * 10 + "\n\n"
        "## Mapping Operators ¶\nUse operator.\\_\\_matmul\\_\\_ for `a @ b`. " + "More text here. " * 15 + "\n\n"
        "## Menu\n- Home\n- Topics\n- Heat\n- Prevention\n"
    )
    secs = common.sectionize(common.clean_markdown(md))
    assert [s["title"] for s in secs] == ["Installing crictl", "Mapping Operators"]
    assert "operator.__matmul__" in secs[1]["text"]


def test_cleaning_drops_page_stamps_but_keeps_sentences_about_updates():
    md = (
        "Ticks spread Lyme disease.\nUpdated: November 20, 2026\n**Reviewed:** Nov 2026\n"
        "- Food Poisoning Risk Jan. 31, 2025, visit link for details.\nUpdate the config file before a restart."
    )
    assert common.clean_markdown(md) == "Ticks spread Lyme disease.\nUpdate the config file before a restart."


def test_table_of_contents_run_is_navigation():
    toc = "27.4.1. ANALYZE Progress Reporting27.4.2. CLUSTER Progress Reporting27.4.3. COPY Progress Reporting"
    assert common.is_navigation("Introduction", toc)
    assert not common.is_navigation("Restart policy", "A Pod restarts its containers when they fail. " * 10)


def test_generator_drops_valid_quote_that_does_not_hold_the_answer(monkeypatch):
    def answer(provider, messages, temperature=0.7, max_tokens=800):
        if "Write a question" in messages[-1]["content"]:
            return Q_OK
        sid = next(s["id"] for s in ctx["secs"] if "default value" in s["text"])
        return f'The default is Always [{sid}: "The spec of a Pod has a restartPolicy field"].'

    ctx = {}
    orig = make_items.make_context

    def spy(*a, **k):
        ctx["secs"], gold = orig(*a, **k)
        return ctx["secs"], gold

    monkeypatch.setattr(make_items, "chat", answer)
    monkeypatch.setattr(make_items, "make_context", spy)
    assert make_items.item_for(_doc(), 2, True, 0, "nebius", ["nebius"]) is None


def test_server_backend_sends_sampling_and_tools_and_reads_choices(monkeypatch):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "a"}}, {"message": {"content": None}}],
                    "usage": {"completion_tokens": 10},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("VLLM_SERVER_URL", f"http://127.0.0.1:{server.server_port}/")
    try:
        backend = generation.build_backend("server", "citeqa", None, None)
        convs = [{"messages": [{"role": "user", "content": "q"}]}, {"messages": [], "tools": [{"name": "f"}]}]
        out = backend.generate(convs, generation.Sampling(seed=2, n=2, max_tokens=64))
    finally:
        server.shutdown()
    assert out == [[("a", 5), ("", 5)], [("a", 5), ("", 5)]]
    bodies = sorted((b for _, b in seen), key=lambda b: "tools" in b)
    assert all(path == "/v1/chat/completions" for path, _ in seen)
    assert (
        bodies[0]["model"] == "citeqa" and bodies[0]["seed"] == 2 and bodies[0]["n"] == 2 and bodies[0]["top_k"] == 20
    )
    assert "tools" not in bodies[0] and bodies[1]["tool_choice"] == "none"
    with pytest.raises(SystemExit):
        generation.build_backend("server", "citeqa", "rev", None)


def test_every_dataset_card_fills_from_a_release(tmp_path):
    sft = [
        {"kind": "docqa-answerable", "generator": "nebius: m1"},
        {"kind": "docqa-unanswerable", "generator": "openrouter: m2"},
        {"kind": "docqa-answerable", "generator": "nebius: m1"},
        {"kind": "replay-gsm8k", "generator": "self"},
    ]
    (tmp_path / "citeqa-sft.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sft))
    report = {
        "sft_rows": 4,
        "mix": {"docqa-answerable": 2, "docqa-unanswerable": 1, "replay-gsm8k": 1},
        "eval_rows": {"eval": 7, "test": 9},
        "docs": 11,
        "dropped_ngram_overlap": 3,
    }
    (tmp_path / "report.json").write_text(json.dumps(report))
    fields = build_datasets.card_fields(tmp_path, "someone")
    assert (fields["doc_qa_rows"], fields["replay_rows"], fields["replay_pct"]) == (3, 1, 25)
    assert fields["writers"] == "nebius: m1 (2 rows); openrouter: m2 (1 rows)"
    for card in (ROOT / "cards").glob("*.md"):
        text = card.read_text().format(**fields)  # a field the card names and the release lacks raises here
        assert "White Circle Halo Competition" in text


def test_an_added_eval_split_matches_the_published_schema_and_is_counted(tmp_path):
    item = {
        "question": "q",
        "sections": [{"id": "S1", "title": "t", "text": "x"}],
        "verifier": {"ok": True},
        "answerable": True,
        "gold_answer": "x",
    }
    (tmp_path / "items.jsonl").write_text(json.dumps(item) + "\n")
    (tmp_path / "report.json").write_text(json.dumps({"eval_rows": {"test": 9}}))
    build_datasets.add_eval_split(tmp_path / "items.jsonl", tmp_path, "fresh")
    row = json.loads((tmp_path / "citeqa-eval-fresh.jsonl").read_text())
    assert json.loads(row["sections"]) == item["sections"] and json.loads(row["verifier"]) == item["verifier"]
    assert json.loads((tmp_path / "report.json").read_text())["eval_rows"] == {"test": 9, "fresh": 1}


def test_every_hub_card_names_the_competition():
    cards = list((ROOT / "cards" / "hub").glob("*.md"))
    assert cards
    for card in cards:
        assert "White Circle Halo Competition" in card.read_text(), card.name


def test_meta_questions_are_caught_and_subject_questions_kept():
    assert common.is_meta_question("Why is the information on this page reviewed by subject matter experts?")
    assert common.is_meta_question("When can an admin change a password according to the document?")
    assert not common.is_meta_question("What is the default link local range handled by the ip-masq agent?")
    assert not common.is_meta_question("Which page size does PostgreSQL use for heap files?")


def test_hub_rows_are_written_once_then_read_without_datasets(tmp_path, monkeypatch):
    calls = []

    class FakeDatasets:
        @staticmethod
        def load_dataset(repo, config, split, revision):
            calls.append((repo, config, split, revision))
            return [
                {"q": "a\u2028b", "kwargs": {"n": None}},
                {"q": "b", "kwargs": {}},
            ]  # U+2028: a line break to splitlines

    monkeypatch.setenv("CITEQA_HUB_CACHE", str(tmp_path))
    monkeypatch.setitem(sys.modules, "datasets", FakeDatasets)
    first = common.load_hub_rows("org/set", "test", "abc", config="main")
    assert (tmp_path / "org/set/main-test-abc.jsonl").exists()

    monkeypatch.setitem(sys.modules, "datasets", None)  # the vLLM image: importing datasets would raise
    assert common.load_hub_rows("org/set", "test", "abc", config="main") == first
    assert calls == [("org/set", "main", "test", "abc")]


def test_tools_block_is_found_past_the_prose_that_names_empty_tags():
    system = (
        "You are provided with function signatures within <tools> </tools> XML tags.\n"
        '<tools>\n[{"type": "function", "function": {"name": "get_feed"}}]\n</tools>'
    )
    assert json.loads(replay.TOOLS_RE.search(system).group(1))[0]["function"]["name"] == "get_feed"


def test_jsonl_rows_survive_unicode_line_separators(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"q": "a\u2028b\x85c"}, ensure_ascii=False) + "\n" + json.dumps({"q": "d"}) + "\n")
    assert common.read_jsonl(path) == [{"q": "a\u2028b\x85c"}, {"q": "d"}]


def test_bfcl_schema_keeps_a_parameter_named_type():
    fn = {
        "type": "dict",
        "properties": {"type": {"type": "string"}, "year": {"type": "float"}},
        "required": ["type"],
    }
    assert general._to_json_schema(fn) == {
        "type": "object",
        "properties": {"type": {"type": "string"}, "year": {"type": "number"}},
        "required": ["type"],
    }


def test_a_completion_the_rate_limit_dropped_is_rescored_and_joins_its_group(tmp_path):
    comps = [[{"role": "assistant", "content": t}] for t in ("r1", "r2", "r3")]
    rows = [
        {
            "id": "a",
            "prompt": [{"role": "user", "content": "q"}],
            "completions": comps,
            "verifier_rewards": [1.0, 0.0, 0.5],
        }
    ]
    (tmp_path / "rows.jsonl").write_text(json.dumps(rows[0]) + "\n")
    first = {"id": "a", "prompt": rows[0]["prompt"], "completions": [comps[0], comps[2]], "rewards": [1.0, 0.0]}
    (tmp_path / "wc-1.jsonl").write_text(json.dumps(first) + "\n")

    left = tmp_path / "left.jsonl"
    grpo_data.cmd_pending(
        type("A", (), {"rows": tmp_path / "rows.jsonl", "scored": [tmp_path / "wc-1.jsonl"], "out": left})
    )
    assert [(r["completions"], r["verifier_rewards"]) for r in common.read_jsonl(left)] == [([comps[1]], [0.0])]

    second = {"id": "a", "prompt": rows[0]["prompt"], "completions": [comps[1]], "rewards": [1.0]}
    (tmp_path / "wc-2.jsonl").write_text(json.dumps(second) + "\n")
    out = tmp_path / "grpo.jsonl"
    scored = [tmp_path / "wc-1.jsonl", tmp_path / "wc-2.jsonl"]
    grpo_data.cmd_merge(
        type(
            "A",
            (),
            {
                "rows": tmp_path / "rows.jsonl",
                "scored": scored,
                "out": out,
                "wc_weight": 0.5,
                "min_spread": grpo_data.MIN_SPREAD,
            },
        )
    )
    (got,) = common.read_jsonl(out)
    assert got["completions"] == [comps[0], comps[2], comps[1]] and got["rewards"] == [1.5, 0.5, 0.5]


def test_a_round_with_no_scoring_pass_yet_leaves_every_completion_pending(tmp_path, capsys, monkeypatch):
    comps = [[{"role": "assistant", "content": t}] for t in ("r1", "r2")]
    row = {
        "id": "a",
        "prompt": [{"role": "user", "content": "q"}],
        "completions": comps,
        "verifier_rewards": [1.0, 0.0],
    }
    (tmp_path / "rows.jsonl").write_text(json.dumps(row) + "\n")
    left = tmp_path / "left.jsonl"
    # the job's command line for a fresh round: no --scored file follows the flag
    argv = ["grpo_data.py", "pending", "--rows", str(tmp_path / "rows.jsonl"), "--scored", "--out", str(left)]
    monkeypatch.setattr("sys.argv", argv)
    grpo_data.main()
    assert common.read_jsonl(left) == [row]
    assert json.loads(capsys.readouterr().out) == {"unscored_completions": 2}
