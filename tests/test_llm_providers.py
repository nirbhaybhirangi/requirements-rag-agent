import json
from types import SimpleNamespace

import httpx
import pytest

from reqrag.chunking import Chunk
from reqrag.providers import ProviderError, get_provider
from reqrag.providers.anthropic_provider import FALLBACK_BETA, AnthropicProvider
from reqrag.providers.base import build_user_prompt, drafts_to_requirements
from reqrag.providers.ollama_provider import OllamaProvider, inline_refs
from reqrag.schema import DraftRequirementSet

CHUNKS = [
    Chunk("brief-p1-c1", "brief", 1, "Patients must be able to book appointments online.", 0, 51),
    Chunk("brief-p2-c2", "brief", 2, "Search must answer within 2 seconds.", 0, 36, "Quality"),
]

DRAFT = {
    "requirements": [
        {
            "type": "functional",
            "category": "other",
            "statement": "The system shall allow patients to book appointments online.",
            "rationale": "Patients asked for online booking.",
            "priority": "Must",
            "acceptance_criteria": ["A patient books a free slot and receives a confirmation."],
            "source_refs": [
                {
                    "chunk_id": "brief-p1-c1",
                    "quote": "Patients must be able to book appointments online.",
                }
            ],
        },
        {
            "type": "non_functional",
            "category": "performance",
            "statement": "Search results are returned within 2 seconds.",
            "rationale": "Speed.",
            "priority": "Must",
            "acceptance_criteria": [],
            "source_refs": [
                {"chunk_id": "brief-p2-c2", "quote": "an invented quote"},
                {"chunk_id": "made-up-chunk", "quote": "x"},
            ],
        },
        {
            "type": "functional",
            "category": "other",
            "statement": "The system shall print invoices.",
            "rationale": "",
            "priority": "Could",
            "acceptance_criteria": [],
            "source_refs": [{"chunk_id": "nope", "quote": "x"}],
        },
    ]
}


def test_user_prompt_lists_chunk_ids():
    prompt = build_user_prompt(CHUNKS, "Focus on performance")
    assert '<chunk id="brief-p1-c1" doc="brief" page="1">' in prompt
    assert 'section="Quality"' in prompt
    assert "Focus on performance" in prompt


def test_drafts_are_grounded_and_repaired():
    reqs, notes = drafts_to_requirements(DraftRequirementSet.model_validate(DRAFT), CHUNKS)
    assert len(reqs) == 2  # the requirement citing only an unknown chunk is dropped
    book, speed = reqs
    assert book.confidence == 0.9 and book.source_refs[0].page == 1
    assert speed.confidence == 0.5  # quote not found in the cited chunk
    assert speed.statement.startswith("The system shall ensure that search results")
    assert [r.chunk_id for r in speed.source_refs] == ["brief-p2-c2"]
    assert any("made-up-chunk" in n for n in notes)


def test_inline_refs_removes_defs():
    schema = inline_refs(DraftRequirementSet.model_json_schema())
    assert "$defs" not in json.dumps(schema) and "$ref" not in json.dumps(schema)
    item = schema["properties"]["requirements"]["items"]
    assert "statement" in item["properties"]


def test_ollama_provider_with_mock_transport():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200, json={"message": {"role": "assistant", "content": json.dumps(DRAFT)}}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OllamaProvider(model="llama3.1:8b", host="http://ollama:11434", client=client)
    result = provider.generate_requirements(CHUNKS)
    assert seen["url"] == "http://ollama:11434/api/chat"
    assert seen["body"]["stream"] is False
    assert seen["body"]["format"]["type"] == "object"
    assert seen["body"]["messages"][0]["role"] == "system"
    assert [r.id for r in result.requirements] == ["FR-001", "NFR-001"]
    assert result.metadata.model == "llama3.1:8b"


def test_ollama_errors_are_clear():
    bad_json = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"message": {"content": "not json"}})
        )
    )
    with pytest.raises(ProviderError, match="schema"):
        OllamaProvider(host="http://x", client=bad_json).generate_requirements(CHUNKS)

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    down = httpx.Client(transport=httpx.MockTransport(refuse))
    with pytest.raises(ProviderError, match="ollama serve"):
        OllamaProvider(host="http://x", client=down).generate_requirements(CHUNKS)

    error = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(404, text="no model"))
    )
    with pytest.raises(ProviderError, match="404"):
        OllamaProvider(host="http://x", client=error).generate_requirements(CHUNKS)


class FakeStream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.message


class FakeAnthropic:
    """Mimics client.beta.messages.stream(...) from the anthropic SDK."""

    def __init__(self, message):
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))
        self.message = message

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        return FakeStream(self.message)


def message(stop_reason="end_turn", parsed=None, **extra):
    return SimpleNamespace(
        stop_reason=stop_reason,
        parsed_output=parsed,
        model="claude-opus-5-5",
        usage=SimpleNamespace(iterations=extra.pop("iterations", None)),
        **extra,
    )


def test_anthropic_request_shape_and_result():
    fake = FakeAnthropic(message(parsed=DraftRequirementSet.model_validate(DRAFT)))
    provider = AnthropicProvider(
        model="claude-opus-5-5", client=fake, effort="medium", max_tokens=32000
    )
    result = provider.generate_requirements(CHUNKS, "Extract everything")
    (call,) = fake.calls
    assert call["model"] == "claude-opus-5-5"
    assert call["output_format"] is DraftRequirementSet
    assert call["thinking"] == {"type": "adaptive"}
    assert call["output_config"] == {"effort": "medium"}
    assert call["betas"] == [FALLBACK_BETA] and call["fallbacks"] == "default"
    assert "tool_choice" not in call
    assert call["messages"][-1]["role"] == "user"  # no assistant prefill
    assert "brief-p1-c1" in call["messages"][0]["content"]
    assert [r.id for r in result.requirements] == ["FR-001", "NFR-001"]
    assert result.metadata.provider == "anthropic"


def test_anthropic_reports_fallback_model():
    fake = FakeAnthropic(
        message(
            parsed=DraftRequirementSet.model_validate(DRAFT),
            iterations=[SimpleNamespace(type="message"), SimpleNamespace(type="fallback_message")],
        )
    )
    result = AnthropicProvider(client=fake).generate_requirements(CHUNKS)
    assert any("fallback" in note for note in result.metadata.notes)


def test_anthropic_refusal_and_truncation():
    refused = FakeAnthropic(message("refusal", stop_details=SimpleNamespace(category="cyber")))
    with pytest.raises(ProviderError, match=r"declined.*cyber"):
        AnthropicProvider(client=refused).generate_requirements(CHUNKS)
    truncated = FakeAnthropic(message("max_tokens"))
    with pytest.raises(ProviderError, match="REQRAG_MAX_TOKENS"):
        AnthropicProvider(client=truncated, max_tokens=100).generate_requirements(CHUNKS)
    empty = FakeAnthropic(message("end_turn", parsed=None))
    with pytest.raises(ProviderError, match="No structured output"):
        AnthropicProvider(client=empty).generate_requirements(CHUNKS)


def test_anthropic_defaults_from_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    provider = get_provider("anthropic", client=FakeAnthropic(message()))
    assert provider.model == "claude-sonnet-5-5"
