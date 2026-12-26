import random

import pytest
import torch
from fastapi.testclient import TestClient

from lab.data import BASE, END, NEW, START, parse, sample, target
from lab.extract import check, dates_in, extract, generate, supported
from lab.failures import classify, distance
from lab.main import create_app
from lab.model import GPT
from lab.store import Store
from lab.train import batch

DOC = {"text": "Notary Nazu Monar certifies that Punaco Gosur (Mexico, 30 Sep 1957) holds licence DS532805, valid to Jan 30, 2030. Signed 2022-08-30.",
       "fields": {"name": "Punaco Gosur", "born": "1957-09-30", "country": "MX", "id": "DS532805", "expires": "2030-01-30"}, "distractors": ["Nazu Monar", "2022-08-30"]}


def test_correct_answers_always_pass_the_document_check():
    rng = random.Random(0)
    for _ in range(2000):
        s = sample(rng, BASE + NEW)
        assert all(supported(f, v, s["text"]) for f, v in s["fields"].items()) and parse(target(s["fields"])) == s["fields"]


def test_dates_in_three_styles():
    assert dates_in(DOC["text"]) == {"1957-09-30", "2030-01-30", "2022-08-30"}


@pytest.mark.parametrize("field,value,cause", [("name", "Nazu Monar", "picked_wrong_item"), ("born", "2030-01-30", "swapped_field"),
                                               ("name", "Punaca Gosur", "miscopied"), ("id", "XX111111", "invented")])
def test_failure_causes(field, value, cause):
    assert classify(DOC, {**DOC["fields"], field: value}) == {field: cause}


def test_failure_edges():
    assert classify(DOC, DOC["fields"]) == {} and set(classify(DOC, None).values()) == {"wrong_shape"}
    assert distance("kitten", "sitting") == 3


def test_check_flags_without_knowing_the_answer():
    good = target(DOC["fields"])
    sure = [1.0] * len(good)
    assert check(DOC["text"], good, sure, .9)["reasons"] == []
    assert check(DOC["text"], good.replace("DS", "DX"), sure, .9)["reasons"] == ["id is not in the document"]
    assert check(DOC["text"], "a|b", sure, .9)["reasons"] == ["answer has the wrong shape"]
    unsure = sure.copy()
    unsure[good.index("MX")] = .5
    assert check(DOC["text"], good, unsure, .9)["reasons"] == ["country is uncertain"]


def test_cached_batch_generation_matches_plain_decoding():
    torch.manual_seed(1)
    m, texts = GPT(d=32, layers=2, heads=2).eval(), ["short text", "a much longer piece of text than the first"]
    got = [o for o, _ in generate(m, texts, limit=12)]
    for t, g in zip(texts, got):
        ids, out = [ord(c) for c in t + START], ""
        with torch.no_grad():
            for _ in range(12):
                c = int(m(torch.tensor([ids]), torch.arange(len(ids)))[0, -1].argmax())
                if c == ord(END):
                    break
                ids.append(c)
                out += chr(c)
        assert g == out


def test_lora_starts_neutral_and_trains_only_adapters():
    torch.manual_seed(0)
    m = GPT(d=32, layers=2, heads=2)
    x, y, _ = batch([DOC])
    before = m(x, torch.arange(x.shape[1]))
    frozen = {k: v.clone() for k, v in m.state_dict().items()}
    m.add_lora(rank=2, alpha=4)
    assert torch.allclose(before, m(x, torch.arange(x.shape[1])), atol=1e-5)
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1)
    m(x, torch.arange(x.shape[1])).square().mean().backward()
    opt.step()
    now = {k.replace(".base", ""): v for k, v in m.state_dict().items()}
    assert all(torch.equal(v, now[k]) for k, v in frozen.items()) and any(v.abs().sum() > 0 for k, v in m.adapters().items() if k.endswith(".b"))


def test_gate_sees_a_drop_hidden_by_the_average():
    s = Store()
    a = s.add_run("a", [("old", i, i < 95, 0, {}) for i in range(100)] + [("new", i, i < 20, 0, {}) for i in range(100)])
    b = s.add_run("b", [("old", i, i < 85, 0, {}) for i in range(100)] + [("new", i, i < 90, 0, {}) for i in range(100)])
    assert s.gate(a, b) == ["old fell from 95.0% to 85.0%"] and s.gate(a, a) == []
    assert s.compare(a, b)[0]["broken"] == 0 and s.compare(a, b)[0]["fixed"] == 70


def test_api_sends_bad_output_to_review_once(tmp_path):
    torch.manual_seed(0)
    with TestClient(create_app(GPT(d=32, layers=1, heads=2).eval(), .9, str(tmp_path / "x.db"))) as c:
        r = c.post("/api/extract", json={"text": DOC["text"]}).json()
        assert r["review_id"] and len(c.get("/api/reviews").json()) == 1
        body = {"fields": DOC["fields"], "reviewer": "ann"}
        assert [c.post(f"/api/reviews/{r['review_id']}", json=body).status_code for _ in range(2)] == [200, 409]
        assert c.get("/api/reviews").json() == [] and c.post("/api/extract", json={"text": "x"}).status_code == 422
        assert c.get("/").status_code == 200


def test_documents_fit_the_model():
    assert extract(GPT(d=32, layers=1, heads=2).eval(), [DOC["text"]])[0]["reasons"]
    with pytest.raises(ValueError):
        generate(GPT(d=32, layers=1, heads=2), ["x" * 300])
