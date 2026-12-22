import json

import live_eval
from test_backends import server, url  # noqa: F401  (fake OpenAI-compatible server)


def test_live_eval_saves_provenance_and_row(server, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")
    live_eval.main(["--model", "llama3.1:8b", "--base-url", url(server) + "/v1", "--out-dir", str(tmp_path)])
    res = json.loads((tmp_path / "live_llama3.1-8b.json").read_text(encoding="utf-8"))
    assert res["summary"]["model"] == "llama3.1:8b"
    assert len(res["rows"]) == 20 and len(res["rows"][0]["samples"]) == 5
    assert "ROW: | llama3.1:8b | N=5, tau=0.6 |" in (tmp_path / "live_llama3.1-8b.txt").read_text(encoding="utf-8")
    assert len(server.requests) == 1 + 20 * 6
    assert all("must-not-be-sent" not in str(h) for _, h, _ in server.requests)
