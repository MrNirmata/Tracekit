"""A hosted answer whose model name is not a fixed snapshot only suggests (issue 1177). Mocked answers, no API key."""
import contextlib
import io
import json
import os
import unittest

import test_approver as ta
from tracekit import doctor, reviewer
from tracekit.policy2 import compile as pc


def chat(model, fp="fp_1"):
    """An OpenAI chat answer that names `model`."""
    return {"choices": [{"message": {"content": json.dumps({"decision": "approve", "reason": "ok"})}}],
            "model": model, "system_fingerprint": fp}


def judge(model, fp="fp_1", asked="gpt-4o"):
    _, _, ai = reviewer.judge(lambda tenant, view, name: chat(model, fp), "", {"approval_id": "a"}, True,
                              (asked, asked))
    return ai["answers"]


class TestPinned(unittest.TestCase):
    def test_a_dated_suffix_and_a_gemini_number_are_pinned_and_the_rest_are_not(self):
        for name in ("gpt-4o-2024-08-06", "claude-sonnet-4-5-20250929", "gemini-1.5-pro-002",
                     "gemini-2.0-flash-001", "models/gemini-2.0-flash-001"):
            self.assertTrue(reviewer.pinned(name), name)
        for name in ("gpt-4o", "gpt-4o-latest", "claude-opus-5-5", "gemini-2.0-flash", "gemini-2.0-flash-latest",
                     "my-ft-v3", "gpt-4o-001", ""):
            self.assertFalse(reviewer.pinned(name), name)

    def test_a_mocked_answer_is_judged_by_the_model_it_names(self):
        """Ask for an alias. A snapshot in the answer decides; an echo, an unknown shape, is held. Ollama is not."""
        self.assertFalse(reviewer.hold_alias(judge("gpt-4o-2024-08-06")))
        self.assertFalse(reviewer.hold_alias(judge("claude-sonnet-4-5-20250929")))
        self.assertFalse(reviewer.hold_alias(judge("gemini-1.5-pro-002", asked="gemini-1.5-pro")))
        self.assertFalse(reviewer.hold_alias(judge("gemini-2.0-flash-001", asked="gemini-2.0-flash")))
        self.assertTrue(reviewer.hold_alias(judge("gpt-4o")))
        self.assertTrue(reviewer.hold_alias(judge("my-ft-v3", asked="my-ft-v3")))
        self.assertFalse(reviewer.hold_alias(judge("gpt-4o"), allow_alias=True))
        self.assertFalse(reviewer.hold_alias(judge("q", "ollama:sha256:" + "ab" * 32, asked="q")))

    def test_allow_alias_must_be_a_boolean(self):
        self.assertFalse([e for e in pc._lint(ta.laptop(allow_alias=True), "p") if "allow_alias" in e])
        self.assertTrue(any("allow_alias must be true or false" in e
                            for e in pc._lint(ta.laptop(allow_alias="yes"), "p")))


def yaml(case, text):
    d = case.dir if hasattr(case, "dir") else ta.ts.tmpdir(case)
    key = os.path.join(d, "k")
    with open(key, "w") as f:
        f.write("sk-test\n")
    os.chmod(key, 0o600)
    path = os.path.join(d, "reviewer.yaml")
    with open(path, "w") as f:
        f.write("signer: /s.sock\nurl: https://api.openai.com/v1/chat/completions\nkey_file: k\n" + text)
    return path


class TestAliasShown(unittest.TestCase):
    def test_doctor_and_status_warn_on_an_alias_and_say_when_the_opt_out_is_on(self):
        path = yaml(self, "model: gpt-4o\n")
        row = {r["id"]: r for r in doctor.reviewer_checks(path)}["D-REVIEWER-ALIAS"]
        self.assertEqual(row["status"], "warn")
        self.assertIn("only suggests", row["detail"])
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(reviewer.main(["status", "--config", path, "--signer", "/no/signer.sock"]), 2)
        self.assertIn("only suggests", out.getvalue())
        path = yaml(self, "model: gpt-4o\nallow_alias: true\n")
        row = {r["id"]: r for r in doctor.reviewer_checks(path)}["D-REVIEWER-ALIAS"]
        self.assertEqual(row["status"], "info")
        self.assertIn("allow_alias is on", row["detail"])
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(reviewer.main(["status", "--config", path, "--signer", "/no/signer.sock"]), 2)
        self.assertIn("allow_alias is on", out.getvalue())
        path = yaml(self, "model: gpt-4o-2024-08-06\n")
        row = {r["id"]: r for r in doctor.reviewer_checks(path)}["D-REVIEWER-ALIAS"]
        self.assertEqual((row["status"], "fixed snapshot" in row["detail"]), ("ok", True))


def answer(case, model, fp="fp_1"):
    """The reviewer's two yeses, the answer's model in the identity, as judge records a mocked chat answer."""
    case.precedent()
    aid, _ = case.ask()
    ident = f"{model} {fp}"
    ai = {"answers": [{"model": "gpt-4o", "decision": "approve", "identity": ident},
                      {"model": "gpt-4o", "decision": "approve", "identity": ident}]}
    return case.ai(aid, ai=ai)


class TestAliasDecides(ta.Case):
    def test_an_alias_the_answer_resolves_decides(self):
        self.assertTrue(reviewer.pinned("gpt-4o-2024-08-06"))
        self.assertEqual(answer(self, "gpt-4o-2024-08-06")["state"], "approved")

    def test_a_dated_snapshot_decides(self):
        self.assertTrue(reviewer.pinned("claude-sonnet-4-5-20250929"))
        self.assertEqual(answer(self, "claude-sonnet-4-5-20250929")["state"], "approved")

    def test_a_gemini_numbered_version_decides(self):
        self.assertTrue(reviewer.pinned("gemini-2.0-flash-001"))
        self.assertEqual(answer(self, "gemini-2.0-flash-001")["state"], "approved")

    def test_an_echoed_alias_only_suggests(self):
        out = answer(self, "gpt-4o")
        self.assertEqual((out["state"], out.get("suggested")), ("requested", True))
        self.assertEqual(self.s.log.agent["demoted"], {})

    def test_an_unknown_shape_only_suggests(self):
        self.assertFalse(reviewer.pinned("my-ft-v3"))
        out = answer(self, "my-ft-v3")
        self.assertEqual((out["state"], out.get("suggested")), ("requested", True))

    def test_an_ollama_digest_still_decides(self):
        self.assertFalse(reviewer.hold_alias([{"identity": "q ollama:sha256:" + "ab" * 32}]))
        self.assertEqual(answer(self, "q", "ollama:sha256:" + "ab" * 32)["state"], "approved")


class TestAllowAlias(ta.Case):
    policy = {"allow_alias": True}

    def test_the_opt_out_decides_and_doctor_and_status_say_it_is_on(self):
        self.assertEqual(answer(self, "gpt-4o")["state"], "approved")
        path = yaml(self, "model: gpt-4o\nallow_alias: true\n")
        row = {r["id"]: r for r in doctor.reviewer_checks(path)}["D-REVIEWER-ALIAS"]
        self.assertEqual(row["status"], "info")
        self.assertIn("allow_alias is on", row["detail"])
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(reviewer.main(["status", "--config", path, "--signer", "/no/signer.sock"]), 2)
        self.assertIn("allow_alias is on", out.getvalue())
