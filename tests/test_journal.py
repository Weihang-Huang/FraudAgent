"""Journal durability and resume tests (offline, mock backend)."""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _run(args, cwd=ROOT):
    return subprocess.run([sys.executable, "-m", "fraudagent.run_experiment"] + args,
                          cwd=cwd, capture_output=True, text=True)


def test_journal_repairs_torn_line_and_roundtrips():
    from fraudagent.journal import Journal, load_records

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "predictions.jsonl")
        good = {"key": "a", "row": 1, "p": 0.1, "label": 0, "amt": 10.0,
                "tools": {"final": None, "verifier": {"accepted": False}},
                "notools": {"final": None, "verifier": {"accepted": False}}}
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(good) + "\n")
            fh.write('{"key": "torn", "row": 2')          # hard kill mid-write
        j = Journal(path)                                  # must repair the tail
        j.append({**good, "key": "b"})
        j.close()
        recs = load_records(path)
        assert [r["key"] for r in recs] == ["a", "b"]
        assert len(j) == 2


def test_resume_matches_uninterrupted_run():
    with tempfile.TemporaryDirectory() as d:
        data = os.path.join(d, "data")
        subprocess.check_call([sys.executable, os.path.join(ROOT, "scripts", "make_synthetic.py"), data],
                              stdout=subprocess.DEVNULL)
        resumed = os.path.join(d, "resumed")
        single = os.path.join(d, "single")

        # first launch stops gracefully after 3 new cases
        r1 = _run(["--data-dir", data, "--out", resumed, "--backend", "mock",
                   "--max-new-cases", "3", "--bootstrap-reps", "20"])
        assert r1.returncode == 0, r1.stderr
        assert os.path.exists(os.path.join(resumed, "predictions.jsonl"))
        assert not os.path.exists(os.path.join(resumed, "results.json"))
        n_first = sum(1 for _ in open(os.path.join(resumed, "predictions.jsonl"), encoding="utf-8"))
        assert n_first == 3

        # second launch resumes and completes
        r2 = _run(["--data-dir", data, "--out", resumed, "--backend", "mock",
                   "--bootstrap-reps", "20"])
        assert r2.returncode == 0, r2.stderr
        assert os.path.exists(os.path.join(resumed, "results.json"))

        # uninterrupted reference run
        r3 = _run(["--data-dir", data, "--out", single, "--backend", "mock",
                   "--bootstrap-reps", "20"])
        assert r3.returncode == 0, r3.stderr

        a = json.load(open(os.path.join(resumed, "results.json")))
        b = json.load(open(os.path.join(single, "results.json")))
        band = b["band"]["n_cases"]
        journal_lines = sum(1 for _ in open(os.path.join(resumed, "predictions.jsonl"), encoding="utf-8"))
        traces_lines = sum(1 for _ in open(os.path.join(resumed, "traces.jsonl"), encoding="utf-8"))
        assert journal_lines == band
        assert traces_lines == band
        for name in a["systems"]:
            for metric in ("precision", "recall", "f1", "cost"):
                assert abs(a["systems"][name][metric] - b["systems"][name][metric]) < 1e-9, (name, metric)
        assert a["agent_diagnostics"] == b["agent_diagnostics"]
