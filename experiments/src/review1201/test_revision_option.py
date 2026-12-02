"""A3 offline test of the --revision option of fit_prior_from_measurement_db.py (no network, no download).

    python -I test_revision_option.py  ->  experiments/results/review1201/revision_option_test.json
"""
import json
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SRC = HERE.parent
sys.path.insert(0, str(SRC))
import fit_prior_from_measurement_db as fp  # noqa: E402

OUT = HERE.parents[1] / "results" / "review1201"
checks = []


def check(name, ok):
    checks.append({"check": name, "ok": bool(ok)})


check("default revision is the report's", fp.resolve_revision(None) == "54074453da7b9911be0f48e4c560be547bc84d21")
check("'head' selects the current head", fp.resolve_revision("head") is None)
check("a short hash is accepted", fp.resolve_revision("54074453da") == "54074453da")
try:
    fp.resolve_revision("not a hash")
    check("a malformed revision is rejected", False)
except SystemExit:
    check("a malformed revision is rejected", True)


class FakeEntry:
    def __init__(self, path, size=0):
        self.path, self.size = path, size


class RepoFolder(FakeEntry):
    pass


class RepoFile(FakeEntry):
    pass


class FakeApi:
    def __init__(self):
        self.calls = []

    def dataset_info(self, repo, revision=None):
        self.calls.append(("dataset_info", revision))
        return types.SimpleNamespace(sha=revision or "f" * 40)

    def list_repo_tree(self, repo, path_in_repo=None, repo_type=None, recursive=False, revision=None):
        self.calls.append(("list_repo_tree", revision))
        if path_in_repo is None:
            return [RepoFolder("benchA")]
        return [RepoFile(f"{path_in_repo}/benchmarks.parquet", 10)]


api = FakeApi()
rev, tables = fp.list_tables(api, fp.resolve_revision(None))
check("list_tables pins every listing call to the requested revision",
      rev == fp.DEFAULT_REVISION and all(r == fp.DEFAULT_REVISION for _, r in api.calls) and "benchA" in tables)
api2 = FakeApi()
rev2, _ = fp.list_tables(api2, None)
check("with 'head' the listing uses the head and records its sha", rev2 == "f" * 40 and api2.calls[0] == ("dataset_info", None))

# download refuses a plan made for another revision (checked before any file is fetched)
tmp = OUT / "_revtest_payload"
tmp.mkdir(parents=True, exist_ok=True)
(tmp / "plan.json").write_text(json.dumps({"within_cap": True, "revision": "a" * 40, "tables_to_download": [],
                                           "sizes": {}, "eligible_dirs": []}), encoding="utf-8")
try:
    fp.cmd_download(types.SimpleNamespace(payload=str(tmp), revision=None, workers=1))
    check("download refuses a plan for a different revision", False)
except SystemExit as e:
    check("download refuses a plan for a different revision", "re-run plan" in str(e))
check("nothing was created besides plan.json before the refusal", sorted(p.name for p in tmp.iterdir()) == ["plan.json"])
(tmp / "plan.json").unlink()
tmp.rmdir()

# the parser accepts --revision for plan and download
import argparse  # noqa: E402
src = (SRC / "fit_prior_from_measurement_db.py").read_text(encoding="utf-8")
check("the argument parser defines --revision", 'ap.add_argument("--revision"' in src)

res = {"checks": checks, "all_ok": all(c["ok"] for c in checks)}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "revision_option_test.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
sys.exit(0 if res["all_ok"] else 1)
