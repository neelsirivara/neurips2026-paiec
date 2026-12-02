"""A4 side check: does the measurement database's current head differ from our revision, and does it add benchmark
directories?  Metadata only (huggingface_hub dataset_info and a non-recursive listing of the repository root at both
revisions); nothing is downloaded.

    python -I head_check.py  ->  experiments/results/review1201/head_check.json
"""
import json
import time
from pathlib import Path

from huggingface_hub import HfApi

REPO = "aims-foundations/measurement-db"
OURS = "54074453da7b9911be0f48e4c560be547bc84d21"
OUT = Path(__file__).resolve().parents[2] / "results" / "review1201"


def folders(api, rev):
    return sorted(e.path for e in api.list_repo_tree(REPO, repo_type="dataset", recursive=False, revision=rev)
                  if type(e).__name__ == "RepoFolder")


def main():
    api = HfApi()
    head = api.dataset_info(REPO)
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ours": OURS, "head": head.sha,
           "head_last_modified": str(getattr(head, "last_modified", "")), "same": head.sha == OURS}
    if not res["same"]:
        a, b = folders(api, OURS), folders(api, head.sha)
        res.update({"n_dirs_ours": len(a), "n_dirs_head": len(b), "new_dirs": sorted(set(b) - set(a)),
                    "removed_dirs": sorted(set(a) - set(b))})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "head_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
