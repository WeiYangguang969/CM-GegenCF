"""Explicitly fetch or offline-check optional, commit-pinned reference files.

Nothing is downloaded by import, and no downloaded source is executed here.
Destinations are generated/ignored paths, not redistributable source bundles.
See THIRD_PARTY.md for provenance and licensing scope.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
MEMGF_COMMIT = "ef70fc4826543f84d6ca5ba2a8e8c5f0becd626e"
CHEBYCF_COMMIT = "6961667fa45132dfe396df8be45fa49021037a03"
SOURCES = {
    "memgf": {
        "repository": "https://github.com/jindeok/Mem-GF",
        "commit": MEMGF_COMMIT,
        "destination": "results/verification_20261123/sources",
        "raw_root": f"https://raw.githubusercontent.com/jindeok/Mem-GF/{MEMGF_COMMIT}/",
        "files": {
            "official_models.py": ("models.py", "8e8c2826d3204d7272fd6d9636e67c98ee281b865c6226d436f6004658a8ded9"),
            "official_utils.py": ("utils.py", "983aadbb06702d5b44d3026115fe6c6ae7b4b8632be77ac73fd873ac1002cb72"),
            "official_main.py": ("main.py", "1840cf2a3b460b0c5bddf189e25ce51abf3f0dccca9aaba79ae1e6b358870a2e"),
            "official_README.md": ("README.md", "b43f319d49ad146f8d7be5a6d3f7d0f727ce03ab34dfbfb9e785d5e273c01790"),
        },
    },
    "chebycf": {
        "repository": "https://github.com/chanwoo0806/ChebyCF",
        "commit": CHEBYCF_COMMIT,
        "destination": "results/redesign_20261124/sources/chebycf",
        "raw_root": f"https://raw.githubusercontent.com/chanwoo0806/ChebyCF/{CHEBYCF_COMMIT}/",
        "files": {
            "README.md": ("README.md", "dd64e25325e4b61cb2086f5007032ca2095196f92594e4d448f41895c40c4968"),
            "src/model.py": ("src/model.py", "acd39781b0ccaa7a3ac8b764c2800ec1cc1efe5054b4a73fff662801f2dcfa9f"),
            "src/module.py": ("src/module.py", "e95e440df7ed22f528aa4ff71be9c722bd730a10c92f1adabb136acff5ad32b1"),
            "src/initializer.py": ("src/initializer.py", "c1338cb12b4d3432f489a8b80da6431a61a6710c93a9c5a6f3e9dcfbb654b6aa"),
            "src/dataloader.py": ("src/dataloader.py", "373a53180b60b9ffac0b63aa725cc4b571c4e1d29bf193b4b1828be99c077327"),
            "config/default.yml": ("config/default.yml", "bf4151e1ba54d4629910f518de646715beb00ddcf54e1f8c6ba512c4faa2207a"),
            "config/chebycf_amazon-book.yml": ("config/chebycf_amazon-book.yml", "9b2e550b6fa021ff123fb262bb64ed2f6be32ebfd26de59c0dccb946169d0f74"),
            "config/chebycf_gowalla.yml": ("config/chebycf_gowalla.yml", "8bc099d7691af7ed0305cfe743ae5293e445a3c11eb09ab567e322c933636766"),
            "config/chebycf_last-fm.yml": ("config/chebycf_last-fm.yml", "5653ea669b263efe594f52d0aecec186f23935e85ad524add4b1e27d0deb42bb"),
        },
    },
}


NAIVE_BAYES_MANIFEST = {
    "repo": "noah-daniels/naive_bayes_recsys",
    "sha": "fc10bbc5c90b4db1a5a4744138a9d40a38b60f78",
    "commit_date": "2026-11-13T03:51:56Z",
    "files": {
        "README.md": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/README.md",
            "sha256": "9011f6fca268617fb9edeb74b19c628a2a26e3e57a486437a406e3e32d1c38dc",
            "bytes": 1871
        },
        "pyproject.toml": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/pyproject.toml",
            "sha256": "8be3e2e96dc1da02b6583f911c87f798f25759bc2c0b82072568d40ea232cb8f",
            "bytes": 519
        },
        "scripts/run_ablation.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/scripts/run_ablation.py",
            "sha256": "651f1d9e5c14b1dca00c40dbe8ac17bd19d7d6e0a39e01af47f166e8ede6d733",
            "bytes": 5488
        },
        "scripts/run_final.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/scripts/run_final.py",
            "sha256": "21afa25d2a9788717040ec3ea6cb18b87e70ba4db0dd327e07133b1b98988617",
            "bytes": 2445
        },
        "scripts/run_pruning.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/scripts/run_pruning.py",
            "sha256": "2447c4fcb040963a3012dd1ecd0e991a91f92cb1c8306a1d4ad270c150645217",
            "bytes": 2222
        },
        "src/naive_bayes/__init__.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/src/naive_bayes/__init__.py",
            "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "bytes": 0
        },
        "src/naive_bayes/algorithms/base.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/src/naive_bayes/algorithms/base.py",
            "sha256": "0af0193ad079cd5fc1e144700d562a116e31ef798415239c8504f4743ef75d8e",
            "bytes": 720
        },
        "src/naive_bayes/algorithms/bernoulli.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/src/naive_bayes/algorithms/bernoulli.py",
            "sha256": "0fbfeef2852e87209ed31e39449e2a83ccb08c58c5efc3cf6393cd9ded3fe65d",
            "bytes": 7938
        },
        "src/naive_bayes/algorithms/ease.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/src/naive_bayes/algorithms/ease.py",
            "sha256": "d5f43cfd257334c8787a8df16820bbc3b06e93ffdd48cdea6a47527008ab97d0",
            "bytes": 678
        },
        "src/naive_bayes/algorithms/knn.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/src/naive_bayes/algorithms/knn.py",
            "sha256": "4943e9e2d56f71685f5f5637f6aba4f79a26d370f8fa6d3b5068857669ca1ce5",
            "bytes": 3192
        },
        "src/naive_bayes/algorithms/multinomial.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/src/naive_bayes/algorithms/multinomial.py",
            "sha256": "c219943dec23cf2bc122e84ee9bf39e9e931c341e09109d33eb9c586f8381fe4",
            "bytes": 6364
        },
        "src/naive_bayes/algorithms/popularity.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/src/naive_bayes/algorithms/popularity.py",
            "sha256": "627cc3f401bb9937e8e274384c716c737f849af2e3c42ff5fc846a809997b9b8",
            "bytes": 2297
        },
        "src/naive_bayes/datasets/__init__.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/src/naive_bayes/datasets/__init__.py",
            "sha256": "f83cb24c94b8127cd7ad6a21d9ac1ad86b9704d8b186241e878c0fd44ca1a365",
            "bytes": 111
        },
        "src/naive_bayes/datasets/amazon.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/src/naive_bayes/datasets/amazon.py",
            "sha256": "3923d4e196bd15ca0858430962fd15b2b20f7b3ab85712ff12a34e9543709e0c",
            "bytes": 3026
        },
        "src/naive_bayes/datasets/mind.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/src/naive_bayes/datasets/mind.py",
            "sha256": "dcbf2fadc03384c6b2266ba04fd756a981c0b23b43595ea65e5dead243721145",
            "bytes": 4788
        },
        "src/naive_bayes/datasets/movielens.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/src/naive_bayes/datasets/movielens.py",
            "sha256": "0777985bb44c9a988422f907b297c1a320ccad38ab8a0a199c12fd216f97b42f",
            "bytes": 3573
        },
        "src/naive_bayes/datasets/utils.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/src/naive_bayes/datasets/utils.py",
            "sha256": "aa1654b05198eea8cc94f93461b5ef47c18678aef5738cff7337964fa4d3caf0",
            "bytes": 3069
        },
        "src/naive_bayes/pipeline.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/src/naive_bayes/pipeline.py",
            "sha256": "b49136182eb979d32df5d9b40dc1f125c933fd79e2aa1366ca5e2c42d803ad20",
            "bytes": 11340
        },
        "src/naive_bayes/results.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/src/naive_bayes/results.py",
            "sha256": "bd2216adf11614f1d52410d66472957e9dfa8eb094d15a91b6e586ae26281f86",
            "bytes": 4830
        },
        "src/naive_bayes/utils.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/src/naive_bayes/utils.py",
            "sha256": "16a15b7debb9d69e001287ba8c520ca8fd5a4645b5a27a16925f15fdc77a4f8f",
            "bytes": 3938
        },
        "tests/test_bernoulli.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/tests/test_bernoulli.py",
            "sha256": "7db934f328d789ad37f3d1c94159af4c1e86b6e5916e8ea461c7bddf945eb197",
            "bytes": 11627
        },
        "tests/test_multinomial.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/tests/test_multinomial.py",
            "sha256": "713ee6f64523ff104de437d35241d54e4d1b7047aa8d48236e78bbe228aca6f9",
            "bytes": 5262
        },
        "tests/test_popularity.py": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/tests/test_popularity.py",
            "sha256": "25fdf854f61c8f198be733600398ae4576b44f8c872d70a980edb242dd7b95be",
            "bytes": 1350
        },
        "results/amazon_books_final.csv": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/results/amazon_books_final.csv",
            "sha256": "718ba7a1d22ce54d1aaf70c15a8abfc3a7b1900117f4c67b16f840de57808782",
            "bytes": 12762,
            "git_blob_sha1": "b664dbb850d45796f7ef60d813765322ccadbc02"
        },
        "results/mind_final.csv": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/results/mind_final.csv",
            "sha256": "31d2ced54e8117ee857f25be044e3d01950d9acc73ef2132ae6fccf791a40150",
            "bytes": 12800,
            "git_blob_sha1": "094ae4e347c4777e43c81bddc5d9d2a0b3253056"
        },
        "results/ml25m_final.csv": {
            "url": "https://raw.githubusercontent.com/noah-daniels/naive_bayes_recsys/fc10bbc5c90b4db1a5a4744138a9d40a38b60f78/results/ml25m_final.csv",
            "sha256": "f6221e619606c79a68e679cd86e88b3de063fdaf1ae3cc6d8359acef86be6736",
            "bytes": 12578,
            "git_blob_sha1": "cc60fc4553b78d0e1fabacaecadeb5dc8fac1421"
        }
    }
}

SOURCES["naive-bayes"] = {
    "repository": "https://github.com/" + NAIVE_BAYES_MANIFEST["repo"],
    "commit": NAIVE_BAYES_MANIFEST["sha"],
    "destination": "results/extension_20261124/sources/naive_bayes",
    "raw_root": "https://raw.githubusercontent.com/" + NAIVE_BAYES_MANIFEST["repo"] + "/" + NAIVE_BAYES_MANIFEST["sha"] + "/",
    "files": {relative: (relative, entry["sha256"]) for relative, entry in NAIVE_BAYES_MANIFEST["files"].items()},
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def destination_path(relative: str) -> Path:
    destination = (ROOT / relative).resolve()
    if not destination.is_relative_to(ROOT.resolve()):
        raise ValueError("Reference destination resolves outside this repository")
    return destination


def verify_or_fetch(path: Path, url: str, expected: str, fetch: bool) -> str:
    if path.exists():
        if not path.is_file() or digest(path.read_bytes()) != expected:
            raise ValueError(f"Existing reference differs; refusing to overwrite: {path.relative_to(ROOT)}")
        return "verified_existing"
    if not fetch:
        raise FileNotFoundError(f"Missing reference: {path.relative_to(ROOT)}; run the explicit --fetch command")
    request = urllib.request.Request(url, headers={"User-Agent": "CM-GegenCF-reference-source-fetcher"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read(10 * 1024 * 1024 + 1)
    if len(payload) > 10 * 1024 * 1024:
        raise ValueError("Reference unexpectedly exceeds the source-file size limit")
    if digest(payload) != expected:
        raise ValueError(f"Downloaded source failed SHA-256 verification: {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects an existing file if another process wrote it.
    with path.open("xb") as target:
        target.write(payload)
    return "downloaded_and_verified"


def provenance(name: str, record: dict) -> tuple[str, dict]:
    if name == "naive-bayes":
        return "source_manifest.json", NAIVE_BAYES_MANIFEST
    if name == "memgf":
        return "memgf_commit.json", {
            "sha": record["commit"],
            "repository": record["repository"],
            "html_url": record["repository"] + "/commit/" + record["commit"],
            "record_kind": "generated_pin_record_not_historical_commit_api_response",
            "files": {local: {"sha256": expected, "url": record["raw_root"] + remote}
                      for local, (remote, expected) in record["files"].items()},
        }
    return "manifest.json", {
        "repository": record["repository"],
        "commit": record["commit"],
        "tree_git_oid": "864863bcf7ea6e8dbe7a8e211952fcdabb3ffdf6",
        "files": {local: {"sha256": expected, "url": record["raw_root"] + remote}
                  for local, (remote, expected) in record["files"].items()},
    }


def check_metadata(name: str, path: Path, wanted: dict, fetch: bool) -> None:
    if not path.exists():
        if not fetch:
            raise FileNotFoundError(f"Missing reference metadata: {path.relative_to(ROOT)}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as target:
            json.dump(wanted, target, indent=2)
            target.write("\n")
        return
    actual = json.loads(path.read_text(encoding="utf-8-sig"))
    if name == "memgf":
        # A historical full API record is also accepted; it must name the pin.
        valid = actual.get("sha") == wanted["sha"]
    elif name == "naive-bayes":
        valid = (actual.get("repo") == wanted["repo"] and actual.get("sha") == wanted["sha"]
                 and actual.get("files") == wanted["files"])
    else:
        valid = actual.get("commit") == wanted["commit"] and actual.get("files") == wanted["files"]
    if not valid:
        raise ValueError(f"Existing reference metadata differs: {path.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=(*SOURCES, "all"))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--fetch", action="store_true", help="explicitly download missing source files; never execute them")
    action.add_argument("--check", action="store_true", help="offline check only; no downloads or writes")
    args = parser.parse_args()
    chosen = tuple(SOURCES) if args.source == "all" else (args.source,)
    reports = []
    for name in chosen:
        record = SOURCES[name]
        files = []
        for local, (remote, expected) in record["files"].items():
            path = destination_path(record["destination"] + "/" + local)
            status = verify_or_fetch(path, record["raw_root"] + remote, expected, args.fetch)
            files.append({"path": path.relative_to(ROOT).as_posix(), "sha256": expected, "status": status})
        filename, metadata = provenance(name, record)
        check_metadata(name, destination_path(record["destination"] + "/" + filename), metadata, args.fetch)
        reports.append({"source": name, "commit": record["commit"], "files": files})
    print(json.dumps({"action": "fetch" if args.fetch else "offline_check", "sources": reports}, indent=2))


if __name__ == "__main__":
    main()
