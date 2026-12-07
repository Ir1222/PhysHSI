"""Archive a validated full run without copying checkpoints or uncompressed CSVs.

Usage: python archive_results.py PATH_TO_EVALUATION_RUN
Archives use relative seed_N paths and can be extracted in fixed/ or mixed/.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile


def normalize_generated_text(path):
    """Keep generated CSV/SVG diffs clean without changing data or raw archives."""
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")


def archive(source, target, names):
    with tarfile.open(target, "w:gz", compresslevel=6) as stream:
        for name in sorted(names):
            stream.add(source / name, arcname=str(name), recursive=False)
    print(target.name, round(target.stat().st_size / 1024 ** 2, 2), "MiB", flush=True)


def main(source, modes):
    destination = Path(__file__).resolve().parent
    for mode in modes:
        origin, output = source / mode, destination / mode
        manifest = json.loads((origin / "manifest.json").read_text())
        validation = json.loads((origin / "raw_validation.json").read_text())
        assert validation["status"] == "passed"
        assert validation["trials"] == len(manifest["cases"]) * len(manifest["seeds"])
        output.mkdir(exist_ok=True)
        for path in origin.iterdir():
            if path.is_file() and path.suffix in (".json", ".csv"):
                shutil.copy2(path, output / path.name)
                if path.suffix == ".csv":
                    normalize_generated_text(output / path.name)
        shutil.copytree(origin / "figures", output / "figures", dirs_exist_ok=True)
        for path in (output / "figures").rglob("*.svg"):
            normalize_generated_text(path)
        metadata = []
        for seed in manifest["seeds"]:
            prefix = Path("seed_" + str(seed))
            metadata += [p.relative_to(origin) for p in (origin / prefix).iterdir()
                         if p.name in ("complete.json", "progress.json", "environment.json", "simulation.log")]
            groups = ([(h, [c for c in manifest["cases"] if c["height"] == h])
                       for h in sorted({c["height"] for c in manifest["cases"]})]
                      if mode == "fixed" else [(None, manifest["cases"])])
            for index, (_, cases) in enumerate(groups):
                names = [prefix / (c["name"] + suffix) for c in cases
                         for suffix in (".csv", ".metadata.json", ".summary.json")]
                archive(origin, output / ("raw_seed{}_group{}.tar.gz".format(seed, index)), names)
        archive(origin, output / "seed_metadata.tar.gz", metadata)
    sources = []
    root = destination.parents[2]
    for base in (root / "legged_gym/legged_gym", root / "rsl_rl/rsl_rl"):
        for path in sorted(base.rglob("*.py")):
            sources.append(dict(path=str(path.relative_to(root)), size=path.stat().st_size,
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (destination / "source_files.json").write_text(json.dumps(sources, indent=2) + "\n")
    archives = []
    for path in sorted(destination.rglob("*.tar.gz")):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        archives.append(dict(path=str(path.relative_to(destination)), size=path.stat().st_size,
                             sha256=digest.hexdigest()))
    (destination / "raw_archives.json").write_text(json.dumps(archives, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--modes", nargs="+", choices=("fixed", "mixed"), default=["fixed", "mixed"])
    args = parser.parse_args()
    main(args.source.resolve(), args.modes)
