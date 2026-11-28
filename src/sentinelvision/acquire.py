"""Download and preserve the assigned Kaggle archive."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import ZipFile

SLUG = "kaustubhdikshit/neu-surface-defect-database"
SOURCE = f"https://www.kaggle.com/datasets/{SLUG}"
API = "https://www.kaggle.com/api/v1/datasets"
VERSION = 1
ARCHIVE = "neu-surface-defect-database-v1.zip"
ARCHIVE_SHA256 = "2ccaff85d88567c52708c2f9dc4dec10cff8650749df2984f03b38716998460f"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire(root: Path, local_archive: Path | None = None, metadata: Path | None = None) -> None:
    """Stage the archive and safely extract all original members."""
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as directory:
        stage = Path(directory)
        archive = stage / ARCHIVE
        if local_archive is None:
            with urlopen(f"{API}/download/{SLUG}?datasetVersionNumber={VERSION}", timeout=60) as response:
                with archive.open("wb") as target:
                    copyfileobj(response, target)
        else:
            with local_archive.open("rb") as source, archive.open("wb") as target:
                copyfileobj(source, target)
        archive_digest = sha256(archive)
        if archive_digest != ARCHIVE_SHA256:
            raise ValueError("Archive SHA-256 does not match the verified Kaggle version 1 download.")
        if metadata is None:
            with urlopen(f"{API}/view/{SLUG}", timeout=30) as response:
                listing = json.load(response)
        else:
            listing = json.loads(metadata.read_text())
        if listing.get("ref") != SLUG or not any(
            release["versionNumber"] == VERSION for release in listing.get("versions", [])
        ):
            raise ValueError("Kaggle metadata does not identify the assigned release.")

        originals = stage / "original"
        with ZipFile(archive) as zipped:
            seen = set()
            for member in zipped.infolist():
                path = PurePosixPath(member.filename)
                if path.is_absolute() or ".." in path.parts or path in seen:
                    raise ValueError(f"Unsafe or repeated ZIP member {member.filename!r}")
                seen.add(path)
                destination = originals.joinpath(*path.parts)
                if member.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(member) as source, destination.open("xb") as target:
                    copyfileobj(source, target)

        provenance = {
            "source": SOURCE, "ref": SLUG, "dataset_id": listing["id"],
            "version": VERSION, "uploader": listing["ownerName"],
            "release_date": next(release["creationDate"] for release in listing["versions"]
                                 if release["versionNumber"] == VERSION),
            "license": listing["licenseName"], "archive": ARCHIVE,
            "archive_bytes": archive.stat().st_size, "archive_sha256": archive_digest,
            "file_sha256": {
                path.relative_to(originals).as_posix(): sha256(path)
                for path in sorted(originals.rglob("*")) if path.is_file()
            },
        }
        (stage / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        if any((root / name).exists() for name in (ARCHIVE, "original", "provenance.json")):
            raise FileExistsError("The destination already contains an acquisition.")
        for name in (ARCHIVE, "original", "provenance.json"):
            (stage / name).rename(root / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/neu"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    try:
        acquire(args.root, args.archive, args.metadata)
    except HTTPError as error:
        if error.code in (401, 403):
            parser.exit(1, "Kaggle denied access. Sign in on the dataset page, download version 1 "
                        "and rerun with --archive /path/to/download.zip.\n")
        raise


if __name__ == "__main__":
    main()
