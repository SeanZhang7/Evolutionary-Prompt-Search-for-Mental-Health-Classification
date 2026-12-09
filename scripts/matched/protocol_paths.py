"""Recognize the source-only relocation when resuming a frozen matched search."""

from pathlib import PurePosixPath

from .search import key

# SHA-256 of the nine {filename: source_sha256} entries before and after the move.
# Any other code revision must use its own protocol and cache.
LEGACY_SOURCES = "f2c6050bf2905e0de4657789a7f4d3e3bab02cb1643f7fb73a9731e17d63e217"
RELOCATED_SOURCES = "c98fff20bd6f9225c468d1dd22b2d50c334b77a4741bab9d25e96e28e847c756"


def checkpoint_source_hashes(current, frozen):
    if "experiment/matched_search.py" not in frozen:
        return current

    old = {path: sha for path, sha in frozen.items() if path.startswith("experiment/")}
    moved = {path: sha for path, sha in current.items()
             if path == "scripts/matched_search.py" or path.startswith("scripts/matched/")}

    def fingerprint(files):
        return key({PurePosixPath(path).name: sha for path, sha in files.items()})

    if fingerprint(old) != LEGACY_SOURCES or fingerprint(moved) != RELOCATED_SOURCES:
        raise ValueError("Frozen matched-search sources differ from the verified relocation")
    # Preserve the original protocol hash used by every checkpoint and cached request.
    return {**{path: sha for path, sha in current.items() if path not in moved}, **old}
