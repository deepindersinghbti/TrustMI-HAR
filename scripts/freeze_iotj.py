"""IoTJ freeze (docs/plan_iotj_freeze_2026-12-04.md), steps F1 and F3. Imports freeze_manifest.py (not edited).

  python scripts/freeze_iotj.py check-v3   F1: every file of the journal v3 manifest (results/FROZEN_MANIFEST.sha256)
                                           must be byte-identical. Only exception: a LOG whose first N bytes
                                           (N = its frozen size) still have the frozen checksum, i.e. lines were only
                                           added at the end (scripts/on_boot.sh restarting finished queues). Listed by
                                           name; anything else -> exit 1.
  python scripts/freeze_iotj.py write      F3: results/FROZEN_MANIFEST_IOTJ.sha256, add-only: the journal patterns plus
                                           results/certificate/*.json; every v3 entry present with its frozen checksum
                                           (or a grown log, listed in the header). Runs check-v3 first.
Later: python scripts/freeze_manifest.py check --manifest results/FROZEN_MANIFEST_IOTJ.sha256
"""
import argparse, hashlib, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import freeze_manifest as FM

V3 = "results/FROZEN_MANIFEST.sha256"
OUT = "results/FROZEN_MANIFEST_IOTJ.sha256"
EXTRA = ("results/certificate/*.json",)


def sha_prefix(p, n, buf=1 << 22):
    h, left = hashlib.sha256(), n
    with open(p, "rb") as f:
        while left > 0:
            chunk = f.read(min(buf, left))
            if not chunk:
                break
            h.update(chunk)
            left -= len(chunk)
    return h.hexdigest()


def check_v3(root):
    ref = FM.read_manifest(root / V3)
    same, grown, bad, missing = 0, [], [], []
    for i, (rel, (h, n)) in enumerate(ref.items(), 1):
        p = root / rel
        if not p.is_file():
            missing.append(rel)
        elif p.stat().st_size == n and FM.sha(p) == h:
            same += 1
        elif rel.endswith(".log") and p.stat().st_size > n and sha_prefix(p, n) == h:
            grown.append((rel, n, p.stat().st_size))
        else:
            bad.append(rel)
        if i % 250 == 0:
            print(f"  checked {i}/{len(ref)}", flush=True)
    print(f"F1: {len(ref)} frozen journal-v3 files: {same} byte-identical, {len(grown)} logs only grew at the end, "
          f"{len(bad)} different, {len(missing)} missing")
    for rel, n, m in grown:
        print(f"  grew at the end only (frozen first {n} bytes intact, now {m} bytes): {rel}")
    for rel in bad:
        print(f"  DIFFERENT: {rel}")
    for rel in missing:
        print(f"  MISSING: {rel}")
    if bad or missing:
        print("F1 FAILED: a frozen file changed or disappeared: stop and paste this")
        sys.exit(1)
    print("F1 PASSED: nothing frozen has changed" + (" (apart from lines added at the end of the logs above)" if grown else ""))
    return ref, grown


def all_files(root):
    out = set(FM.files(root))
    for pat in EXTRA:
        out.update(p for p in root.glob(pat) if p.is_file())
    return sorted(out, key=lambda p: p.relative_to(root).as_posix())


def write(root):
    ref, grown = check_v3(root)
    grown_rel = {g[0] for g in grown}
    fs = all_files(root)
    rels = {p.relative_to(root).as_posix() for p in fs}
    lost = sorted(set(ref) - rels)
    if lost:
        sys.exit(f"F3: frozen v3 files not found by the patterns: {lost[:5]}...: stop and paste this")
    lines, total, new = [], 0, 0
    for i, p in enumerate(fs, 1):
        rel = p.relative_to(root).as_posix()
        n = p.stat().st_size
        h = FM.sha(p)
        if rel in ref and rel not in grown_rel and (h, n) != ref[rel]:
            sys.exit(f"F3: {rel} changed while hashing: stop and paste this")
        new += rel not in ref
        total += n
        lines.append(f"{h}  {n}  {rel}")
        if i % 250 == 0:
            print(f"  hashed {i}/{len(fs)}", flush=True)
    head = [f"# frozen IoTJ results: {len(fs)} files ({len(ref)} from journal v3, {new} new); patterns: "
            f"{', '.join(FM.PATTERNS + EXTRA)}"]
    head += [f"# journal-v3 log that only grew at the end after its freeze (first {n} bytes = frozen): {rel}"
             for rel, n, _ in grown]
    (root / OUT).write_text("\n".join(head + lines) + "\n")
    print(f"F3: wrote {OUT}: {len(fs)} files ({len(ref)} frozen in v3, {new} new), {total / 1e9:.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("check-v3", "write"))
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args()
    root = Path(a.root).resolve()
    if a.mode == "check-v3":
        check_v3(root)
    else:
        write(root)


if __name__ == "__main__":
    main()
