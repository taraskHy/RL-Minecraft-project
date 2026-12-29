"""Build a 3D viewer for 45 offline prismarine-physics recordings.

    python scripts/make_showcase_replays.py OUT.html [--ref REF | --dir DIR]

Use the pinned export when available. A single-branch checkout can instead
rebuild from the verified recordings embedded in results/showcase_replays.html.
Use --ref or --dir to check a specific export against its manifest.
The post-training demos feature g995-adv (iteration 99) and g995-ice (449).
The page embeds the recordings and loads three.js from a CDN.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "results" / "showcase_replays.html"
RECORDINGS_SHA256 = "84be73e779930d2742e0dae292385d58bb701214d7b1593b0513d1542dbdf7f3"
TEMPLATE = ROOT / "scripts" / "showcase_replays_template.html"
EXPORT_COMMIT = "6994797fa6d6f71e41172867e388ff00af940d96"
FOLDER = "exports/advanced-ice-replays/"
SHARED = ["schema", "tick_hz", "measurement", "purpose", "selection", "coordinates", "frame_columns", "timing",
          "action_columns", "yaw_steps_degrees"]  # must be the same in both files


def git(*args) -> bytes:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True).stdout


def bundled_recordings():
    if not VIEWER.exists():
        raise SystemExit("missing results/showcase_replays.html, supply an export with --ref or --dir")
    page = VIEWER.read_text(encoding="utf-8")
    marker = '<script type="application/json" id="replay-data">'
    data = page.partition(marker)[2].partition("</script>")[0]
    if hashlib.sha256(data.encode()).hexdigest() != RECORDINGS_SHA256:
        raise SystemExit("the bundled recordings have changed, supply an export with --ref or --dir")
    return json.loads(data)


def load_recordings(folder, ref):
    if folder:
        read = lambda name: (folder / name).read_bytes()  # noqa: E731
        commit = "unknown (read from a folder)"
    else:
        if ref is None:
            try:
                git("cat-file", "-e", EXPORT_COMMIT + "^{commit}")
            except (FileNotFoundError, subprocess.CalledProcessError):
                return bundled_recordings()
            ref = EXPORT_COMMIT
        read = lambda name: git("show", f"{ref}:{FOLDER}{name}")  # noqa: E731
        commit = git("log", "-1", "--format=%H", ref, "--",
                     FOLDER + "advanced.json", FOLDER + "ice.json").decode().strip()
    raw = {name: read(name) for name in ("advanced.json", "ice.json", "manifest.json", "verification.json")}
    manifest = json.loads(raw["manifest.json"])
    files = {}
    for name in ("advanced.json", "ice.json", "verification.json"):
        files[name] = hashlib.sha256(raw[name]).hexdigest()
        if files[name] != manifest["files"][name]["sha256"]:
            raise SystemExit(f"{name} does not match the export's manifest")
    adv, ice = json.loads(raw["advanced.json"]), json.loads(raw["ice.json"])
    for k in SHARED:
        assert adv[k] == ice[k], f"advanced.json and ice.json differ in {k}"
    payload = {k: v for k, v in adv.items() if k not in ("runs", "episodes")}
    payload.update({"data_folder": FOLDER, "data_commit": commit, "files": files,
                    "verification": json.loads(raw["verification.json"]),
                    "runs": adv["runs"] + ice["runs"], "episodes": adv["episodes"] + ice["episodes"]})
    eps = payload["episodes"]
    assert len({e["id"] for e in eps}) == len(eps) == manifest["episodes"], "episodes missing or repeated"
    assert sum(len(e["frames"]) for e in eps) == manifest["frames"]
    for e in eps:
        assert len(e["frames"]) == len(e["actions"]) + 1 == e["ticks"] + 1, e["id"]
        assert len(e["course"]["specs"]) == len(e["course"]["platforms"]) - 1, e["id"]
    return payload


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--ref", help="git ref holding the export folder")
    source.add_argument("--dir", type=Path, help="a copy of exports/advanced-ice-replays/ instead of --ref")
    a = ap.parse_args()
    try:
        payload = load_recordings(a.dir, a.ref)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Cannot read the requested export. Check --ref or --dir. {exc}") from None
    eps, commit = payload["episodes"], payload["data_commit"]
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    assert "</" not in data and "<!--" not in data  # safe inside the page's <script> element
    template = TEMPLATE.read_text(encoding="utf-8")
    assert template.count("__REPLAY_DATA__") == 1
    a.out.write_text(template.replace("__REPLAY_DATA__", data), encoding="utf-8")
    print(json.dumps({"out": str(a.out), "bytes": a.out.stat().st_size, "episodes": len(eps), "data_commit": commit}))


if __name__ == "__main__":
    main()
