"""Build the therapist-portal demo page from a real pipeline run.

    python tools/make_portal.py runs/meeting
    start portal/index.html

The page shows the run's actual outputs (people found, measured template, review video, angle trace, key
postures). Approve and prescribe are interactive in the page and mirror the `approve` / `prescribe` commands.
"""

import base64
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_data(run: Path, prefix: str, inline: bool) -> dict:
    """Portal data for one run folder. prefix: how the page reaches the run folder (URL or relative path)."""
    people = json.loads((run / "people.json").read_text(encoding="utf-8"))
    analysis = json.loads((run / "analysis.json").read_text(encoding="utf-8"))
    ex = analysis["exercises"][0]
    ex_dir = run / ex["folder"]
    tpl = json.loads((ex_dir / "template.json").read_text(encoding="utf-8"))
    feat = ex["dominant_feature"]
    trace = []
    with (run / f"features_person_{analysis['person_id']}.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v = row.get(feat, "")
            trace.append([float(row["t_s"]), float(v) if v else None])
    data = {
        "run": prefix,
        "video": people["video"], "pose_model": people["pose_model"],
        "people": [{**p, "thumbnail": p["thumbnail"].replace("\\", "/")} for p in people["people"]],
        "analysis": analysis, "exercise": ex, "template": tpl, "trace": trace[::2],
        "media": {
            "review": f"{ex['folder']}/review.mp4", "reference": f"{ex['folder']}/{tpl.get('reference_media_id')}",
            "postures": [f"{ex['folder']}/{p}" for p in tpl.get("key_posture_media_ids", [])],
        },
    }
    if inline:  # embed media so the page works from any folder, any browser, offline
        def embed(rel_path: str) -> str:
            f = run / rel_path
            mime = "video/mp4" if f.suffix == ".mp4" else "image/jpeg"
            return f"data:{mime};base64," + base64.b64encode(f.read_bytes()).decode()
        data["inline"] = {k: embed(k) for k in [p["thumbnail"] for p in data["people"]]
                          + [data["media"]["review"], data["media"]["reference"], *data["media"]["postures"]]}
    return data


def render(data: dict) -> str:
    html = (ROOT / "tools" / "portal_template.html").read_text(encoding="utf-8")
    return html.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))


def main() -> None:
    run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/meeting").resolve()
    out_dir = ROOT / "portal"
    out_dir.mkdir(exist_ok=True)
    rel = str(Path("..") / run.relative_to(ROOT)).replace("\\", "/")
    (out_dir / "index.html").write_text(render(build_data(run, rel, inline=True)), encoding="utf-8")
    print(f"wrote {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
