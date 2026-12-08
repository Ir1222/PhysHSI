"""Render all physical pose pairs at the middle of each clip with the same camera."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import yaml
from common import DATA, REPORT, ROOT, Robot, sha, transform
from command_windows import CONFIG, DEST, canonical, mirror, joint_mapping


def main():
    template = json.loads((REPORT / "grasp_template.json").read_text())
    robot = Robot(template["box_size_m"], template["box_mass_kg"])
    legacy_robot = Robot()
    entries = sum(yaml.safe_load(CONFIG.read_text())["motions"].values(), [])
    sheet = Image.new("RGB", (3 * 320, ((len(entries) + 2) // 3) * 178), "white")
    draw = ImageDraw.Draw(sheet)
    for model in (robot.model, legacy_robot.model):
        model.vis.headlight.ambient[:] = 0.65
    renderers = [mujoco.Renderer(r.model, height=148, width=160) for r in (robot, legacy_robot)]
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 35, -12, 2.7
    try:
        for i, e in enumerate(entries):
            legacy = e["source_kind"] == "legacy"
            actor = legacy_robot if legacy else robot
            renderer = renderers[int(legacy)]
            path = DATA / e["file"]
            d = canonical(path)
            x, y = (i % 3) * 320, (i // 3) * 178
            for k, pair in enumerate([d, mirror(d, *joint_mapping())]):
                f = len(d["p"]) // 2
                p = pair["p"][f]
                actor.set(p, pair["q"][f], pair["j"][f], transform(pair["b"][f], pair["bq"][f]))
                camera.lookat[:] = p
                renderer.update_scene(actor.data, camera)
                sheet.paste(Image.fromarray(renderer.render()), (x + k * 160, y))
            draw.text((x + 3, y + 149), path.stem + "  |  original / mirror", fill="black")
        sheet.save(DEST / "pose_pairs.jpg", quality=88)
    finally:
        for renderer in renderers:
            renderer.close()


def source_frame(meta, cache, decoder, temporary):
    """Measured/captured input near the middle of the original segment, before transplant."""
    relative = Path(meta["source"])
    path = (cache if relative.suffix == ".h5" else ROOT) / relative
    if sha(path) != meta["source_sha256"]:
        raise ValueError(f"Source digest differs: {path}")
    a, b = meta["source_frames"]
    mid = (a + b - 1) // 2
    absent_box = transform([50., 50., -2.], [0., 0., 0., 1.])
    if path.suffix == ".pt":
        original = canonical(path)
        box = (transform(original["b"][mid], original["bq"][mid])
               if path.parent.name == "hold_synthetic" else absent_box)
        return (original["p"][mid], original["q"][mid], original["j"][mid], box), ([.3,.3,.25], 1.125)
    if path.suffix == ".h5":
        if relative.parent.name == "walk":
            from refine_turns import source
            p, q, j, _ = source(path.stem, cache, decoder, temporary)
            return (p[mid], q[mid], j[mid], absent_box), None
        decoded = temporary / (path.stem + ".npz")
        subprocess.run([decoder, str(Path(__file__).with_name("read_hold.py")), str(path), str(decoded)], check=True)
        with np.load(decoded) as source_data:
            return tuple(source_data[k][mid] for k in ("pos","quat","joints")) + (absent_box,), None
    # Captured evidence contains precisely the retained source interval.
    with np.load(path) as data:
        mid = len(data["root"]) // 2
        p, box = data["root"][mid], data["box"][mid]
        return ((p[:3], p[3:7], data["joints"][mid], transform(box[:3],box[3:7])),
                (data["box_size"][mid], float(np.asarray(data["box_mass"][mid]).item())))


def refined_sheet(config, cache, decoder):
    cfg = yaml.safe_load(config.read_text())
    folder = (config.parent / cfg["v4"]["manifest"]).resolve().parent
    template = json.loads((REPORT / "grasp_template.json").read_text())
    entries = [e for group in cfg["motions"].values() for e in group
               if Path(e["file"]).parent.name == "carry_reference_v4_refined"]
    width, height = 150, 155
    sheet = Image.new("RGB", (width * 6, ((len(entries)+1)//2)*(height+33)), "white")
    draw = ImageDraw.Draw(sheet)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 35, -12, 2.45
    models = {}
    def snapshot(state, geometry):
        size, mass = geometry
        key = (tuple(size), mass)
        if key not in models:
            robot = Robot(size, mass)
            robot.model.vis.headlight.ambient[:] = .65
            models[key] = robot, mujoco.Renderer(robot.model, height=height, width=width)
        robot, renderer = models[key]
        # Captures retain the Isaac environment's world offset. Recenter the
        # camera and both bodies together so every donor is on the rendered floor.
        p, q, joints, box = state
        origin = np.array([p[0], p[1], 0.0])
        box = box.copy()
        box[:3, 3] -= origin
        robot.set(p - origin, q, joints, box)
        camera.lookat[:] = p - origin
        renderer.update_scene(robot.data, camera)
        return Image.fromarray(renderer.render())

    try:
        with tempfile.TemporaryDirectory() as tmp:
            for i, entry in enumerate(entries):
                path = DATA / entry["file"]
                meta = json.loads(path.with_suffix(".json").read_text())
                geometry = (meta.get("box_size_m", template["box_size_m"]),
                            meta.get("box_mass_kg", template["box_mass_kg"]))
                raw, raw_geometry = source_frame(meta, cache, decoder, Path(tmp))
                converted = canonical(path)
                x, y = (i%2) * width*3, (i//2)*(height+33)
                sheet.paste(snapshot(raw, raw_geometry or geometry), (x,y))
                for k, variant in enumerate((converted, mirror(converted, *joint_mapping())), start=1):
                    j = len(variant["p"])//2
                    state = (variant["p"][j], variant["q"][j], variant["j"][j],
                             transform(variant["b"][j], variant["bq"][j]))
                    sheet.paste(snapshot(state, geometry), (x+k*width,y))
                draw.text((x+4,y+height), path.stem, fill="black")
                for k, label in enumerate(("Source", "Carrying reference", "Reflected reference")):
                    draw.text((x+4+k*width,y+height+15), label, fill="black")
        sheet.save(folder / "source_carry_mirror.jpg", quality=90)
    finally:
        for _, renderer in models.values():
            renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Refined YAML for a source/carry/mirror comparison")
    parser.add_argument("--hold-cache", type=Path, default=ROOT.parent / "PhysHSI-data-cache/HOLD")
    parser.add_argument("--hdf-python", default="python", help="Interpreter with h5py for raw HOLD donors")
    args = parser.parse_args()
    if args.config:
        refined_sheet(args.config, args.hold_cache, args.hdf_python)
    else:
        main()
