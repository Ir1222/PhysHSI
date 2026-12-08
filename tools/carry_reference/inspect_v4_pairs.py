"""Render all physical pose pairs at the middle of each clip with the same camera."""
import os
os.environ.setdefault("MUJOCO_GL","egl")
import json
import mujoco
from PIL import Image, ImageDraw
import yaml
from common import DATA, REPORT, Robot, transform
from command_windows import CONFIG, DEST, canonical, mirror, joint_mapping


def main():
    template=json.loads((REPORT/"grasp_template.json").read_text())
    robot=Robot(template["box_size_m"],template["box_mass_kg"])
    entries=sum(yaml.safe_load(CONFIG.read_text())["motions"].values(),[])
    sheet=Image.new("RGB",(3*320,((len(entries)+2)//3)*178),"white")
    draw=ImageDraw.Draw(sheet)
    renderer=mujoco.Renderer(robot.model,height=148,width=160)
    camera=mujoco.MjvCamera()
    camera.azimuth,camera.elevation,camera.distance=35,-12,2.7
    try:
        for i,e in enumerate(entries):
            path=DATA/e["file"]
            d=canonical(path)
            x,y=(i%3)*320,(i//3)*178
            for k,pair in enumerate([d,mirror(d,*joint_mapping())]):
                f=len(d["p"])//2
                p=pair["p"][f]
                robot.set(p,pair["q"][f],pair["j"][f],transform(pair["b"][f],pair["bq"][f]))
                camera.lookat[:]=p
                renderer.update_scene(robot.data,camera)
                sheet.paste(Image.fromarray(renderer.render()),(x+k*160,y))
            draw.text((x+3,y+149),path.stem+"  |  original / mirror",fill="black")
        sheet.save(DEST/"pose_pairs.jpg",quality=88)
    finally:
        renderer.close()


if __name__=="__main__":
    main()

