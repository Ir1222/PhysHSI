"""Render actual URDF collision meshes by FK; deliberately no physics stepping."""
import argparse
import json
import os
os.environ.setdefault('MUJOCO_GL','egl')
import subprocess
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *


def render(path,template,video_dir):
    d=load(path);meta=json.loads(path.with_suffix('.json').read_text())
    robot=Robot(template['box_size_m'],template['box_mass_kg'])
    renderer=mujoco.Renderer(robot.model,height=600,width=800)
    camera=mujoco.MjvCamera();camera.distance=2.8;camera.azimuth=135;camera.elevation=-16
    video_dir.mkdir(parents=True,exist_ok=True)
    output=video_dir/(path.stem+'.mp4')
    ffmpeg=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-vcodec','rawvideo',
        '-pix_fmt','rgb24','-s','800x600','-r','30','-i','-','-an','-vcodec','libx264',
        '-crf','20','-pix_fmt','yuv420p',str(output)],stdin=subprocess.PIPE)
    try:
        for i in range(0,len(d['base_position']),2):
            p,q,j=d['base_position'][i],d['base_quat'][i],d['joint_position'][i]
            robot.set(p,q,j,transform(p+d['box_pos_local'][i],d['box_quat'][i]))
            camera.lookat[:]=p+np.array([.1,0,-.05])
            renderer.update_scene(robot.data,camera=camera)
            image=Image.fromarray(renderer.render());draw=ImageDraw.Draw(image)
            draw.rectangle((0,0,800,65),fill=(15,23,33))
            draw.text((15,10),'KINEMATIC FK REPLAY | NO PHYSICS SIMULATION',fill='white')
            draw.text((15,32),path.name+' | t=%.2fs | pelvis z=%.3fm'%(i/FPS,p[2]),fill='white')
            draw.text((15,49),'kinematics: '+meta['kinematics']+' | physics: '+meta['physics'],fill=(255,200,110))
            ffmpeg.stdin.write(np.asarray(image).tobytes())
            if i==len(d['base_position'])//4*2:
                image.save(video_dir/(path.stem+'.png'))
    finally:
        ffmpeg.stdin.close();code=ffmpeg.wait();renderer.close()
    if code:raise RuntimeError('ffmpeg failed')
    print('rendered',output,flush=True)


def coverage(paths,video_dir):
    fig,axes=plt.subplots(3,1,figsize=(11,9),constrained_layout=True)
    for path in paths:
        d=load(path);_,v=heading_stats(d['base_position'],d['base_quat']);t=np.arange(len(v))/FPS
        label=path.stem.replace('r1_','')
        axes[0].plot(v[:,0],v[:,1],label=label,alpha=.65,lw=1)
        axes[1].plot(t,d['pelvis_ground_height'],label=label)
        axes[2].plot(t,v[:,2],label=label)
    axes[0].set(xlabel='heading vx [m/s]',ylabel='heading vy [m/s]',title='Reference kinematics; velocities describe coverage, not learned commands')
    axes[1].set(xlabel='time [s]',ylabel='pelvis-ground height [m]')
    axes[2].set(xlabel='time [s]',ylabel='heading yaw rate [rad/s]')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2)
    fig.savefig(video_dir/'coverage.png',dpi=160);fig.savefig(video_dir/'coverage.svg');plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--clips',nargs='+')
    args=parser.parse_args()
    names=args.clips or ['r1_loco_B3_grasp.pt','r1_omni_slow_walk_1_reviewed.pt',
                        'r1_omni_backward_1_reviewed.pt','r1_height_cycle.pt']
    paths=[OUT/name for name in names];template=json.loads((REPORT/'grasp_template.json').read_text())
    video_dir=REPORT/'replays'
    for path in paths:render(path,template,video_dir)
    coverage(paths,video_dir)
    (video_dir/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>PhysHSI reference FK replays</title>'
        '<style>body{font:16px sans-serif;background:#edf1f4;color:#152431;max-width:1000px;margin:35px auto}video,img{width:100%}article{margin-bottom:40px}</style>'
        '<h1>PhysHSI reference expansion — kinematic FK replay</h1><p>No physics simulation. Ground artifacts inherited from donors are recorded in the audit. New poses do not imply learned Student control.</p>'+
        ''.join('<article><h2>'+p.stem+'</h2><video controls loop src="'+p.stem+'.mp4"></video></article>' for p in paths)+
        '<img src="coverage.png" alt="Reference coverage statistics">')
