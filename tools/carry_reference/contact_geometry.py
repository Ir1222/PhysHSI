"""Check the template's actual convex hand surface normals and contact patch."""
import json
from scipy.spatial import ConvexHull
from common import *


if __name__=='__main__':
    template=json.loads((REPORT/'grasp_template.json').read_text())
    robot=Robot(template['box_size_m'],template['box_mass_kg'])
    box=transform(template['base_position'],template['base_quat'])@np.asarray(template['T_pelvis_box'])
    robot.set(template['base_position'],template['base_quat'],template['joint_position'],box)
    rows=[]
    for g,stored in zip(robot.hand_geoms,template['contact_geometry']):
        points=(robot.points(g)-box[:3,3])@box[:3,:3]
        hull=ConvexHull(points);triangles=points[hull.simplices];center=triangles.mean(axis=1)
        axis=stored['box_face_axis'];sign=stored['box_face_sign'];normal=np.zeros(3);normal[axis]=sign
        tangents=[k for k in range(3) if k!=axis]
        gap=center[:,axis]*sign-robot.box_size[axis]/2
        alignment=hull.equations[:,:3]@(-normal)
        area=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)/2
        patch=(gap>=-.003)&(gap<=.004)&np.all(abs(center[:,tangents])<=robot.box_size[tangents]/2,axis=1)&(alignment>=.7)
        patch_area=float(area[patch].sum())
        rows.append(dict(side=stored['side'],box_face_outward_normal=normal.tolist(),
                         patch_area_m2=patch_area,normal_alignment_min=float(alignment[patch].min()) if patch.any() else None,
                         normal_alignment_mean=float(np.average(alignment[patch],weights=area[patch])) if patch.any() else None,
                         signed_gap_range_m=[float(gap[patch].min()),float(gap[patch].max())] if patch.any() else None,
                         accepted=patch_area>=.00005))
    opposed=(rows[0]['box_face_outward_normal']==(-np.asarray(rows[1]['box_face_outward_normal'])).tolist())
    result=dict(status='passed' if opposed and all(r['accepted'] for r in rows) else 'failed',
                geometry='Training URDF rubber-hand convex collision surface, not palm_link origins',
                template_sha256=sha(REPORT/'grasp_template.json'),opposing_box_faces=opposed,
                thresholds=dict(gap_max_m=.004,penetration_max_m=.003,normal_alignment_min=.7,patch_area_min_m2=.00005),hands=rows)
    write_json(REPORT/'grasp_contact_geometry_audit.json',result)
    print(json.dumps(result,indent=2))
    if result['status']!='passed':raise SystemExit(1)
