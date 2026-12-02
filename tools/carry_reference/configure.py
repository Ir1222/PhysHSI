"""Write opt-in audited expert lists with explicit per-group sampling budgets."""
import argparse
import json
from collections import defaultdict
import yaml
from common import *

CONFIG = ROOT/'legged_gym/resources/config'


def create(moving_old=None,moving_local=None,moving_omni=None,height_budget=30.):
    review_path=REPORT/'omni_review_decisions.json'
    review=json.loads(review_path.read_text()) if review_path.exists() else {}
    budgets=review.get('moving_budgets',dict(legacy=60.,local=20.,omni=20.))
    moving_old=budgets['legacy'] if moving_old is None else moving_old
    moving_local=budgets['local'] if moving_local is None else moving_local
    moving_omni=budgets['omni'] if moving_omni is None else moving_omni
    if min(moving_old,moving_local,moving_omni,height_budget)<=0 or height_budget>=100:
        raise ValueError('Budgets must be positive; height budget must be below 100')
    manifest=[]
    for path in sorted(OUT.glob('*.pt')):
        meta=json.loads(path.with_suffix('.json').read_text())
        manifest.append(meta)
    reviewed_out=review.get('excluded',{})
    for name,decision in reviewed_out.items():
        if sha(OUT/name)!=decision['sha256']:
            raise ValueError('Reviewed source changed; repeat visual review before configuring: '+name)
    passed=[m for m in manifest if m['kinematics']=='passed' and m['physics']!='failed' and m['file'] not in reviewed_out]
    reports={}
    for include_height,label in [(False,'expanded'),(True,'expanded_height')]:
        cfg=dict(schema_version=2,fps=60,dataset_root='../dataset/dataset_carrybox',
                 description='Opt-in kinematic references; per-clip physics status in metadata; no command/discriminator dimension changes',
                 motions=dict(carryWith=[],hold=[]))
        if review:
            cfg['reference_review']=dict(file=str(review_path.relative_to(ROOT)),sha256=sha(review_path))
        def legacy(skill,name,weight,category):
            source=DATA/('carryWith' if skill=='carryWith' else 'hold_synthetic')/name
            cfg['motions'][skill].append(dict(file=str(source.relative_to(DATA)),weight=float(weight),
                source_kind='legacy',sha256=sha(source),category=category))
        for name,ratio in zip(['carrywith1.pt','carrywith2.pt','carrywith3.pt'],[5,2,5]):
            legacy('carryWith',name,moving_old*ratio/12,'legacy_'+name[:-3])
        selected=[m for m in passed if m['group']!='height' or include_height]
        groups=defaultdict(lambda:defaultdict(list))
        for m in selected:groups[m['group']][m['category']].append(m)
        for group,categories in groups.items():
            budget={'local':moving_local,'omni':moving_omni,'height':height_budget}[group]
            for category,rows in categories.items():
                for meta in rows:
                    path=OUT/meta['file'];mp=path.with_suffix('.json')
                    skill='hold' if group=='height' else 'carryWith'
                    cfg['motions'][skill].append(dict(file=str(path.relative_to(DATA)),weight=budget/len(categories)/len(rows),
                        source_kind='generated',sha256=sha(path),metadata_file=str(mp.relative_to(DATA)),
                        metadata_sha256=sha(mp),category=category,group=group,
                        physics=meta['physics']))
        old_hold_total=100-height_budget if include_height and groups.get('height') else 100.
        # Preserve original HOLD order before generated states.
        generated_holds=cfg['motions']['hold'];cfg['motions']['hold']=[]
        for name in ['hold_carrywith1.pt','hold_carrywith2.pt','hold_pickup2.pt','hold_pickup3.pt']:
            legacy('hold',name,old_hold_total/4,'legacy_hold')
        cfg['motions']['hold'].extend(generated_holds)
        path=CONFIG/('carrybox_pose_amp_r1_'+label+'.yaml')
        path.write_text(yaml.safe_dump(cfg,sort_keys=False))
        distribution={}
        for skill,entries in cfg['motions'].items():
            total=sum(e['weight'] for e in entries)
            cats=defaultdict(float);group_weights=defaultdict(float);heights=defaultdict(float)
            for e in entries:
                cats[e['category']]+=e['weight']/total
                group_weights[e.get('group','legacy')]+=e['weight']/total
                data=load(DATA/e['file']);h=data['base_position'][:,2]
                # Continuous-uniform frame coordinates: trapezoidal endpoint mass.
                frame_weights=np.ones(len(h));frame_weights[[0,-1]]=.5
                frame_weights/=frame_weights.sum()
                for low,high,key in [(-100,.70,'below_0p70'),(.70,.75,'0p70_to_0p75'),(.75,100,'at_least_0p75')]:
                    heights[key]+=e['weight']/total*float(frame_weights[(h>=low)&(h<high)].sum())
            distribution[skill]=dict(total_weight=total,categories=dict(cats),groups=dict(group_weights),height_bins=dict(heights),
                height_note='World pelvis Z relative to assumed z=0 ground; original donor ground artifacts remain documented. Trapezoidal approximation to continuous frame sampling.',
                entries=[dict(file=e['file'],weight=e['weight'],conditional_probability=e['weight']/total) for e in entries])
        reports[label]=dict(config=str(path.relative_to(ROOT)),config_sha256=sha(path),distribution=distribution,
            mode_mixture='Conditional on runner stand_mode; YAML does not set Stand/Moving probability',
            budget_policy='Group budget split equally across available categories, then equally across clips; missing categories receive zero',
            note='Initial configurable weights, not a trained optimum. Original CarryWith internal ratio 5:2:5.')
        print('wrote',path,flush=True)
    write_json(REPORT/'sampling_distribution.json',reports)
    write_json(REPORT/'manifest.json',dict(clips=manifest,excluded=[m['file'] for m in manifest if m not in passed],
        training_review_exclusions=reviewed_out))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--moving-old',type=float)
    parser.add_argument('--moving-local',type=float)
    parser.add_argument('--moving-omni',type=float)
    parser.add_argument('--height-budget',type=float,default=30.)
    args=parser.parse_args()
    create(args.moving_old,args.moving_local,args.moving_omni,args.height_budget)
