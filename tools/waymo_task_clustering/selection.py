"""Offline reproduction of set_active_agents for the current self-play modes."""
from dataclasses import dataclass,asdict
import configparser
import numpy as np

@dataclass(frozen=True)
class Config:
    max_actors:int=32
    control_slots:int=32
    init_steps:int=0
    init_mode:str='create_all_valid'
    control_mode:str='control_agents'
    sdc_controller:str='policy'
    non_sdc_controller:str='policy'
    non_vehicle_controller:str='policy'
    max_controlled_agents:int=32
    dt:float=.1

def read_config(path,max_actors,control_slots=None,overrides=None):
    parser=configparser.ConfigParser(inline_comment_prefixes=('#',';'));parser.read(path,encoding='utf-8')
    if 'env' not in parser:raise ValueError('Missing [env] in INI')
    env=parser['env'];data=asdict(Config(max_actors=max_actors,control_slots=max_actors if control_slots is None else control_slots))
    for key in data:
        if key in env and key not in ('max_actors','control_slots'):
            value=env[key].strip().strip('\"\'')
            data[key]=int(value) if key in ('init_steps','max_controlled_agents') else float(value) if key=='dt' else value
    data.update({k:v for k,v in (overrides or {}).items() if v is not None})
    if data['non_vehicle_controller']=='auto':data['non_vehicle_controller']='replay' if data['non_sdc_controller'] in ('idm','corridor_idm') else data['non_sdc_controller']
    config=Config(**data);validate(config);return config

def validate(c):
    if c.control_mode not in ('control_agents','control_vehicles','control_mixed_play'):raise ValueError('Only self-play control_agents/control_vehicles/control_mixed_play are supported; other modes have different initialization semantics')
    if c.init_mode not in ('create_all_valid','create_only_controlled'):raise ValueError('Unsupported init_mode')
    if min(c.max_actors,c.control_slots,c.max_controlled_agents)<=0 or c.init_steps<0 or not np.isfinite(c.dt) or c.dt<=0:raise ValueError('Invalid count, initialization frame or dt')
    if c.control_slots>c.max_actors:raise ValueError('control_slots exceeds max_actors')
    if any(v not in ('policy','static','replay','idm','corridor_idm') for v in [c.sdc_controller,c.non_sdc_controller,c.non_vehicle_controller]):raise ValueError('Unsupported controller')

def goal_distance(actor):
    # Keep float32 arithmetic aligned with the C selector.
    dx=np.float32(actor['scalars'][3]-actor['xyz'][0,0]);dy=np.float32(actor['scalars'][4]-actor['xyz'][1,0])
    h=np.float32(actor['heading'][0]);co=np.cos(h);si=np.sin(h)
    x=np.float32(dx*co+dy*si);y=np.float32(-dx*si+dy*co)
    return float(np.sqrt(np.float32(x*x+y*y)))

def centered_for_selection(actors,roads):
    """Match set_means float32 order before the formal environment selects actors."""
    mx=np.float32(0);my=np.float32(0);count=0
    for entity in list(actors)+list(roads):
        points=entity['xyz'][:2].T
        if entity['type']<=3:points=points[entity['valid']==1]
        for px,py in points:
            count+=1;den=np.float32(count)
            mx=np.float32(mx+np.float32(np.float32(px-mx)/den))
            my=np.float32(my+np.float32(np.float32(py-my)/den))
    centered=[]
    for actor in actors:
        copy=dict(actor);copy['xyz']=actor['xyz'].copy();copy['scalars']=actor['scalars'].copy()
        use=copy['xyz'][0]!=np.float32(-10000.)
        copy['xyz'][0,use]-=mx;copy['xyz'][1,use]-=my
        copy['scalars'][3]-=mx;copy['scalars'][4]-=my;centered.append(copy)
    return centered,[float(mx),float(my)]

def select(actors,sdc,c):
    validate(c)
    if not 0<=sdc<len(actors):raise ValueError('Invalid SDC index')
    if any(c.init_steps>=len(a['valid']) for a in actors):raise ValueError('init_steps out of actor trajectory range')
    limit=min(c.control_slots,c.max_controlled_agents) if c.control_mode=='control_mixed_play' else c.control_slots
    created=[];active=[];background=[];controllers={};reasons={};eligible=[]
    for i,a in enumerate(actors):
        valid_type=a['type']==1 if c.control_mode=='control_vehicles' else a['type'] in (1,2,3)
        if a['valid'][c.init_steps] and valid_type and not a['expert'] and goal_distance(a)>=2.:eligible.append(i)
    # SDC is always inserted first in the source, even if it fails ordinary gates.
    created.append(sdc);active.append(sdc);controllers[sdc]=c.sdc_controller;reasons[sdc]='sdc_forced_first'
    for i,a in enumerate(actors):
        if len(created)>=c.max_actors:break
        if i==sdc:continue
        if not a['valid'][c.init_steps]:reasons[i]='invalid_at_init';continue
        should_create=c.init_mode=='create_all_valid' or a['type']==1 or (c.control_mode!='control_vehicles' and a['type'] in (2,3))
        if not should_create:reasons[i]='type_not_created';continue
        created.append(i);controlled=len(active)<limit and i in eligible
        requested=c.non_sdc_controller if a['type']==1 else c.non_vehicle_controller
        if controlled:
            active.append(i);controllers[i]=requested;reasons[i]='passes_control_gates'
        elif c.init_mode!='create_only_controlled':
            background.append(i)
            replay=bool(a['expert']) or len(active)>=limit
            controllers[i]='replay' if replay else 'static' if requested=='policy' else requested
            reasons[i]='control_slots_exhausted' if len(active)>=limit else 'expert_flag' if a['expert'] else 'type_not_controllable' if c.control_mode=='control_vehicles' and a['type']!=1 else 'goal_displacement_below_2m'
        else:
            # Source increments num_actors before this branch but does not put
            # failed candidates on active/static lists. Keep that distinction.
            controllers[i]='unmanaged';reasons[i]='created_but_not_on_control_lists'
    policy=[i for i in active if controllers[i]=='policy']
    return dict(created=created,active=active,policy=policy,background=background,controllers=controllers,reasons=reasons,eligible=eligible,control_limit=limit)
