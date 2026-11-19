"""Soft-reference generator; never executes actions or changes rewards.

IDM and limited pose approach adapted from PufferDrive 3.0 idm.h at
73ffdcbbe8e0c37ad82e4785af84f42daba828be. MIT notice: idm_relations.py.
Lane-change inference, stop-sign release and delta_local conversion are project
adaptations. Thresholds below are engineering defaults, not measured optima.
"""
from dataclasses import dataclass, field
import numpy as np
from .idm_relations import wrap
from tools.waymo_task_clustering.observation_geometry import ego_frame


@dataclass(frozen=True)
class ReferenceConfig:
    acceleration: float = 1.
    braking: float = 3.
    spacing: float = 1.
    headway: float = 1.5
    free_speed: float = 10.
    lateral_acceleration: float = 2.
    transition_seconds: float = 3.
    confirm_frames: int = 3
    stop_seconds: float = 1.
    uncertain_weight: float = .25


def idm_acceleration(speed, desired_speed, gap=None, leader_speed=0., config=None):
    c=config or ReferenceConfig();v=max(0.,float(speed));v0=max(1.,float(desired_speed))
    term=0.
    if gap is not None:
        desired=c.spacing+max(0.,v*c.headway+v*(v-leader_speed)/(2*np.sqrt(c.acceleration*c.braking)))
        term=(desired/max(float(gap),c.spacing))**2
    return float(c.acceleration*(1-(v/v0)**4-term))


def decode_delta(command, previous_dx, dt, limits):
    """Same ordering as current drive.h: ranges, acceleration, lateral envelope."""
    sx,sy,sa,accel,steer=limits
    dx=float(np.clip(command[0]*sx,-sx,sx))
    dx=float(np.clip(dx,previous_dx-accel*dt*dt,previous_dx+accel*dt*dt))
    dy=float(np.clip(command[1]*sy,-sy,sy))
    dy=float(np.clip(dy,-abs(dx)*np.tan(steer),abs(dx)*np.tan(steer)))
    return np.array([dx,dy,float(wrap(command[2]*sa))])


def limited_pose(position, heading, target, target_heading, speed, dt):
    """Port of 3.0 idm_limit_pose_toward_target, with its .05 snap rules."""
    forward=np.array([np.cos(target_heading),np.sin(target_heading)])
    lateral=np.array([-forward[1],forward[0]])
    delta=np.asarray(target[:2])-position[:2]
    along=float(delta@forward);across=float(delta@lateral)
    maximum=min(.5*dt,max(0.,speed)*dt*.2)
    if abs(across)>.05 and abs(across)>maximum:across=float(np.clip(across,-maximum,maximum))
    point=np.asarray(position[:2])+along*forward+across*lateral
    angle=float(wrap(target_heading-heading));maximum=min(.5*dt,max(0.,speed)*dt*.1)
    if abs(angle)>.05 and abs(angle)>maximum:angle=float(np.clip(angle,-maximum,maximum))
    return point,float(wrap(heading+angle))


def ahead(roads, hit, distance):
    lane_id=hit['lane_id'];s=hit['s']+max(0.,distance);seen=set()
    while lane_id not in seen:
        seen.add(lane_id);lane,points=roads.lanes[lane_id]
        geometry=roads.geometry[lane_id];lengths=geometry['length'];cum=geometry['cumulative']
        if s<=cum[-1]:
            j=min(int(np.searchsorted(cum,s,side='right')-1),len(lengths)-1);j=max(0,j)
            if lengths[j]<1e-6:return None
            t=(s-cum[j])/lengths[j]
            return points[j]+t*(points[j+1]-points[j]),float(np.arctan2(points[j+1,1]-points[j,1],points[j+1,0]-points[j,0]))
        exits=[x for x in lane.exit_lanes if x in roads.lanes and x not in seen]
        if len(exits)!=1 or np.linalg.norm(roads.lanes[exits[0]][1][0]-points[-1])>2.:return None
        s-=cum[-1];lane_id=exits[0]
    return None


def advance_locked_lane(roads, lane_id, ego):
    """Advance a locked lane only through unique, geometrically joined exits."""
    seen = set()
    while lane_id in roads.lanes and lane_id not in seen:
        seen.add(lane_id)
        lane, points = roads.lanes[lane_id]
        # Like 3.0 route projection, locate the nearest segment first. A global
        # end-tangent half-plane can contain the beginning of a winding lane.
        hit = roads.project(lane_id, ego[5:8])
        if hit is None: return None
        if hit['within_extent'] or hit['t'] < 1.:
            return lane_id
        exits = [x for x in lane.exit_lanes if x in roads.lanes and x not in seen]
        if len(exits) != 1 or np.linalg.norm(roads.lanes[exits[0]][1][0] - points[-1]) > 2.:
            return None
        lane_id = exits[0]
    return None


def lateral_projection(roads, lane_id, ego):
    """Project only onto supported lane extent or a unique joined successor."""
    if lane_id not in roads.lanes:return None
    hit=roads.project(lane_id,ego[5:8],ego[8])
    if hit is None:return None
    if not hit['within_extent']:
        successor=advance_locked_lane(roads,lane_id,ego)
        if successor is None or successor==lane_id:return None
        lane_id=successor
        hit=roads.project(lane_id,ego[5:8],ego[8])
        if hit is None or not hit['within_extent']:return None
    return dict(hit,lane_id=lane_id)


@dataclass
class State:
    frame: int = -1
    ego: tuple = ()
    match: object = None
    roles: dict = field(default_factory=dict)
    mode: int = 0  # keep/left/right/return
    origin: object = None
    target: object = None
    anchor: object = None
    elapsed: float = 0.
    duration: float = 3.
    progress: float = 0.
    direction: int = 0
    confirmations: int = 0
    completed: int = 0
    reverse: int = 0
    stops: dict = field(default_factory=dict)
    result: object = None


class ReferenceGenerator:
    def __init__(self, config=None):
        self.config=config or ReferenceConfig();self.states={}
        c=self.config
        if any(not np.isfinite(x) or x<=0 for x in (c.acceleration,c.braking,c.spacing,c.headway,c.free_speed,c.lateral_acceleration,c.transition_seconds,c.stop_seconds)):
            raise ValueError('Reference parameters must be finite and positive')
        if type(c.confirm_frames) is not int or c.confirm_frames<1 or not 0<=c.uncertain_weight<=1:raise ValueError('Invalid reference thresholds')

    def reset(self):self.states.clear()

    def _intent(self, st, ego, roads, mean, dt, limits):
        if mean is None or st.match is None:return 0
        lane_id=st.origin if st.mode else st.match['lane_id']
        if lane_id not in roads.lanes:return 0
        old=roads.project(lane_id,st.ego[5:8],st.ego[8])
        now=roads.project(lane_id,ego[5:8],ego[8])
        if old is None or now is None or not old['within_extent'] or not now['within_extent']:return 0
        pose=np.array(st.ego[5:8],dtype=float);angle=st.ego[8];previous=st.ego[15]
        for _ in range(3):
            step=decode_delta(mean,previous,dt,limits);c,s=np.cos(angle),np.sin(angle)
            pose[:2]+=[c*step[0]-s*step[1],s*step[0]+c*step[1]]
            angle=float(wrap(angle+step[2]));previous=step[0]
        predicted=roads.project(lane_id,pose,angle)
        if predicted is None or not predicted['within_extent']:return 0
        proposal=-(predicted['lateral_offset']-old['lateral_offset']);motion=-(now['lateral_offset']-old['lateral_offset'])
        if abs(proposal)<=.03 or abs(motion)<=.005 or proposal*motion<=0:return 0
        return 1 if proposal>0 else -1

    def _start(self, st, ego, roads, target, mode):
        hit=lateral_projection(roads,target,ego)
        if hit is None:return
        st.target=hit['lane_id'];st.mode=mode;st.elapsed=0.;st.completed=st.reverse=0
        st.anchor=-hit['lateral_offset'];st.progress=0.
        st.duration=max(self.config.transition_seconds,1.5*abs(st.anchor)/.5)

    def _stop(self, st, scenario, frame, roads, hit, ego, dt, radius):
        path,_=roads.path(hit,40.);offsets={hit['lane_id']:-hit['s']}
        for distance,point,heading,lane_id in path:
            if lane_id not in offsets:
                h=roads.project(lane_id,point,heading)
                if h:offsets[lane_id]=distance-h['s']
        controls=[];unknown=False;phase=0
        for feature in scenario.map_features:
            if not feature.HasField('stop_sign') or not feature.stop_sign.HasField('position'):continue
            sign=feature.stop_sign;point=np.array([sign.position.x,sign.position.y,sign.position.z])
            distance=float(np.linalg.norm(point[:2]-ego[5:7]))
            if distance>10 and st.stops.get(feature.id,{}).get('served'):st.stops.pop(feature.id)
            for lane_id in sign.lane:
                if lane_id in offsets:controls.append((feature.id,point,lane_id,True))
        if 0<=frame<len(scenario.dynamic_map_states):
            for signal in scenario.dynamic_map_states[frame].lane_states:
                if signal.lane not in offsets or not signal.HasField('stop_point'):continue
                p=signal.stop_point;point=np.array([p.x,p.y,p.z])
                if signal.state in (1,2,4,5):controls.append((signal.lane,point,signal.lane,False))
                elif signal.state not in (3,6):unknown=True
        elif len(scenario.dynamic_map_states):unknown=True
        candidates=[]
        for identifier,point,lane_id,is_sign in controls:
            if np.linalg.norm(point[:2]-ego[5:7])>radius or abs(point[2]-ego[7])>roads.height:continue
            h=roads.project(lane_id,point)
            if h is None:continue
            gap=offsets[lane_id]+h['s']-ego[12]/2-1.
            if gap< -2:continue
            if is_sign:
                stop=st.stops.setdefault(identifier,dict(wait=0.,served=False))
                if stop['served']:phase=max(phase,2);unknown=True;continue
                speed=np.hypot(ego[9],ego[10])
                if stop.get('frame')!=frame:
                    stop['wait']=stop['wait']+dt if gap<=2 and speed<.2 else 0.;stop['frame']=frame
                if stop['wait']+1e-9>=self.config.stop_seconds:
                    stop['served']=True;phase=2;unknown=True;continue
                phase=max(phase,1 if stop['wait'] else 0)
            candidates.append(max(.1,gap))
        return min(candidates) if candidates else None,phase,unknown

    def generate(self, key, frame, ego, roads, current, roles, others, scenario, dt, limits, mean=None, radius=50.):
        if len(ego)<18:raise RuntimeError('Rebuild binding: executed delta_local state missing')
        st=self.states.get(key)
        if st is not None and frame==st.frame:return st.result
        if st is None or frame!=st.frame+1:st=State();self.states[key]=st
        targets=np.zeros(3,np.float32);weights=np.zeros(2,np.float32)
        info={};long_mode=3;phase=0
        topology_valid = True
        if st.mode:
            st.origin = advance_locked_lane(roads, st.origin, ego)
            st.target = advance_locked_lane(roads, st.target, ego)
            topology_valid = st.origin is not None and st.target is not None
            if not topology_valid:
                st.mode = 0;st.target = None;st.confirmations = 0
        if current is not None and not ego[4] and topology_valid:
            direction=self._intent(st,ego,roads,mean,dt,limits) if st.ego else 0
            if not st.mode:
                role=2 if direction==1 else 3
                candidates=[lane for lane,r in roles.items() if r==role]
                st.confirmations=st.confirmations+1 if direction and direction==st.direction and len(candidates)==1 else int(bool(direction and len(candidates)==1))
                st.direction=direction
                if st.confirmations>=self.config.confirm_frames:
                    st.origin=current['lane_id'];self._start(st,ego,roads,candidates[0],1 if direction==1 else 2)
            else:
                st.elapsed+=dt
                if st.target in roads.lanes:
                    h=lateral_projection(roads,st.target,ego)
                    done=h is not None and abs(h['lateral_offset'])<.2 and abs(wrap(ego[8]-h['heading']))<.1
                    st.completed=st.completed+1 if done else 0
                    if st.completed>=self.config.confirm_frames:st.mode=0;st.target=None;st.confirmations=0
                reversal=(direction==-1 if st.mode==1 else direction==1 if st.mode==2 else False)
                st.reverse=st.reverse+1 if reversal else 0
                if st.mode in (1,2) and (st.reverse>=self.config.confirm_frames or st.elapsed>2*st.duration):
                    if st.origin in roads.lanes:self._start(st,ego,roads,st.origin,3)
            target=st.target if st.mode else current['lane_id']
            lateral_hit=lateral_projection(roads,target,ego)
            hit=lateral_hit
            if hit is None and target in roads.lanes:
                hit=roads.project(target,ego[5:8],ego[8])
            if hit is not None:
                if lateral_hit is not None:target=lateral_hit['lane_id']
                hit=dict(hit,lane_id=target)
                lane=roads.lanes[target][0]
                speed=roads.longitudinal_speed(hit,ego)
                desired=float(lane.speed_limit_mph)*.44704;weight=1.
                if desired<=0:desired=self.config.free_speed;weight*=self.config.uncertain_weight
                path,_=roads.path(hit,min(30.,max(5.,speed*3)))
                curves=[abs(roads.curvature(target,hit['segment'])[0])]
                for _,point,heading,lane_id in path:
                    h=roads.project(lane_id,point,heading)
                    if h:curves.append(abs(roads.curvature(lane_id,h['segment'])[0]))
                maximum=max(curves)
                if maximum>1e-5:desired=min(desired,np.sqrt(self.config.lateral_acceleration/maximum))
                leads=[roads.leader(hit,ego,others)]
                if st.mode and st.origin in roads.lanes and st.origin!=target:
                    h=roads.project(st.origin,ego[5:8],ego[8])
                    if h:leads.append(roads.leader(dict(h,lane_id=st.origin),ego,others))
                found=[lead for lead in leads if lead['valid']]
                best=min(found,key=lambda lead:idm_acceleration(speed,max(1.,desired),lead['gap'],
                    lead['leader_speed'],self.config)) if found else None
                gap=best['gap'] if best else None;leader_speed=best['leader_speed'] if best else 0.
                long_mode=1 if best else 0
                if not best and not all(lead['search_valid'] for lead in leads):weight*=self.config.uncertain_weight
                stop,phase,unknown=self._stop(st,scenario,frame,roads,hit,ego,dt if st.frame>=0 else 0.,radius)
                if st.mode and st.origin in roads.lanes and st.origin!=target:
                    origin_hit=roads.project(st.origin,ego[5:8],ego[8])
                    if origin_hit:
                        old_stop,old_phase,old_unknown=self._stop(st,scenario,frame,roads,dict(origin_hit,lane_id=st.origin),ego,dt if st.frame>=0 else 0.,radius)
                        if old_stop is not None:stop=old_stop if stop is None else min(stop,old_stop)
                        phase=max(phase,old_phase);unknown=unknown or old_unknown
                if stop is not None and (gap is None or
                        idm_acceleration(speed,max(1.,desired),stop,0.,self.config) <
                        idm_acceleration(speed,max(1.,desired),gap,leader_speed,self.config)):
                    gap=stop;leader_speed=0.;long_mode=2
                if unknown:weight*=self.config.uncertain_weight
                acceleration=idm_acceleration(speed,max(1.,desired),gap,leader_speed,self.config)
                distance=max(0.,(speed+acceleration*dt)*dt)
                origin=np.asarray(ego[5:7])
                physical=np.zeros(3)
                lateral_valid=False
                step=ahead(roads,hit,distance)
                if step is not None and lateral_hit is not None:
                    point,heading=step
                    progress=min(1.,st.elapsed/st.duration) if st.mode else 1.
                    blend=progress*progress*(3-2*progress)
                    if st.mode:
                        later=min(1.,(st.elapsed+dt)/st.duration);advance=later*later*(3-2*later)-blend
                        observed=1-(-hit['lateral_offset'])/st.anchor if abs(st.anchor)>1e-6 else 1.
                        blend=float(np.clip(max(blend,observed+advance),0,1));st.progress=blend
                        point=point.copy();point[:2]+=np.array([-np.sin(heading),np.cos(heading)])*st.anchor*(1-blend)
                    position,angle=limited_pose(np.asarray(ego[5:8]),ego[8],point,heading,speed,dt)
                    # 3.0 returns a world pose; convert BOTH displacement components.
                    local=ego_frame([position],origin,ego[8])[0]
                    physical[:]=[local[0],local[1],float(wrap(angle-ego[8]))]
                    lateral_valid=True
                else:
                    # Without a lateral path, keep an independent longitudinal
                    # reference, still projected from lane travel to the body frame.
                    forward=np.array([np.cos(hit['heading']),np.sin(hit['heading'])])
                    physical[0]=ego_frame([origin+distance*forward],origin,ego[8])[0,0]
                scales=np.asarray(limits[:3]);targets[:]=np.clip(physical/scales,-1,1)
                if lateral_valid:
                    # Preserve the existing reachable-lateral-input convention.
                    targets[1]=decode_delta(targets,ego[15],dt,limits)[1]/scales[1]
                executed=decode_delta(targets,ego[15],dt,limits)
                # Gate against the FINAL body-frame target and execution prediction.
                weights[0]=weight
                if abs(executed[0]-physical[0])>.01:weights[0]*=self.config.uncertain_weight
                if lateral_valid:
                    weights[1]=1.
                    if (abs(executed[1]-physical[1])>.01 or
                            abs(float(wrap(executed[2]-physical[2])))>1e-6):
                        weights[1]*=self.config.uncertain_weight
                curve,curve_valid=roads.curvature(target,hit['segment'])
                limit=float(lane.speed_limit_mph)*.44704
                info=dict(acceleration=acceleration,desired_speed=desired,gap=gap,own_speed=speed,leader_speed=leader_speed,
                          target_lane=target,executed=executed.tolist(),
                          target_summary=[hit['lateral'],float(wrap(ego[8]-hit['heading'])),curve,max(0.,limit),gap or 0.,
                          speed-leader_speed if gap is not None else 0.,1,int(limit>0),int(gap is not None),int(curve_valid),int(best is not None or stop is not None or all(lead['search_valid'] for lead in leads))])
                if ego[9]*np.cos(ego[8])+ego[10]*np.sin(ego[8])<-.1:weights[:]=0
        progress=st.progress if st.mode else 0.
        target_role=roles.get(st.target,0) if st.mode else int(current is not None)
        context=np.array([st.mode,target_role,progress,phase,int(bool(weights.any())),long_mode,info.get('desired_speed',0.)],np.float32)
        result=(targets,weights,context,info)
        st.frame=frame;st.ego=tuple(ego);st.match=current;st.roles=dict(roles);st.result=result
        return result
