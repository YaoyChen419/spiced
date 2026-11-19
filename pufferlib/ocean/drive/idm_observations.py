"""CPU observation producer for current simulator states and enhanced static maps.

No actor/reference decisions or expert trajectories are accessed. Road geometry is adapted from PufferDrive 3.0. Unresolved matches,
missing boundaries and reference states keep explicit invalid markers. New physical channels are not normalized yet.
"""
from pathlib import Path
from .idm_relations import RoadRelations
from .idm_reference import ReferenceGenerator
from .idm_road_sampling import merge_runs, ordered_lane_indices, spatial_boundaries
import numpy as np
from tools.waymo_task_clustering.enhanced_bin import read
from tools.waymo_task_clustering.observation_schema import ObservationLayout, SCHEMA_VERSION
from tools.waymo_task_clustering.observation_geometry import ego_frame, relative_velocity, relative_heading, preserve_baseline


class ObservationProducer:
    def __init__(self, layout=None, radius=50., height_tolerance=2., reference_config=None):
        self.layout=layout or ObservationLayout()
        self.radius=float(radius); self.height_tolerance=float(height_tolerance)
        if self.radius<=0 or self.height_tolerance<0: raise ValueError('Invalid observation window')
        self.reference=ReferenceGenerator(reference_config)
        self.maps={}; self.roads={}; self.previous={}; self.lane_previous={}; self.diagnostics=[]

    def reset(self):
        self.previous.clear();self.lane_previous.clear();self.reference.reset()

    def metadata(self, path):
        key=str(Path(path).resolve())
        if key not in self.maps:
            scenario,_=read(path)
            # Permanently remove every vehicle trajectory and prediction field.
            scenario.ClearField('tracks'); scenario.ClearField('tracks_to_predict')
            scenario.ClearField('objects_of_interest'); scenario.ClearField('timestamps_seconds')
            self.maps[key]=scenario
            self.roads[key]=RoadRelations(scenario,self.height_tolerance)
        return self.maps[key]

    def _near(self, points, ego):
        local=ego_frame(points,ego[5:8],ego[8])
        valid=(np.linalg.norm(local[:,:2],axis=1)<=self.radius)&(np.abs(local[:,2])<=self.height_tolerance)
        return local,valid

    def _static(self, o, scenario, ego, frame, roles=None, roads=None):
        roles=roles or {}
        lanes=[];edges=[];controls=[]
        features=scenario.map_features if roads is None else roads.nearby_features(ego[5:8],self.radius)
        for feature in features:
            kind=feature.WhichOneof('feature_data')
            if kind=='lane':
                if roads is not None and feature.id not in roads.geometry:continue
                points=roads.geometry[feature.id]['points'] if roads is not None else np.array([[p.x,p.y,p.z] for p in feature.lane.polyline])
                if len(points)<2:continue
                local,valid=self._near(points,ego)
                indices=np.flatnonzero(valid)
                if not len(indices):continue
                nearest=int(indices[np.argmin(np.linalg.norm(local[indices,:2],axis=1))])
                lanes.append((float(np.linalg.norm(local[nearest,:2])),feature.id,local,valid,feature.lane))
            elif kind in ('road_edge','road_line'):
                element=getattr(feature,kind)
                if roads is not None and feature.id not in roads.geometry:continue
                points=roads.geometry[feature.id]['points'] if roads is not None else np.array([[p.x,p.y,p.z] for p in element.polyline])
                if len(points)<2:continue
                local,valid=self._near(points,ego)
                for i,j in merge_runs(local,valid):
                    delta=local[j,:2]-local[i,:2]
                    length=float(np.linalg.norm(delta))
                    if length<=1e-6:continue
                    midpoint=(local[i]+local[j])*.5
                    subtype=int(element.type)+(100 if kind=='road_line' else 0)
                    edges.append((float(np.linalg.norm(midpoint[:2])),feature.id,i,
                        [midpoint[0],midpoint[1],np.arctan2(delta[1],delta[0]),length,subtype,int(kind=='road_line' and element.type==1),int(kind=='road_edge' or element.type in (1,2,3,6,7))]))
            elif kind=='stop_sign':
                if not feature.stop_sign.HasField('position'):continue
                local,valid=self._near([[feature.stop_sign.position.x,feature.stop_sign.position.y,feature.stop_sign.position.z]],ego)
                linked={roles[x] for x in feature.stop_sign.lane if x in roles}
                role=next(iter(linked)) if len(linked)==1 else 0
                if valid[0]:controls.append((float(np.linalg.norm(local[0,:2])),feature.id,[*local[0,:2],1,0,0,role,int(role!=0)]))
        lanes.sort(key=lambda x:((0 if roles.get(x[1])==5 else roles.get(x[1],6)),x[0],x[1]));edges.sort(key=lambda x:x[:3])
        for i,(_,lane_id,local,valid,lane) in enumerate(lanes[:self.layout.lanes]):
            selected=ordered_lane_indices(local,valid,self.layout.points_per_lane)
            for j,k in enumerate(selected):
                a=max(0,k-1);b=min(len(local)-1,k+1);delta=local[b,:2]-local[a,:2]
                if np.linalg.norm(delta)<=1e-6:continue
                speed=float(lane.speed_limit_mph)*.44704
                width,width_valid=roads.width(lane_id,k) if roads is not None and lane_id in roads.lanes else (0.,False)
                o['lanes'][i,j]=[*local[k],np.arctan2(delta[1],delta[0]),width,int(width_valid),speed if speed>0 else 0,int(speed>0),int(lane.type),roles.get(lane_id,0),int(lane_id in roles)]
                o['lanes_mask'][i,j]=True
        retained_edges=spatial_boundaries(edges,self.layout.boundaries)
        for i,entry in enumerate(retained_edges):
            o['boundaries'][i]=entry[3];o['boundaries_mask'][i]=True
        # Only the current signal frame; past/future states never enter outputs.
        if 0<=frame<len(scenario.dynamic_map_states):
            for signal in scenario.dynamic_map_states[frame].lane_states:
                if not signal.HasField('stop_point'):continue
                point=signal.stop_point;local,valid=self._near([[point.x,point.y,point.z]],ego)
                if valid[0]:controls.append((float(np.linalg.norm(local[0,:2])),signal.lane,[*local[0,:2],2,int(signal.state),int(signal.state!=0),roles.get(signal.lane,0),int(signal.lane in roles)]))
        controls.sort(key=lambda x:x[:2])
        for i,entry in enumerate(controls[:self.layout.controls]):
            o['controls'][i]=entry[2];o['controls_mask'][i]=True
        stats={name:dict(available=n,kept=min(n,cap),truncated=max(0,n-cap)) for name,n,cap in
                [('lanes',len(lanes),self.layout.lanes),('boundaries',len(edges),self.layout.boundaries),('controls',len(controls),self.layout.controls)]}
        stats['road_sampling']='pd3_merge_arc_spatial_v1'
        stats['boundary_types_kept']=sorted({int(e[3][4]) for e in retained_edges})
        stats['boundary_max_radius']=max((e[0] for e in retained_edges),default=0.)
        stats['lane_ids']=[int(entry[1]) for entry in lanes[:self.layout.lanes]]
        return stats

    def build(self, states, baseline, offsets, dt, previous_actions=None, policy_means=None):
        output=[];self.diagnostics=[];targets=[];weights=[]
        for world,(state,lo,hi) in enumerate(zip(states,offsets[:-1],offsets[1:])):
            scenario=self.metadata(state['map_path']);frame=state['timestep']
            actors={row[0]:row for row in state['actors']}
            roads=self.roads[str(Path(state['map_path']).resolve())]
            roads._leader_cache={}
            clock=(world,state['map_path']);last=self.lane_previous.get(clock)
            prior=last[1] if last is not None and frame in (last[0],last[0]+1) else {}
            matches={i:roads.match(a,prior[i]['lane_id'] if prior.get(i) else None) for i,a in actors.items()}
            self.lane_previous[clock]=(frame,matches)
            active=state['active_indices']
            if len(active)!=hi-lo:raise ValueError('Native observation ordering differs from active state')
            for slot,index in enumerate(active,lo):
                ego=actors[index];o=preserve_baseline(self.layout.empty(),baseline[slot])
                key=(world,state['map_path'],ego[1]);old=self.previous.get(key)
                if ego[4]:
                    self.previous.pop(key,None);self.reference.states.pop(key,None);targets.append(np.zeros(3,np.float32));weights.append(np.zeros(2,np.float32));output.append(self.layout.pack(o));self.diagnostics.append({'removed':True});continue
                c,s=np.cos(ego[8]),np.sin(ego[8]);vx,vy=ego[9:11]
                speed=np.copysign(np.hypot(vx,vy),vx*c+vy*s)
                o['ego'][:2]=[speed,-vx*s+vy*c];o['ego'][6]=1;o['ego'][9]=1
                if old is not None and frame==old[0] and speed==old[1]:
                    o['ego'][:]=old[2]
                elif old is not None and frame==old[0]+1:
                    o['ego'][2]=(speed-old[1])/dt;o['ego'][7]=1
                    if previous_actions is not None:o['ego'][3:6]=np.clip(previous_actions[slot],-1,1);o['ego'][8]=1
                self.previous[key]=(frame,speed,o['ego'].copy())
                goal=ego_frame([[ego[13],ego[14]]],ego[5:7],ego[8])[0]
                o['context'][:]=[*goal,1,*baseline[slot,1:4]]
                current=matches[index];roles,neighbor_diagnostics=roads.roles(current)
                nearby=[]
                for other in actors.values():
                    if other[0]==index or other[4]:continue
                    local,valid=self._near([other[5:8]],ego)
                    if not valid[0]:continue
                    velocity=relative_velocity([other[9:11]],ego[9:11],ego[8])[0]
                    heading=relative_heading([other[8]],ego[8])[0]
                    other_match=matches[other[0]]
                    role=roles.get(other_match['lane_id'],0) if other_match else 0
                    nearby.append((float(np.linalg.norm(local[0,:2])),other[0],[*local[0,:2],*velocity,heading,other[12],other[11],other[2],role,int(role!=0)]))
                nearby.sort(key=lambda x:x[:2])
                for j,entry in enumerate(nearby[:self.layout.partners]):o['partners'][j]=entry[2];o['partners_mask'][j]=True
                visible=[actors[entry[1]] for entry in nearby]
                target,weight,context,ref_info=self.reference.generate(key,frame,ego,roads,current,roles,visible,
                    scenario,dt,state['delta_limits'],None if policy_means is None else policy_means[slot],self.radius)
                if ref_info.get('target_lane') not in roles and ref_info.get('target_lane') is not None:
                    roles=dict(roles);roles[ref_info['target_lane']]=5;context=context.copy();context[1]=5
                    for j,entry in enumerate(nearby[:self.layout.partners]):
                        hit=matches[entry[1]]
                        if hit and hit['lane_id']==ref_info['target_lane']:o['partners'][j,-2:]=[5,1]
                targets.append(target);weights.append(weight);o['reference'][:]=context
                if ref_info.get('target_summary') is not None:o['reference_summary'][:]=ref_info['target_summary']
                stats=self._static(o,scenario,ego,frame,roles,roads)
                leaders={}
                if current is not None:
                    for lane_id,role in roles.items():
                        if role not in (1,2,3):continue
                        lane=roads.lanes[lane_id][0]
                        hit=current if role==1 else roads.project(lane_id,ego[5:8],ego[8])
                        if hit is None:continue
                        if role!=1:hit=dict(hit,lane_id=lane_id,error=float(relative_heading([ego[8]],hit['heading'])[0]))
                        curve,curve_valid=roads.curvature(lane_id,hit['segment'])
                        lead=roads.leader(hit,ego,visible);leaders[role]=lead
                        speed=float(lane.speed_limit_mph)*.44704
                        value=[hit['lateral'],hit['error'],curve,speed if speed>0 else 0,
                               lead['gap'],lead['closing'],1,int(speed>0),int(lead['valid']),int(curve_valid),int(lead['search_valid'])]
                        o['lane_summaries'][role-1]=value;o['lane_summaries_mask'][role-1]=True
                stats.update(current_lane=current['lane_id'] if current else None,roles=roles,leaders=leaders,
                             neighbor_candidates=neighbor_diagnostics,reference=ref_info)
                stats['partners']=dict(available=len(nearby),kept=min(len(nearby),self.layout.partners),truncated=max(0,len(nearby)-self.layout.partners))
                self.diagnostics.append(stats);output.append(self.layout.pack(o))
            roads._leader_cache=None
        # Retain only the current batch. Fifty thousand maps must not accumulate
        # full protobuf/topology objects over a long training run.
        live = {str(Path(state['map_path']).resolve()) for state in states}
        for key in list(self.maps):
            if key not in live:
                del self.maps[key]
                self.roads.pop(key, None)
        self.reference_frames=np.repeat([state['timestep'] for state in states],np.diff(offsets))
        self.reference_actions=np.stack(targets);self.reference_weights=np.stack(weights)
        return np.stack(output)
