"""CPU observation producer for current simulator states and enhanced static maps.

No actor/reference decisions or expert trajectories are accessed. Lane roles,
widths, matching summaries and reference states remain explicitly invalid until
those modules are implemented. New physical channels are not normalized yet.
"""
from pathlib import Path
import numpy as np
from tools.waymo_task_clustering.enhanced_bin import read
from tools.waymo_task_clustering.observation_schema import ObservationLayout, SCHEMA_VERSION
from tools.waymo_task_clustering.observation_geometry import ego_frame, relative_velocity, relative_heading, preserve_baseline


class ObservationProducer:
    def __init__(self, layout=None, radius=50., height_tolerance=2.):
        self.layout=layout or ObservationLayout()
        self.radius=float(radius); self.height_tolerance=float(height_tolerance)
        if self.radius<=0 or self.height_tolerance<0: raise ValueError('Invalid observation window')
        self.maps={}; self.previous={}; self.diagnostics=[]

    def reset(self):
        self.previous.clear()

    def metadata(self, path):
        key=str(Path(path).resolve())
        if key not in self.maps:
            scenario,_=read(path)
            # Permanently remove every vehicle trajectory and prediction field.
            scenario.ClearField('tracks'); scenario.ClearField('tracks_to_predict')
            scenario.ClearField('objects_of_interest'); scenario.ClearField('timestamps_seconds')
            self.maps[key]=scenario
        return self.maps[key]

    def _near(self, points, ego):
        local=ego_frame(points,ego[5:8],ego[8])
        valid=(np.linalg.norm(local[:,:2],axis=1)<=self.radius)&(np.abs(local[:,2])<=self.height_tolerance)
        return local,valid

    def _static(self, o, scenario, ego, frame):
        lanes=[];edges=[];controls=[]
        for feature in scenario.map_features:
            kind=feature.WhichOneof('feature_data')
            if kind=='lane':
                points=np.array([[p.x,p.y,p.z] for p in feature.lane.polyline])
                if len(points)<2:continue
                local,valid=self._near(points,ego)
                indices=np.flatnonzero(valid)
                if not len(indices):continue
                # Nearest local segment windows preserve ORIGINAL point order.
                nearest=int(indices[np.argmin(np.linalg.norm(local[indices,:2],axis=1))])
                start=nearest
                for _ in range(2):
                    if start>0 and valid[start-1]:start-=1
                end=nearest+1
                while end<len(valid) and valid[end]:end+=1
                selected=np.arange(start,min(end,start+self.layout.points_per_lane))
                lanes.append((float(np.linalg.norm(local[nearest,:2])),feature.id,local,selected,feature.lane))
            elif kind in ('road_edge','road_line'):
                element=getattr(feature,kind);points=np.array([[p.x,p.y,p.z] for p in element.polyline])
                if len(points)<2:continue
                local,valid=self._near(points,ego)
                for i in range(len(points)-1):
                    if not (valid[i] and valid[i+1]):continue
                    delta=local[i+1,:2]-local[i,:2]
                    if np.linalg.norm(delta)<=1e-6:continue
                    # Type namespace: edge subtype 1..2, line subtype 101..108.
                    subtype=int(element.type)+(100 if kind=='road_line' else 0)
                    edges.append((float(np.linalg.norm(local[i,:2])),feature.id,i,
                        [local[i,0],local[i,1],np.arctan2(delta[1],delta[0]),np.linalg.norm(delta),subtype,0,0]))
            elif kind=='stop_sign':
                if not feature.stop_sign.HasField('position'):continue
                local,valid=self._near([[feature.stop_sign.position.x,feature.stop_sign.position.y,feature.stop_sign.position.z]],ego)
                if valid[0]:controls.append((float(np.linalg.norm(local[0,:2])),feature.id,[*local[0,:2],1,0,0,0,0]))
        lanes.sort(key=lambda x:(x[0],x[1]));edges.sort(key=lambda x:x[:3])
        for i,(_,_,local,selected,lane) in enumerate(lanes[:self.layout.lanes]):
            for j,k in enumerate(selected):
                a=max(0,k-1);b=min(len(local)-1,k+1);delta=local[b,:2]-local[a,:2]
                if np.linalg.norm(delta)<=1e-6:continue
                speed=float(lane.speed_limit_mph)*.44704
                o['lanes'][i,j]=[*local[k],np.arctan2(delta[1],delta[0]),0,0,speed if speed>0 else 0,int(speed>0),0,0]
                o['lanes_mask'][i,j]=True
        for i,entry in enumerate(edges[:self.layout.boundaries]):
            o['boundaries'][i]=entry[3];o['boundaries_mask'][i]=True
        # Only the current signal frame; past/future states never enter outputs.
        if 0<=frame<len(scenario.dynamic_map_states):
            for signal in scenario.dynamic_map_states[frame].lane_states:
                if not signal.HasField('stop_point'):continue
                point=signal.stop_point;local,valid=self._near([[point.x,point.y,point.z]],ego)
                if valid[0]:controls.append((float(np.linalg.norm(local[0,:2])),signal.lane,[*local[0,:2],2,int(signal.state),int(signal.state!=0),0,0]))
        controls.sort(key=lambda x:x[:2])
        for i,entry in enumerate(controls[:self.layout.controls]):
            o['controls'][i]=entry[2];o['controls_mask'][i]=True
        return {name:dict(available=n,kept=min(n,cap),truncated=max(0,n-cap)) for name,n,cap in
                [('lanes',len(lanes),self.layout.lanes),('boundaries',len(edges),self.layout.boundaries),('controls',len(controls),self.layout.controls)]}

    def build(self, states, baseline, offsets, dt, previous_actions=None):
        output=[];self.diagnostics=[]
        for world,(state,lo,hi) in enumerate(zip(states,offsets[:-1],offsets[1:])):
            scenario=self.metadata(state['map_path']);frame=state['timestep']
            actors={row[0]:row for row in state['actors']}
            active=state['active_indices']
            if len(active)!=hi-lo:raise ValueError('Native observation ordering differs from active state')
            for slot,index in enumerate(active,lo):
                ego=actors[index];o=preserve_baseline(self.layout.empty(),baseline[slot])
                key=(world,state['map_path'],ego[1]);old=self.previous.get(key)
                if ego[4]:
                    self.previous.pop(key,None);output.append(self.layout.pack(o));self.diagnostics.append({'removed':True});continue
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
                nearby=[]
                for other in actors.values():
                    if other[0]==index or other[4]:continue
                    local,valid=self._near([other[5:8]],ego)
                    if not valid[0]:continue
                    velocity=relative_velocity([other[9:11]],ego[9:11],ego[8])[0]
                    heading=relative_heading([other[8]],ego[8])[0]
                    nearby.append((float(np.linalg.norm(local[0,:2])),other[0],[*local[0,:2],*velocity,heading,other[12],other[11],other[2],0,0]))
                nearby.sort(key=lambda x:x[:2])
                for j,entry in enumerate(nearby[:self.layout.partners]):o['partners'][j]=entry[2];o['partners_mask'][j]=True
                stats=self._static(o,scenario,ego,frame)
                stats['partners']=dict(available=len(nearby),kept=min(len(nearby),self.layout.partners),truncated=max(0,len(nearby)-self.layout.partners))
                self.diagnostics.append(stats);output.append(self.layout.pack(o))
        return np.stack(output)
