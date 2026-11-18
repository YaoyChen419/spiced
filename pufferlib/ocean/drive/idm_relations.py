"""CPU adapters of PufferDrive 3.0 road geometry for raw WOMD lane records.

Source: Emerge-Lab/PufferDrive@73ffdcbbe8e0c37ad82e4785af84f42daba828be
drive.h: compute_lane_progress, lane_segment_distance_sq, find_lane_and_offroad,
compute_lane_curvature, check_obb_collision; idm.h: path sampling / leader query.
Differences: original WOMD IDs/segments, boundary-derived widths, no expert route,
only unique forward connections, and conservative ambiguity/visibility masks.

MIT License, Copyright (c) 2022 PufferAI
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
import numpy as np


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def project(points, position, heading=None, z_limit=2.):
    """3.0 clamped segment projection; original order resolves exact ties."""
    points=np.asarray(points,dtype=float);position=np.asarray(position,dtype=float)
    delta=np.diff(points[:,:2],axis=0);square=(delta*delta).sum(axis=1)
    valid=(square>1e-6)&(np.abs(points[:-1,2]-position[2])<=z_limit)
    if heading is not None:
        valid &= delta@np.array([np.cos(heading),np.sin(heading)])>=0
    if not valid.any():return None
    t=np.clip(((position[:2]-points[:-1,:2])*delta).sum(axis=1)/np.maximum(square,1e-30),0,1)
    closest=points[:-1,:2]+t[:,None]*delta
    d2=((closest-position[:2])**2).sum(axis=1);d2[~valid]=np.inf
    i=int(np.argmin(d2));length=np.sqrt(square)
    cross=delta[i,0]*(position[1]-points[i,1])-delta[i,1]*(position[0]-points[i,0])
    return dict(segment=i,t=float(t[i]),s=float(length[:i].sum()+t[i]*length[i]),
                distance=float(np.sqrt(d2[i])),lateral=float(-np.copysign(np.sqrt(d2[i]),cross)),
                heading=float(np.arctan2(delta[i,1],delta[i,0])),point=closest[i])


def curvature(points, segment):
    """Same adjacent-heading / segment-length definition as 3.0."""
    p=np.asarray(points,dtype=float);d=np.diff(p[:,:2],axis=0)
    if len(d)<2:return 0.,False
    nxt=segment+1 if segment<len(d)-1 else segment;prev=nxt-1
    length=float(np.linalg.norm(d[prev]))
    if length<1e-3 or np.linalg.norm(d[nxt])<1e-3:return 0.,False
    headings=np.arctan2(d[:,1],d[:,0])
    return float(wrap(headings[nxt]-headings[prev])/length),True


def boxes_overlap(center, heading, length, width, other):
    """3.0 SAT four-axis overlap, with the same 5 cm bbox margin idea."""
    axes=np.array([[np.cos(heading),np.sin(heading)],[-np.sin(heading),np.cos(heading)],
                   [np.cos(other[8]),np.sin(other[8])],[-np.sin(other[8]),np.cos(other[8])]])
    a=axes[:2];b=axes[2:];distance=np.abs(axes@(np.asarray(other[5:7])-center))
    radius_a=np.abs(axes@a.T)@np.array([length/2+.05,width/2+.05])
    radius_b=np.abs(axes@b.T)@np.array([other[12]/2+.05,other[11]/2+.05])
    return bool(np.all(distance<=radius_a+radius_b))


class RoadRelations:
    def __init__(self, scenario, height_tolerance=2.):
        self.features={m.id:m for m in scenario.map_features};self.lanes={};self.height=height_tolerance
        for m in scenario.map_features:
            if m.HasField('lane') and m.lane.type in (1,2) and len(m.lane.polyline)>=2:
                points=np.array([[p.x,p.y,p.z] for p in m.lane.polyline])
                self.lanes[m.id]=(m.lane,points)

    def match(self, actor, previous=None):
        if actor[4]:return None
        candidates=[]
        for lane_id,(_,points) in self.lanes.items():
            hit=project(points,actor[5:8],actor[8],self.height)
            if hit is None or hit['distance']>3*actor[11]:continue
            # 3.0 weighted 3-segment heading smoothing.
            delta=np.diff(points[:,:2],axis=0);heads=np.arctan2(delta[:,1],delta[:,0])
            average=0.;weight_sum=0.;i=hit['segment']
            for j in range(max(0,i-1),min(len(heads),i+2)):
                if np.linalg.norm(delta[j])<=1e-3:continue
                weight=2. if j==i else 1.
                if weight_sum==0:average=float(heads[j])
                else:average+=weight*float(wrap(heads[j]-average))/(weight_sum+weight)
                weight_sum+=weight
            error=float(wrap(actor[8]-average))
            if abs(error)>np.pi/2:continue
            score=.7*hit['distance']/4.+.3*abs(error)/np.pi
            if previous is not None and lane_id!=previous:score+=.05
            candidates.append((score,lane_id,dict(hit,lane_id=lane_id,heading=average,error=error)))
        candidates.sort(key=lambda x:(x[0],x[1]))
        if not candidates:return None
        # New validity guard: do not force a reference at unresolved crossings.
        if len(candidates)>1 and candidates[1][0]-candidates[0][0]<.01 and candidates[0][1]!=previous:return None
        return candidates[0][2]

    def width(self, lane_id, point_index):
        lane,points=self.lanes[lane_id];index=float(np.clip(point_index,0,len(points)-1));i=min(int(index),len(points)-2)
        position=points[i]+(index-i)*(points[i+1]-points[i])
        tangent=points[i+1,:2]-points[i,:2];norm=np.linalg.norm(tangent)
        if norm<=1e-3:return 0.,False
        normal=np.array([-tangent[1],tangent[0]])/norm;distances=[]
        for side,boundaries in [(1,lane.left_boundaries),(-1,lane.right_boundaries)]:
            found=[]
            for boundary in boundaries:
                if not boundary.lane_start_index<=point_index<=boundary.lane_end_index:continue
                feature=self.features.get(boundary.boundary_feature_id)
                if feature is None:continue
                kind=feature.WhichOneof('feature_data')
                if kind not in ('road_line','road_edge'):continue
                line=np.array([[p.x,p.y,p.z] for p in getattr(feature,kind).polyline])
                if len(line)<2:continue
                delta=np.diff(line[:,:2],axis=0);start=line[:-1,:2]-position[:2]
                denominator=normal[0]*delta[:,1]-normal[1]*delta[:,0]
                good=np.abs(denominator)>1e-8;safe=np.where(good,denominator,1.)
                signed=(start[:,0]*delta[:,1]-start[:,1]*delta[:,0])/safe
                t=(start[:,0]*normal[1]-start[:,1]*normal[0])/safe
                z=line[:-1,2]+t*np.diff(line[:,2])
                good &= (t>=0)&(t<=1)&(side*signed>.05)&(np.abs(signed)<10)&(np.abs(z-position[2])<=self.height)
                found.extend(np.abs(signed[good]).tolist())
            if not found:return 0.,False
            distances.append(min(found))
        return float(sum(distances)),True

    def roles(self, match):
        """Only same-direction, active-segment, explicitly crossable neighbours."""
        if match is None:return {},{}
        current=match['lane_id'];lane,points=self.lanes[current];index=match['segment']+match['t']
        roles={current:1};diagnostics={}
        for role,neighbors in [(2,lane.left_neighbors),(3,lane.right_neighbors)]:
            available=[]
            for neighbor in neighbors:
                if not all(neighbor.HasField(field) for field in ('feature_id','self_start_index','self_end_index','neighbor_start_index','neighbor_end_index')):continue
                if neighbor.feature_id==current or neighbor.feature_id not in self.lanes or not neighbor.self_start_index<=index<=neighbor.self_end_index:continue
                rules=[b.boundary_type for b in neighbor.boundaries if b.lane_start_index<=index<=b.lane_end_index]
                # Only broken white is unambiguously crossable here. Unknown/yellow
                # semantics do not become permission merely because geometry exists.
                if not rules or any(rule!=1 for rule in rules):continue
                other=self.lanes[neighbor.feature_id][1]
                i=match['segment'];position=points[i]+match['t']*(points[i+1]-points[i])
                hit=project(other,position,match['heading'],self.height)
                if hit is not None and neighbor.neighbor_start_index<=hit['segment']+hit['t']<=neighbor.neighbor_end_index:
                    available.append((hit['distance'],neighbor.feature_id))
            unique={lane_id for _,lane_id in available}
            if len(unique)==1:roles[next(iter(unique))]=role
            diagnostics[role]=len(unique)
        exits=[x for x in lane.exit_lanes if x in self.lanes]
        if len(exits)==1 and exits[0] not in roles:roles[exits[0]]=4
        return roles,diagnostics

    def path(self, match, lookahead):
        lane_id=match['lane_id'];progress=match['s'];result=[];visited=set();traveled=0.
        while lane_id not in visited:
            visited.add(lane_id);lane,points=self.lanes[lane_id]
            lengths=np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1);cum=np.r_[0.,np.cumsum(lengths)]
            for distance in np.arange(1.,lookahead+1e-4,1.):
                local_s=progress+distance-traveled
                if local_s<0 or local_s>cum[-1]:continue
                j=min(int(np.searchsorted(cum,local_s,side='right')-1),len(lengths)-1)
                if lengths[j]<1e-6:continue
                t=(local_s-cum[j])/lengths[j];point=points[j]+t*(points[j+1]-points[j])
                heading=np.arctan2(points[j+1,1]-points[j,1],points[j+1,0]-points[j,0])
                result.append((float(distance),point,float(heading),lane_id))
            traveled+=cum[-1]-progress
            if traveled>=lookahead:return result,True
            exits=[x for x in lane.exit_lanes if x in self.lanes and x not in visited]
            if len(exits)!=1:break
            next_id=exits[0]
            if np.linalg.norm(self.lanes[next_id][1][0]-points[-1])>2.:break
            lane_id=next_id;progress=0.
        return result,False

    def leader(self, match, ego, others):
        lookahead=float(np.clip(max(0.,ego[9]*np.cos(ego[8])+ego[10]*np.sin(ego[8]))*5,20,40))
        path,complete=self.path(match,lookahead)
        for distance,point,heading,_ in path:
            hits=[]
            for other in others:
                if other[0]==ego[0] or other[4]:continue
                if abs(other[7]-point[2])>self.height:continue
                if boxes_overlap(point[:2],heading,ego[12],ego[11],other):
                    speed=max(0.,other[9]*np.cos(heading)+other[10]*np.sin(heading))
                    hits.append((other[0],speed))
            if hits:
                actor,speed=min(hits,key=lambda item:(item[1],item[0]))
                own=max(0.,ego[9]*np.cos(heading)+ego[10]*np.sin(heading))
                # Source-compatible sampled box contact distance, not exact bumper gap.
                return dict(actor=actor,gap=distance,closing=own-speed,valid=True,search_valid=True)
        return dict(actor=None,gap=0.,closing=0.,valid=False,search_valid=complete)
