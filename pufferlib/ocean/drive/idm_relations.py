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


def forward_speed(actor, heading):
    """Nonnegative longitudinal speed on the explicitly supplied tangent (m/s)."""
    return max(0.,float(actor[9]*np.cos(heading)+actor[10]*np.sin(heading)))


def polyline_geometry(points):
    points=np.asarray(points,dtype=float)
    delta=np.diff(points[:,:2],axis=0);square=(delta*delta).sum(axis=1)
    length=np.sqrt(square)
    return dict(points=points,delta=delta,square=square,length=length,
                cumulative=np.r_[0.,np.cumsum(length)],nonzero=np.flatnonzero(square>1e-6),
                headings=np.arctan2(delta[:,1],delta[:,0]))


class RoadSpatialIndex:
    """3.0-style coarse spatial candidates; exact existing filters remain final."""
    def __init__(self, records, cell_size=50.):
        self.cell_size=cell_size;self.cells={}
        for index,points in records:
            lower=np.floor(points[:,:2].min(axis=0)/cell_size).astype(int)
            upper=np.floor(points[:,:2].max(axis=0)/cell_size).astype(int)
            for x in range(lower[0],upper[0]+1):
                for y in range(lower[1],upper[1]+1):
                    self.cells.setdefault((x,y),[]).append(index)

    def query(self, position, radius):
        # Conservative for float32 ego-frame window tests at cell/radius edges.
        radius+=max(1e-4,abs(radius)*1e-6)
        lower=np.floor((np.asarray(position[:2])-radius)/self.cell_size).astype(int)
        upper=np.floor((np.asarray(position[:2])+radius)/self.cell_size).astype(int)
        found=set()
        for x in range(lower[0],upper[0]+1):
            for y in range(lower[1],upper[1]+1):found.update(self.cells.get((x,y),()))
        return sorted(found)  # Original feature order also resolves geometric ties.


def project(points, position, heading=None, z_limit=2., *, geometry=None):
    """3.0 clamped segment projection; original order resolves exact ties."""
    geometry=polyline_geometry(points) if geometry is None else geometry
    points=geometry['points'];position=np.asarray(position,dtype=float)
    delta=geometry['delta'];square=geometry['square']
    valid=(square>1e-6)&(np.abs(points[:-1,2]-position[2])<=z_limit)
    if heading is not None:
        valid &= delta@np.array([np.cos(heading),np.sin(heading)])>=0
    if not valid.any():return None
    raw_t=((position[:2]-points[:-1,:2])*delta).sum(axis=1)/np.maximum(square,1e-30)
    t=np.clip(raw_t,0,1)
    closest=points[:-1,:2]+t[:,None]*delta
    d2=((closest-position[:2])**2).sum(axis=1);d2[~valid]=np.inf
    i=int(np.argmin(d2));length=geometry['length']
    cross=delta[i,0]*(position[1]-points[i,1])-delta[i,1]*(position[0]-points[i,0])
    nonzero=geometry['nonzero']
    within_extent=not ((i==nonzero[0] and raw_t[i]<0) or (i==nonzero[-1] and raw_t[i]>1))
    # Matching distance includes endpoint overshoot; lateral motion must not.
    return dict(segment=i,t=float(t[i]),s=float(length[:i].sum()+t[i]*length[i]),
                lateral_offset=float(-cross/length[i]),within_extent=bool(within_extent),
                distance=float(np.sqrt(d2[i])),lateral=float(-np.copysign(np.sqrt(d2[i]),cross)),
                heading=float(np.arctan2(delta[i,1],delta[i,0])),point=closest[i])


def curvature(points, segment, *, geometry=None):
    """Same adjacent-heading / segment-length definition as 3.0."""
    geometry=polyline_geometry(points) if geometry is None else geometry
    d=geometry['delta']
    if len(d)<2:return 0.,False
    nxt=segment+1 if segment<len(d)-1 else segment;prev=nxt-1
    length=float(geometry['length'][prev])
    if length<1e-3 or geometry['length'][nxt]<1e-3:return 0.,False
    headings=geometry['headings']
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
        self._leader_cache=None;self._width_cache={};self.geometry={}
        self.static_features=list(scenario.map_features);records=[]
        for index,m in enumerate(self.static_features):
            kind=m.WhichOneof('feature_data')
            if kind in ('lane','road_edge','road_line'):
                points=np.array([[p.x,p.y,p.z] for p in getattr(m,kind).polyline])
                if len(points)<2:continue
                self.geometry[m.id]=polyline_geometry(points);records.append((index,points))
                if kind=='lane' and m.lane.type in (1,2):self.lanes[m.id]=(m.lane,points)
            elif kind=='stop_sign' and m.stop_sign.HasField('position'):
                p=m.stop_sign.position
                records.append((index,np.array([[p.x,p.y,p.z]])))
        self.spatial_index=RoadSpatialIndex(records)

    def nearby_features(self, position, radius):
        return [self.static_features[i] for i in self.spatial_index.query(position,radius)]

    def project(self, lane_id, position, heading=None):
        return project(self.lanes[lane_id][1],position,heading,self.height,geometry=self.geometry[lane_id])

    def longitudinal_speed(self, match, actor):
        # Matching smooths headings for scoring; speed uses the actual local segment.
        heading=self.geometry[match['lane_id']]['headings'][match['segment']]
        return forward_speed(actor,heading)

    def curvature(self, lane_id, segment):
        return curvature(self.lanes[lane_id][1],segment,geometry=self.geometry[lane_id])

    def match(self, actor, previous=None):
        if actor[4]:return None
        candidates=[]
        for feature in self.nearby_features(actor[5:8],3*actor[11]):
            lane_id=feature.id
            if lane_id not in self.lanes:continue
            hit=self.project(lane_id,actor[5:8],actor[8])
            if hit is None or hit['distance']>3*actor[11]:continue
            # 3.0 weighted 3-segment heading smoothing.
            geometry=self.geometry[lane_id];heads=geometry['headings']
            average=0.;weight_sum=0.;i=hit['segment']
            for j in range(max(0,i-1),min(len(heads),i+2)):
                if geometry['length'][j]<=1e-3:continue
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
        key=(lane_id,float(point_index))
        if key not in self._width_cache:self._width_cache[key]=self._compute_width(lane_id,point_index)
        return self._width_cache[key]

    def _compute_width(self, lane_id, point_index):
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
                geometry=self.geometry.get(feature.id)
                if geometry is None:continue
                line=geometry['points'];delta=geometry['delta'];start=line[:-1,:2]-position[:2]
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
                i=match['segment'];position=points[i]+match['t']*(points[i+1]-points[i])
                hit=self.project(neighbor.feature_id,position,match['heading'])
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
            geometry=self.geometry[lane_id];lengths=geometry['length'];cum=geometry['cumulative']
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
        if self._leader_cache is None:return self._find_leader(match,ego,others)
        # All inputs affecting the path/boxes are part of the same-build key.
        key=(match['lane_id'],match['s'],match['segment'],tuple(ego),tuple(tuple(row) for row in others))
        if key not in self._leader_cache:
            self._leader_cache[key]=self._find_leader(match,ego,others)
        return self._leader_cache[key]

    def _find_leader(self, match, ego, others):
        lookahead=float(np.clip(forward_speed(ego,ego[8])*5,20,40))
        own=self.longitudinal_speed(match,ego)
        path,complete=self.path(match,lookahead)
        for distance,point,heading,_ in path:
            hits=[]
            for other in others:
                if other[0]==ego[0] or other[4]:continue
                if abs(other[7]-point[2])>self.height:continue
                if boxes_overlap(point[:2],heading,ego[12],ego[11],other):
                    speed=forward_speed(other,heading)
                    hits.append((other[0],speed))
            if hits:
                actor,speed=min(hits,key=lambda item:(item[1],item[0]))
                # Source-compatible sampled box contact distance, not exact bumper gap.
                return dict(actor=actor,gap=distance,leader_speed=speed,closing=own-speed,valid=True,search_valid=True)
        return dict(actor=None,gap=0.,leader_speed=0.,closing=0.,valid=False,search_valid=complete)
