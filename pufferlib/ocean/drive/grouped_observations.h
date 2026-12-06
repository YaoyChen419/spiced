#ifndef SPICED_GROUPED_OBSERVATIONS_IMPL_H
#define SPICED_GROUPED_OBSERVATIONS_IMPL_H
// Geometry slots and count-masked pools adapted from OpenGigaFlow drive.h (MIT), d4e4d9e.
typedef struct { float distance_sq; int index; int segment; } GroupedCandidate;

static void grouped_insert(GroupedCandidate *rows, int *count, int capacity,
                           float distance_sq, int index, int segment) {
    int at = *count;
    if (at == capacity) {
        if (distance_sq >= rows[at-1].distance_sq) return;
        at--;
    } else (*count)++;
    while (at > 0 && distance_sq < rows[at-1].distance_sq) {
        rows[at] = rows[at-1]; at--;
    }
    rows[at] = (GroupedCandidate){distance_sq,index,segment};
}

static void grouped_local(Entity *ego, float x, float y, float *out_x, float *out_y) {
    float dx=x-ego->x,dy=y-ego->y;
    *out_x=dx*ego->heading_x+dy*ego->heading_y;
    *out_y=-dx*ego->heading_y+dy*ego->heading_x;
}

static int og_control_affects(Drive *env, Entity *ego, int index) {
    IDMControl *control=&env->idm_map->controls[index];
    if (control->num_controlled_lanes==0) return 0;
    int lane=ego->reward_lane_idx;
    if (lane<0) return 0;
    if (cosf(ego->heading-control->heading)<=0.0f) return 0;
    for (int i=0;i<control->num_controlled_lanes;i++) {
        int controlled=control->controlled_lanes[i];
        if (controlled==lane) return 1;
        int from=env->idm_map->lane_to_graph_idx[lane];
        int to=env->idm_map->lane_to_graph_idx[controlled];
        if (from<0 || to<0) continue;
        float along=ego->reward_lane_s;
        float distance=env->idm_map->graph_distances[from*env->idm_map->graph_lane_count+to]-along;
        if (isfinite(distance) && distance>=-ego->length && distance<=GROUPED_CONTROL_LOOKAHEAD_M)
            return 1;
    }
    return 0;
}

static float grouped_goal_distance(Drive *env,int lane,int goal) {
    if (lane<0 || goal<0) return -1.0f;
    int from=env->idm_map->lane_to_graph_idx[lane],to=env->idm_map->lane_to_graph_idx[goal];
    if (from<0 || to<0) return -1.0f;
    return env->idm_map->graph_distances[from*env->idm_map->graph_lane_count+to];
}

static void grouped_segment(Entity *ego,IDMRoadElement *road,int segment,float *row) {
    float dx=road->x[segment+1]-road->x[segment],dy=road->y[segment+1]-road->y[segment];
    float length=hypotf(dx,dy),x,y;
    grouped_local(ego,0.5f*(road->x[segment]+road->x[segment+1]),
                   0.5f*(road->y[segment]+road->y[segment+1]),&x,&y);
    row[0]=x/GROUPED_XY_NORM_M;row[1]=y/GROUPED_XY_NORM_M;
    row[2]=(0.5f*(road->z[segment]+road->z[segment+1])-ego->z)/GROUPED_Z_NORM_M;
    row[3]=0.5f*length/10.0f;
    row[4]=(dx*ego->heading_x+dy*ego->heading_y)/length;
    row[5]=(-dx*ego->heading_y+dy*ego->heading_x)/length;
}

static void compute_grouped_observations(Drive *env) {
    memset(env->observations,0,(size_t)env->active_agent_count*GROUPED_OBS_SIZE*sizeof(float));
    IDMMap *map=env->idm_map;
    for (int i=0;i<env->active_agent_count;i++) {
        Entity *ego=&env->entities[env->active_agent_indices[i]];
        if (ego->removed || ego->x==INVALID_POSITION) continue;
        if (ego->reward_lane_idx<0) opengigaflow_reward_lane(env,ego);
        float *obs=env->observations+(size_t)i*GROUPED_OBS_SIZE;
        int lane_idx=ego->reward_lane_idx;
        float x,y;
        obs[0]=idm_signed_speed(ego)/GROUPED_SPEED_NORM_MPS;
        obs[1]=ego->width/5.0f;obs[2]=ego->length/10.0f;
        obs[3]=ego->reward_previous[3]/5.0f;obs[4]=ego->reward_previous[4]/4.0f;
        obs[5]=lane_idx>=0?clip(ego->reward_lane_distance/4.0f,-1.0f,1.0f):0.0f;
        obs[6]=lane_idx>=0?normalize_heading(ego->heading-ego->reward_lane_heading)/M_PI:0.0f;
        obs[7]=(lane_idx>=0 && map->roads[lane_idx].speed_limit>0.0f ?
                map->roads[lane_idx].speed_limit:OG_DEFAULT_SPEED_LIMIT_MPS)/GROUPED_SPEED_NORM_MPS;
        obs[8]=fminf(ego->observation_stopped_seconds/GROUPED_STOPPED_NORM_S,1.0f);
        obs[9]=clip(ego->reward_lane_curvature/0.2f,-1.0f,1.0f);
        obs[10]=(float)ego->type;
        grouped_local(ego,ego->goal_position_x,ego->goal_position_y,&x,&y);
        float goal_norm=fmaxf(GROUPED_GOAL_NORM_M,hypotf(x,y));
        obs[11]=x/goal_norm;obs[12]=y/goal_norm;
        int actor=env->active_agent_indices[i];
        obs[13]=(ego->goal_position_z-ego->z)/GROUPED_Z_NORM_M;
        const float conditions[15]={ego->lambda,-OG_COLLISION_COEF,-OG_OFFROAD_COEF,
            ego->reward_goal_cond,-OG_COLLISION_SPEED_COEF,-OG_STOP_LINE_COEF,-OG_STOP_LINE_COEF,
            OG_LANE_ALIGN_COEF,-OG_LANE_CENTER_COEF,-OG_COMFORT_COEF,OG_VELOCITY_COEF,
            -OG_TIMESTEP_COEF,-OG_REVERSE_COEF,-OG_OVERSPEED_COEF,OG_VEL_ALIGN_COEF};
        memcpy(obs+14,conditions,sizeof(conditions));
        int goal_lane=map->goal_lane_indices[actor];
        obs[29]=lane_idx>=0;obs[30]=goal_lane>=0;
        int offset=GROUPED_EGO_FEATURES;
        GroupedCandidate partners[MAX_AGENTS-1];int partner_count=0;
        int actor_count=env->active_agent_count+env->static_agent_count;
        for (int j=0;j<actor_count;j++) {
            int index=j<env->active_agent_count?env->active_agent_indices[j]:env->static_agent_indices[j-env->active_agent_count];
            Entity *other=&env->entities[index];
            if (other==ego || other->removed || other->x==INVALID_POSITION) continue;
            float dx=other->x-ego->x,dy=other->y-ego->y,dz=other->z-ego->z;
            if (dx*dx+dy*dy>2500.0f || fabsf(dz)>GROUPED_HEIGHT_RANGE_M) continue;
            grouped_insert(partners,&partner_count,MAX_AGENTS-1,dx*dx+dy*dy,index,0);
        }
        for (int j=0;j<partner_count;j++) {
            Entity *other=&env->entities[partners[j].index];float *row=obs+offset+j*GROUPED_PARTNER_FEATURES;
            grouped_local(ego,other->x,other->y,&x,&y);
            row[0]=x/GROUPED_XY_NORM_M;row[1]=y/GROUPED_XY_NORM_M;row[2]=(other->z-ego->z)/GROUPED_Z_NORM_M;
            row[3]=other->length/10.0f;row[4]=other->width/5.0f;
            row[5]=other->heading_x*ego->heading_x+other->heading_y*ego->heading_y;
            row[6]=other->heading_y*ego->heading_x-other->heading_x*ego->heading_y;
            row[7]=fminf(other->observation_stopped_seconds/GROUPED_STOPPED_NORM_S,1.0f);
            float vx=other->vx-ego->vx,vy=other->vy-ego->vy;
            row[8]=(vx*ego->heading_x+vy*ego->heading_y)/GROUPED_SPEED_NORM_MPS;
            row[9]=(-vx*ego->heading_y+vy*ego->heading_x)/GROUPED_SPEED_NORM_MPS;
            row[10]=(float)other->type;
        }
        offset+=(MAX_AGENTS-1)*GROUPED_PARTNER_FEATURES;
        GroupedCandidate lanes[GROUPED_LANE_SLOTS],boundaries[GROUPED_BOUNDARY_SLOTS],areas[GROUPED_AREA_SLOTS];
        int lane_count=0,boundary_count=0,area_count=0;
        for (int j=0;j<map->num_roads;j++) {
            IDMRoadElement *road=&map->roads[j];
            int kind=idm_is_lane_type(road->type)?0:(road->type>=10 && road->type<30?1:(road->type>=31 && road->type<=33?2:-1));
            if (kind<0) continue;
            for (int k=0;k+1<road->segment_length;k++) {
                grouped_local(ego,0.5f*(road->x[k]+road->x[k+1]),0.5f*(road->y[k]+road->y[k+1]),&x,&y);
                float dz=0.5f*(road->z[k]+road->z[k+1])-ego->z;
                if (x < -GROUPED_ROAD_BEHIND_M || x>GROUPED_ROAD_FRONT_M || fabsf(y)>GROUPED_ROAD_SIDE_M
                    || fabsf(dz)>GROUPED_HEIGHT_RANGE_M) continue;
                float dx=road->x[k+1]-road->x[k],dy=road->y[k+1]-road->y[k];
                if (dx*dx+dy*dy<=1e-6f) continue;
                if (kind==0) grouped_insert(lanes,&lane_count,GROUPED_LANE_SLOTS,x*x+y*y,j,k);
                else if (kind==1) grouped_insert(boundaries,&boundary_count,GROUPED_BOUNDARY_SLOTS,x*x+y*y,j,k);
                else grouped_insert(areas,&area_count,GROUPED_AREA_SLOTS,x*x+y*y,j,k);
            }
        }
        float ego_graph=grouped_goal_distance(env,lane_idx,goal_lane);
        for (int j=0;j<lane_count;j++) {
            GroupedCandidate c=lanes[j];IDMRoadElement *road=&map->roads[c.index];float *row=obs+offset+j*GROUPED_LANE_FEATURES;
            grouped_segment(ego,road,c.segment,row);
            row[6]=road->widths?0.5f*(road->widths[c.segment]+road->widths[c.segment+1])/5.0f:-1.0f;
            float distance=grouped_goal_distance(env,c.index,goal_lane);
            row[7]=distance<0.0f?-1.0f:(isfinite(distance)?clip(distance/GROUPED_GRAPH_NORM_M,0.0f,1.0f):1.0f);
            row[8]=-1.0f;
            if (distance>=0.0f && ego_graph>=0.0f) {
                if (isfinite(distance) && isfinite(ego_graph)) row[8]=clip((distance-ego_graph)/GROUPED_GRAPH_NORM_M,-1.0f,1.0f);
                else if (isfinite(distance)) row[8]=-1.0f;
                else if (isfinite(ego_graph)) row[8]=1.0f;
                else row[8]=0.0f;
            }
            row[9]=(road->speed_limit>0.0f?road->speed_limit:OG_DEFAULT_SPEED_LIMIT_MPS)/GROUPED_SPEED_NORM_MPS;
        }
        offset+=GROUPED_LANE_SLOTS*GROUPED_LANE_FEATURES;
        for (int j=0;j<boundary_count;j++) {
            GroupedCandidate c=boundaries[j];float *row=obs+offset+j*GROUPED_BOUNDARY_FEATURES;
            grouped_segment(ego,&map->roads[c.index],c.segment,row);
            row[6]=map->roads[c.index].type<20?0.0f:1.0f;
        }
        offset+=GROUPED_BOUNDARY_SLOTS*GROUPED_BOUNDARY_FEATURES;
        GroupedCandidate controls[GROUPED_CONTROL_SLOTS];int control_count=0;
        for (int j=0;j<map->num_controls;j++) {
            IDMControl *control=&map->controls[j];
            if ((control->type!=1 && control->type!=2) || !og_control_affects(env,ego,j)) continue;
            float dx=0.5f*(control->line[0]+control->line[3])-ego->x;
            float dy=0.5f*(control->line[1]+control->line[4])-ego->y;
            float dz=0.5f*(control->line[2]+control->line[5])-ego->z;
            if (dx*dx+dy*dy>GROUPED_CONTROL_RANGE_M*GROUPED_CONTROL_RANGE_M || fabsf(dz)>GROUPED_HEIGHT_RANGE_M) continue;
            grouped_insert(controls,&control_count,GROUPED_CONTROL_SLOTS,dx*dx+dy*dy,j,0);
        }
        for (int j=0;j<control_count;j++) {
            IDMControl *control=&map->controls[controls[j].index];float *row=obs+offset+j*GROUPED_CONTROL_FEATURES;
            grouped_local(ego,control->line[0],control->line[1],&x,&y);row[0]=x/GROUPED_XY_NORM_M;row[1]=y/GROUPED_XY_NORM_M;
            grouped_local(ego,control->line[3],control->line[4],&x,&y);row[2]=x/GROUPED_XY_NORM_M;row[3]=y/GROUPED_XY_NORM_M;
            row[4]=(0.5f*(control->line[2]+control->line[5])-ego->z)/GROUPED_Z_NORM_M;
            row[5]=cosf(control->heading-ego->heading);row[6]=sinf(control->heading-ego->heading);
            row[7]=(float)control->type;
            row[8]=control->type==1?(env->timestep<control->state_count?control->states[env->timestep]:4):
                (ego->reward_stop_target==controls[j].index && ego->reward_stop_completed?3:1);
        }
        offset+=GROUPED_CONTROL_SLOTS*GROUPED_CONTROL_FEATURES;
        for (int j=0;j<area_count;j++) {
            GroupedCandidate c=areas[j];float *row=obs+offset+j*GROUPED_AREA_FEATURES;
            grouped_segment(ego,&map->roads[c.index],c.segment,row);row[6]=(float)(map->roads[c.index].type-31);
        }
        offset+=GROUPED_AREA_SLOTS*GROUPED_AREA_FEATURES;
        obs[offset]=partner_count;obs[offset+1]=lane_count;obs[offset+2]=boundary_count;
        obs[offset+3]=control_count;obs[offset+4]=area_count;
    }
}
#endif
