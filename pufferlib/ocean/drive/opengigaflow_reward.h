#ifndef SPICED_OPENGIGAFLOW_REWARD_H
#define SPICED_OPENGIGAFLOW_REWARD_H

// Fixed-coefficient formulas adapted from OpenGigaFlow drive.h (MIT), d4e4d9e.
// SPiCED owns actions, dynamics, goal handling, collision detection and observations.
static void opengigaflow_reset_reward(Drive *env, Entity *agent) {
    agent->reward_previous[0] = agent->vx;
    agent->reward_previous[1] = agent->vy;
    agent->reward_previous[2] = agent->heading;
    agent->reward_previous[3] = 0.0f;
    agent->reward_previous[4] = 0.0f;
    agent->reward_previous[5] = agent->x;
    agent->reward_previous[6] = agent->y;
    agent->reward_lane_idx = -1;
    agent->reward_lane_heading = 0.0f;
    agent->reward_lane_distance = 0.0f;
    agent->reward_lane_s = 0.0f;
    agent->reward_lane_curvature = 0.0f;
    agent->observation_stopped_seconds = 0.0f;
    agent->reward_light_latch = -1;
    agent->reward_stop_target = -1;
    agent->reward_stop_completed = 0;
    agent->reward_stop_last_failed = -1;
    agent->reward_stop_standstill = -1;
    (void)env;
}

static IDMLaneProjection opengigaflow_reward_lane(Drive *env, Entity *agent) {
    IDMLaneProjection best = {0};
    best.lane_idx = -1;
    best.dist_sq = INFINITY;
    float best_score = INFINITY;
    GridMapEntity candidates[MAX_ENTITIES_PER_CELL * 25];
    int count = checkNeighbors(env, agent->x, agent->y, candidates,
                              MAX_ENTITIES_PER_CELL * 25, collision_offsets, 25);
    int visited[env->idm_map->num_roads];
    memset(visited, 0, sizeof(visited));
    for (int i = 0; i < count; i++) {
        int lane_idx = candidates[i].entity_idx - env->num_objects;
        if (lane_idx < 0 || lane_idx >= env->idm_map->num_roads || visited[lane_idx]) continue;
        visited[lane_idx] = 1;
        IDMRoadElement *lane = &env->idm_map->roads[lane_idx];
        if (!idm_is_lane_type(lane->type)) continue;
        float nearest = INFINITY, nearest_t = 0.0f;
        int segment = -1;
        for (int j = 0; j + 1 < lane->segment_length; j++) {
            if (fabsf(agent->z - lane->z[j]) > 4.0f) continue;
            float dx = lane->x[j+1] - lane->x[j], dy = lane->y[j+1] - lane->y[j];
            float length_sq = dx*dx + dy*dy;
            if (length_sq <= 1e-6f) continue;
            float t = clip(((agent->x-lane->x[j])*dx + (agent->y-lane->y[j])*dy)/length_sq, 0.0f, 1.0f);
            float x = agent->x-lane->x[j]-t*dx, y = agent->y-lane->y[j]-t*dy;
            float distance = x*x+y*y;
            if (distance < nearest) { nearest=distance; nearest_t=t; segment=j; }
        }
        if (segment < 0 || sqrtf(nearest) > 3.0f*agent->width) continue;
        float heading=0.0f, total=0.0f;
        int start=segment>0?segment-1:segment;
        int end=segment<lane->segment_length-2?segment+1:lane->segment_length-2;
        for (int j=start;j<=end;j++) {
            float weight=j==segment?2.0f:1.0f;
            if (total==0.0f) heading=lane->headings[j];
            else heading+=weight*normalize_heading(lane->headings[j]-heading)/(total+weight);
            total+=weight;
        }
        float score=0.7f*sqrtf(nearest)/4.0f+0.3f*fabsf(normalize_heading(agent->heading-heading))/M_PI;
        if (agent->reward_lane_idx!=-1 && agent->reward_lane_idx!=lane_idx) score+=0.05f;
        if (score < best_score) {
            best_score=score;
            best.valid=1; best.lane_idx=lane_idx; best.segment_idx=segment;
            best.t=nearest_t; best.dist_sq=nearest;
            agent->reward_lane_heading=heading;
        }
    }
    agent->reward_lane_idx=best.lane_idx;
    agent->reward_lane_distance=0.0f;
    agent->reward_lane_s=0.0f;
    agent->reward_lane_curvature=0.0f;
    if (best.valid) {
        IDMRoadElement *road=&env->idm_map->roads[best.lane_idx];
        int j=best.segment_idx;
        float dx=road->x[j+1]-road->x[j],dy=road->y[j+1]-road->y[j];
        float cross=dx*(agent->y-road->y[j])-dy*(agent->x-road->x[j]);
        agent->reward_lane_distance=copysignf(sqrtf(best.dist_sq),-cross);
        if (road->cumulative_lengths)
            agent->reward_lane_s=road->cumulative_lengths[j]+best.t*(road->cumulative_lengths[j+1]-road->cumulative_lengths[j]);
        if (j+2<road->segment_length) {
            float span=hypotf(dx,dy);
            if (span>1e-6f) agent->reward_lane_curvature=normalize_heading(road->headings[j+1]-road->headings[j])/span;
        }
    }
    return best;
}

#include "opengigaflow_traffic_reward.h"

static void opengigaflow_traffic_reward(Drive *env, Entity *agent, int *red, int *stop) {
    int index = (int)(agent - env->entities);
    *red = *stop = 0;
    if (agent->offroad_state || agent->collision_state) return;
    *red = og_check_red_light_violation(env, index);
    if (!*red) *stop = og_update_stop_sign_state(env, index);
}

static void opengigaflow_dense_reward(Drive *env, int index) {
    Entity *agent = &env->entities[env->active_agent_indices[index]];
    if (agent->x == INVALID_POSITION)
        return;
    float speed = hypotf(agent->vx, agent->vy);
    float signed_speed = idm_signed_speed(agent);
    float dvx = (agent->vx - agent->reward_previous[0]) / env->dt;
    float dvy = (agent->vy - agent->reward_previous[1]) / env->dt;
    float a_long = dvx * agent->heading_x + dvy * agent->heading_y;
    float yaw_rate = normalize_heading(agent->heading - agent->reward_previous[2]) / env->dt;
    float a_lat = signed_speed * yaw_rate;
    float jerk_long = (a_long - agent->reward_previous[3]) / env->dt;
    float jerk_lat = (a_lat - agent->reward_previous[4]) / env->dt;
    int comfort = (fabsf(a_long) > OG_ACCEL_THRESHOLD_MPS2) + (fabsf(a_lat) > OG_ACCEL_THRESHOLD_MPS2)
        + (fabsf(jerk_long) > OG_JERK_THRESHOLD_MPS3 || fabsf(jerk_lat) > OG_JERK_THRESHOLD_MPS3);
    IDMLaneProjection projection = opengigaflow_reward_lane(env, agent);
    float cos_theta = 0.0f;
    float lane_distance = 4.0f;
    float speed_limit = OG_DEFAULT_SPEED_LIMIT_MPS;
    if (projection.valid) {
        IDMRoadElement *lane = &env->idm_map->roads[projection.lane_idx];
        cos_theta = cosf(normalize_heading(agent->heading-agent->reward_lane_heading));
        lane_distance = sqrtf(projection.dist_sq);
        if (lane->speed_limit > 0.0f)
            speed_limit = lane->speed_limit;
    }
    float theta = acosf(clip(cos_theta, -1.0f, 1.0f));
    float component[OG_REWARD_COUNT] = {0};
    int red, stop;
    opengigaflow_traffic_reward(env, agent, &red, &stop);
    component[2] = !(agent->offroad_state || agent->collision_state) && red ? -OG_STOP_LINE_COEF : 0.0f;
    component[3] = !(agent->offroad_state || agent->collision_state || red) && stop ? -OG_STOP_LINE_COEF : 0.0f;
    component[5] = OG_LANE_ALIGN_COEF * env->dt * (fminf(cos_theta, 0.0f)
        + OG_VEL_ALIGN_COEF * fminf(cos_theta * signed_speed, 0.0f) + 0.0025f * (1.0f - theta / (M_PI / 2.0f)));
    component[6] = -OG_LANE_CENTER_COEF * env->dt * ((cos_theta > 0.5f) * lane_distance - 0.05f / expf(lane_distance - 0.5f));
    component[7] = -OG_COMFORT_COEF * comfort;
    component[8] = OG_VELOCITY_COEF * env->dt * (projection.valid && signed_speed > OG_PROGRESS_MIN_SPEED_MPS ? fmaxf(cos_theta, 0.0f) : 0.0f);
    component[9] = speed > 0.01f || hypotf(a_long, a_lat) > 0.01f ? -OG_TIMESTEP_COEF * env->dt : 0.0f;
    component[10] = signed_speed < -0.01f ? -OG_REVERSE_COEF * env->dt : 0.0f;
    component[11] = speed > speed_limit ? -OG_OVERSPEED_COEF * env->dt : 0.0f;
    for (int k = 2; k < OG_REWARD_COUNT; k++) {
        env->rewards[index] += component[k];
        env->logs[index].episode_return += component[k];
        env->logs[index].opengigaflow_rewards[k] += component[k];
    }
    agent->reward_previous[0] = agent->vx;
    agent->reward_previous[1] = agent->vy;
    agent->reward_previous[2] = agent->heading;
    agent->reward_previous[3] = a_long;
    agent->reward_previous[4] = a_lat;
    agent->reward_previous[5] = agent->x;
    agent->reward_previous[6] = agent->y;
}
#endif
