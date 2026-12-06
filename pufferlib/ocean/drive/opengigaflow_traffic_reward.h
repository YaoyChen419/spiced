// Adapted from OpenGigaFlow drive.h and constants.h (MIT), d4e4d9e.
#ifndef SPICED_OG_TRAFFIC_REWARD_H
#define SPICED_OG_TRAFFIC_REWARD_H
#define OG_TRAFFIC_CONTROL_TYPE_NONE 0
#define OG_TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT 1
#define OG_TRAFFIC_CONTROL_TYPE_STOP_SIGN 2
#define OG_TRAFFIC_CONTROL_TYPE_YIELD_SIGN 3
#define OG_TRAFFIC_CONTROL_STATE_UNKNOWN 0
#define OG_TRAFFIC_CONTROL_STATE_RED 1
#define OG_TRAFFIC_CONTROL_STATE_YELLOW 2
#define OG_TRAFFIC_CONTROL_STATE_GREEN 3
#define OG_TRAFFIC_CONTROL_STATE_OFF 4
#define OG_RED_LIGHT_TRIGGER_DIST_SQ (30.0f * 30.0f)
#define OG_RED_LIGHT_LATERAL_EXTENSION_M 15.0f // Beyond each stop line endpoint, so the line cannot be driven around
#define OG_RED_LIGHT_ENTER_HEADING_THRESHOLD (M_PI / 2.0f)
#define OG_RED_LIGHT_TAIL_CLEARANCE_M 1.0f // CARLA's RunningRedLightTest scores the tail down to 1 m behind the rear edge
#define OG_STOP_SIGN_PROXIMITY_DIST_SQ (20.0f * 20.0f)
#define OG_STOP_SIGN_TRIGGER_HALF_DEPTH_M 1.7f // CARLA traffic.stop trigger volume half extent along the lane
#define OG_STOP_SIGN_AFFECTED_BOX_SCALE 1.2f
#define OG_STOP_SIGN_STOP_SPEED_MPS 0.1f
#define OG_STOP_SIGN_REVERSING_SPEED_MPS 0.17f
#define OG_STOP_SIGN_APPROACH_HEADING_THRESHOLD (M_PI / 4.0f)
#define OG_STOP_SIGN_LATERAL_EXTENSION_M 17.5f // Five lane widths beyond each endpoint, cannot be driven around
#define OG_Z_BUFFER 4.0f
#define OG_RED_LIGHT_IDX 2
#define OG_STOP_SIGN_IDX 3
static void og_compute_bounding_box_corners(
    float x,
    float y,
    float cos_h,
    float sin_h,
    float half_l,
    float half_w,
    float corners[4][2]) {
    static const float offsets[4][2] = {{1, 1}, {1, -1}, {-1, -1}, {-1, 1}};
    for (int i = 0; i < 4; i++) {
        corners[i][0] = x + (offsets[i][0] * half_l * cos_h - offsets[i][1] * half_w * sin_h);
        corners[i][1] = y + (offsets[i][0] * half_l * sin_h + offsets[i][1] * half_w * cos_h);
    }
}

static inline void og_compute_agent_corners(const Entity *agent, float corners[4][2]) {
    og_compute_bounding_box_corners(
        agent->x,
        agent->y,
        agent->heading_x,
        agent->heading_y,
        agent->length / 2.0f,
        agent->width / 2.0f,
        corners);
}


static bool og_check_corner_boxes_overlap(float corners_a[4][2], float corners_b[4][2], float axes[4][2]) {
    for (int i = 0; i < 4; i++) {
        float min_a = INFINITY, max_a = -INFINITY;
        float min_b = INFINITY, max_b = -INFINITY;
        for (int j = 0; j < 4; j++) {
            float proj_a = corners_a[j][0] * axes[i][0] + corners_a[j][1] * axes[i][1];
            min_a = fminf(min_a, proj_a);
            max_a = fmaxf(max_a, proj_a);
            float proj_b = corners_b[j][0] * axes[i][0] + corners_b[j][1] * axes[i][1];
            min_b = fminf(min_b, proj_b);
            max_b = fmaxf(max_b, proj_b);
        }
        if (max_a < min_b || min_a > max_b) {
            return false;
        }
    }
    return true;
}

typedef struct {
    float mid_x;
    float mid_y;
    float along_x; // unit travel direction, normal to the stop line
    float along_y;
    float half_len;
} og_StopLineFrame;

static bool og_compute_stop_line_frame(IDMControl *tc, og_StopLineFrame *frame) {
    float line_dx = tc->line[3] - tc->line[0];
    float line_dy = tc->line[4] - tc->line[1];
    float line_len = sqrtf(line_dx * line_dx + line_dy * line_dy);
    if (line_len <= 0.0f) {
        return false;
    }
    float along_x = -line_dy / line_len;
    float along_y = line_dx / line_len;
    if (along_x * cosf(tc->heading) + along_y * sinf(tc->heading) < 0.0f) {
        along_x = -along_x;
        along_y = -along_y;
    }
    frame->mid_x = (tc->line[0] + tc->line[3]) * 0.5f;
    frame->mid_y = (tc->line[1] + tc->line[4]) * 0.5f;
    frame->along_x = along_x;
    frame->along_y = along_y;
    frame->half_len = 0.5f * line_len;
    return true;
}

// directed segment a->b crosses the line in its travel direction (a before it, b at or past); |offset| along the line
static bool og_segment_crosses_stop_line_frame(
    const og_StopLineFrame *frame,
    float a_x,
    float a_y,
    float b_x,
    float b_y,
    float *abs_lateral_m) {
    float s_a = (a_x - frame->mid_x) * frame->along_x + (a_y - frame->mid_y) * frame->along_y;
    float s_b = (b_x - frame->mid_x) * frame->along_x + (b_y - frame->mid_y) * frame->along_y;
    if (!(s_a < 0.0f && s_b >= 0.0f)) {
        return false;
    }
    float crossing_frac = s_a / (s_a - s_b);
    float cross_x = a_x + crossing_frac * (b_x - a_x);
    float cross_y = a_y + crossing_frac * (b_y - a_y);
    *abs_lateral_m = fabsf((cross_x - frame->mid_x) * frame->along_y - (cross_y - frame->mid_y) * frame->along_x);
    return true;
}

static bool og_segment_crosses_stop_line(IDMControl *tc, float a_x, float a_y, float b_x, float b_y) {
    og_StopLineFrame frame;
    float abs_lateral_m;
    return og_compute_stop_line_frame(tc, &frame)
        && og_segment_crosses_stop_line_frame(&frame, a_x, a_y, b_x, b_y, &abs_lateral_m)
        && abs_lateral_m <= frame.half_len + OG_RED_LIGHT_LATERAL_EXTENSION_M;
}

// include_yellow: spawn probe, a yellow line has to be cleared before red just like a red one
static bool og_check_red_light_footprint(Drive *env, Entity *agent, bool include_yellow) {
    // On red the line may not lie between the tail clearance point and the front edge, moving or standing
    bool eval_semantics = false;
    float front_offset_m = 0.5f * agent->length + (eval_semantics ? 0.0f : 0.3f);
    float rear_offset_m = 0.5f * agent->length + OG_RED_LIGHT_TAIL_CLEARANCE_M;
    float front_x = agent->x + front_offset_m * agent->heading_x;
    float front_y = agent->y + front_offset_m * agent->heading_y;
    float rear_x = agent->x - rear_offset_m * agent->heading_x;
    float rear_y = agent->y - rear_offset_m * agent->heading_y;
    // one violation per stay: nothing fires while the footprint is on the latched line, re-armed once it has left
    bool was_latched = agent->reward_light_latch != -1;
    if (was_latched) {
        IDMControl *latched_light = &env->idm_map->controls[agent->reward_light_latch];
        if (og_segment_crosses_stop_line(latched_light, rear_x, rear_y, front_x, front_y)) {
            return false;
        }
        agent->reward_light_latch = -1;
    }
    for (int i = 0; i < env->idm_map->num_controls; i++) {
        IDMControl *tc = &env->idm_map->controls[i];
        if (tc->type != OG_TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT || !og_control_affects(env, agent, i)) {
            continue;
        }
        if (env->timestep >= tc->state_count) {
            continue;
        }
        int light_state = tc->states[env->timestep];
        if (light_state != OG_TRAFFIC_CONTROL_STATE_RED
            && !(include_yellow && light_state == OG_TRAFFIC_CONTROL_STATE_YELLOW)) {
            continue;
        }
        float mid_x = (tc->line[0] + tc->line[3]) * 0.5f;
        float mid_y = (tc->line[1] + tc->line[4]) * 0.5f;
        float dx = agent->x - mid_x;
        float dy = agent->y - mid_y;
        if (dx * dx + dy * dy > OG_RED_LIGHT_TRIGGER_DIST_SQ) {
            continue;
        }
        float mid_z = (tc->line[2] + tc->line[5]) * 0.5f;
        if (fabsf(agent->z - mid_z) > OG_Z_BUFFER) {
            continue;
        }
        if (fabsf(normalize_heading(agent->heading - tc->heading)) >= OG_RED_LIGHT_ENTER_HEADING_THRESHOLD) {
            continue;
        }
        if (!og_segment_crosses_stop_line(tc, rear_x, rear_y, front_x, front_y)) {
            continue;
        }
        agent->reward_light_latch = i;
        return !was_latched; // an overlapping red line takes over the latch without a second violation
    }
    return false;
}

static bool og_check_red_light_violation(Drive *env, int agent_idx) {
    return og_check_red_light_footprint(env, &env->entities[agent_idx], false);
}

// RunStopSign2 acquisition: the path ahead reaches the scaled trigger box within 20 m, never while reversing
static int og_find_stop_sign_target(Drive *env, Entity *agent) {
    if (idm_signed_speed(agent) < -OG_STOP_SIGN_REVERSING_SPEED_MPS) {
        return -1;
    }
    int target_idx = -1;
    float target_dist_sq = OG_STOP_SIGN_PROXIMITY_DIST_SQ;
    for (int i = 0; i < env->idm_map->num_controls; i++) {
        IDMControl *tc = &env->idm_map->controls[i];
        if (tc->type != OG_TRAFFIC_CONTROL_TYPE_STOP_SIGN || !og_control_affects(env, agent, i) || i == agent->reward_stop_last_failed) {
            continue;
        }
        float mid_z = (tc->line[2] + tc->line[5]) * 0.5f;
        if (fabsf(agent->z - mid_z) > OG_Z_BUFFER) {
            continue;
        }
        og_StopLineFrame frame;
        if (!og_compute_stop_line_frame(tc, &frame)) {
            continue;
        }
        float dx = agent->x - frame.mid_x;
        float dy = agent->y - frame.mid_y;
        float dist_sq = dx * dx + dy * dy;
        if (dist_sq >= target_dist_sq) {
            continue;
        }
        if (fabsf(normalize_heading(agent->heading - tc->heading)) > OG_STOP_SIGN_APPROACH_HEADING_THRESHOLD) {
            continue;
        }
        float along = dx * frame.along_x + dy * frame.along_y;
        float across = dx * frame.along_y - dy * frame.along_x;
        if (along > OG_STOP_SIGN_AFFECTED_BOX_SCALE * OG_STOP_SIGN_TRIGGER_HALF_DEPTH_M
            || fabsf(across) > OG_STOP_SIGN_AFFECTED_BOX_SCALE * frame.half_len) {
            continue;
        }
        target_idx = i;
        target_dist_sq = dist_sq;
    }
    return target_idx;
}

static bool og_check_agent_in_stop_sign_box(Entity *agent, og_StopLineFrame *frame) {
    float agent_corners[4][2];
    og_compute_agent_corners(agent, agent_corners);
    float box_corners[4][2];
    og_compute_bounding_box_corners(
        frame->mid_x,
        frame->mid_y,
        frame->along_x,
        frame->along_y,
        OG_STOP_SIGN_TRIGGER_HALF_DEPTH_M,
        frame->half_len,
        box_corners);
    float axes[4][2]
        = {{agent->heading_x, agent->heading_y},
           {-agent->heading_y, agent->heading_x},
           {frame->along_x, frame->along_y},
           {-frame->along_y, frame->along_x}};
    return og_check_corner_boxes_overlap(agent_corners, box_corners, axes);
}

static bool og_stop_sign_beyond_proximity(Drive *env, Entity *agent, int element_idx) {
    IDMControl *tc = &env->idm_map->controls[element_idx];
    float dx = agent->x - (tc->line[0] + tc->line[3]) * 0.5f;
    float dy = agent->y - (tc->line[1] + tc->line[4]) * 0.5f;
    return dx * dx + dy * dy > OG_STOP_SIGN_PROXIMITY_DIST_SQ;
}

// A standstill inside a sign's trigger box is remembered so it still counts once that sign becomes the target
static int og_find_stop_sign_standstill(Drive *env, Entity *agent) {
    if (hypotf(agent->vx, agent->vy) >= OG_STOP_SIGN_STOP_SPEED_MPS) {
        return -1;
    }
    for (int i = 0; i < env->idm_map->num_controls; i++) {
        IDMControl *tc = &env->idm_map->controls[i];
        if (tc->type != OG_TRAFFIC_CONTROL_TYPE_STOP_SIGN || !og_control_affects(env, agent, i) || og_stop_sign_beyond_proximity(env, agent, i)) {
            continue;
        }
        float mid_z = (tc->line[2] + tc->line[5]) * 0.5f;
        if (fabsf(agent->z - mid_z) > OG_Z_BUFFER) {
            continue;
        }
        og_StopLineFrame frame;
        if (og_compute_stop_line_frame(tc, &frame) && og_check_agent_in_stop_sign_box(agent, &frame)) {
            return i;
        }
    }
    return -1;
}

// True on the step the centre crosses the target's stop line without a completed stop.
static bool og_update_stop_sign_state(Drive *env, int agent_idx) {
    Entity *agent = &env->entities[agent_idx];
    og_StopLineFrame frame = {0};
    if (agent->reward_stop_target >= 0 && !og_control_affects(env, agent, agent->reward_stop_target)) {
        agent->reward_stop_target = -1;
        agent->reward_stop_completed = 0;
    }
    if (agent->reward_stop_last_failed >= 0
        && og_stop_sign_beyond_proximity(env, agent, agent->reward_stop_last_failed)) {
        agent->reward_stop_last_failed = -1;
    }
    if (agent->reward_stop_standstill >= 0
        && og_stop_sign_beyond_proximity(env, agent, agent->reward_stop_standstill)) {
        agent->reward_stop_standstill = -1;
    }
    if (agent->reward_stop_target >= 0 && og_stop_sign_beyond_proximity(env, agent, agent->reward_stop_target)) {
        agent->reward_stop_target = -1;
        agent->reward_stop_completed = 0;
    }
    // an uncompleted target keeps competing: a curved approach latches the neighbour lane's sign first
    if (agent->reward_stop_target < 0 || !agent->reward_stop_completed) {
        int standstill_idx = og_find_stop_sign_standstill(env, agent);
        if (standstill_idx >= 0) {
            agent->reward_stop_standstill = standstill_idx;
        }
        int target_idx = og_find_stop_sign_target(env, agent);
        if (target_idx >= 0 && target_idx != agent->reward_stop_target) {
            agent->reward_stop_target = target_idx;
            agent->reward_stop_completed = target_idx == agent->reward_stop_standstill;
        }
        if (agent->reward_stop_target < 0) {
            return false;
        }
    }
    og_compute_stop_line_frame(&env->idm_map->controls[agent->reward_stop_target], &frame);
    if (!agent->reward_stop_completed && hypotf(agent->vx, agent->vy) < OG_STOP_SIGN_STOP_SPEED_MPS
        && og_check_agent_in_stop_sign_box(agent, &frame)) {
        agent->reward_stop_completed = 1;
    }
    if (agent->reward_stop_completed) {
        return false;
    }
    float abs_lateral_m;
    if (!og_segment_crosses_stop_line_frame(
            &frame,
            agent->reward_previous[5],
            agent->reward_previous[6],
            agent->x,
            agent->y,
            &abs_lateral_m)
        || abs_lateral_m > frame.half_len + OG_STOP_SIGN_LATERAL_EXTENSION_M) {
        return false;
    }
    agent->reward_stop_last_failed = agent->reward_stop_target;
    agent->reward_stop_target = -1;
    return true;
}


#endif
