#ifndef PUFFERLIB_OCEAN_DRIVE_MOBIL_H
#define PUFFERLIB_OCEAN_DRIVE_MOBIL_H

// Two sides. Each row is: status, local outward normal (x,y), distance,
// half length, half width, previous executed dx, longitudinal dx limit,
// and the post-action entry status (excluded from replay).
#define MOBIL_SIDE_WIDTH 9
#define MOBIL_LABEL_WIDTH (2 * MOBIL_SIDE_WIDTH)
#define MOBIL_RULE_WIDTH 8

typedef struct {
    float x, y, tx, ty, progress, distance_sq;
} MobilProjection;

static MobilProjection mobil_project(const Entity *road, const Entity *ego, float tx, float ty,
                                     float radius, float min_progress, float max_progress) {
    MobilProjection result = {.distance_sq = INFINITY};
    float progress = 0.0f;
    int is_target = max_progress > 0.0f;
    for (int i = 0; i + 1 < road->array_size; i++) {
        float x = road->traj_x[i], y = road->traj_y[i];
        float end_x = road->traj_x[i + 1], end_y = road->traj_y[i + 1];
        int nearby = ego->x >= fminf(x, end_x) - radius && ego->x <= fmaxf(x, end_x) + radius &&
                     ego->y >= fminf(y, end_y) - radius && ego->y <= fmaxf(y, end_y) + radius;
        // Boundary projections do not need arc length, unlike target-lane projections.
        if (!nearby && !is_target)
            continue;
        float dx = end_x - x, dy = end_y - y;
        float length = hypotf(dx, dy);
        if (length <= 1e-3f)
            continue;
        float station = progress;
        progress += length;
        if (is_target && station > max_progress)
            break;
        if (!nearby || (is_target && progress < min_progress))
            continue;
        float along_x = dx / length, along_y = dy / length;
        float along = along_x * tx + along_y * ty;
        float offset = (ego->x - x) * along_x + (ego->y - y) * along_y;
        float projected_progress = station + offset;
        if ((is_target ? along : fabsf(along)) >= 0.90f && offset >= 0.0f && offset <= length &&
            (!is_target || (projected_progress >= min_progress && projected_progress <= max_progress))) {
            x += offset * along_x;
            y += offset * along_y;
            float z = road->traj_z[i] + offset / length * (road->traj_z[i + 1] - road->traj_z[i]);
            float distance = (ego->x - x) * (ego->x - x) + (ego->y - y) * (ego->y - y);
            if (fabsf(ego->z - z) <= 1.5f && distance < result.distance_sq)
                result = (MobilProjection){x, y, along_x, along_y, projected_progress, distance};
        }
    }
    return result;
}

static int mobil_merge_status(Drive *env, const Entity *ego, int lane, MobilProjection target,
                              const IDMFollowingMatch *matches) {
    float ego_speed = fmaxf(0.0f, ego->vx * target.tx + ego->vy * target.ty);
    float rear_gap = INFINITY, rear_speed = 0.0f;
    int unknown = 0;
    for (int group = 0; group < 2; group++) {
        const int *indices = group == 0 ? env->active_agent_indices : env->static_agent_indices;
        int count = group == 0 ? env->active_agent_count : env->static_agent_count;
        for (int i = 0; i < count; i++) {
            int idx = indices[i];
            const Entity *other = &env->entities[idx];
            if (other == ego)
                continue;
            if (matches[idx].lane_idx != lane) {
                // An unassigned nearby vehicle can make the target lane uncertain.
                if (matches[idx].lane_idx < 0 && other->type == VEHICLE && !other->removed &&
                    other->x != INVALID_POSITION && (env->ranked_frames || other->valid) &&
                    fabsf(other->z - ego->z) <= 1.5f) {
                    float x = other->x - target.x, y = other->y - target.y;
                    if (fabsf(x * target.ty - y * target.tx) < 1.2f &&
                        fabsf(x * target.tx + y * target.ty) <= IDM_MAX_LOOKAHEAD)
                        unknown = 1;
                }
                continue;
            }
            float relative = matches[idx].progress - target.progress;
            float gap = fabsf(relative) - 0.5f * (ego->length + env->entities[idx].length);
            if (gap <= 0.0f)
                return 2;
            if (relative < 0.0f && gap < rear_gap) {
                rear_gap = gap;
                rear_speed = matches[idx].speed;
            }
        }
    }
    if (!isfinite(rear_gap))
        return unknown ? 0 : 1;
    IDMLeader inserted = {.has_leader = 1, .gap = rear_gap, .leader_speed = ego_speed};
    float after = idm_acceleration_from_speeds(rear_speed, fmaxf(rear_speed, IDM_DEFAULT_DESIRED_SPEED), inserted);
    return after < -env->mobil_safe_braking ? 2 : unknown ? 0 : 1;
}

static void mobil_following_boundaries(Drive *env, int ego_idx, const IDMFollowingMatch *matches, float *labels) {
    const Entity *ego = &env->entities[ego_idx];
    const IDMFollowingMatch *match = &matches[ego_idx];
    if (match->lane_idx < 0 || ego->controller != CONTROLLER_POLICY || ego->stopped ||
        !isfinite(ego->prev_action_dx) || !isfinite(ego->length) || !isfinite(ego->width) ||
        ego->length <= 0.0f || ego->width <= 0.0f)
        return;
    const Entity *source = &env->entities[match->lane_idx];
    int j = match->segment;
    float dx = source->traj_x[j + 1] - source->traj_x[j], dy = source->traj_y[j + 1] - source->traj_y[j];
    float length = hypotf(dx, dy);
    float tx = dx / length, ty = dy / length;
    float source_x = source->traj_x[j] + match->segment_offset * tx;
    float source_y = source->traj_y[j] + match->segment_offset * ty;
    int source_index = match->lane_idx - env->num_objects;
    int first = 0, last = env->mobil_rule_count;
    while (first < last) {
        int mid = first + (last - first) / 2;
        if ((int)env->mobil_rules[mid * MOBIL_RULE_WIDTH] < source_index)
            first = mid + 1;
        else
            last = mid;
    }
    unsigned char seen[2] = {0, 0};
    for (int i = first; i < env->mobil_rule_count; i++) {
        const float *rule = env->mobil_rules + i * MOBIL_RULE_WIDTH;
        if ((int)rule[0] != source_index)
            break;
        if (match->progress < rule[4] || match->progress > rule[5])
            continue;
        int side = rule[1] > 0.0f ? 0 : 1;
        float *label = labels + side * MOBIL_SIDE_WIDTH;
        if (seen[side] == 2)
            continue;
        int target_lane = (int)rule[2];
        const Entity *line = &env->entities[env->num_objects + (int)rule[3]];
        MobilProjection boundary = mobil_project(line, ego, tx, ty, 4.0f, 0.0f, 0.0f);
        if (!(boundary.distance_sq <= 16.0f))
            continue;
        float normal_x = -boundary.ty, normal_y = boundary.tx;
        if ((normal_x * -ty + normal_y * tx) * rule[1] < 0.0f) {
            normal_x = -normal_x;
            normal_y = -normal_y;
        }
        if ((boundary.x - source_x) * normal_x + (boundary.y - source_y) * normal_y < 0.4f)
            continue;
        float distance = (boundary.x - ego->x) * normal_x + (boundary.y - ego->y) * normal_y;
        MobilProjection target = {0};
        if (target_lane >= 0) {
            target_lane += env->num_objects;
            target = mobil_project(&env->entities[target_lane], ego, tx, ty, 6.0f, rule[6], rule[7]);
            if (!(target.distance_sq <= 36.0f &&
                  (target.x - boundary.x) * normal_x + (target.y - boundary.y) * normal_y > 0.0f))
                continue;
        }
        // Only geometrically verified rules can make this side ambiguous.
        if (seen[side]) {
            seen[side] = 2;
            label[0] = 0.0f;
            continue;
        }
        seen[side] = 1;
        int status = target_lane < 0 ? 3 : mobil_merge_status(env, ego, target_lane, target, matches);
        if (!status)
            continue;
        label[0] = status;
        label[1] = normal_x * ego->heading_x + normal_y * ego->heading_y;
        label[2] = -normal_x * ego->heading_y + normal_y * ego->heading_x;
        label[3] = distance;
        label[4] = 0.5f * ego->length;
        label[5] = 0.5f * ego->width;
        label[6] = ego->prev_action_dx;
        label[7] = A_LONG_MAX * env->dt * env->dt;
    }
}

static void mobil_record_entry(Drive *env, int action_idx, float dx, float dy, float yaw) {
    float *labels = env->mobil_boundaries + action_idx * MOBIL_LABEL_WIDTH;
    if (labels[0] <= 0.0f && labels[MOBIL_SIDE_WIDTH] <= 0.0f)
        return;
    float c = cosf(yaw), s = sinf(yaw);
    for (int side = 0; side < 2; side++) {
        float *row = labels + side * MOBIL_SIDE_WIDTH;
        if (row[0] <= 0.0f)
            continue;
        float nx = row[1], ny = row[2];
        float start = row[4] * fabsf(nx) + row[5] * fabsf(ny) - row[3];
        if (start > 0.0f)
            continue;
        float end = nx * dx + ny * dy + row[4] * fabsf(nx * c + ny * s) +
                    row[5] * fabsf(-nx * s + ny * c) - row[3];
        if (end > 0.0f)
            row[8] = row[0];
    }
}

#endif
