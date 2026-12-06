// Offline only. Python must provide a disposable, SDC-only ranked environment.
static bool il_pose_valid(const Entity *agent, int frame) {
    return frame >= 0 && frame < agent->array_size && agent->traj_valid[frame]
        && agent->traj_x[frame] != INVALID_POSITION && agent->traj_y[frame] != INVALID_POSITION
        && isfinite(agent->traj_x[frame]) && isfinite(agent->traj_y[frame])
        && isfinite(agent->traj_heading[frame]);
}

static void il_logged_delta(const Entity *agent, int t, float delta[3]) {
    float dx = agent->traj_x[t + 1] - agent->traj_x[t];
    float dy = agent->traj_y[t + 1] - agent->traj_y[t];
    float c = cosf(agent->traj_heading[t]), s = sinf(agent->traj_heading[t]);
    delta[0] = c * dx + s * dy;
    delta[1] = -s * dx + c * dy;
    delta[2] = normalize_heading(agent->traj_heading[t + 1] - agent->traj_heading[t]);
}

static PyObject *collect_ranked_sdc_il(PyObject *self, PyObject *args) {
    if (PyTuple_GET_SIZE(args) != 1) {
        PyErr_SetString(PyExc_TypeError, "collect_ranked_sdc_il expects one environment handle");
        return NULL;
    }
    Drive *env = unpack_env(args);
    if (!env)
        return NULL;
    if (env->ranked_frames < 2 || env->active_agent_count != 1 ||
            env->active_agent_indices[0] != env->sdc_track_index ||
            env->static_agent_count != env->expert_static_agent_count ||
            env->dynamics_model != DELTA_LOCAL || env->action_type != 1) {
        PyErr_SetString(PyExc_ValueError, "Expected one ranked continuous delta_local SDC with replay traffic");
        return NULL;
    }

    const int obs_size = drive_ego_features(env) + PARTNER_FEATURES * (MAX_AGENTS - 1)
        + ROAD_FEATURES * MAX_ROAD_SEGMENT_OBSERVATIONS;
    // Per row: observation, bounded action, raw normalized action, physical
    // reconstruction residual, valid flag. Row index is the Waymo frame.
    npy_intp dims[] = {env->ranked_frames - 1, obs_size + 10};
    PyArrayObject *result = (PyArrayObject *)PyArray_ZEROS(2, dims, NPY_FLOAT32, 0);
    if (!result)
        return NULL;
    float *rows = PyArray_DATA(result);
    const float scales[] = {DELTA_MAX_DX, DELTA_MAX_DY, DELTA_MAX_DYAW};
    int sdc = env->sdc_track_index;
    Entity *ego = &env->entities[sdc];
    c_reset(env);
    for (int t = 0; t < env->ranked_frames - 1; t++) {
        if (!il_pose_valid(ego, t) || !il_pose_valid(ego, t + 1))
            continue;
        env->timestep = t;
        for (int i = 0; i < env->expert_static_agent_count; i++)
            move_expert(env, env->actions, env->expert_static_agent_indices[i]);
        move_expert(env, env->actions, sdc);
        ego->collision_state = ego->offroad_state = ego->rear_collision_state = 0;
        compute_agent_metrics(env, sdc);
        compute_observations(env);

        float *row = rows + (size_t)t * dims[1];
        memcpy(row, env->observations, obs_size * sizeof(float));
        float *action = row + obs_size;
        float *raw = action + 3;
        float *error = raw + 3;
        float delta[3];
        il_logged_delta(ego, t, delta);
        for (int axis = 0; axis < 3; axis++) {
            raw[axis] = delta[axis] / scales[axis];
            action[axis] = clip(raw[axis], -1.0f, 1.0f);
        }

        // Test one simulator step from the logged state and logged previous
        // motion. Never propagate reconstruction error to the next label.
        float previous[3] = {(ego->vx * ego->heading_x + ego->vy * ego->heading_y)
                            * env->dt, 0.0f, 0.0f};
        if (il_pose_valid(ego, t - 1))
            il_logged_delta(ego, t - 1, previous);
        ego->prev_action_dx = clip(previous[0], -DELTA_MAX_DX, DELTA_MAX_DX);
        ego->prev_action_dy = previous[1];
        ego->prev_action_dyaw = previous[2];
        float c = ego->heading_x, s = ego->heading_y;
        memcpy(env->actions, action, 3 * sizeof(float));
        move_dynamics(env, 0, sdc);
        float err_x = ego->x - ego->traj_x[t + 1], err_y = ego->y - ego->traj_y[t + 1];
        error[0] = c * err_x + s * err_y;
        error[1] = -s * err_x + c * err_y;
        error[2] = normalize_heading(ego->heading - ego->traj_heading[t + 1]);
        error[3] = 1.0f;
    }
    return (PyObject *)result;
}
