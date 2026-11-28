#include <Python.h>
#include "drive.h"
#define Env Drive
#define MY_SHARED
#define MY_PUT
static PyObject *set_transition_buffers(PyObject *self, PyObject *args);
static PyObject *set_idm_dx_buffer(PyObject *self, PyObject *args);
static PyObject *set_mobil_buffer(PyObject *self, PyObject *args);
static PyObject *ranked_scene_info(PyObject *self, PyObject *args);
static PyObject *collect_ranked_sdc_il(PyObject *self, PyObject *args);
static PyObject *ranked_map_version(PyObject *self, PyObject *unused) {
    return PyLong_FromLong(2);
}
#define MY_METHODS {"set_transition_buffers", set_transition_buffers, METH_VARARGS, "Attach optional transition outputs"}, \
                   {"set_mobil_buffer", set_mobil_buffer, METH_VARARGS, "Attach MOBIL boundary labels and map rules"}, \
                   {"set_idm_dx_buffer", set_idm_dx_buffer, METH_VARARGS, "Attach longitudinal IDM labels"}, \
                   {"ranked_map_version", ranked_map_version, METH_NOARGS, "Ranked map interface version"}, \
                   {"ranked_scene_info", ranked_scene_info, METH_VARARGS, "Read ranked arena counts and timing"}, \
                   {"collect_ranked_sdc_il", collect_ranked_sdc_il, METH_VARARGS, "Collect offline ranked SDC data"}
#include "../env_binding.h"
#include "ranked_il.h"

static PyObject *ranked_scene_info(PyObject *self, PyObject *args) {
    if (PyTuple_GET_SIZE(args) != 1) {
        PyErr_SetString(PyExc_TypeError, "ranked_scene_info expects one environment handle");
        return NULL;
    }
    Drive *env = unpack_env(args);
    if (!env)
        return NULL;
    double logged_time = env->ranked_frames ? env->ranked_frame_times[env->timestep] : 0.0;
    return Py_BuildValue("{s:i,s:i,s:i,s:i,s:i,s:f,s:d}",
                        "actors", env->num_actors, "policy_slots", env->active_agent_count,
                        "replay", env->expert_static_agent_count, "frames", env->ranked_frames,
                        "frame", env->timestep, "dt", env->dt, "logged_time_s", logged_time);
}

static PyObject *set_transition_buffers(PyObject *self, PyObject *args) {
    if (PyTuple_Size(args) != 4) {
        PyErr_SetString(PyExc_TypeError, "set_transition_buffers expects handle, observations, terminals, valid");
        return NULL;
    }
    Env *env = unpack_env(args);
    if (!env) return NULL;
    if (env->obs_partner_noise_pos != 0.0f || env->obs_partner_noise_speed != 0.0f) {
        PyErr_SetString(PyExc_ValueError, "Final-state capture requires zero observation noise");
        return NULL;
    }
    int ego_dim = env->dynamics_model == JERK ? EGO_FEATURES_JERK : EGO_FEATURES;
    int n_obs = ego_dim + PARTNER_FEATURES * (MAX_AGENTS - 1) + ROAD_FEATURES * MAX_ROAD_SEGMENT_OBSERVATIONS;
    PyArrayObject *arrays[3];
    for (int i = 0; i < 3; i++) {
        PyObject *obj = PyTuple_GetItem(args, i + 1);
        if (!PyArray_Check(obj)) {
            PyErr_SetString(PyExc_TypeError, "Transition outputs must be NumPy arrays");
            return NULL;
        }
        arrays[i] = (PyArrayObject *)obj;
        int ndim = i == 0 ? 2 : 1;
        int dtype = i == 0 ? NPY_FLOAT32 : NPY_UINT8;
        if (PyArray_TYPE(arrays[i]) != dtype || PyArray_NDIM(arrays[i]) != ndim ||
            !PyArray_ISCARRAY(arrays[i]) || PyArray_DIM(arrays[i], 0) != env->active_agent_count ||
            (i == 0 && PyArray_DIM(arrays[i], 1) != n_obs)) {
            PyErr_SetString(PyExc_ValueError, "Transition output shape/dtype/contiguity differs from Drive");
            return NULL;
        }
    }
    env->transition_observations = PyArray_DATA(arrays[0]);
    env->transition_terminals = PyArray_DATA(arrays[1]);
    env->transition_final_valid = PyArray_DATA(arrays[2]);
    Py_RETURN_NONE;
}

static PyObject *set_idm_dx_buffer(PyObject *self, PyObject *args) {
    Py_ssize_t count = PyTuple_Size(args);
    if (count != 2 && count != 3) {
        PyErr_SetString(PyExc_TypeError, "set_idm_dx_buffer expects handle, limits and optional status");
        return NULL;
    }
    Env *env = unpack_env(args);
    if (!env)
        return NULL;
    PyObject *obj = PyTuple_GetItem(args, 1);
    if (!PyArray_Check(obj) || !env->transition_observations ||
        (env->dynamics_model != CLASSIC && env->dynamics_model != DELTA_LOCAL) || env->action_type != 1) {
        PyErr_SetString(PyExc_ValueError, "IDM labels require transition capture and continuous classic or delta_local");
        return NULL;
    }
    PyArrayObject *array = (PyArrayObject *)obj;
    if (PyArray_TYPE(array) != NPY_FLOAT32 || PyArray_NDIM(array) != 1 ||
        !PyArray_ISCARRAY(array) || PyArray_DIM(array, 0) != env->active_agent_count) {
        PyErr_SetString(PyExc_ValueError, "Invalid IDM label buffer");
        return NULL;
    }
    PyArrayObject *status = NULL;
    if (count == 3) {
        PyObject *obj = PyTuple_GetItem(args, 2);
        if (!PyArray_Check(obj)) {
            PyErr_SetString(PyExc_TypeError, "IDM status must be a NumPy array");
            return NULL;
        }
        status = (PyArrayObject *)obj;
        if (PyArray_TYPE(status) != NPY_UINT8 || PyArray_NDIM(status) != 1 ||
            !PyArray_ISCARRAY(status) || PyArray_DIM(status, 0) != env->active_agent_count) {
            PyErr_SetString(PyExc_ValueError, "Invalid IDM status buffer");
            return NULL;
        }
    }
    env->idm_dx_limits = PyArray_DATA(array);
    env->idm_dx_status = status ? PyArray_DATA(status) : NULL;
    Py_RETURN_NONE;
}

static PyObject *set_mobil_buffer(PyObject *self, PyObject *args) {
    PyObject *handle;
    PyArrayObject *labels, *rules;
    double safe_braking;
    const char *scene_id;
    if (!PyArg_ParseTuple(args, "OO!O!ds", &handle,
                          &PyArray_Type, &labels, &PyArray_Type, &rules, &safe_braking, &scene_id))
        return NULL;
    Env *env = unpack_env(args);
    if (!env)
        return NULL;
    if (!env->transition_observations || env->dynamics_model != DELTA_LOCAL || env->action_type != 1 ||
        !isfinite(safe_braking) || safe_braking <= 0.0 ||
        PyArray_TYPE(labels) != NPY_FLOAT32 || PyArray_NDIM(labels) != 2 || !PyArray_ISCARRAY(labels) ||
        PyArray_DIM(labels, 0) != env->active_agent_count || PyArray_DIM(labels, 1) != MOBIL_LABEL_WIDTH ||
        PyArray_TYPE(rules) != NPY_FLOAT32 || PyArray_NDIM(rules) != 2 || !PyArray_ISCARRAY(rules) ||
        PyArray_DIM(rules, 1) != MOBIL_RULE_WIDTH || PyArray_DIM(rules, 0) > INT32_MAX) {
        PyErr_SetString(PyExc_ValueError, "Invalid MOBIL labels, map rules or braking threshold");
        return NULL;
    }
    int count = (int)PyArray_DIM(rules, 0);
    if (scene_id[0] && (strlen(scene_id) != strnlen(env->scenario_id, 16) ||
                        strncmp(scene_id, env->scenario_id, 16) != 0)) {
        PyErr_SetString(PyExc_ValueError, "MOBIL sidecar scenario differs from the simulator map");
        return NULL;
    }
    const float *data = PyArray_DATA(rules);
    for (int row = 0; row < count; row++) {
        const float *rule = data + (size_t)row * MOBIL_RULE_WIDTH;
        for (int j = 0; j < MOBIL_RULE_WIDTH; j++) {
            if (!isfinite(rule[j])) {
                PyErr_SetString(PyExc_ValueError, "Nonfinite MOBIL map rule");
                return NULL;
            }
        }
        if (rule[0] < 0 || rule[0] >= env->num_roads || (rule[1] != 1 && rule[1] != -1) ||
            rule[2] < -1 || rule[2] >= env->num_roads || rule[3] < 0 || rule[3] >= env->num_roads ||
            truncf(rule[0]) != rule[0] || truncf(rule[2]) != rule[2] || truncf(rule[3]) != rule[3] ||
            (row && rule[0] < rule[-MOBIL_RULE_WIDTH]) ||
            rule[4] < 0 || rule[5] <= rule[4] ||
            (rule[2] >= 0 && (rule[6] < 0 || rule[7] <= rule[6])) ||
            env->entities[env->num_objects + (int)rule[0]].type != ROAD_LANE ||
            (rule[2] >= 0 && env->entities[env->num_objects + (int)rule[2]].type != ROAD_LANE) ||
            (env->entities[env->num_objects + (int)rule[3]].type != ROAD_LINE &&
             env->entities[env->num_objects + (int)rule[3]].type != ROAD_EDGE)) {
            PyErr_SetString(PyExc_ValueError, "MOBIL rules do not match the map geometry");
            return NULL;
        }
    }
    size_t bytes = (size_t)PyArray_NBYTES(rules);
    float *copy = bytes ? malloc(bytes) : NULL;
    if (bytes && !copy)
        return PyErr_NoMemory();
    if (bytes)
        memcpy(copy, data, bytes);
    free(env->mobil_rules);
    env->mobil_rules = copy;
    env->mobil_rule_count = count;
    env->mobil_safe_braking = (float)safe_braking;
    env->mobil_boundaries = PyArray_DATA(labels);
    Py_RETURN_NONE;
}

static int my_put(Env *env, PyObject *args, PyObject *kwargs) {
    PyObject *obs = PyDict_GetItemString(kwargs, "observations");
    if (!PyObject_TypeCheck(obs, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Observations must be a NumPy array");
        return 1;
    }
    PyArrayObject *observations = (PyArrayObject *)obs;
    if (!PyArray_ISCONTIGUOUS(observations)) {
        PyErr_SetString(PyExc_ValueError, "Observations must be contiguous");
        return 1;
    }
    env->observations = PyArray_DATA(observations);

    PyObject *act = PyDict_GetItemString(kwargs, "actions");
    if (!PyObject_TypeCheck(act, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Actions must be a NumPy array");
        return 1;
    }
    PyArrayObject *actions = (PyArrayObject *)act;
    if (!PyArray_ISCONTIGUOUS(actions)) {
        PyErr_SetString(PyExc_ValueError, "Actions must be contiguous");
        return 1;
    }
    env->actions = PyArray_DATA(actions);
    if (PyArray_ITEMSIZE(actions) == sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "Action tensor passed as float64 (pass np.float32 buffer)");
        return 1;
    }

    PyObject *rew = PyDict_GetItemString(kwargs, "rewards");
    if (!PyObject_TypeCheck(rew, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Rewards must be a NumPy array");
        return 1;
    }
    PyArrayObject *rewards = (PyArrayObject *)rew;
    if (!PyArray_ISCONTIGUOUS(rewards)) {
        PyErr_SetString(PyExc_ValueError, "Rewards must be contiguous");
        return 1;
    }
    if (PyArray_NDIM(rewards) != 1) {
        PyErr_SetString(PyExc_ValueError, "Rewards must be 1D");
        return 1;
    }
    env->rewards = PyArray_DATA(rewards);

    PyObject *term = PyDict_GetItemString(kwargs, "terminals");
    if (!PyObject_TypeCheck(term, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Terminals must be a NumPy array");
        return 1;
    }
    PyArrayObject *terminals = (PyArrayObject *)term;
    if (!PyArray_ISCONTIGUOUS(terminals)) {
        PyErr_SetString(PyExc_ValueError, "Terminals must be contiguous");
        return 1;
    }
    if (PyArray_NDIM(terminals) != 1) {
        PyErr_SetString(PyExc_ValueError, "Terminals must be 1D");
        return 1;
    }
    env->terminals = PyArray_DATA(terminals);
    return 0;
}

static int configure_ranked_map(Drive *env, PyObject *maps, int map_id) {
    if (!maps || maps == Py_None)
        return 0;
    PyObject *row = PyTuple_GetItem(maps, map_id);
    if (!row)
        return -1;
    if (!PyTuple_Check(row) || PyTuple_GET_SIZE(row) != 5) {
        PyErr_SetString(PyExc_ValueError, "Invalid ranked map entry");
        return -1;
    }
    const char *scenario_id = PyBytes_AsString(PyTuple_GetItem(row, 0));
    long sdc_id = PyLong_AsLong(PyTuple_GetItem(row, 1));
    long sdc_start = PyLong_AsLong(PyTuple_GetItem(row, 2));
    PyArrayObject *tasks = (PyArrayObject *)PyTuple_GetItem(row, 3);
    PyArrayObject *times = (PyArrayObject *)PyTuple_GetItem(row, 4);
    if (PyErr_Occurred())
        return -1;
    if (PyBytes_Size(PyTuple_GetItem(row, 0)) != 16 ||
            !PyArray_Check(tasks) || !PyArray_ISCARRAY_RO(tasks) || PyArray_TYPE(tasks) != NPY_INT32 ||
            PyArray_NDIM(tasks) != 2 || PyArray_DIM(tasks, 1) != 3 ||
            !PyArray_Check(times) || !PyArray_ISCARRAY_RO(times) || PyArray_TYPE(times) != NPY_FLOAT64 ||
            PyArray_NDIM(times) != 1 || PyArray_DIM(times, 0) < 2) {
        PyErr_SetString(PyExc_ValueError, "Invalid ranked track or timing buffer");
        return -1;
    }
    int frames = (int)PyArray_DIM(times, 0);
    int sdc = env->sdc_track_index;
    if (!env->entities || sdc < 0 || sdc >= env->num_objects ||
            memcmp(scenario_id, env->scenario_id, sizeof(env->scenario_id)) != 0 ||
            env->entities[sdc].id != sdc_id || env->entities[sdc].type != VEHICLE ||
            sdc_start < 0 || sdc_start >= frames - 1 ||
            env->entities[sdc].array_size != frames || !env->entities[sdc].traj_valid[sdc_start]) {
        PyErr_Format(PyExc_ValueError, "Ranked manifest and BIN disagree for map %d (scenario or SDC)", map_id);
        return -1;
    }
    const int *data = PyArray_DATA(tasks);
    int count = (int)PyArray_DIM(tasks, 0);
    for (int i = 0; i < count; i++) {
        const int *task = data + 3*i;
        int j = 0;
        while (j < env->num_objects && env->entities[j].id != task[0])
            j++;
        if (j == env->num_objects || env->entities[j].type != VEHICLE ||
                env->entities[j].array_size != frames || task[1] < 0 ||
                task[1] >= task[2] || task[2] >= frames || !env->entities[j].traj_valid[task[1]]) {
            PyErr_Format(PyExc_ValueError, "Ranked manifest and BIN disagree for map %d, track %d", map_id, task[0]);
            return -1;
        }
    }
    env->ranked_frames = frames;
    env->ranked_sdc_start = (int)sdc_start;
    env->ranked_frame_times = PyArray_DATA(times);
    env->ranked_tasks = data;
    env->ranked_task_count = count;
    env->max_scene_actors = FULL_SCENE_REPLAY;
    env->episode_length = frames;
    return 0;
}

static void free_ranked_load(Drive *env) {
    if (env->entities) {
        for (int i = 0; i < env->num_entities; i++)
            free_entity(&env->entities[i]);
        free(env->entities);
    }
    free(env->tracks_to_predict_indices);
}

static PyObject *my_shared(PyObject *self, PyObject *args, PyObject *kwargs) {
    // This function samples maps until we have enough agents to fill the batch.
    // It returns a tuple of (agent_offsets, map_ids, env_count).
    char *map_dir = unpack_str(kwargs, "map_dir");
    int num_agents = unpack(kwargs, "num_agents");
    int num_maps = unpack(kwargs, "num_maps");
    int init_mode = unpack(kwargs, "init_mode");
    int control_mode = unpack(kwargs, "control_mode");
    int sdc_controller = unpack(kwargs, "sdc_controller");
    int non_sdc_controller = unpack(kwargs, "non_sdc_controller");
    int non_vehicle_controller = unpack(kwargs, "non_vehicle_controller");
    int init_steps = unpack(kwargs, "init_steps");
    int goal_behavior = unpack(kwargs, "goal_behavior");
    float goal_target_distance = unpack(kwargs, "goal_target_distance");
    int max_controlled_agents = unpack(kwargs, "max_controlled_agents");
    int max_scene_actors = unpack(kwargs, "max_scene_actors");
    PyObject *ranked_maps = PyDict_GetItemString(kwargs, "ranked_maps");

    // Deterministic map sampling
    int seed = unpack(kwargs, "seed");
    srand(seed);

    int total_agent_count = 0;
    int env_count = 0;
    int max_envs = num_agents;
    int maps_checked = 0;

    PyObject *agent_offsets = PyList_New(max_envs + 1);
    PyObject *map_ids = PyList_New(max_envs);

    // printf("map_dir: %s, num_maps: %d\n", map_dir, num_maps);

    // Getting env count
    while (total_agent_count < num_agents && env_count < max_envs) {
        char map_file[512];

        // printf("Sampling map for env %d (total agents so far: %d)\n", env_count, total_agent_count);
        //   Always sample randomly with replacement
        int map_id = rand() % num_maps;

        // printf("Sampling map_id: %d\n", map_id);

        Drive *env = calloc(1, sizeof(Drive));
        env->init_mode = init_mode;
        env->control_mode = control_mode;
        env->sdc_controller = sdc_controller;
        env->non_sdc_controller = non_sdc_controller;
        env->non_vehicle_controller = non_vehicle_controller;
        env->init_steps = init_steps;
        env->goal_behavior = goal_behavior;
        env->goal_target_distance = goal_target_distance;
        env->max_controlled_agents = max_controlled_agents;
        env->max_scene_actors = max_scene_actors == 0 ? FULL_SCENE_REPLAY : max_scene_actors;
        snprintf(map_file, sizeof(map_file), "%s/map_%03d.bin", map_dir, map_id);
        env->entities = load_map_binary(map_file, env);
        if (configure_ranked_map(env, ranked_maps, map_id) < 0) {
            free_ranked_load(env);
            free(env);
            Py_DECREF(agent_offsets);
            Py_DECREF(map_ids);
            return NULL;
        }

        // Count the number of controllable agents in map
        set_active_agents(env);

        // Skip map if it doesn't contain any controllable agents
        if (env->active_agent_count == 0) {
            maps_checked++;

            // Safeguard: if we've checked all available maps and found no active agents, raise an error
            if (maps_checked >= num_maps) {
                for (int j = 0; j < env->num_entities; j++) {
                    free_entity(&env->entities[j]);
                }
                free(env->entities);
                free(env->active_agent_indices);
                free(env->static_agent_indices);
                free(env->expert_static_agent_indices);
                free(env->tracks_to_predict_indices);
                free(env);
                Py_DECREF(agent_offsets);
                Py_DECREF(map_ids);
                char error_msg[256];
                sprintf(error_msg, "No controllable agents found in any of the %d available maps", num_maps);
                PyErr_SetString(PyExc_ValueError, error_msg);
                return NULL;
            }

            for (int j = 0; j < env->num_entities; j++) {
                free_entity(&env->entities[j]);
            }
            free(env->entities);
            free(env->active_agent_indices);
            free(env->static_agent_indices);
            free(env->expert_static_agent_indices);
            free(env->tracks_to_predict_indices);
            free(env);
            continue;
        }

        // Store map_id
        PyObject *map_id_obj = PyLong_FromLong(map_id);
        PyList_SetItem(map_ids, env_count, map_id_obj);
        // Store agent offset
        PyObject *offset = PyLong_FromLong(total_agent_count);
        PyList_SetItem(agent_offsets, env_count, offset);
        total_agent_count += env->active_agent_count;
        env_count++;
        for (int j = 0; j < env->num_entities; j++) {
            free_entity(&env->entities[j]);
        }
        free(env->entities);
        free(env->active_agent_indices);
        free(env->static_agent_indices);
        free(env->tracks_to_predict_indices);
        free(env->expert_static_agent_indices);
        free(env);
    }

    if (total_agent_count >= num_agents) {
        total_agent_count = num_agents;
    }

    PyObject *final_total_agent_count = PyLong_FromLong(total_agent_count);
    PyList_SetItem(agent_offsets, env_count, final_total_agent_count);
    PyObject *final_env_count = PyLong_FromLong(env_count);

    // resize lists
    PyObject *resized_agent_offsets = PyList_GetSlice(agent_offsets, 0, env_count + 1);
    PyObject *resized_map_ids = PyList_GetSlice(map_ids, 0, env_count);
    PyObject *tuple = PyTuple_New(3);
    PyTuple_SetItem(tuple, 0, resized_agent_offsets);
    PyTuple_SetItem(tuple, 1, resized_map_ids);
    PyTuple_SetItem(tuple, 2, final_env_count);
    return tuple;
}

static int my_init(Env *env, PyObject *args, PyObject *kwargs) {
    env->human_agent_idx = unpack(kwargs, "human_agent_idx");
    env->ini_file = unpack_str(kwargs, "ini_file");
    env_init_config conf = {0};
    if (ini_parse(env->ini_file, handler, &conf) < 0) {
        printf("Error while loading %s", env->ini_file);
    }
    PyObject *ranked_maps = PyDict_GetItemString(kwargs, "ranked_maps");
    bool ranked = ranked_maps && ranked_maps != Py_None;
    if (!ranked && kwargs && PyDict_GetItemString(kwargs, "episode_length")) {
        conf.episode_length = (int)unpack(kwargs, "episode_length");
    }
    if (!ranked && conf.episode_length <= 0) {
        PyErr_SetString(PyExc_ValueError, "episode_length must be > 0 (set in INI or kwargs)");
        return -1;
    }

    // async_resets: default to 1 (training behavior), set 0 for eval
    env->async_resets = conf.async_resets;
    if (kwargs && PyDict_GetItemString(kwargs, "async_resets")) {
        env->async_resets = (int)unpack(kwargs, "async_resets");
    }
// Allow all settings to be overridden via kwargs (ini provides defaults)
#define OVERRIDE_INT(field)                                                                                            \
    if (kwargs && PyDict_GetItemString(kwargs, #field)) {                                                              \
        conf.field = (int)unpack(kwargs, #field);                                                                      \
    }
#define OVERRIDE_FLOAT(field)                                                                                          \
    if (kwargs && PyDict_GetItemString(kwargs, #field)) {                                                              \
        conf.field = (float)unpack(kwargs, #field);                                                                    \
    }

    OVERRIDE_INT(render_mode);
    OVERRIDE_INT(action_type);
    OVERRIDE_INT(dynamics_model);
    OVERRIDE_FLOAT(reward_vehicle_collision);
    OVERRIDE_FLOAT(reward_offroad_collision);
    OVERRIDE_FLOAT(obs_partner_noise_speed);
    OVERRIDE_FLOAT(obs_partner_noise_pos);
    OVERRIDE_FLOAT(reward_goal);
    OVERRIDE_INT(collision_behavior);
    OVERRIDE_INT(offroad_behavior);
    OVERRIDE_FLOAT(dt);
    OVERRIDE_INT(termination_mode);
    OVERRIDE_INT(init_mode);
    OVERRIDE_INT(control_mode);
    OVERRIDE_INT(goal_behavior);
    OVERRIDE_FLOAT(goal_target_distance);
    OVERRIDE_FLOAT(goal_radius);
    OVERRIDE_FLOAT(goal_speed);
    OVERRIDE_INT(max_controlled_agents);
    OVERRIDE_INT(fix_rewards);
    OVERRIDE_INT(fix_lambdas);
    OVERRIDE_FLOAT(lambda_value);
    OVERRIDE_INT(async_resets);

#undef OVERRIDE_INT
#undef OVERRIDE_FLOAT

    env->action_type = conf.action_type;
    env->dynamics_model = conf.dynamics_model;
    env->reward_vehicle_collision = conf.reward_vehicle_collision;
    env->reward_offroad_collision = conf.reward_offroad_collision;
    env->obs_partner_noise_speed = conf.obs_partner_noise_speed;
    env->obs_partner_noise_pos = conf.obs_partner_noise_pos;
    env->reward_goal = conf.reward_goal;
    env->fix_rewards = conf.fix_rewards;
    env->fix_lambdas = conf.fix_lambdas;
    env->lambda_value = conf.lambda_value;
    env->episode_length = conf.episode_length;
    env->termination_mode = conf.termination_mode;
    env->collision_behavior = conf.collision_behavior;
    env->offroad_behavior = conf.offroad_behavior;
    env->max_controlled_agents = unpack(kwargs, "max_controlled_agents");
    int max_scene_actors = unpack(kwargs, "max_scene_actors");
    env->max_scene_actors = max_scene_actors == 0 ? FULL_SCENE_REPLAY : max_scene_actors;
    env->dt = conf.dt;
    env->init_mode = (int)unpack(kwargs, "init_mode");
    env->control_mode = (int)unpack(kwargs, "control_mode");
    env->sdc_controller = (int)unpack(kwargs, "sdc_controller");
    env->non_sdc_controller = (int)unpack(kwargs, "non_sdc_controller");
    env->non_vehicle_controller = (int)unpack(kwargs, "non_vehicle_controller");
    env->goal_behavior = (int)unpack(kwargs, "goal_behavior");
    env->goal_target_distance = (float)unpack(kwargs, "goal_target_distance");
    env->goal_radius = (float)unpack(kwargs, "goal_radius");
    env->goal_speed = (float)unpack(kwargs, "goal_speed");
    env->render_mode = (int)unpack(kwargs, "render_mode");
    char *map_dir = unpack_str(kwargs, "map_dir");
    int map_id = unpack(kwargs, "map_id");
    int max_agents = unpack(kwargs, "max_agents");
    int init_steps = unpack(kwargs, "init_steps");
    char map_file[512];
    snprintf(map_file, sizeof(map_file), "%s/map_%03d.bin", map_dir, map_id);
    env->num_agents = max_agents;
    env->map_name = strdup(map_file);
    env->init_steps = init_steps;
    env->timestep = init_steps;
    env->async_resets = conf.async_resets;
    if (ranked) {
        PyObject *mask = PyDict_GetItemString(kwargs, "ranked_mask");
        if (!mask || !PyArray_Check(mask) ||
                !PyArray_ISCARRAY((PyArrayObject *)mask) ||
                PyArray_TYPE((PyArrayObject *)mask) != NPY_BOOL ||
                PyArray_SIZE((PyArrayObject *)mask) != max_agents) {
            PyErr_SetString(PyExc_ValueError, "Ranked Drive requires a contiguous bool mask for every policy slot");
            return -1;
        }
        env->ranked_masks = PyArray_DATA((PyArrayObject *)mask);
        env->entities = load_map_binary(map_file, env);
        if (configure_ranked_map(env, ranked_maps, map_id) < 0) {
            free_ranked_load(env);
            return -1;
        }
        size_t time_bytes = (size_t)env->ranked_frames * sizeof(double);
        double *owned_times = malloc(time_bytes);
        if (!owned_times) {
            free_ranked_load(env);
            PyErr_NoMemory();
            return -1;
        }
        memcpy(owned_times, env->ranked_frame_times, time_bytes);
        env->ranked_frame_times = owned_times;
    }
    init(env);
    env->ranked_tasks = NULL;
    return 0;
}

static int my_log(PyObject *dict, Log *log) {
    assign_to_dict(dict, "n", log->n);
    assign_to_dict(dict, "score", log->score);
    assign_to_dict(dict, "offroad_rate", log->offroad_rate);
    assign_to_dict(dict, "collision_rate", log->collision_rate);
    assign_to_dict(dict, "at_fault_collision_rate", log->at_fault_collision_rate);
    assign_to_dict(dict, "episode_length", log->episode_length);
    assign_to_dict(dict, "episode_return", log->episode_return);
    assign_to_dict(dict, "completion_rate", log->completion_rate);
    assign_to_dict(dict, "offroad_per_agent", log->offroad_per_agent);
    assign_to_dict(dict, "collisions_per_agent", log->collisions_per_agent);
    assign_to_dict(dict, "perc_controlled", log->perc_controlled);
    assign_to_dict(dict, "route_progress", log->route_progress);
    assign_to_dict(dict, "lateral_error_avg", log->lateral_error_avg);
    assign_to_dict(dict, "rear_collision_rate", log->rear_collision_rate);
    assign_to_dict(dict, "longitudinal_error_avg", log->longitudinal_error_avg);
    assign_to_dict(dict, "displacement_error_avg", log->displacement_error_avg);
    assign_to_dict(dict, "delta_v_sum", log->delta_v_sum);
    assign_to_dict(dict, "delta_v_max", log->delta_v_max);
    assign_to_dict(dict, "delta_v_count", log->delta_v_count);
    assign_to_dict(dict, "delta_v_under_1mph", log->delta_v_under_1mph);
    //   assign_to_dict(dict, "dnf_rate", log->dnf_rate);
    //  assign_to_dict(dict, "perc_other", log->perc_other);
    //  assign_to_dict(dict, "goals_sampled_this_episode", log->goals_sampled_this_episode);
    //  assign_to_dict(dict, "goals_reached_this_episode", log->goals_reached_this_episode);
    //  assign_to_dict(dict, "speed_at_goal", log->speed_at_goal);
    //   assign_to_dict(dict, "avg_displacement_error", log->avg_displacement_error);
    return 0;
}
