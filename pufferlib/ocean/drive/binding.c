#include <Python.h>
#include "drive.h"
#define Env Drive
#define MY_SHARED
#define MY_PUT
#define MY_GET
static PyObject *set_transition_buffers(PyObject *self, PyObject *args);
static PyObject *enable_idm_capture(PyObject *self, PyObject *args);
#define MY_METHODS {"set_transition_buffers", set_transition_buffers, METH_VARARGS, "Attach optional transition outputs"}, {"enable_idm_capture", enable_idm_capture, METH_VARARGS, "Enable scalar final-state snapshots"}
#include "../env_binding.h"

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

static PyObject *enable_idm_capture(PyObject *self, PyObject *args) {
    Env *env = unpack_env(args);
    if (!env) return NULL;
    if (!env->transition_observations) {
        PyErr_SetString(PyExc_ValueError, "IDM capture requires transition buffers first");
        return NULL;
    }
    if (!env->transition_idm_actors) {
        env->transition_idm_actors = calloc((env->active_agent_count + env->static_agent_count) * 18, sizeof(double));
        if (!env->transition_idm_actors) return PyErr_NoMemory();
    }
    env->transition_idm_frame = -1;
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
        snprintf(map_file, sizeof(map_file), "%s/map_%03d.bin", map_dir, map_id);
        env->entities = load_map_binary(map_file, env);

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
    if (kwargs && PyDict_GetItemString(kwargs, "episode_length")) {
        conf.episode_length = (int)unpack(kwargs, "episode_length");
    }
    if (conf.episode_length <= 0) {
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
    env->idm_ego_observations = kwargs && PyDict_GetItemString(kwargs, "idm_ego_observations")
        ? (int)unpack(kwargs, "idm_ego_observations") : 0;
    if (env->idm_ego_observations && (conf.dynamics_model != DELTA_LOCAL ||
            conf.obs_partner_noise_pos != 0.0f || conf.obs_partner_noise_speed != 0.0f)) {
        PyErr_SetString(PyExc_ValueError, "IDM ego observations require delta_local and zero observation noise");
        return -1;
    }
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
    init(env);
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

// Read-only current simulator state for the opt-in IDM observation adapter.
// Never expose expert trajectories or future signal states here.
static PyObject *idm_state_dict(PyObject *dict, Env *env, int final) {
    PyObject *actors = PyList_New(0);
    PyObject *active = PyList_New(env->active_agent_count);
    if (!actors || !active) { Py_XDECREF(actors); Py_XDECREF(active); return NULL; }
    for (int i=0; i<env->active_agent_count; i++)
        PyList_SET_ITEM(active, i, PyLong_FromLong(env->active_agent_indices[i]));
    int slot = 0;
    for (int group=0; group<2; group++) {
        int count = group == 0 ? env->active_agent_count : env->static_agent_count;
        int *indices = group == 0 ? env->active_agent_indices : env->static_agent_indices;
        for (int j=0; j<count; j++) {
            double current[18];
            if (!final) idm_actor_row(env, indices[j], current);
            double *r = final ? env->transition_idm_actors + 18 * slot : current;
            slot++;
            PyObject *row=Py_BuildValue("(iiiiiddddddddddddd)", (int)r[0],(int)r[1],(int)r[2],(int)r[3],(int)r[4],
                r[5],r[6],r[7],r[8],r[9],r[10],r[11],r[12],r[13],r[14],r[15],r[16],r[17]);
            if (!row || PyList_Append(actors,row)<0) { Py_XDECREF(row); Py_DECREF(actors); Py_DECREF(active); return NULL; }
            Py_DECREF(row);
        }
    }
    PyObject *ego_only=PyBool_FromLong(env->idm_ego_observations);
    if (!ego_only || PyDict_SetItemString(dict,"idm_ego_observations",ego_only)<0) {
        Py_XDECREF(ego_only); Py_DECREF(actors); Py_DECREF(active); return NULL;
    }
    Py_DECREF(ego_only);
    PyObject *step=PyLong_FromLong(final ? env->transition_idm_frame : env->timestep);
    PyObject *map=PyUnicode_FromString(env->map_name);
    int failed=!step || !map;
    if (!failed) failed=PyDict_SetItemString(dict,"actors",actors)<0 ||
        PyDict_SetItemString(dict,"active_indices",active)<0 ||
        PyDict_SetItemString(dict,"timestep",step)<0 || PyDict_SetItemString(dict,"map_path",map)<0;
    PyObject *limits=Py_BuildValue("(ddddd)",(double)DELTA_MAX_DX,(double)DELTA_MAX_DY,
        (double)DELTA_MAX_DYAW,(double)A_LONG_MAX,(double)MAX_STEER);
    if (!limits) failed=1;
    else { if (PyDict_SetItemString(dict,"delta_limits",limits)<0) failed=1; Py_DECREF(limits); }
    Py_DECREF(actors); Py_DECREF(active); Py_XDECREF(step); Py_XDECREF(map);
    return failed ? NULL : dict;
}

static PyObject *my_get(PyObject *dict, Env *env) {
    if (!idm_state_dict(dict, env, 0)) return NULL;
    // Diagnostic-only current event flags; never part of policy observations.
    PyObject *events = PyList_New(env->active_agent_count);
    if (!events) return NULL;
    for (int i = 0; i < env->active_agent_count; i++) {
        int index = env->active_agent_indices[i];
        Entity *e = &env->entities[index];
        PyObject *row = Py_BuildValue("(iiiiiii)", index, e->current_goal_reached,
            e->collision_state, e->offroad_state, e->failure_before_goal, e->stopped, e->removed);
        if (!row) { Py_DECREF(events); return NULL; }
        PyList_SET_ITEM(events, i, row);
    }
    int event_failed = PyDict_SetItemString(dict, "current_events", events);
    Py_DECREF(events);
    if (event_failed < 0) return NULL;
    if (env->transition_idm_actors && env->transition_idm_frame >= 0) {
        PyObject *final = PyDict_New();
        if (!final) return NULL;
        if (!idm_state_dict(final, env, 1) || PyDict_SetItemString(dict, "final_state", final) < 0) {
            Py_DECREF(final); return NULL;
        }
        Py_DECREF(final);
    }
    return dict;
}
