"""Check against the actual DELTA_LOCAL C constraint/update body, not a replica."""

import ctypes
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from pufferlib.bc_guidance import (ACTION_SCALE, corner_distance, executed_from_poses,
                                  predict_candidates, select_candidate, wrap)


class GuidanceTests(unittest.TestCase):
    def test_corner_metric_and_angle_wrap(self):
        pose = np.array([3., 2., np.pi - .01])
        equivalent = pose.copy()
        equivalent[2] -= 2 * np.pi
        self.assertAlmostEqual(corner_distance(pose, equivalent, 4, 2)[0], 0)
        self.assertAlmostEqual(corner_distance(pose + [1, 0, 0], pose, 4, 2)[0], 1)
        executed = executed_from_poses([0, 0, np.pi / 2], [0, 1, np.pi / 2 + .1])
        np.testing.assert_allclose(executed, [1, 0, .1], atol=1e-7)

    def test_selection_and_canonical_command(self):
        pose = np.array([0., 0., 0.])
        candidates = np.array([[1, 1, .1], [0, 0, 0], [.03, -.01, -.01]])
        action, chosen, scores, poses = select_candidate(pose, .1, candidates, [.1, 0, 0], .1, 4, 2)
        self.assertLessEqual(scores[chosen], scores[0])
        prediction, _ = predict_candidates(pose, .1, action[None], .1)
        np.testing.assert_allclose(prediction[0], poses[chosen], atol=1e-7)
        self.assertTrue((np.abs(action) <= 1).all())
        with self.assertRaises(ValueError):
            predict_candidates(pose, .1, np.array([[np.nan, 0, 0]]), .1)

    @unittest.skipUnless(shutil.which("gcc"), "gcc unavailable")
    def test_actual_c_body(self):
        source = (Path(__file__).resolve().parents[1] / "pufferlib/ocean/drive/drive.h").read_text()
        start = source.index("        action_dx = clip(action_dx, -DELTA_MAX_DX")
        end = source.index("    } else {\n        // JERK dynamics model", start)
        body = source[start:end]
        code = r'''
#include <math.h>
#define DELTA_MAX_DX 3.5f
#define DELTA_MAX_DY 0.1f
#define A_LONG_MAX 8.0f
#define MAX_STEER 0.7f
typedef struct {float x,y,heading,heading_x,heading_y,vx,vy;
 float prev_action_dx,prev_action_dy,prev_action_dyaw,jerk_long,jerk_lat,jerk_yaw;} Agent;
typedef struct {float dt;} Env;
float clip(float x,float lo,float hi){return fminf(fmaxf(x,lo),hi);}
float normalize_heading(float x){if(x>M_PI)x-=2*M_PI;if(x < -M_PI)x+=2*M_PI;return x;}
void evaluate(float *in,float *out){
 Agent storage={0}; Agent *agent=&storage; Env e={in[4]}; Env *env=&e;
 agent->x=in[0]; agent->y=in[1]; agent->heading=in[2];
 agent->heading_x=cosf(in[2]);agent->heading_y=sinf(in[2]);agent->prev_action_dx=in[3];
 float action_dx=in[5]*3.5f,action_dy=in[6]*.1f,action_dyaw=in[7]*(M_PI/6);
'''+body+r'''
 out[0]=agent->x;out[1]=agent->y;out[2]=agent->heading;
 out[3]=agent->prev_action_dx;out[4]=agent->prev_action_dy;out[5]=agent->prev_action_dyaw;
}
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "oracle.c").write_text(code)
            subprocess.run(["gcc", "-shared", "-fPIC", "-O2", str(path / "oracle.c"),
                            "-lm", "-o", str(path / "oracle.so")], check=True)
            oracle = ctypes.CDLL(str(path / "oracle.so")).evaluate
            pointer = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
            oracle.argtypes, oracle.restype = [pointer, pointer], None
            rng = np.random.default_rng(42)
            for _ in range(500):
                pose = rng.uniform([-50, -50, -np.pi], [50, 50, np.pi]).astype(np.float32)
                previous = float(rng.uniform(-3, 3))
                dt = float(rng.choice([.05, .1, .2]))
                command = rng.uniform(-1, 1, 3).astype(np.float32)
                inputs = np.array([*pose, previous, dt, *command], dtype=np.float32)
                output = np.empty(6, dtype=np.float32)
                oracle(inputs, output)
                predicted, executed = predict_candidates(pose, previous, command[None], dt)
                np.testing.assert_allclose(predicted[0, :2], output[:2], atol=1e-5)
                self.assertLess(abs(wrap(predicted[0, 2] - output[2])), 1e-6)
                np.testing.assert_allclose(executed[0], output[3:], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
