"""
planner.py — Student Motion Planner Implementation
====================================================
See README.md for full instructions.

VPL EVALUATION CONTROL:
    Set TEST_ENVS below to choose which environments VPL evaluates.
    This saves time while developing — test on env 1 first, then
    add more as your planner improves.

    TEST_ENVS = [1]            # only env 1 (fastest)
    TEST_ENVS = [1, 2]        # envs 1 and 2
    TEST_ENVS = [1, 2, 3, 4]  # all environments (for final submission)
    TEST_ENVS = None           # same as [1, 2, 3, 4]

LOCAL TESTING (use test_local.py):
    python test_local.py --env 1 --pairs 3     # quick local test
    python test_local.py --env 1 --env 2       # multiple envs
    python test_local.py --gui                  # with visualisation
    python test_local.py                        # all envs, 10 pairs
"""
import math
import numpy as np
from motion_planning_env import UR5_JOINT_LOWER, UR5_JOINT_UPPER
from concurrent.futures import ThreadPoolExecutor

TEST_ENVS = [1, 2, 3]

class StudentPlanner:
    def __init__(self):
        pass

    def _to_list(self, x):
        return x.tolist() if hasattr(x, "tolist") else list(x)

    def _densify_path(self, path):
        refined = [path[0]]
        for i in range(1, len(path)):
            q1 = np.array(path[i - 1])
            q2 = np.array(path[i])
            dist = np.linalg.norm(q2 - q1)

            if dist <= 0.25:
                refined.append(path[i])
                continue

            steps = int(np.ceil(dist / 0.2))
            for t in np.linspace(0, 1, steps, endpoint=False)[1:]:
                refined.append(self._to_list(q1 + t * (q2 - q1)))

            refined.append(path[i])

        return refined

    def _normalize_paths(self, paths):
        max_len = max(len(p) for p in paths)
        new_paths = []
        for p in paths:
            new_p = p.copy()
            while len(new_p) < max_len:
                new_p.append(new_p[-1])
            new_paths.append(new_p)
        return new_paths

    # =========================================================
   
    def _smooth_paths(self, env, paths, iterations=40):

        def shortcut(path, r, full_paths):
            if len(path) < 4:
                return path

            path = path.copy()

            for _ in range(iterations):

                if len(path) < 4:
                    break

                i = np.random.randint(0, len(path) - 3)
                j = np.random.randint(i + 2, len(path))

                q1 = np.array(path[i])
                q2 = np.array(path[j])

                dist = np.linalg.norm(q2 - q1)
                steps = max(2, int(dist / 0.2))

                valid = True

                for k, alpha in enumerate(np.linspace(0, 1, steps)):
                    q_interp = q1 + alpha * (q2 - q1)
                    t = i + k

                    cfg = []
                    for ri in range(len(full_paths)):
                        if ri == r:
                            cfg.append(self._to_list(q_interp))
                        else:
                            other = full_paths[ri]
                            idx = min(t, len(other) - 1)
                            cfg.append(other[idx])

                    if env.check_collision_all(cfg):
                        valid = False
                        break

                if valid:
                    path = path[:i+1] + path[j:]

            return path

        new_paths = []
        for r, p in enumerate(paths):
            p2 = shortcut(p, r, paths)
            new_paths.append(self._densify_path(p2))

        return new_paths

    # =========================================================

    def plan(self, env, start_configs, goal_configs):
        n = env.num_robots

        def plan_single(r):
            return self._rrt_connect_lazy(env, r, start_configs[r], goal_configs[r])

        with ThreadPoolExecutor(max_workers=n) as executor:
            paths = list(executor.map(plan_single, range(n)))

        if any(p is None for p in paths):
            return None

        paths = self._resolve_collisions(env, paths)

        if self._check_no_collision(env, paths):
            paths = self._smooth_paths(env, paths)  
            return self._normalize_paths(paths)

        for _ in range(2):
            order = np.random.permutation(n)
            new_paths = [None] * n

            for r in order:
                for _ in range(2):
                    p = self._rrt_priority(env, r, start_configs, goal_configs, new_paths)
                    if p is not None:
                        new_paths[r] = p
                        break
                if new_paths[r] is None:
                    break

            if all(p is not None for p in new_paths):
                if self._check_no_collision(env, new_paths):
                    new_paths = self._smooth_paths(env, new_paths)  
                    return self._normalize_paths(new_paths)

        cbs = self._cbs_lite(env, start_configs, goal_configs)
        if cbs is not None:
            cbs = self._smooth_paths(env, cbs) 
            return self._normalize_paths(cbs)

        return None

    # =========================================================

    def _fix_endpoints(self, path, start, goal):
        path[0] = self._to_list(start)
        path[-1] = self._to_list(goal)
        return path

    def _check_no_collision(self, env, paths):
        max_len = max(len(p) for p in paths)

        for t in range(max_len):
            cfg = []
            for i in range(len(paths)):
                idx = min(t, len(paths[i]) - 1)
                cfg.append(paths[i][idx])

            if env.check_collision_all(cfg):
                return False

        return True

    def _resolve_collisions(self, env, paths, max_delay=25):
        import copy
        paths = copy.deepcopy(paths)

        for _ in range(max_delay):
            max_len = max(len(p) for p in paths)

            for t in range(max_len):
                cfg = []
                for i in range(len(paths)):
                    idx = min(t, len(paths[i]) - 1)
                    cfg.append(paths[i][idx])

                if env.check_collision_all(cfg):
                    r = np.random.randint(len(paths))
                    paths[r] = [paths[r][0]] + paths[r]
                    break
            else:
                return paths

        return paths


    def _rrt_priority(self, env, ri, start_configs, goal_configs, all_paths,
                     max_iter=1400, step=0.35, goal_thresh=0.2):

        start = np.array(start_configs[ri])
        goal = np.array(goal_configs[ri])

        def sample():
            return np.array([np.random.uniform(l, h)
                             for l, h in zip(UR5_JOINT_LOWER, UR5_JOINT_UPPER)])

        def nearest(nodes, q):
            return int(np.argmin([np.linalg.norm(n[0] - q) for n in nodes]))

        def steer(q_from, q_to):
            d = q_to - q_from
            dist = np.linalg.norm(d)
            if dist > step:
                d = d / dist * step
            return q_from + d

        def get_other_config(i, t):
            if all_paths[i] is None:
                return start_configs[i]
            if t < len(all_paths[i]):
                return all_paths[i][t]
            return all_paths[i][-1]

        def is_valid_edge(q_from, q_to, t_from):
            dist = np.linalg.norm(q_to - q_from)
            if dist < 0.2:
                steps = 2
            else:
                steps = int(dist / 0.2)

            for k, alpha in enumerate(np.linspace(0, 1, steps)):
                q_interp = q_from + alpha * (q_to - q_from)
                t = t_from + k

                cfg = []
                for i in range(len(all_paths)):
                    if i == ri:
                        cfg.append(self._to_list(q_interp))
                    else:
                        cfg.append(get_other_config(i, t))

                if env.check_collision_all(cfg):
                    return False

            return True

        for attempt in range(2):
            np.random.seed(None)

            nodes = [(start, 0)]
            parents = [-1]

            for _ in range(max_iter):

                if np.random.rand() < 0.2:
                    idx = np.random.randint(len(nodes))
                    q_near, t_near = nodes[idx]
                    q_new = q_near.copy()
                else:
                    q_rand = goal if np.random.rand() < 0.2 else sample()
                    idx = nearest(nodes, q_rand)
                    q_near, t_near = nodes[idx]
                    q_new = steer(q_near, q_rand)

                t_new = nodes[idx][1] + 1

                if not is_valid_edge(nodes[idx][0], q_new, nodes[idx][1]):
                    continue

                nodes.append((q_new, t_new))
                parents.append(idx)

                if np.linalg.norm(q_new - goal) < goal_thresh:

                    if not is_valid_edge(q_new, goal, t_new):
                        continue

                    nodes.append((goal, t_new + 1))
                    parents.append(len(nodes) - 2)

                    path = []
                    i = len(nodes) - 1
                    while i != -1:
                        path.append(nodes[i][0])
                        i = parents[i]

                    path = [self._to_list(p) for p in path[::-1]]
                    path = self._fix_endpoints(path, start, goal)
                    return self._densify_path(path)

        # fallback
        for _ in range(2):
            p = self._rrt_connect_lazy(env, ri, start_configs[ri], goal_configs[ri])
            if p is not None:
                return p

        return None

    # =========================================================

    def _cbs_lite(self, env, start_configs, goal_configs):
        paths = []

        for r in range(env.num_robots):
            p = self._rrt_connect_lazy(env, r, start_configs[r], goal_configs[r])
            if p is None:
                return None
            paths.append(p)

        return paths if self._check_no_collision(env, paths) else None

    # =========================================================

    def _rrt_connect_lazy(self, env, ri, start, goal,
                          max_iter=2000, step=0.35, goal_thresh=0.2):

        start = np.array(start)
        goal = np.array(goal)

        def sample():
            return np.array([np.random.uniform(l, h)
                             for l, h in zip(UR5_JOINT_LOWER, UR5_JOINT_UPPER)])

        def nearest(nodes, q):
            return int(np.argmin([np.linalg.norm(n - q) for n in nodes]))

        def steer(q_from, q_to):
            d = q_to - q_from
            dist = np.linalg.norm(d)
            if dist > step:
                d = d / dist * step
            return q_from + d

        def is_valid(q):
            return not env.check_collision_single_robot(ri, self._to_list(q))

        for attempt in range(3):
            np.random.seed(None)

            nodes = [start]
            parents = [-1]

            for _ in range(max_iter):
                q_rand = goal if np.random.rand() < 0.25 else sample()
                i = nearest(nodes, q_rand)
                q_new = steer(nodes[i], q_rand)

                steps = max(2, int(np.linalg.norm(q_new - nodes[i]) / 0.1))
                valid = True
                for alpha in np.linspace(0, 1, steps):
                    q_interp = nodes[i] + alpha * (q_new - nodes[i])
                    if not is_valid(q_interp):
                        valid = False
                        break

                if not valid:
                    continue

                nodes.append(q_new)
                parents.append(i)

                if np.linalg.norm(q_new - goal) < goal_thresh:
                    path = []
                    idx = len(nodes) - 1
                    while idx != -1:
                        path.append(nodes[idx])
                        idx = parents[idx]

                    path = [self._to_list(p) for p in path[::-1]]
                    path = self._fix_endpoints(path, start, goal)
                    return self._densify_path(path)

        return None


def get_planner():
    return StudentPlanner()