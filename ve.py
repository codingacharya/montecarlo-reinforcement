# app.py
# Streamlit MCTS demo: Autonomous vehicle decision-making at an intersection
# Run: streamlit run app.py

import math
import random
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrow

# -------------------------
# Environment (grid-world)
# -------------------------

"""
World layout (top-down):
- 4-lane cross intersection centered at (0,0)
- Ego starts on southbound-to-northbound approach (y < 0 going +y).
- Discrete time steps, simple kinematics.
- Cross traffic can randomly appear from left->right or right->left.
- Traffic light cycles: {GREEN_NS, YELLOW_NS, RED_NS} for north-south;
  east-west is complementary.
"""

@dataclass(frozen=True)
class Vehicle:
    x: float
    y: float
    vx: float
    vy: float
    length: float = 4.0
    width: float = 2.0
    id: str = "other"

@dataclass(frozen=True)
class Ego:
    x: float
    y: float
    speed: float
    heading: float  # radians; 0 means +x, pi/2 means +y
    length: float = 4.5
    width: float = 2.0

@dataclass(frozen=True)
class State:
    ego: Ego
    others: Tuple[Vehicle, ...]
    light_phase: str        # "GREEN_NS", "YELLOW_NS", "RED_NS"
    t_in_phase: int         # steps elapsed in current phase
    step: int
    done: bool
    reached_goal: bool

class IntersectionEnv:
    def __init__(
        self,
        seed: int = 0,
        dt: float = 0.5,                # seconds per step
        light_cycle: Dict[str, int] = None,
        spawn_prob_lr: float = 0.15,    # cross-traffic spawn probability per step per side
        lane_center_x: float = 0.0,
        goal_y: float = 40.0,
        min_y: float = -50.0,
        max_y: float = 50.0,
        speed_limits=(0.0, 14.0),       # m/s (0..~50 km/h)
        intersection_half: float = 6.0, # half-width of the intersection box
    ):
        self.rng = random.Random(seed)
        self.dt = dt
        self.spawn_prob_lr = spawn_prob_lr
        self.lane_center_x = lane_center_x
        self.goal_y = goal_y
        self.min_y = min_y
        self.max_y = max_y
        self.vmin, self.vmax = speed_limits
        self.intersection_half = intersection_half

        if light_cycle is None:
            # steps per phase (with dt=0.5s, this is 10s/3s/10s)
            light_cycle = {"GREEN_NS": 20, "YELLOW_NS": 6, "RED_NS": 20}
        self.light_cycle = light_cycle
        self.phases = ["GREEN_NS", "YELLOW_NS", "RED_NS"]  # NS; EW is complementary

        self.reset()

    # --------- Public API ----------
    def reset(self) -> State:
        ego = Ego(x=self.lane_center_x, y=-45.0, speed=6.0, heading=math.pi/2)
        self.state = State(
            ego=ego,
            others=tuple(),
            light_phase="GREEN_NS",
            t_in_phase=0,
            step=0,
            done=False,
            reached_goal=False,
        )
        return self.state

    def clone(self) -> "IntersectionEnv":
        env = IntersectionEnv(
            seed=0, dt=self.dt, light_cycle=self.light_cycle,
            spawn_prob_lr=self.spawn_prob_lr, lane_center_x=self.lane_center_x,
            goal_y=self.goal_y, min_y=self.min_y, max_y=self.max_y,
            speed_limits=(self.vmin, self.vmax), intersection_half=self.intersection_half
        )
        env.state = self.state
        env.rng = random.Random(self.rng.random())  # decouple clones
        return env

    def step(self, action: str) -> Tuple[State, float, bool, Dict]:
        """
        Actions: "ACCEL", "DECEL", "MAINTAIN", "STOP"
        """
        if self.state.done:
            return self.state, 0.0, True, {}

        ego = self.state.ego
        accel = 0.0
        if action == "ACCEL": accel = 2.5
        elif action == "DECEL": accel = -3.0
        elif action == "STOP": accel = -5.0
        elif action == "MAINTAIN": accel = 0.0

        # update ego speed (bounded)
        new_speed = max(self.vmin, min(self.vmax, ego.speed + accel * self.dt))
        # simple kinematics along heading (+y)
        new_y = ego.y + new_speed * self.dt * math.sin(ego.heading)
        new_ego = Ego(x=ego.x, y=new_y, speed=new_speed, heading=ego.heading,
                      length=ego.length, width=ego.width)

        # advance light
        phase, t = self._advance_light(self.state.light_phase, self.state.t_in_phase)

        # spawn/move others
        others = list(self._evolve_others(self.state.others))

        # compute reward, collisions, goal
        collided = self._check_collision(new_ego, others)
        reached_goal = new_ego.y >= self.goal_y

        reward = 0.0
        # safety
        if collided:
            reward -= 100.0
        # progress reward
        reward += (new_ego.y - ego.y) * 0.8
        # red-light penalty if in intersection box
        if self._in_intersection(new_ego) and phase in ("RED_NS",):
            reward -= 15.0
        # yellow caution penalty small
        if self._in_intersection(new_ego) and phase in ("YELLOW_NS",):
            reward -= 4.0
        # comfort penalty for hard braking
        if accel < -3.5:
            reward -= 1.0
        # small living cost to discourage idling forever
        reward -= 0.1

        done = collided or reached_goal or (new_ego.y < self.min_y) or (new_ego.y > self.max_y)

        new_state = State(
            ego=new_ego,
            others=tuple(others),
            light_phase=phase,
            t_in_phase=t,
            step=self.state.step + 1,
            done=done,
            reached_goal=reached_goal,
        )
        self.state = new_state
        return new_state, reward, done, {}

    # --------- Internals ----------
    def _advance_light(self, phase: str, t_in_phase: int) -> Tuple[str, int]:
        t = t_in_phase + 1
        if t < self.light_cycle[phase]:
            return phase, t
        # switch phase
        idx = self.phases.index(phase)
        next_phase = self.phases[(idx + 1) % len(self.phases)]
        return next_phase, 0

    def _evolve_others(self, others: Tuple[Vehicle, ...]) -> List[Vehicle]:
        # move existing cross-traffic along x; cull if out of bounds
        moved = []
        for v in others:
            new_x = v.x + v.vx * self.dt
            new_y = v.y + v.vy * self.dt
            if abs(new_x) < 60 and abs(new_y) < 60:
                moved.append(Vehicle(new_x, new_y, v.vx, v.vy, v.length, v.width, v.id))
        # spawn new cross traffic occasionally on y ~ 0 (the intersection lane)
        # left->right
        if self.rng.random() < self.spawn_prob_lr:
            moved.append(Vehicle(x=-60.0, y=self.rng.uniform(-2.0, 2.0),
                                 vx=self.rng.uniform(8.0, 12.0), vy=0.0, id=f"L{self.rng.randint(0,9999)}"))
        # right->left
        if self.rng.random() < self.spawn_prob_lr:
            moved.append(Vehicle(x=60.0, y=self.rng.uniform(-2.0, 2.0),
                                 vx=-self.rng.uniform(8.0, 12.0), vy=0.0, id=f"R{self.rng.randint(0,9999)}"))
        return moved

    def _rect(self, x, y, length, width, heading_rad):
        # return rectangle corners axis-aligned approximation (no rotation for simplicity)
        return (x - width/2, y - length/2, width, length)

    def _overlap(self, r1, r2):
        x1,y1,w1,h1 = r1
        x2,y2,w2,h2 = r2
        return not (x1+w1 < x2 or x2+w2 < x1 or y1+h1 < y2 or y2+h2 < y1)

    def _check_collision(self, ego: Ego, others: List[Vehicle]) -> bool:
        ego_rect = self._rect(ego.x, ego.y, ego.length, ego.width, ego.heading)
        for v in others:
            v_rect = self._rect(v.x, v.y, v.length, v.width, 0.0)
            if self._overlap(ego_rect, v_rect):
                return True
        return False

    def _in_intersection(self, ego: Ego) -> bool:
        h = self.intersection_half
        return (-h <= ego.x <= h) and (-h <= ego.y <= h)

    def legal_actions(self, state: State) -> Tuple[str, ...]:
        # simple action set; if already nearly stopped, no STOP again penalty difference
        return ("ACCEL", "DECEL", "MAINTAIN", "STOP")

# -------------------------
# MCTS Implementation
# -------------------------

class MCTSNode:
    def __init__(self, state: State, parent=None, action_from_parent: Optional[str]=None):
        self.state = state
        self.parent = parent
        self.children: Dict[str, "MCTSNode"] = {}
        self.action_from_parent = action_from_parent
        self.N = 0  # visit count
        self.W = 0.0  # total value
        self.Q = 0.0  # mean value
        self.untried_actions: List[str] = []

    def expand(self, env: IntersectionEnv):
        if not self.untried_actions:
            self.untried_actions = list(env.legal_actions(self.state))
        if not self.untried_actions:
            return None
        action = self.untried_actions.pop()
        env_copy = env.clone()
        env_copy.state = self.state  # set exact state
        next_state, reward, done, _ = env_copy.step(action)
        child = MCTSNode(next_state, parent=self, action_from_parent=action)
        child._edge_reward = reward
        self.children[action] = child
        return child

    def is_leaf(self):
        return len(self.children) == 0

    def backprop(self, value: float):
        node = self
        while node is not None:
            node.N += 1
            node.W += value
            node.Q = node.W / node.N
            node = node.parent

def uct_score(parent: MCTSNode, child: MCTSNode, c_puct: float) -> float:
    # Classic UCT: Q + c * sqrt(ln(N_parent)/(1+N_child))
    if child.N == 0:
        return float("inf")
    return child.Q + c_puct * math.sqrt(math.log(parent.N + 1) / child.N)

def default_rollout_policy(env: IntersectionEnv, state: State, horizon: int) -> float:
    # random policy within legal actions, sum rewards
    total = 0.0
    discount = 1.0
    gamma = 0.98
    env_copy = env.clone()
    env_copy.state = state
    for _ in range(horizon):
        if env_copy.state.done:
            break
        actions = env_copy.legal_actions(env_copy.state)
        a = random.choice(actions)
        s2, r, d, _ = env_copy.step(a)
        total += discount * r
        discount *= gamma
        if d: break
    return total

def mcts_plan(
    env: IntersectionEnv,
    root_state: State,
    iters: int = 300,
    c_puct: float = 1.4,
    rollout_horizon: int = 16,
) -> Tuple[str, Dict]:
    root = MCTSNode(root_state, parent=None)
    root.untried_actions = list(env.legal_actions(root_state))

    for _ in range(iters):
        # Selection
        node = root
        env_sim = env.clone()
        env_sim.state = root_state

        # Descend using UCT until a node with untried actions (or terminal)
        while node.untried_actions == [] and not node.state.done and node.children:
            # pick child with highest UCT
            best_a, best_child, best_score = None, None, -1e9
            for a, child in node.children.items():
                score = uct_score(node, child, c_puct)
                if score > best_score:
                    best_a, best_child, best_score = a, child, score
            # step the environment using that action so rollout starts from correct state
            env_sim.state = node.state
            ns, r, d, _ = env_sim.step(best_a)
            node = best_child

        # Expansion
        if not node.state.done:
            child = node.expand(env_sim)
            if child is not None:
                node = child

        # Simulation
        # Start from node.state (already advanced) and add rollout value;
        # also include the immediate edge reward if present
        edge_reward = getattr(node, "_edge_reward", 0.0)
        rollout_value = default_rollout_policy(env, node.state, rollout_horizon)

        # Backprop
        node.backprop(edge_reward + rollout_value)

    # Choose action with highest visit count
    if not root.children:
        # fallback (e.g., terminal)
        actions = env.legal_actions(root_state)
        return random.choice(actions), {"fallback": True}

    best_a = max(root.children.items(), key=lambda kv: kv[1].N)[0]
    info = {
        "visits": {a: child.N for a, child in root.children.items()},
        "values": {a: round(child.Q, 2) for a, child in root.children.items()},
        "fallback": False,
    }
    return best_a, info

# -------------------------
# Visualization
# -------------------------

def draw_scene(state: State, env: IntersectionEnv, plan_info: Optional[Dict] = None):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-30, 30)
    ax.set_ylim(-50, 50)
    ax.set_aspect('equal', adjustable='box')

    # Road (simple rectangles)
    ax.add_patch(Rectangle((-30, -3), 60, 6, alpha=0.2))  # East-West road
    ax.add_patch(Rectangle((-3, -50), 6, 100, alpha=0.2)) # North-South road

    # Intersection box
    h = env.intersection_half
    ax.add_patch(Rectangle((-h, -h), 2*h, 2*h, fill=False, linewidth=2))

    # Traffic light indicator for NS
    phase = state.light_phase
    title = f"Light (NS): {phase} | Step: {state.step}"
    ax.set_title(title)

    # Ego vehicle (arrow)
    ex, ey = state.ego.x, state.ego.y
    ax.add_patch(Rectangle((ex - state.ego.width/2, ey - state.ego.length/2),
                           state.ego.width, state.ego.length, linewidth=2))
    ax.add_patch(FancyArrow(ex, ey - 3, 0, 6, width=0.2, length_includes_head=True))

    # Other vehicles
    for v in state.others:
        ax.add_patch(Rectangle((v.x - v.width/2, v.y - v.length/2),
                               v.width, v.length, linewidth=1))
        ax.add_patch(Circle((v.x, v.y), 0.3))

    # Goal line
    ax.axhline(env.goal_y, linestyle='--')

    # Legend-like text
    ax.text(-29, 47, "Ego: northbound", fontsize=9)
    ax.text(-29, 43, "Cross-traffic: east-west", fontsize=9)
    if plan_info:
        visits = plan_info.get("visits", {})
        values = plan_info.get("values", {})
        lines = ["MCTS (visits / value):"]
        for a in ("ACCEL", "MAINTAIN", "DECEL", "STOP"):
            if a in visits:
                lines.append(f"{a}: {visits[a]} / {values.get(a, 0)}")
        ax.text(-29, -47, "\n".join(lines), fontsize=9, va="bottom")

    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    st.pyplot(fig)

# -------------------------
# Streamlit UI
# -------------------------

st.set_page_config(page_title="MCTS for Autonomous Intersection", layout="wide")
st.title("🚗 Monte Carlo Tree Search for Intersection Decision-Making")

with st.sidebar:
    st.header("Simulation Settings")
    seed = st.number_input("Random seed", min_value=0, value=42, step=1)
    spawn_prob = st.slider("Cross-traffic spawn prob", 0.0, 0.6, 0.15, 0.01)
    vmax = st.slider("Ego max speed (m/s)", 5.0, 20.0, 14.0, 0.5)
    green = st.slider("NS GREEN steps", 5, 60, 20, 1)
    yellow = st.slider("NS YELLOW steps", 3, 30, 6, 1)
    red = st.slider("NS RED steps", 5, 60, 20, 1)

    st.header("MCTS Settings")
    iters = st.slider("MCTS iterations", 50, 2000, 400, 50)
    c_puct = st.slider("UCT exploration (c)", 0.1, 3.0, 1.4, 0.1)
    horizon = st.slider("Rollout horizon (steps)", 4, 40, 16, 1)

    st.caption("Tip: increase iterations for more reliable decisions, "
               "increase spawn probability for harder scenarios.")

# Session state for environment
def make_env():
    return IntersectionEnv(
        seed=seed,
        dt=0.5,
        light_cycle={"GREEN_NS": int(green), "YELLOW_NS": int(yellow), "RED_NS": int(red)},
        spawn_prob_lr=float(spawn_prob),
        speed_limits=(0.0, float(vmax))
    )

if "env" not in st.session_state or st.button("🔄 Reset Simulation"):
    st.session_state.env = make_env()
    st.session_state.env.reset()
    st.session_state.info = None

env: IntersectionEnv = st.session_state.env

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Top-Down View")
    draw_scene(env.state, env, st.session_state.info)

with col2:
    st.subheader("Agent Controls")
    if env.state.done:
        if env.state.reached_goal:
            st.success("Goal reached! ✅")
        else:
            st.error("Episode ended (collision or bounds). ❌")
    else:
        st.write(f"Speed: **{env.state.ego.speed:.1f} m/s**")
        st.write(f"Position y: **{env.state.ego.y:.1f} m**")
        st.write(f"Light (NS): **{env.state.light_phase}**")

    st.markdown("---")
    st.write("### MCTS Plan")
    if not env.state.done:
        # Plan now
        best_action, info = mcts_plan(
            env=env, root_state=env.state,
            iters=int(iters), c_puct=float(c_puct), rollout_horizon=int(horizon)
        )
        st.session_state.info = info
        st.write("Recommended action:", f"**{best_action}**")
        st.json(info)
        if st.button("▶️ Execute Best Action"):
            s2, r, d, _ = env.step(best_action)
            st.toast(f"Action {best_action} → reward {r:.2f}")
            time.sleep(0.05)
            st.rerun()

    st.markdown("---")
    st.write("### Manual Step")
    a = st.selectbox("Choose action", ("ACCEL", "MAINTAIN", "DECEL", "STOP"))
    if st.button("Step with manual action"):
        s2, r, d, _ = env.step(a)
        st.toast(f"Manual {a} → reward {r:.2f}")
        time.sleep(0.05)
        st.rerun()

st.markdown(
    """
**How it works**

- The **environment** simulates a northbound ego car, a signalized intersection, and **stochastic cross traffic**.
- The **MCTS planner** runs for a configurable number of iterations:
  - **Selection** with UCT, **Expansion** of new actions, **Simulation** via random rollouts,
  - **Backpropagation** of discounted rewards (progress, safety, traffic-law penalties).
- The chosen action balances **safety (avoid collisions & red-light penalty)** and **efficiency (progress to goal)**.
"""
)
