import math
from ed5315 import sim_interface, robot_params
from ed5315.sensors import TrackedObstacle

gtg_curr_time = None
gtg_previous_time = None
obs_curr_time = None
obs_previous_time = None

class PIDController:
    def __init__(self, Kp = 0.0, Ki = 0.0, Kd = 0.0):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.prev_error = 0.0
        self.total_error = 0.0

    def control(self, error, timestep):
        self.total_error += error
        qty = self.Kp * error + self.Kd * (error - self.prev_error) / timestep + self.Ki * self.total_error * timestep

        self.prev_error = error
        return qty

class FOVMask:
    def __init__(self, c):
        self.c = c

    def mask(self, angle, c=None):
        """
        Calculates the field of view mask.

        Parameters:
        - angle (float): The interaction angle in RADIANS.
        - c (float, optional): Overrides self.c for this call if provided.
        """
        if c is None:
            c = self.c
        return c + (1 - c) * (1 + math.cos(angle)) / 2

v_controller = PIDController(0.25, 0, 0)
w_controller = PIDController(0.5, 0, 0.1)
obs_controller = PIDController(0.5, 0, 0.15)
fov_mask = FOVMask(0.2)


def euclid_dist(dx, dy):
    return math.sqrt(dx**2 + dy**2)

def circ_diff(a, b, max_val=2*math.pi):
    return (a - b + max_val / 2) % max_val - max_val / 2

def at_goal(robot_state, goal_state):
    if euclid_dist((robot_state[0] - goal_state[0]), (robot_state[1] - goal_state[1])) < robot_params.goal_threshold:
        return True
    return False

def gtg(robot_state, goal_state):

    #The Go to goal controller
    #Create a PD controller for angular velocity
    #Create a seperate P controller for linear velocity
    #return [V, W]
    global gtg_curr_time, gtg_previous_time, v_controller, w_controller
    
    if gtg_curr_time is None:
        gtg_curr_time = sim_interface.sim_time()
        gtg_previous_time = gtg_curr_time
        return [0.0, 0.0]

    gtg_previous_time = gtg_curr_time
    gtg_curr_time = sim_interface.sim_time()
    timestep = gtg_curr_time - gtg_previous_time

    if timestep <= 0.0:
        return [0.0, 0.0]
    
    dist_e = max(euclid_dist((robot_state[0] - goal_state[0]), (robot_state[1] - goal_state[1])), 1e-4)
    orit_e = circ_diff(math.atan2(goal_state[1] - robot_state[1], goal_state[0] - robot_state[0]), robot_state[2])

    V = v_controller.control(dist_e, timestep) * (1.0 + math.cos(orit_e)) / 2.0
    W = w_controller.control(orit_e, timestep)

    return V, W

def avoid_obstacles(robot_state, nearby_obstacles):
    global obs_curr_time, obs_previous_time, obs_controller
    x, y, theta = robot_state

    # Initialize time if it's the first run
    if obs_curr_time is None:
        obs_curr_time = sim_interface.sim_time()
        obs_previous_time = obs_curr_time
        return [0.0, 0.0]

    obs_previous_time = obs_curr_time
    obs_curr_time = sim_interface.sim_time()
    timestep = obs_curr_time - obs_previous_time

    if timestep <= 0.0:
        return [0.0, 0.0]

    net_x, net_y = 0.0, 0.0
    min_dist = float('inf')

    for obs_x, obs_y in nearby_obstacles:
        dx = x - obs_x
        dy = y - obs_y
        dist = max(euclid_dist(dx, dy), 1e-3)  # avoid div-by-zero
        min_dist = min(min_dist, dist)

        weight = 1.0 / dist**2
        fov = fov_mask.mask(circ_diff(math.atan2(-dy, -dx), theta))
        net_x += fov * weight * dx / dist
        net_y += fov * weight * dy / dist

    desired_heading = math.atan2(net_y, net_x)
    heading_error = circ_diff(desired_heading, theta)

    W = obs_controller.control(heading_error, timestep)
    V = robot_params.pioneer_max_V * min(1.0, min_dist / robot_params.obstacle_sense_radius)

    return [V, W]

def pruned_obstacles(nearby:list[TrackedObstacle], robot_state):
    obs = []
    x, y, _ = robot_state

    for ob in nearby:
        if euclid_dist(ob.world_x - x, ob.world_y - y) <= 2:
            obs.append((ob.world_x, ob.world_y))
    return obs

def navigation_state_machine(robot_state, goal_state, nearby_obstacles):
    #Combine gtg() and avoid_obstacles() into a state machine that switches
    #between goal-seeking and obstacle-avoidance behaviour.
    #Design your own switching logic here.
    #return [V, W]
    V_goal, W_goal = gtg(robot_state, goal_state)
    pruned = pruned_obstacles(nearby_obstacles, robot_state)
    # print(pruned)
    if pruned:
        V_obs, W_obs = avoid_obstacles(robot_state, pruned)

        x, y, theta = robot_state
        obs_x, obs_y = min(pruned, key=lambda o: euclid_dist(x - o[0], y - o[1]))
        bearing = circ_diff(math.atan2(obs_y - y, obs_x - x), theta)
        behind_weight = fov_mask.mask(bearing, c=0.0)

        return behind_weight * V_obs + 0.4 * V_goal, behind_weight * W_obs + 0.4 * W_goal
    else:
        return V_goal, W_goal
    
def differential_drive_ik(V, W):
    #Ensure the given V and W fall within robot_params.pioneer_max_W, robot_params.pioneer_max_V
    #Convert a desired linear velocity V [m/s] and angular velocity W [rad/s]
    #into left/right wheel angular velocities [rad/s], using
    #robot_params.wheel_radius and robot_params.track_width.
    #return [Vl, Vr]
    
    V = max(min(V, robot_params.pioneer_max_V), -robot_params.pioneer_max_V)
    W = max(min(W, robot_params.pioneer_max_W), -robot_params.pioneer_max_W)

    Vl = (2 * V - W * robot_params.track_width) / (2 * robot_params.wheel_radius)
    Vr = (2 * V + W * robot_params.track_width) / (2 * robot_params.wheel_radius)
        
    return [Vl, Vr]