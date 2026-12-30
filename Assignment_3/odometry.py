from ed5315 import sim_interface, robot_params
import math

previous_time = None

def estimate_pose(robot_state, Vl, Vr):
    #Dead-reckoning: integrate the two wheels' angular velocities into an
    #updated pose estimate.
    #
    #robot_state: [x, y, theta] - your own previous pose ESTIMATE, not ground
    #    truth. main.py seeds this once at the start from
    #    sim_interface.localize_robot(), then only ever updates it by
    #    calling this function from here on - it's never re-queried from the
    #    simulator.
    #Vl, Vr: left/right wheel angular velocities [rad/s], from
    #    ed5315.sensors.read_wheel_velocities() - these carry simulated
    #    encoder noise (not the commanded velocity), so your estimate will
    #    drift from ground truth over time. That drift is expected - it's
    #    exactly what this assignment is about.
    #
    #Use ed5315.sim_interface.sim_time() (and a module-level variable, e.g.
    #previous_time above) to get the elapsed time dt since your last call,
    #the same way Assignment 1/2's gtg sources its own dt.
    #Convert Vl/Vr to linear wheel speeds via robot_params.wheel_radius, then
    #to robot linear/angular velocity via robot_params.track_width, then
    #integrate x/y/theta forward by dt.
    #
    #return the updated [x, y, theta] estimate

    global previous_time
    x, y, theta = robot_state
    curr_time = sim_interface.sim_time()
    if previous_time is None:
        previous_time = curr_time
        return robot_state

    dt = curr_time - previous_time

    V, W = differential_drive(Vl, Vr)

    Vx, Vy = to_global(V, robot_state[2])

    x += Vx * dt
    y += Vy * dt
    theta += W * dt
    theta =  wrap(theta)

    previous_time = curr_time
    return (x, y, theta)

def differential_drive(Vl, Vr):
    
    V = 0.5 * (Vl + Vr) * robot_params.wheel_radius
    W = (Vr - Vl) * robot_params.wheel_radius / robot_params.track_width
    
    return V, W

def to_global(V, theta):
    Vx = V * math.cos(theta)
    Vy = V * math.sin(theta)
        
    return Vx, Vy


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))