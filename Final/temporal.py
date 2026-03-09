import tensorflow as tf
import numpy as np
import cv2
# deepflow = cv2.optflow.createOptFlow_DeepFlow()
def warp_flow(img,flow):

    h,w = flow.shape[:2]
    flow = -flow
    flow[:,:,0] += np.arange(w)
    flow[:,:,1] += np.arange(h)[:,np.newaxis]
    # print(f"img dtype:  {img.dtype},  shape: {img.shape}")
    # print(f"flow dtype: {flow.dtype}, shape: {flow.shape}")

    res = cv2.remap(img, flow, None, cv2.INTER_LINEAR)
    return res

def create_average_flow(flow,backward_flow):

    average_flow = np.zeros(flow.shape)

    for x in range(len(flow[0])):
        for y in range(len(flow[0][x])):
            x_index = int(round(x + backward_flow[0][x][y][1]))
            y_index = int(round(y + backward_flow[0][x][y][0])) 
            if x_index < len(flow[0]) and y_index < len(flow[0][x]):
                average_flow[0][x][y] = flow[0][int(round(x + backward_flow[0][x][y][1]))][int(round(y + backward_flow[0][x][y][0]))]
    return average_flow


def get_flow(img1, img2):
    """
    Computes optical flow between two frames using Farneback.

    Input:
        img1: np.array (H, W, 3) float32 or uint8 — source frame
        img2: np.array (H, W, 3) float32 or uint8 — target frame

    Returns:
        flow: np.array (H, W, 2) float32 — (u, v) displacement vectors
    """
    gray1 = np.ascontiguousarray(cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY))
    gray2 = np.ascontiguousarray(cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY))

    # flow = deepflow.calc(gray1, gray2, None)
    flow = cv2.calcOpticalFlowFarneback(
        gray1, gray2,
        flow=None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0
    )


    return flow  # shape (H, W, 2), dtype float32

def create_flow_list(index,J,frames):

    flow_list = {}
    backward_flow_list = {}
    average_flow_list = {}

    for i in J:
        if index - i < 0:
            break
        # print(type(frames[index-i][0]))
        flow_list[i] = tf.convert_to_tensor([get_flow(frames[index-i][0].numpy() * 255, frames[index][0].numpy() * 255)]).numpy() 
        
        backward_flow_list[i] = tf.convert_to_tensor([get_flow(frames[index][0].numpy() * 255, frames[index-i][0].numpy() * 255)]).numpy()
        average_flow_list[i] = create_average_flow(flow_list[i], backward_flow_list[i])

    return flow_list, backward_flow_list, average_flow_list

def check_disocclusion(warped_flow, backward_flow):

    foward_flow = (warped_flow + backward_flow)
    
    lhs = np.linalg.norm(foward_flow + backward_flow) ** 2
    rhs = (0.01 * (np.linalg.norm(foward_flow)**2 + np.linalg.norm(backward_flow)**2) + 0.5)

    # lhs = (residual + backward_flow) ** 2
    # rhs = (0.01 * ((residual)**2 + (backward_flow)**2) + 0.5)

    return lhs > rhs 

def detect_motion_boundary(a,b,c,d):

    grad_u = np.linalg.norm(a-b) ** 2
    grad_v = np.linalg.norm(c-d) ** 2

    rhs = 0.01 * (np.linalg.norm((a,c))**2) + 0.002

    # grad_u = a-b ** 2
    # grad_v = c-d ** 2
    # rhs = 0.01 * ((a,c)**2) + 0.002

    lhs = grad_u + grad_v
    return lhs > rhs

def create_c_matrix(index, i, average_flow, backward_flow, frames):

    c = np.ones(frames[index - i].shape)

    for x in range(len(average_flow[0])):
        for y in range(len(average_flow[0][x])):
            if check_disocclusion(average_flow[0][x][y], backward_flow[0][x][y]) or x < len(backward_flow[0]) - 1 and y < len(backward_flow[0][x]) - 1 and detect_motion_boundary(backward_flow[0][x][y][1],
                    backward_flow[0][x + 1][y][1],
                    backward_flow[0][x][y][0],
                    backward_flow[0][x][y + 1][0]):
                
                c[0][x][y] = np.zeros(3)

    return c

def create_c_list(index, average_flow_list, backward_flow_list, J, frames):

    c_list = {}
    for i in J:
        if index - i < 0:
            break

        c_list[i] = create_c_matrix(index, i, average_flow_list[i], backward_flow_list[i], frames)

    return c_list

def create_c_long(i, c_list, J):

    
    sum = np.zeros(c_list[i].shape)
    
    for x in J:
        if x == i:
            break
        sum += c_list[x]
    return np.maximum(c_list[i] - sum, np.zeros(c_list[i].shape))