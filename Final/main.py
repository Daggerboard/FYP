import tensorflow as tf
import numpy as np
import argparse

import math
import time
import datetime
import utils
import model
import temporal
import loss as Loss

from tensorflow.keras.applications.vgg19 import VGG19
from tensorflow.keras.models import Model


def train_step(image, omega, c, index,num_content_layers,num_style_layers, style_targets, content_targets):
    with tf.GradientTape() as tape:
        outputs = extractor(image)
        loss = Loss.style_content_loss(outputs,omega, c, index, image, num_content_layers,num_style_layers,style_targets, content_targets, J)
        loss += total_variation_weight*tf.image.total_variation(image)

    grad = tape.gradient(loss, image)
    opt.apply_gradients([(grad, image)])
    image.assign(utils.clip_0_1(image))

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Currently, memory growth needs to be the same across GPUs
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logical_gpus = tf.config.list_logical_devices('GPU')
        # print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
    except RuntimeError as e:
        # Memory growth must be set before GPUs have been initialized
        print(e)

style_path = "../Data/Style/starry_night.png"

style_image,_ = utils.load_img(style_path)
vgg = tf.keras.applications.VGG19(include_top=False, weights='imagenet')

content_layers = ['block5_conv2'] 

style_layers = ['block1_conv1',
                'block2_conv1',
                'block3_conv1', 
                'block4_conv1', 
                'block5_conv1']

num_content_layers = len(content_layers)
num_style_layers = len(style_layers)

extractor = model.StyleContentModel(style_layers, content_layers)

style_targets = extractor(style_image)['style']

tf.keras.backend.clear_session()
print("Session Cleared")

start = time.time()

frames, frame_height,frame_width,fps = utils.get_frames_from_video('../Data/Video/giraffes_1280p.mp4')

epochs = 3
steps_per_epoch = 50
total_variation_weight=30

results = []
J = [1]

count = 0
time_taken = 0

for index,frame in enumerate(frames):
    frame_time = time.time()
    opt = tf.keras.optimizers.Adam(learning_rate=0.02, beta_1=0.99, epsilon=1e-1)    
    step = 0
    content_targets = extractor(frame)['content']
    
    c = np.ones(frames[index].shape)

    #temporal flow
    mask = np.ones(frame.shape)
    omega = 0
    if len(results) > 0:
        flow_dict,backward_flow_dict,average_flow_dict = temporal.create_flow_list(index,J,frames)
        
        c_list = temporal.create_c_list(index,average_flow_dict,backward_flow_dict,J,frames)

        omega = {}
        c = {}

        for i in J:
            if index - i < 0:
                break
            omega[i] = tf.convert_to_tensor([temporal.warp_flow(results[index - i][0].numpy(), flow_dict[i][0])])
            c[i] = temporal.create_c_long(i, c_list, J)
        
        frame = tf.convert_to_tensor([temporal.warp_flow(results[-1][0].numpy(), flow_dict[1][0])])

    image = tf.Variable(frame)
    
    for n in range(epochs):
        for m in range(steps_per_epoch):
            
            train_step(image, omega, c, index, num_content_layers, num_style_layers, style_targets, content_targets)
            print(".", end='', flush=True)
        step += 1
        print("Train epoch: {}".format(step))
    # utils.tensor_to_image(image,count)
    # utils.tensor_to_image(image)
    end_frame_time = time.time()
    time_taken += end_frame_time-frame_time
    count += 1
    print("Frame {}/{} done: {:.1f}, Time taken: {}".format(count,len(frames),end_frame_time-frame_time,time.strftime("%H:%M:%S", time.gmtime(time_taken))))
    utils.save_image(image,index)
    results.append(image)
    

utils.get_video_from_frames(results,288,512,fps)

end = time.time()
print("Total time: {:.1f}".format(end-start))
