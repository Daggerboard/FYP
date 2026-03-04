import tensorflow as tf
import numpy as np

import math
import time
import utils
import model

from tensorflow.keras.applications.vgg19 import VGG19
from tensorflow.keras.models import Model

# import os
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1' 

content_path = "../Data/Content/YellowLabradorLooking_new.jpg"
style_path = "../Data/Style/style.png"

# content_image = utils.load_img(content_path)
style_image,_ = utils.load_img(style_path)

# x = tf.keras.applications.vgg19.preprocess_input(content_image*255)
# x = tf.image.resize(x, (224, 224))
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
# content_targets = extractor(content_image)['content']
# content_targets = extractor(content_image)['content']
# image = tf.Variable(content_image)

# opt = tf.keras.optimizers.Adam(learning_rate=0.02, beta_1=0.99, epsilon=1e-1)


def style_content_loss(outputs):
    style_weight=1e-2
    content_weight=1e4

    style_outputs = outputs['style']
    content_outputs = outputs['content']
    style_loss = tf.add_n([tf.reduce_mean((style_outputs[name]-style_targets[name])**2) 
                           for name in style_outputs.keys()])
    style_loss *= style_weight / num_style_layers

    content_loss = tf.add_n([tf.reduce_mean((content_outputs[name]-content_targets[name])**2) 
                             for name in content_outputs.keys()])
    content_loss *= content_weight / num_content_layers

    loss = style_loss + content_loss
    return loss

def train_step(image):
    with tf.GradientTape() as tape:
        outputs = extractor(image)
        loss = style_content_loss(outputs)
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
    print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
  except RuntimeError as e:
    # Memory growth must be set before GPUs have been initialized
    print(e)


tf.keras.backend.clear_session()
print("Session Cleared")

start = time.time()

frames, frame_height,frame_width,fps = utils.get_frames_from_video('../Data/Video/elefant_1280p.mp4')

epochs = 3
steps_per_epoch = 50
total_variation_weight=30

results = []
count = 0
for frame in frames:
    opt = tf.keras.optimizers.Adam(learning_rate=0.02, beta_1=0.99, epsilon=1e-1)
    step = 0
    content_targets = extractor(frame)['content']
    image = tf.Variable(frame)
    frame_time = time.time()
    for n in range(epochs):
        for m in range(steps_per_epoch):
            
            train_step(image)
            print(".", end='', flush=True)
        step += 1
        print("Train epoch: {}".format(step))
    # utils.tensor_to_image(image,count)
    # utils.tensor_to_image(image)
    end_frame_time = time.time()
    count += 1
    print("Frame {}/{} done: {:.1f}".format(count,len(frames),end_frame_time-frame_time))
    results.append(image)
    

utils.get_video_from_frames(results,288,512,fps)
end = time.time()
print("Total time: {:.1f}".format(end-start))
